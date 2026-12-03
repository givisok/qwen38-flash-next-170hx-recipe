# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp n-gram embeddings with device, host, disk and peer storage."""

import ctypes
import functools
import mmap
import os
import threading
import time
from collections.abc import Iterable

import numpy as np
import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm.config import get_current_vllm_config
from vllm.distributed import get_engram_dp_group, get_etp_group, get_tp_group
from vllm.distributed.engram_pool import EngramTable, get_engram_pool
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import is_fp8
from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.models.common.ops.sequence_parallel import sp_reduce_scatter, sp_shard
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.math_utils import round_up
from vllm.utils.platform_utils import is_uva_available

from ..common.ngram_embedding import (
    Qwen4ExpPLEDeviceEmbedding,
    Qwen4ExpPLEEmbedding,
    Qwen4ExpPLEEmbeddingMethod,
    Qwen4ExpPLEFp8EmbeddingMethod,
    Qwen4ExpPLENvFp4EmbeddingMethod,
    Qwen4ExpPLEPinnedHostEmbedding,
    Qwen4ExpPLESharedHostEmbedding,
    Qwen4ExpPLEUnquantizedEmbeddingMethod,
)
from ..common.ops.ple import ple_ngram_ids
from .host_staged_embedding import (
    Qwen4ExpPLEHostMemoryEmbedding,
    Qwen4ExpPLEHostStagedEmbedding,
)

logger = init_logger(__name__)

__all__ = [
    "Qwen4ExpPLEDeviceEmbedding",
    "Qwen4ExpPLEEmbedding",
    "Qwen4ExpPLEEmbeddingMethod",
    "Qwen4ExpPLEDiskOffloadEmbedding",
    "Qwen4ExpPLEFp8EmbeddingMethod",
    "Qwen4ExpPLEHostMemoryEmbedding",
    "Qwen4ExpPLEHostStagedEmbedding",
    "Qwen4ExpPLENvFp4EmbeddingMethod",
    "Qwen4ExpPLEPinnedHostEmbedding",
    "Qwen4ExpPLEUnquantizedEmbeddingMethod",
    "Qwen4ExpNGramEmbedding",
]


def _maps_entry(ptr: int) -> tuple[str, int]:
    """Return the path and file offset of `ptr` from `/proc/self/maps`."""
    with open("/proc/self/maps") as maps:
        for line in maps:
            fields = line.split(maxsplit=5)
            low, high = (int(bound, 16) for bound in fields[0].split("-"))
            if low <= ptr < high:
                path = fields[5].rstrip("\n") if len(fields) > 5 else ""
                return path, ptr - low + int(fields[2], 16)
    return "", 0


# The disk-offload reader gathers its rows straight out of read-only mappings
# of the shard files.  While every shard page is in the page cache a row is a
# memory read; once a page is missing, every page run gets a read-ahead hint
# before it is touched.  Looking at every page of the table stalls the main
# thread for about a second, so the check takes evenly spread samples of every
# file instead and runs rarely: pages only leave the cache under memory
# pressure, and while some are missing each step pays the hints, so then the
# reader looks again sooner.
_RESIDENCY_SAMPLE_CHUNKS = 16
_RESIDENCY_SAMPLE_PAGES = 256
_RESIDENT_SCAN_SECONDS = 60.0
_COLD_SCAN_SECONDS = 10.0

# A page costs a minor fault on its first touch through the mapping, about as
# much as the read of a row it replaces; so once every page is in the cache the
# reader touches them all in the background, one byte per fault-around window
# (the kernel maps the whole window on that fault), in chunks that let the main
# thread in between.  About two seconds and 100 MB of page tables for the table.
_MAP_CHUNK_BYTES = 8 << 20
_FAULT_AROUND_BYTES = 65536


def _map_shard(fd: int) -> tuple[mmap.mmap, int, int]:
    """Map a shard file read-only: the mapping, its address, its pages."""
    mapping = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
    pages = (len(mapping) + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    return mapping, np.frombuffer(mapping, dtype=np.uint8).ctypes.data, pages


@functools.lru_cache(maxsize=1)
def _mincore():
    """Look up libc's mincore once."""
    mincore = ctypes.CDLL(None).mincore
    mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    return mincore


def _pages_in_cache(address: int, pages: int) -> bool:
    """Return whether every page in a range is in the page cache (mincore)."""
    vector = np.empty(pages, dtype=np.uint8)
    if _mincore()(address, pages * mmap.PAGESIZE, vector.ctypes.data) != 0:
        return False
    return bool(np.all(vector & 1))


def _touch_pages(view: np.ndarray) -> None:
    """Read one byte per fault-around window of a mapped file."""
    for start in range(0, view.size, _MAP_CHUNK_BYTES):
        view[start : start + _MAP_CHUNK_BYTES : _FAULT_AROUND_BYTES].max()


class Qwen4ExpPLEDiskOffloadEmbedding(Qwen4ExpPLEHostStagedEmbedding):
    """PLE rows read on the host from the checkpoint shard files.

    No table is allocated; the rows stay in the safetensors files.
    Every ETP rank stages full rows, so no ETP reduction is needed.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._distinct_rows = {
            name: torch.empty_like(host).view(torch.uint8).flatten(0, 1)
            for name, (_, host) in self._planes.items()
        }
        self._dummy = get_current_vllm_config().load_config.load_format == "dummy"
        self._shards: dict[str, dict[int, torch.Tensor]] = {n: {} for n in self._planes}
        self._shard_size = 0
        self._bound = False
        self._fds: dict[str, int] = {}
        # One mapping per shard file: a resident row is then a memory read,
        # not a read syscall.
        self._maps: dict[str, tuple[mmap.mmap, int, int]] = {}
        self._sources: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        # Shards that sit next to each other in a file are gathered in one take.
        self._extents: dict[str, list[tuple[int, np.ndarray, int]]] = {}
        self._extent_of: dict[str, np.ndarray] = {}
        self._row_base: dict[str, np.ndarray] = {}
        self._resident = False
        self._scanned = 0.0
        self._populated = False

    def allocate_embedding_weight(
        self,
        num_embeddings: int,
        embedding_dim: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Allocate no rows; they stay in the checkpoint files."""
        return torch.empty(0, embedding_dim, dtype=dtype)

    def accept_checkpoint_shard(
        self,
        shard_index: int,
        loaded_weight: torch.Tensor,
        shard_size: int,
        name: str,
    ) -> None:
        """Keep a checkpoint shard as a zero-copy byte view of its storage."""
        if self._bound:
            raise RuntimeError("PLE disk offload does not support weight reload")
        dtype = getattr(self, name).dtype
        if loaded_weight.dtype != dtype:
            raise ValueError(
                f"PLE shard {name} dtype {loaded_weight.dtype} must match the "
                f"embedding dtype {dtype}; disk offload serves rows as stored"
            )
        if shard_index in self._shards[name]:
            raise ValueError(f"Duplicate PLE embedding shard {shard_index} {name}")
        self._shards[name][shard_index] = loaded_weight.view(torch.uint8)
        self._shard_size = shard_size

    def bind_file_shards(self) -> None:
        """Record each shard's file and offset and release the loader's views."""
        if self._bound or self._dummy:
            self._bound = True
            return
        for name, shards in self._shards.items():
            rows = sum(shard.shape[0] for shard in shards.values())
            if rows != self.org_vocab_size:
                raise ValueError(
                    f"PLE {name} shards cover {rows} of {self.org_vocab_size} rows"
                )
            fds = np.zeros(len(shards), np.int64)
            bases = np.zeros(len(shards), np.int64)
            paths: dict[int, str] = {}
            for index, shard in shards.items():
                # The loader hands over mmap views, so find their files here.
                path, offset = _maps_entry(shard.data_ptr())
                if not path or not os.path.isfile(path):
                    raise ValueError(
                        f"PLE embedding shard {index} {name} is not a "
                        f"file-backed view ({path or 'anonymous'})"
                    )
                if path not in self._fds:
                    self._fds[path] = os.open(path, os.O_RDONLY)
                    self._maps[path] = _map_shard(self._fds[path])
                fds[index], bases[index] = self._fds[path], offset
                paths[index] = path
            self._sources[name] = (fds, bases)
            self._bind_extents(name, shards, fds, bases, paths)
        self._shards.clear()
        self._bound = True
        self._scanned, self._resident = time.monotonic(), self._all_resident()
        self._after_scan(self._resident)

    def _bind_extents(
        self,
        name: str,
        shards: dict[int, torch.Tensor],
        fds: np.ndarray,
        bases: np.ndarray,
        paths: dict[int, str],
    ) -> None:
        """Take shards that sit next to each other in a file as one piece."""
        row_bytes = next(iter(shards.values())).shape[1]
        extent_of = np.zeros(len(shards), np.int64)
        row_base = np.zeros(len(shards), np.int64)
        extents: list[tuple[int, np.ndarray, int]] = []
        order = sorted(shards)
        run: list[int] = []
        for index, following in zip(order, order[1:] + [None]):
            if run:
                row_base[index] = row_base[run[-1]] + shards[run[-1]].shape[0]
            run.append(index)
            if following is not None and (
                fds[following] == fds[index]
                and bases[following] == bases[index] + shards[index].numel()
            ):
                continue
            count = sum(shards[i].numel() for i in run)
            start = int(bases[run[0]])
            extents.append(
                (
                    int(fds[run[0]]),
                    np.frombuffer(
                        self._maps[paths[run[0]]][0],
                        dtype=np.uint8,
                        count=count,
                        offset=start,
                    ).reshape(-1, row_bytes),
                    start + count,
                )
            )
            extent_of[run] = len(extents) - 1
            run = []
        self._extents[name] = extents
        self._extent_of[name] = extent_of
        self._row_base[name] = row_base

    def _gather_host_rows(self, ids: torch.Tensor) -> None:
        num_tokens = ids.shape[0]
        if not self._fds:
            for _, host in self._planes.values():
                host[:num_tokens].view(torch.uint8).zero_()
            return
        distinct, inverse = np.unique(ids.reshape(-1).numpy(), return_inverse=True)
        if distinct.size and not 0 <= distinct[0] <= distinct[-1] < self.org_vocab_size:
            raise IndexError(f"PLE id out of range for {self.org_vocab_size} rows")
        shard = distinct // self._shard_size
        local = distinct - shard * self._shard_size
        for name, (_, host) in self._planes.items():
            rows = self._distinct_rows[name][: distinct.size]
            self._read_rows(name, shard, local, rows)
            out = host[:num_tokens].flatten(0, 1).view(torch.uint8)
            np.take(rows.numpy(), inverse, axis=0, out=out.numpy())

    def _all_resident(self) -> bool:
        """Sample every shard file; False once a sampled page left the cache."""
        for _, address, pages in self._maps.values():
            for chunk in range(_RESIDENCY_SAMPLE_CHUNKS):
                start = chunk * pages // _RESIDENCY_SAMPLE_CHUNKS
                if not _pages_in_cache(
                    address + start * mmap.PAGESIZE,
                    min(_RESIDENCY_SAMPLE_PAGES, pages - start),
                ):
                    return False
        return True

    def _after_scan(self, resident: bool) -> None:
        """Once every page is in the cache, map them all in the background."""
        if not resident:
            self._populated = False
        elif not self._populated:
            self._populated = True
            threading.Thread(
                target=self._map_pages, name="ple-map-pages", daemon=True
            ).start()

    def _map_pages(self) -> None:
        """Touch every fault-around window of the shard files."""
        for mapping, _, _ in self._maps.values():
            _touch_pages(np.frombuffer(mapping, dtype=np.uint8))

    def _read_rows(
        self,
        name: str,
        shard: np.ndarray,
        local: np.ndarray,
        rows: torch.Tensor,
    ) -> None:
        """Read one plane's rows for sorted distinct ids into `rows`."""
        now = time.monotonic()
        after = _RESIDENT_SCAN_SECONDS if self._resident else _COLD_SCAN_SECONDS
        if now - self._scanned > after:
            self._scanned, resident = now, self._all_resident()
            if resident != self._resident:
                self._after_scan(resident)
            self._resident = resident
        fds, bases = self._sources[name]
        page, row_bytes = mmap.PAGESIZE, rows.shape[1]
        if not self._resident:
            # Queue every page run's read-ahead before the rows are touched.
            start = bases[shard] + local * row_bytes
            first, last = start // page, (start + row_bytes - 1) // page
            run = np.ones(first.size, dtype=bool)
            run[1:] = (first[1:] > last[:-1] + 1) | (shard[1:] != shard[:-1])
            for fd, lo, hi in zip(
                fds[shard[run]].tolist(),
                first[run].tolist(),
                last[np.roll(run, -1)].tolist(),
            ):
                os.posix_fadvise(
                    fd, lo * page, (hi - lo + 1) * page, os.POSIX_FADV_WILLNEED
                )
        # The rows are copied out of the mappings, one take per run of shards
        # that sit next to each other in a file: a page costs a fault on its
        # first touch, then plain memory, whatever the batch size.
        group = self._extent_of[name][shard]
        if not group.size:
            return
        offsets = self._row_base[name][shard] + local
        bounds = [
            0,
            *(np.flatnonzero(group[1:] != group[:-1]) + 1).tolist(),
            group.size,
        ]
        sizes: dict[int, int] = {}
        out = rows.numpy()
        for piece, begin, end in zip(
            group[bounds[:-1]].tolist(), bounds[:-1], bounds[1:]
        ):
            fd, table, end_offset = self._extents[name][piece]
            if sizes.setdefault(fd, os.fstat(fd).st_size) < end_offset:
                raise ValueError(
                    f"PLE shard file {os.readlink(f'/proc/self/fd/{fd}')} is "
                    f"truncated at offset {end_offset - row_bytes}"
                )
            np.take(table, offsets[begin:end], axis=0, out=out[begin:end])


class Qwen4ExpPLEPoolEmbedding(Qwen4ExpPLEDeviceEmbedding, WeightReloadValidator):
    """Serve FP8 PLE rows from shards split over an NVLink or RDMA peer group."""

    def validate_weight_reload(self) -> None:
        raise RuntimeError(
            "Qwen4Exp Engram pool tables cannot reload weights; restart the group"
        )

    def __init__(
        self,
        *args,
        embedding_method: Qwen4ExpPLEEmbeddingMethod,
        num_ngram_heads: int,
        max_total_tokens: int,
        **kwargs,
    ) -> None:
        if not isinstance(embedding_method, Qwen4ExpPLEFp8EmbeddingMethod):
            raise ValueError("Qwen4Exp Engram pool requires an FP8 PLE table")
        self._max_items = max_total_tokens * num_ngram_heads
        self.table: EngramTable | None = None
        self._loaded_ranges: list[tuple[int, int]] = []
        super().__init__(*args, embedding_method=embedding_method, **kwargs)
        if self.table is not None:
            start = self.table.row_start
            end = start + self.table.shard.shape[0]
            self.shard_indices.org_vocab_start_index = start
            self.shard_indices.org_vocab_end_index = end
            self.shard_indices.padded_org_vocab_start_index = start
            self.shard_indices.padded_org_vocab_end_index = end
            self.num_org_embeddings_per_partition = end - start
            if get_current_vllm_config().load_config.load_format == "dummy":
                self._loaded_ranges.append((start, end))

    def allocate_embedding_weight(
        self, num_embeddings: int, embedding_dim: int, dtype: torch.dtype
    ) -> torch.Tensor:
        if torch.get_default_device().type == "meta":
            return torch.empty(num_embeddings, embedding_dim, dtype=dtype)
        self.pool = get_engram_pool(self._max_items, embedding_dim)
        self.table = self.pool.table(num_embeddings, embedding_dim, self.prefix)
        return self.table.shard.view(dtype)

    def process_weights_after_loading(self) -> None:
        if self.table is None or self.weight.data_ptr() != self.table.shard.data_ptr():
            raise RuntimeError("Qwen4Exp PLE weight must alias its Engram pool shard")
        start = self.table.row_start
        end = start + self.table.shard.shape[0]
        cursor = start
        for first, last in sorted(self._loaded_ranges):
            if first != cursor:
                raise RuntimeError(f"Missing or overlapping PLE rows at {cursor}")
            cursor = last
        if cursor != end:
            raise RuntimeError(f"PLE rows covered through {cursor}, expected {end}")
        self.pool.ready(self.table)

    def record_checkpoint_rows(self, start: int, end: int) -> None:
        assert self.table is not None
        first = max(start, self.table.row_start)
        last = min(end, self.table.row_start + self.table.shard.shape[0])
        if first < last:
            self._loaded_ranges.append((first, last))

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        assert self.table is not None
        rows = self.pool.lookup([self.table], ngram_ids.unsqueeze(-2))[0]
        return rows[..., : self.embedding_dim].view(self.weight.dtype)


class Qwen4ExpNGramEmbedding(nn.Module):
    _MASK64 = (1 << 64) - 1
    _SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
    _SPLITMIX_M1 = 0xBF58476D1CE4E5B9
    _SPLITMIX_M2 = 0x94D049BB133111EB
    _PLE_LAYER_PRIME = 10007

    @classmethod
    def _splitmix64(cls, value: int) -> int:
        """Mix an integer into a deterministic unsigned 64-bit value."""
        value = (value + cls._SPLITMIX_GAMMA) & cls._MASK64
        value = ((value ^ (value >> 30)) * cls._SPLITMIX_M1) & cls._MASK64
        value = ((value ^ (value >> 27)) * cls._SPLITMIX_M2) & cls._MASK64
        return (value ^ (value >> 31)) & cls._MASK64

    @staticmethod
    def _is_prime_64(value: int) -> bool:
        """Return whether a 64-bit integer is prime."""
        if value < 2:
            return False
        for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
            if value % prime == 0:
                return value == prime
        exponent = value - 1
        shifts = 0
        while exponent % 2 == 0:
            exponent //= 2
            shifts += 1
        for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
            if base % value == 0:
                continue
            witness = pow(base, exponent, value)
            if witness in (1, value - 1):
                continue
            for _ in range(shifts - 1):
                witness = pow(witness, 2, value)
                if witness == value - 1:
                    break
            else:
                return False
        return True

    @classmethod
    def _nth_prime_after(cls, start: int, count: int) -> int:
        """Return the `count`-th prime strictly greater than `start`."""
        prime = int(start)
        for _ in range(count):
            candidate = prime + 1
            if candidate <= 2:
                prime = 2
                continue
            if candidate % 2 == 0:
                candidate += 1
            while not cls._is_prime_64(candidate):
                candidate += 2
            prime = candidate
        return prime

    @classmethod
    def _make_layer_multipliers(
        cls,
        *,
        ngram_size: int,
        unigram_vocab_size: int,
        seed: int,
        ple_dense_layer_id: int,
    ) -> list[int]:
        """Build deterministic hash multipliers for one PLE layer."""
        max_multiplier = ((1 << 63) - 1) // unigram_vocab_size
        half_bound = max(1, max_multiplier // 2)
        base_seed = seed + cls._PLE_LAYER_PRIME * ple_dense_layer_id
        multipliers = []
        for index in range(ngram_size):
            value = base_seed + cls._SPLITMIX_GAMMA * (index + 1)
            multipliers.append(2 * (cls._splitmix64(value) % half_bound) + 1)
        return multipliers

    @classmethod
    def _make_vocab_layout(
        cls,
        *,
        ngram_vocab_size_base: int,
        ngram_heads: int,
        ple_dense_layer_id: int,
    ) -> tuple[list[int], list[int], int]:
        """Build per-head vocabulary sizes, offsets, and total row count."""
        sizes: list[int] = []
        offsets: list[int] = []
        offset = 0
        for local_head in range(ngram_heads):
            global_head = ple_dense_layer_id * ngram_heads + local_head
            size = cls._nth_prime_after(ngram_vocab_size_base - 1, global_head + 1)
            sizes.append(size)
            offsets.append(offset)
            offset += size
        return sizes, offsets, offset

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        embedding_dim: int,
        ple_dense_layer_id: int,
        max_total_tokens: int,
        *,
        data_parallel_rank: int,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
        params_dtype: torch.dtype | None = None,
        use_sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        self.use_sequence_parallel = use_sequence_parallel
        self.embedding_dim = embedding_dim
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        if self.ngram_size < 2:
            raise ValueError(f"ngram_size must be >= 2, got {self.ngram_size}")
        if self.heads_per_ngram <= 0:
            raise ValueError(f"heads_per_ngram must be > 0, got {self.heads_per_ngram}")
        if embedding_dim % self.ngram_heads:
            raise ValueError(
                "ple_embed_dim must be divisible by total ngram heads: "
                f"{embedding_dim} % {self.ngram_heads} != 0"
            )
        self.head_dim = embedding_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)
        self.unigram_vocab_size = int(config.vocab_size)
        self.split_ngram_parts = int(getattr(config, "split_ngram_parts", 512))
        if self.split_ngram_parts <= 0:
            raise ValueError("split_ngram_parts must be positive")

        multipliers = self._make_layer_multipliers(
            ngram_size=self.ngram_size,
            unigram_vocab_size=self.unigram_vocab_size,
            seed=int(getattr(config, "seed", 1234)),
            ple_dense_layer_id=ple_dense_layer_id,
        )
        self.register_buffer(
            "layer_multipliers",
            torch.tensor(multipliers, dtype=torch.long),
            persistent=True,
        )

        sizes, offsets, total_vocab_size = self._make_vocab_layout(
            ngram_vocab_size_base=int(config.ngram_vocab_size_base),
            ngram_heads=self.ngram_heads,
            ple_dense_layer_id=ple_dense_layer_id,
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(sizes, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(offsets, dtype=torch.long),
            persistent=True,
        )
        divisor = int(config.make_ngram_vocab_size_divisible_by)
        padded_vocab_size = round_up(total_vocab_size, divisor)
        embedding_prefix = f"{prefix}.ngram_embedding"
        embedding_quant_method = Qwen4ExpPLEEmbeddingMethod.from_quant_config(
            quant_config,
            embedding_prefix,
            getattr(config, "ple_embedding_dtype", None),
        )
        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
        engram_config = get_current_vllm_config().engram_config
        embedding_cls: type[Qwen4ExpPLEEmbedding] = (
            Qwen4ExpPLEPoolEmbedding
            if engram_config is not None and engram_config.peer_group_size
            else Qwen4ExpPLEDiskOffloadEmbedding
            if engram_config is not None and engram_config.disk_offload
            else Qwen4ExpPLESharedHostEmbedding
            if engram_config is not None
            and engram_config.dp_shared_memory
            and get_engram_dp_group() is not None
            else Qwen4ExpPLEPinnedHostEmbedding
            if engram_config is not None and engram_config.cpu_offload
            else Qwen4ExpPLEDeviceEmbedding
        )
        if (
            issubclass(embedding_cls, Qwen4ExpPLEPinnedHostEmbedding)
            and not is_uva_available()
        ):
            logger.info_once(
                "UVA is unavailable; staging the CPU-offloaded PLE rows from host RAM."
            )
            embedding_cls = Qwen4ExpPLEHostMemoryEmbedding
        # Disk/shared state is loader-owned, and processed-weight loading cannot
        # materialize the ordinary attributes used by host staging.
        if embedding_cls in (
            Qwen4ExpPLEDiskOffloadEmbedding,
            Qwen4ExpPLESharedHostEmbedding,
            Qwen4ExpPLEHostMemoryEmbedding,
        ):
            embedding_quant_method.supports_pre_processed_weights = False
        # A TP reduce-scatter covers all vocabulary owners only when ETP=TP.
        # Disk-offload ranks hold full rows, so they only shard tokens.
        self.use_reduce_scatter = (
            self.use_sequence_parallel
            and get_etp_group().world_size == get_tp_group().world_size
            and embedding_cls is not Qwen4ExpPLEDiskOffloadEmbedding
        )
        self.ngram_embedding = embedding_cls(
            padded_vocab_size,
            self.head_dim,
            params_dtype=params_dtype,
            padding_size=divisor,
            prefix=embedding_prefix,
            embedding_method=embedding_quant_method,
            num_ngram_heads=self.ngram_heads,
            max_total_tokens=max_total_tokens,
            data_parallel_rank=data_parallel_rank,
            reduce_results=not self.use_reduce_scatter,
        )
        if self.ngram_embedding.supports_prefetch:
            # The side-stream lookup outlives eager-break args, whose
            # graph-pool storage later segments may reuse.
            self._prefetch_ids = torch.empty(
                max_total_tokens, self.ngram_heads, dtype=torch.long
            )
        weight = self.ngram_embedding.weight
        logger.info(
            "Initialized PLE embedding %s: "
            "quantization_config=%s, quantization_method=%s, "
            "weight_dtype=%s, weight_device=%s, pinned=%s",
            embedding_prefix,
            type(quant_config).__name__,
            type(embedding_quant_method).__name__,
            weight.dtype,
            weight.device,
            weight.is_pinned(),
        )

    def process_weights_after_loading(self) -> None:
        if self.ngram_embedding.supports_prefetch and self._prefetch_ids.is_meta:
            self._prefetch_ids = torch.empty_like(
                self._prefetch_ids, device=self.layer_multipliers.device
            )

    @staticmethod
    def _shift_precompute(
        tokens: torch.Tensor, eos_token_id: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if tokens.dim() != 2:
            raise ValueError("tokens must be a 2D tensor")
        batch_size, seq_len = tokens.shape
        positions = torch.arange(seq_len, device=tokens.device, dtype=torch.int64)
        eos_positions = torch.where(tokens == eos_token_id, positions, -1)
        previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
        previous_eos = torch.cat(
            [
                eos_positions.new_full((batch_size, 1), -1),
                previous_eos_inclusive[:, :-1],
            ],
            dim=1,
        )
        return positions, positions.unsqueeze(0) - previous_eos - 1

    @staticmethod
    def _shift_apply(
        tokens: torch.Tensor,
        positions: torch.Tensor,
        position_in_segment: torch.Tensor,
        shift: int,
        eos_token_id: int,
    ) -> torch.Tensor:
        if shift == 0:
            return tokens
        source = positions - shift
        gather_indices = source.clamp_min(0).unsqueeze(0).expand(tokens.shape[0], -1)
        shifted = tokens.gather(1, gather_indices)
        valid = (source.unsqueeze(0) >= 0) & (position_in_segment >= shift)
        return torch.where(valid, shifted, tokens.new_full((), eos_token_id))

    def compute_ngram_ids(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute n-gram embedding indices for the current request layout."""
        input_ids = input_ids.reshape(-1)
        num_reqs = query_start_loc.numel() - 1
        num_tokens = input_ids.shape[0]

        if input_ids.is_cuda:
            return ple_ngram_ids(
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
                layer_multipliers=self.layer_multipliers,
                ngram_heads_vocab_sizes=self.ngram_heads_vocab_sizes,
                ngram_heads_offsets=self.ngram_heads_offsets,
                eos_token_id=self.eos_token_id,
                heads_per_ngram=self.heads_per_ngram,
                output=output,
            )
        input_ids = input_ids.long()
        query_start_loc = query_start_loc.long()
        positions = torch.arange(num_tokens, device=input_ids.device, dtype=torch.int64)
        packed = torch.full(
            (num_reqs, num_tokens),
            self.eos_token_id,
            device=input_ids.device,
            dtype=torch.int64,
        )
        request_indices = torch.searchsorted(query_start_loc, positions, right=True) - 1
        request_indices.clamp_(max=num_reqs - 1)
        columns = (positions - query_start_loc[request_indices]).clamp(
            0, packed.shape[1] - 1
        )
        packed[request_indices, columns] = input_ids
        ngram_context = ngram_context[:num_reqs].to(
            device=input_ids.device, dtype=torch.long
        )

        context = torch.cat([ngram_context, packed], dim=-1)
        positions_2d, position_in_segment = self._shift_precompute(
            context, self.eos_token_id
        )
        shifted = [context]
        for shift in range(1, self.ngram_size):
            shifted.append(
                self._shift_apply(
                    context,
                    positions_2d,
                    position_in_segment,
                    shift,
                    self.eos_token_id,
                )
            )
        adjusted_columns = columns + self.ngram_size - 1
        id_blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for index in range(1, ngram):
                mixed = torch.bitwise_xor(
                    mixed, shifted[index] * self.layer_multipliers[index]
                )
            sizes = self.ngram_heads_vocab_sizes[start:end]
            offsets = self.ngram_heads_offsets[start:end]
            ids = torch.remainder(mixed.unsqueeze(-1), sizes) + offsets
            id_blocks.append(ids[request_indices, adjusted_columns])
        return torch.cat(id_blocks, dim=-1)

    def _sp_shard_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Shard embedding token rows, optionally reducing vocabulary contributions."""
        # Each embedding element has one vocabulary owner, including FP8 bytes.
        output_dtype = embeddings.dtype
        if is_fp8(embeddings):
            embeddings = embeddings.view(torch.int8)
        if self.use_reduce_scatter:
            embeddings = sp_reduce_scatter(embeddings)
        else:
            embeddings = sp_shard(embeddings)
        return embeddings.view(output_dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> torch.Tensor:
        """Return full embeddings or a token shard after combining vocabulary owners."""
        embedding = self.ngram_embedding
        if embedding.supports_prefetch:
            # Prefetch contains full tokens even when hidden states are sharded.
            embeddings = embedding.finalize_prefetch(total_tokens=input_ids.shape[0])
        elif isinstance(embedding, Qwen4ExpPLEHostStagedEmbedding):
            embeddings = embedding.staged_rows(input_ids.shape[0])
        else:
            ngram_ids = self.compute_ngram_ids(
                input_ids, query_start_loc, ngram_context
            )
            embeddings = embedding(ngram_ids).flatten(-2)
        if not self.use_sequence_parallel:
            return embeddings
        return self._sp_shard_embeddings(embeddings)

    def start_prefetch(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> None:
        """Start the pinned lookup while the preceding decoder layer runs."""
        embedding = self.ngram_embedding
        if not embedding.supports_prefetch:
            return
        ngram_ids = self.compute_ngram_ids(
            input_ids,
            query_start_loc,
            ngram_context,
            output=self._prefetch_ids[: input_ids.numel()],
        )
        embedding.start_prefetch(ngram_ids)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load hash buffers and checkpoint-split embedding rows."""
        persistent_buffers = {
            "layer_multipliers": self.layer_multipliers,
            "ngram_heads_offsets": self.ngram_heads_offsets,
            "ngram_heads_vocab_sizes": self.ngram_heads_vocab_sizes,
        }
        loaded: set[str] = set()
        regular_weights: list[tuple[str, torch.Tensor]] = []
        shard_prefix = "ngram_embedding.shard_"
        embedding = self.ngram_embedding
        method = getattr(embedding, "embedding_method", None)
        nvfp4_method = (
            method if isinstance(method, Qwen4ExpPLENvFp4EmbeddingMethod) else None
        )
        # NVFP4 tables split their block scales into shards like the rows.
        shard_parameters = ("weight", "weight_scale") if nvfp4_method else ("weight",)
        shard_size = (
            embedding.org_vocab_size + self.split_ngram_parts - 1
        ) // self.split_ngram_parts

        for name, loaded_weight in weights:
            leaf_name = name.rsplit(".", 1)[-1]
            if leaf_name.startswith("hashstats_") or leaf_name == "token_lookup":
                continue
            if name in persistent_buffers:
                buffer = persistent_buffers[name]
                if buffer.shape != loaded_weight.shape:
                    raise ValueError(
                        f"Shape mismatch for {name}: expected "
                        f"{tuple(buffer.shape)}, got {tuple(loaded_weight.shape)}"
                    )
                buffer.copy_(loaded_weight.to(device=buffer.device, dtype=buffer.dtype))
                loaded.add(name)
                continue
            if name.startswith(shard_prefix):
                shard_text, _, suffix = name[len(shard_prefix) :].partition(".")
                if not shard_text.isdigit() or suffix not in shard_parameters:
                    regular_weights.append((name, loaded_weight))
                    continue
                shard_index = int(shard_text)
                if shard_index >= self.split_ngram_parts:
                    raise ValueError(
                        f"PLE embedding shard index {shard_index} exceeds "
                        f"split_ngram_parts={self.split_ngram_parts}"
                    )
                checkpoint_start = shard_index * shard_size
                expected_rows = max(
                    0,
                    min(shard_size, embedding.org_vocab_size - checkpoint_start),
                )
                parameter = getattr(embedding, suffix)
                expected_shape = (expected_rows, parameter.shape[1])
                if tuple(loaded_weight.shape) != expected_shape:
                    raise ValueError(
                        f"Shape mismatch for PLE embedding shard {shard_index} "
                        f"{suffix}: expected {expected_shape}, got "
                        f"{tuple(loaded_weight.shape)}"
                    )
                # A cast would silently reinterpret packed E2M1 bytes.
                if nvfp4_method is not None and loaded_weight.dtype != parameter.dtype:
                    raise ValueError(
                        f"NVFP4 PLE shard {shard_index} {suffix} requires "
                        f"{parameter.dtype}, got {loaded_weight.dtype}"
                    )
                if isinstance(embedding, Qwen4ExpPLEDiskOffloadEmbedding):
                    embedding.accept_checkpoint_shard(
                        shard_index, loaded_weight, shard_size, suffix
                    )
                else:
                    parameter.weight_loader(
                        parameter,
                        loaded_weight,
                        checkpoint_start=checkpoint_start,
                    )
                    if isinstance(embedding, Qwen4ExpPLEPoolEmbedding):
                        embedding.record_checkpoint_rows(
                            checkpoint_start, checkpoint_start + expected_rows
                        )
                loaded.add(f"ngram_embedding.{suffix}")
                continue
            if nvfp4_method is not None and name in (
                "ngram_embedding.weight",
                "ngram_embedding.weight_scale",
            ):
                raise ValueError(
                    f"NVFP4 PLE tables must be stored as {shard_prefix}<i>.weight "
                    f"and {shard_prefix}<i>.weight_scale shards, got unsharded {name}"
                )
            regular_weights.append((name, loaded_weight))

        if regular_weights:
            loaded.update(AutoWeightsLoader(self).load_weights(regular_weights))
            if isinstance(embedding, Qwen4ExpPLEPoolEmbedding):
                for name, _ in regular_weights:
                    if name == "ngram_embedding.weight":
                        embedding.record_checkpoint_rows(0, embedding.org_vocab_size)
        return loaded


def stage_host_rows(
    modules: list[tuple[Qwen4ExpNGramEmbedding, Qwen4ExpPLEHostStagedEmbedding]],
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
) -> None:
    """Stage host-side PLE rows for one step behind one stream sync.

    The ids hash this step's tokens, which the previous step samples on the
    GPU, so the host read has to wait for them.
    """
    num_tokens = input_ids.shape[0]
    for module, embedding in modules:
        ids = module.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
        embedding.copy_ids_to_host(ids)
    if input_ids.device.type != "cpu":
        with gpu_sync_allowed():
            torch.accelerator.current_stream().synchronize()
    for _, embedding in modules:
        embedding.stage_rows(num_tokens)
