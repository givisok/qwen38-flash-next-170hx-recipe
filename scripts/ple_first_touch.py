#!/usr/bin/env python3
"""Host-only: the price of a row's FIRST TOUCH through a mapping, and of mapping
the pages up front (2026-12-03; found in reader v2's first serving profile).

Runs inside the serving container as a separate CPU-only process
(docker exec -i qwen-intel python3 - <this_file> <variant>):
  cold      fresh id sets (every row a first touch), then the same sets again
  touch     the same, after touching one byte per 64 KB of every file
  madvise   the same, after madvise(MADV_POPULATE_READ) (fails here: EINVAL)
No GPU, no request to the server, nothing written; the mapping dies with the
process.  A decode round reads one row per head and sequence: N x 16 rows.
"""
import ctypes
import glob
import json
import mmap
import os
import struct
import sys
import time

import numpy as np

variant = sys.argv[1] if len(sys.argv) > 1 else "cold"
M = "/models/qwen38fn-awq-g32"
ROW = 160
PAGE = mmap.PAGESIZE
P = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
libc = ctypes.CDLL(None, use_errno=True)
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]

wm = json.load(open(glob.glob(os.path.join(M, "*.index.json"))[0]))["weight_map"]
files = sorted(set(v for k, v in wm.items() if k.startswith(P)))
mappings = [mmap.mmap(os.open(os.path.join(M, f), os.O_RDONLY), 0, access=mmap.ACCESS_READ) for f in files]


def file_rows(path, m):
    """The file's data section as rows (behind the safetensors header)."""
    with open(path, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]
    base = 8 + n
    count = (len(m) - base) // ROW * ROW
    return np.frombuffer(m, dtype=np.uint8, count=count, offset=base).reshape(-1, ROW)


extents = [file_rows(os.path.join(M, f), m) for f, m in zip(files, mappings)]
starts = np.cumsum([0] + [a.shape[0] for a in extents])  # the row each file's rows start at
VOCAB = int(starts[-1])


def pte_kb():
    for line in open("/proc/self/status"):
        if line.startswith("VmPTE:"):
            return int(line.split()[1])
    return -1


def gather(ids):
    """Reader v2's host staging: unique, index maths, one take per file."""
    distinct, inverse = np.unique(ids, return_inverse=True)
    group = np.searchsorted(starts, distinct, side="right") - 1
    local = distinct - starts[group]
    bounds = [0, *(np.flatnonzero(group[1:] != group[:-1]) + 1).tolist(), group.size]
    rows = np.empty((distinct.size, ROW), np.uint8)
    for piece, begin, end in zip(group[bounds[:-1]].tolist(), bounds[:-1], bounds[1:]):
        np.take(extents[piece], local[begin:end], axis=0, out=rows[begin:end])
    out = np.empty((ids.size, ROW), np.uint8)
    np.take(rows, inverse, axis=0, out=out)


def timed(fn, *a):
    t0 = time.perf_counter_ns()
    fn(*a)
    return (time.perf_counter_ns() - t0) / 1e3


print(f"variant {variant}: {len(extents)} files, {VOCAB} rows, page tables {pte_kb()} kB")
if variant == "touch":
    t0 = time.perf_counter_ns()
    for m in mappings:  # what reader v3 does in its background thread, in 8 MB chunks
        view = np.frombuffer(m, dtype=np.uint8)
        for start in range(0, view.size, 8 << 20):
            view[start : start + (8 << 20) : 65536].max()
    ms = (time.perf_counter_ns() - t0) / 1e6
    print(f"touch one byte per 64 KB: {ms:.0f} ms, page tables {pte_kb()} kB")
elif variant == "madvise":
    errors = []
    for m in mappings:
        ctypes.set_errno(0)
        rc = libc.madvise(np.frombuffer(m, dtype=np.uint8).ctypes.data, len(m) & ~(PAGE - 1), 23)
        if rc != 0:
            errors.append(ctypes.get_errno())
    print(f"madvise(MADV_POPULATE_READ): errors {errors[:3]}, page tables {pte_kb()} kB")
rng = np.random.default_rng(2026)
SETS = 16
for n in (1, 4, 8):
    sets = [rng.integers(0, VOCAB, size=n * 16, dtype=np.int64) for _ in range(SETS)]
    first = [timed(gather, ids) for ids in sets]
    again = [timed(gather, ids) for ids in sets]  # the same rows: every page is mapped now
    print(f"  N={n:>2} rows {n * 16:>3}: new rows  median {np.median(first):6.0f} us  "
          f"min {min(first):6.0f}  max {max(first):6.0f} | again {np.median(again):6.0f} us")
