#!/usr/bin/env python3
"""Host-only timing of the PLE row reader at DECODE-sized batches (2026-12-03).

Runs inside the serving container as a separate CPU-only process
(docker exec -i qwen-intel python3 - < this file): no GPU, no request to the
server, nothing written. It maps the 33 real PLE shard files and times the
complete host staging of one call (unique -> reads -> rows into the output)
for the readers compared today:
  upstream   per-row posix_fadvise + preadv (torch index maths)
  v1         gather per shard, 128 pieces (deployed 13:27 MSK)
  refine     per-row preadv without fadvise (branch 7dff598e5d, small batches)
  lean128    gather per shard without the per-piece fstat / tensor indexing
  np-row     numpy index maths + per-row preadv
  np-gather  numpy index maths + gather per CONTIGUOUS FILE EXTENT (<= 33 pieces)
A decode step of N streams reads N * 5 tokens * 16 heads rows.
"""
import collections
import glob
import json
import mmap
import os
import struct
import time

import numpy as np
import torch

M = "/models/qwen38fn-awq-g32"
ROW = 160
P = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"

wm = json.load(open(glob.glob(os.path.join(M, "*.index.json"))[0]))["weight_map"]
shards = sorted(
    (int(k[len(P):-len(".weight")]), v)
    for k, v in wm.items()
    if k.startswith(P) and k.endswith(".weight")
)
SHARD_ROWS = None
layout = []  # (shard index, path, absolute byte offset, rows)
for i, f in shards:
    path = os.path.join(M, f)
    with open(path, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]
        head = json.loads(h.read(n))
    lo, hi = head[P + f"{i}.weight"]["data_offsets"]
    assert (hi - lo) % ROW == 0
    SHARD_ROWS = (hi - lo) // ROW
    layout.append((i, path, 8 + n + lo, SHARD_ROWS))
VOCAB = len(layout) * SHARD_ROWS
print(f"{len(layout)} shards x {SHARD_ROWS} rows = {VOCAB} rows, {len(set(p for _, p, _, _ in layout))} files")

fds_of = {}
maps = {}
for _, path, _, _ in layout:
    if path not in fds_of:
        fds_of[path] = os.open(path, os.O_RDONLY)
        maps[path] = mmap.mmap(fds_of[path], 0, access=mmap.ACCESS_READ)
fd = np.array([fds_of[p] for _, p, _, _ in layout], dtype=np.int64)
base = np.array([o for _, _, o, _ in layout], dtype=np.int64)
fd_t, base_t = torch.from_numpy(fd), torch.from_numpy(base)
tables = [  # one array per shard
    np.frombuffer(maps[p], dtype=np.uint8, count=r * ROW, offset=o).reshape(r, ROW)
    for _, p, o, r in layout
]
# contiguous extents: maximal runs of consecutive shards adjacent inside one file
extent_of = np.empty(len(layout), dtype=np.int64)
extents = []  # (array, row offset of each member shard inside the array)
start = 0
for k in range(1, len(layout) + 1):
    same_file = k < len(layout) and layout[k][1] == layout[k - 1][1]
    adjacent = same_file and layout[k][2] == layout[k - 1][2] + layout[k - 1][3] * ROW
    if k == len(layout) or not adjacent:
        first_off = layout[start][2]
        nbytes = sum(r * ROW for _, _, _, r in layout[start:k])
        arr = np.frombuffer(maps[layout[start][1]], dtype=np.uint8, count=nbytes, offset=first_off).reshape(-1, ROW)
        offs = np.array([(o - first_off) // ROW for _, _, o, _ in layout[start:k]], dtype=np.int64)
        extent_of[start:k] = len(extents)
        extents.append((arr, offs))
        start = k
row_base = np.zeros(len(layout), dtype=np.int64)
for e, (arr, offs) in enumerate(extents):
    members = np.flatnonzero(extent_of == e)
    row_base[members] = offs
print(f"contiguous extents: {len(extents)} (rows per extent {sorted(set(a.shape[0] for a, _ in extents))})")

MAXROWS = 16 * 5 * 16
rows_t = torch.empty(MAXROWS, ROW, dtype=torch.uint8)
rows_np = rows_t.numpy()
out_t = torch.empty(MAXROWS, ROW, dtype=torch.uint8)
out_np = out_t.numpy()
preadv, fadvise = os.preadv, os.posix_fadvise
WILLNEED = os.POSIX_FADV_WILLNEED


def torch_prep(ids_t):
    ids, inverse = ids_t.flatten().unique(return_inverse=True)
    shard = ids // SHARD_ROWS
    return ids, inverse, shard, ids - shard * SHARD_ROWS


def upstream(ids_t):
    ids, inverse, shard, local = torch_prep(ids_t)
    start = base_t[shard] + local * ROW
    first, last = start // 4096, (start + ROW - 1) // 4096
    run = torch.ones_like(first, dtype=torch.bool)
    run[1:] = (first[1:] > last[:-1] + 1) | (shard[1:] != shard[:-1])
    for f, lo, hi in zip(fd_t[shard[run]].tolist(), first[run].tolist(), last[run.roll(-1)].tolist()):
        fadvise(f, lo * 4096, (hi - lo + 1) * 4096, WILLNEED)
    n = ids.numel()
    for row, f, off in zip(rows_t[:n].numpy(), fd_t[shard].tolist(), start.tolist()):
        if preadv(f, [row], off) != ROW:
            raise RuntimeError("short read")
    torch.index_select(rows_t[:n], 0, inverse, out=out_t[: inverse.numel()])


def v1(ids_t):
    ids, inverse, shard, local = torch_prep(ids_t)
    start = base_t[shard] + local * ROW
    index, count = shard.unique_consecutive(return_counts=True)
    local_rows, out, start_rows = local.numpy(), rows_t.numpy(), start.numpy()
    begin, sizes = 0, {}
    for piece, end in zip(index.tolist(), count.cumsum(0).tolist()):
        f, limit = int(fd_t[piece]), int(start_rows[end - 1]) + ROW
        if os.fstat(f).st_size < limit:
            raise RuntimeError("truncated")
        np.take(tables[piece], local_rows[begin:end], axis=0, out=out[begin:end])
        begin = end
    torch.index_select(rows_t[: ids.numel()], 0, inverse, out=out_t[: inverse.numel()])


def refine(ids_t):
    ids, inverse, shard, local = torch_prep(ids_t)
    start = base_t[shard] + local * ROW
    n = ids.numel()
    for row, f, off in zip(rows_t[:n].numpy(), fd_t[shard].tolist(), start.tolist()):
        if preadv(f, [row], off) != ROW:
            raise RuntimeError("short read")
    torch.index_select(rows_t[:n], 0, inverse, out=out_t[: inverse.numel()])


def lean128(ids_t):
    ids, inverse, shard, local = torch_prep(ids_t)
    start = base_t[shard] + local * ROW
    index, count = shard.unique_consecutive(return_counts=True)
    local_rows, out = local.numpy(), rows_t.numpy()
    fd_of = fd_t.tolist()
    begin = 0
    for piece, end in zip(index.tolist(), count.cumsum(0).tolist()):
        np.take(tables[piece], local_rows[begin:end], axis=0, out=out[begin:end])
        begin = end
    torch.index_select(rows_t[: ids.numel()], 0, inverse, out=out_t[: inverse.numel()])


def np_prep(ids_t):
    flat = ids_t.reshape(-1).numpy()
    uid, inverse = np.unique(flat, return_inverse=True)
    shard = uid // SHARD_ROWS
    return uid.size, inverse, shard, uid - shard * SHARD_ROWS


def np_row(ids_t):
    n, inverse, shard, local = np_prep(ids_t)
    offs = (base[shard] + local * ROW).tolist()
    for row, f, off in zip(rows_np[:n], fd[shard].tolist(), offs):
        if preadv(f, [row], off) != ROW:
            raise RuntimeError("short read")
    np.take(rows_np[:n], inverse, axis=0, out=out_np[: inverse.size])


def gather_extents(ids_t, per_shard=False):
    n, inverse, shard, local = np_prep(ids_t)
    group = shard if per_shard else extent_of[shard]
    local_rows = row_base[shard] + local if not per_shard else local
    bounds = np.flatnonzero(group[1:] != group[:-1]) + 1
    begins, ends = np.r_[0, bounds].tolist(), np.r_[bounds, n].tolist()
    for b, e in zip(begins, ends):
        arr = tables[group[b]] if per_shard else extents[group[b]][0]
        np.take(arr, local_rows[b:e], axis=0, out=rows_np[b:e])
    np.take(rows_np[:n], inverse, axis=0, out=out_np[: inverse.size])


VARIANTS = [
    ("upstream", upstream),
    ("v1", v1),
    ("refine", refine),
    ("lean128", lean128),
    ("np-row", np_row),
    ("np-gather128", lambda t: gather_extents(t, True)),
    ("np-gather-extent", gather_extents),
]

rng = np.random.default_rng(12)
SETS = 12
print(f"\nper call, us (median of {SETS} id sets, warm page tables; min in brackets)")
print(f"{'N':>3} {'rows':>5} {'pieces':>6} | " + " | ".join(f"{name:>16}" for name, _ in VARIANTS))
for n_streams in (1, 2, 4, 6, 8, 16):
    r = n_streams * 80
    sets = [torch.from_numpy(rng.integers(0, VOCAB, size=(n_streams * 5, 16), dtype=np.int64)) for _ in range(SETS)]
    pieces = len(np.unique(np.unique(sets[0].reshape(-1).numpy()) // SHARD_ROWS))
    results = {}
    for name, fn in VARIANTS:
        for s in sets:  # warm-up: map the pages, fill the caches
            fn(s)
        out_t.zero_()
        times = []
        for s in sets:
            t0 = time.perf_counter_ns()
            fn(s)
            times.append((time.perf_counter_ns() - t0) / 1e3)
        results[name] = (float(np.median(times)), min(times))
        if name == "upstream":
            ref = out_np[:r * 16].copy()
        elif not np.array_equal(ref, out_np[:r * 16]):
            results[name] = (float("nan"), float("nan"))
    print(f"{n_streams:>3} {r:>5} {pieces:>6} | " + " | ".join(f"{results[name][0]:>9.0f} [{results[name][1]:>5.0f}]" for name, _ in VARIANTS))

# first touch: a fresh id set in this (fresh) mapping pays one minor fault per page
for n_streams in (1, 4, 8):
    s = torch.from_numpy(rng.integers(0, VOCAB, size=(n_streams * 5, 16), dtype=np.int64))
    t0 = time.perf_counter_ns()
    gather_extents(s)
    first = (time.perf_counter_ns() - t0) / 1e3
    t0 = time.perf_counter_ns()
    gather_extents(s)
    second = (time.perf_counter_ns() - t0) / 1e3
    print(f"np-gather-extent N={n_streams}: first touch {first:.0f} us, second {second:.0f} us")
