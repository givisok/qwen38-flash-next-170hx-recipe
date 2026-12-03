#!/usr/bin/env python3
"""Host-only timing of the PLE row readers, as run on 2026-12-03: CT101 has no numpy,
so this runs inside the serving container as a separate CPU-only process:
  docker exec -i qwen-intel python3 - < scripts/ple_reader_bench.py
No GPU, no request to the server, nothing written: it reads rows of one PLE shard that
is already in the page cache."""
import json, collections, glob, os, subprocess, sys, time
M = "/models/qwen38fn-awq-g32"
idx_files = glob.glob(os.path.join(M, "*.index.json"))
print("index files:", [os.path.basename(f) for f in idx_files])
wm = json.load(open(idx_files[0]))["weight_map"]
ple = collections.Counter(v for k, v in wm.items() if "ple" in k.lower() or "ngram" in k.lower())
print("PLE tensors:", sum(1 for k in wm if "ple" in k.lower() or "ngram" in k.lower()), "in", len(ple), "files")
for f, c in sorted(ple.items(), key=lambda x: -x[1])[:5]:
    print("  ", f, c, f"{os.path.getsize(os.path.join(M, f)) / 1e9:.2f} GB")
ple_files = sorted(f for f in ple if f.startswith("official-fp8-ple"))
path = os.path.join(M, ple_files[7])
import mmap
import numpy as np
ROW = 160
n = 55296
size = os.path.getsize(path)
print(f"\nbench file {os.path.basename(path)} size {size / 1e9:.2f} GB, rows {n}, row bytes {ROW}")
fd = os.open(path, os.O_RDONLY)
nrows = size // ROW
rng = np.random.default_rng(0)
ids = np.sort(rng.integers(0, nrows, size=n))
ids_rand = rng.permutation(ids)
offs = (ids * ROW).tolist()
offs_rand = (ids_rand * ROW).tolist()
buf = bytearray(ROW)
view = memoryview(buf)


def preadv_loop(offsets):
    for o in offsets:
        if os.preadv(fd, [view], o) != ROW:
            raise RuntimeError("short read")


preadv_loop(offs)
preadv_loop(offs_rand)
for label, offsets in (("sorted", offs), ("unsorted", offs_rand)):
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        preadv_loop(offsets)
        best = min(best, time.perf_counter() - t0)
    print(f"preadv loop, {label}: {best * 1000:7.1f} ms = {best / n * 1e6:5.2f} us per row")
with open(path, "rb") as f:
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
raw = np.frombuffer(mm, dtype=np.uint8)
arr = raw[: nrows * ROW].reshape(nrows, ROW)
out = np.empty((n, ROW), dtype=np.uint8)
# cold arm (12-03 12:35 MSK): the first gather from a fresh mapping pays one minor
# fault per page - what a row not yet mapped costs in serving; the second gather is
# the re-touch case. preadv above never touches the page tables. Run per shard
# 7 / 9 / 11 it gave 1.11-1.24 / 0.11-0.14 us, a new row set in the same mapping
# 0.21-0.23 us (fault-around maps 64 KB = 409 rows per fault).
for label in ("first gather, page tables cold", "second gather", "third gather"):
    t0 = time.perf_counter()
    np.take(arr, ids, axis=0, out=out)
    dt = time.perf_counter() - t0
    print(f"mmap gather, {label}: {dt * 1000:7.1f} ms = {dt / n * 1e6:5.2f} us per row")
ids_new = np.sort(rng.integers(0, nrows, size=n))
t0 = time.perf_counter()
np.take(arr, ids_new, axis=0, out=out)
dt = time.perf_counter() - t0
print(f"mmap gather, new row set, same mapping: {dt * 1000:7.1f} ms = {dt / n * 1e6:5.2f} us per row")
for label, idx in (("sorted, warm", ids), ("unsorted, warm", ids_rand)):
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        np.take(arr, idx, axis=0, out=out)
        best = min(best, time.perf_counter() - t0)
    print(f"mmap gather, {label}: {best * 1000:7.1f} ms = {best / n * 1e6:5.2f} us per row")
per = n // 8
best = 1e9
for _ in range(3):
    t0 = time.perf_counter()
    for p in range(8):
        np.take(arr, ids[p * per:(p + 1) * per], axis=0, out=out[p * per:(p + 1) * per])
    best = min(best, time.perf_counter() - t0)
print(f"mmap gather, 8 planes x {per} rows: {best * 1000:7.1f} ms")
del arr, raw, out, idx
mm.close()
os.close(fd)
