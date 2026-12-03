#!/usr/bin/env python3
"""CPU-only, inside the serving container, reads only: what remains in the PLE row
read once the per-row preadv is gone - the cost of the per-row posix_fadvise the
reader also issues, and the real checkpoint's shard layout."""
import collections
import glob
import json
import mmap
import os
import time

import numpy as np

M = "/models/qwen38fn-awq-g32"
cfg = json.load(open(os.path.join(M, "config.json")))
tc = cfg.get("text_config", cfg)
for k in ("ngram_size", "heads_per_ngram", "ngram_vocab_size_base",
          "split_ngram_parts", "make_ngram_vocab_size_divisible_by",
          "ple_embed_dim", "ple_embedding_dtype"):
    print(f"  {k}: {tc.get(k, cfg.get(k))}")
idx = glob.glob(os.path.join(M, "*.index.json"))
print("index files:", [os.path.basename(f) for f in idx])
wm = json.load(open(idx[0]))["weight_map"]
kinds = collections.Counter()
for k in wm:
    if "ngram_embedding" in k:
        kinds["shard." + k.split(".")[-1] if ".shard_" in k else k] += 1
print("ngram tensors by kind:", dict(kinds))
ple_files = sorted({v for k, v in wm.items() if ".shard_" in k and "ngram_embedding" in k})
print("files holding ngram shards:", len(ple_files))

files = sorted(glob.glob(os.path.join(M, "official-fp8-ple-model-*.safetensors")))
path = files[7]
ROW = 160
size = os.path.getsize(path)
nrows = size // ROW
fd = os.open(path, os.O_RDONLY)
rng = np.random.default_rng(0)
n = 55_296
ids = np.sort(rng.integers(0, nrows, size=n))
offs = (ids * ROW).tolist()
page = mmap.PAGESIZE

for label, length in (("1 page", page), ("row bytes rounded", None)):
    t0 = time.perf_counter()
    for o in offs:
        if length is None:
            os.posix_fadvise(fd, o, ROW, os.POSIX_FADV_WILLNEED)
        else:
            os.posix_fadvise(fd, (o // page) * page, page, os.POSIX_FADV_WILLNEED)
    dt = time.perf_counter() - t0
    print(f"fadvise WILLNEED per row ({label}), {n}: {dt * 1000:6.1f} ms = {dt / n * 1e6:.2f} us each")

t0 = time.perf_counter()
for _ in range(35):
    os.fstat(fd)
print(f"fstat x35: {(time.perf_counter() - t0) * 1e6:.0f} us")
mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
arr = np.frombuffer(mm, dtype=np.uint8)[: nrows * ROW].reshape(nrows, ROW)
out = np.empty((n, ROW), dtype=np.uint8)
np.take(arr, ids, axis=0, out=out)  # first touch
for reps in (1,):
    t0 = time.perf_counter()
    for i in range(35):
        s = ids[i * (n // 35):(i + 1) * (n // 35)]
        os.posix_fadvise(fd, 0, page, os.POSIX_FADV_WILLNEED)
        np.take(arr, s, axis=0, out=out[i * (n // 35):(i + 1) * (n // 35)])
    dt = time.perf_counter() - t0
    print(f"warm gather of the same rows, 35 slices: {dt * 1000:6.1f} ms = {dt / n * 1e6:.2f} us per row")
ids2 = np.sort(rng.integers(0, nrows, size=n))
for _ in range(3):
    t0 = time.perf_counter()
    np.take(arr, ids2, axis=0, out=out)
    dt = time.perf_counter() - t0
    print(f"warm gather, new rows in the mapped file: {dt * 1000:6.1f} ms = {dt / n * 1e6:.2f} us per row")
del arr, out
mm.close()
os.close(fd)
