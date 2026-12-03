#!/usr/bin/env python3
"""Cold-page-table arm of the PLE reader bench: time the FIRST gather from a fresh
mmap (page cache warm, page tables cold) against the second one, and a new row set
in the same mapping. CPU only, reads only. Runs inside the serving container."""
import glob
import mmap
import os
import time

import numpy as np

M = "/models/qwen38fn-awq-g32"
ROW = 160
files = sorted(glob.glob(os.path.join(M, "official-fp8-ple-model-*.safetensors")))
n = 55_296
rng = np.random.default_rng(0)
for k in (7, 9, 11):
    path = files[k]
    size = os.path.getsize(path)
    nrows = size // ROW
    ids = np.sort(rng.integers(0, nrows, size=n))
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    arr = np.frombuffer(mm, dtype=np.uint8)[: nrows * ROW].reshape(nrows, ROW)
    out = np.empty((n, ROW), dtype=np.uint8)
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        np.take(arr, ids, axis=0, out=out)
        ts.append(time.perf_counter() - t0)
    print(f"{os.path.basename(path)} {size / 1e9:.2f} GB, {nrows} rows")
    print(f"  gather #1 (page tables cold): {ts[0] * 1000:6.1f} ms = {ts[0] / n * 1e6:.2f} us/row")
    print(f"  gather #2 (warm):             {ts[1] * 1000:6.1f} ms = {ts[1] / n * 1e6:.2f} us/row")
    print(f"  gather #3 (warm):             {ts[2] * 1000:6.1f} ms")
    ids2 = np.sort(rng.integers(0, nrows, size=n))
    t0 = time.perf_counter()
    np.take(arr, ids2, axis=0, out=out)
    d = time.perf_counter() - t0
    print(f"  new row set, same mapping:     {d * 1000:6.1f} ms = {d / n * 1e6:.2f} us/row "
          f"(about {100 * n / nrows:.1f} % of the rows overlap the first set)")
    del arr, out
    mm.close()
print("mem:", " ".join(l.strip() for l in open("/proc/meminfo")
                      if l.startswith(("MemAvailable", "Cached"))))
