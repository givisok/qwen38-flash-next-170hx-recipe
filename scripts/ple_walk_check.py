#!/usr/bin/env python3
"""Host-only: does one byte per 64 KiB map every page of a fully cached PLE shard
file (reader v3's background walk), and which pages, if any, stay unmapped?

Runs inside the serving container as a separate CPU-only process
(docker exec -i qwen-intel python3 - <this_file> <shard file name>): maps the
file, walks it as v3 does, reads its own page tables (/proc/self/pagemap) and
smaps. No GPU, no request to the server, nothing written.
"""
import mmap
import os
import struct
import sys
import time

import numpy as np

M = "/models/qwen38fn-awq-g32"
PAGE = mmap.PAGESIZE
name = sys.argv[1]
fd = os.open(os.path.join(M, name), os.O_RDONLY)
mapping = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
view = np.frombuffer(mapping, dtype=np.uint8)
pages = (len(mapping) + PAGE - 1) // PAGE
print(f"{name}: {pages} pages, {view.size} bytes")


def present():
    """One bit per page from our own page tables."""
    with open("/proc/self/pagemap", "rb") as pm:
        pm.seek((view.ctypes.data // PAGE) * 8)  # one 8-byte entry per page, from the mapping's start
        raw = np.frombuffer(pm.read(pages * 8), dtype=np.uint8)
    words = raw.reshape(-1, 8).view("<u8").reshape(-1)
    return (words >> 63) & 1


def rss():
    on, out = False, {}
    for line in open("/proc/self/smaps"):
        head = line.split()[0] if line.strip() else ""
        if "-" in head and head[0] in "0123456789abcdef":
            on = name in line
        elif on and line.startswith(("Rss:", "Size:")):
            out[line.split()[0]] = int(line.split()[1])
    return out


print(f"before the walk: {rss()}")
t0 = time.perf_counter()
for start in range(0, view.size, 8 << 20):
    view[start : start + (8 << 20) : 65536].max()
ms = (time.perf_counter() - t0) * 1000
bits = present()
d = rss()
missing = np.flatnonzero(bits == 0)
print(f"walk {ms:.0f} ms; mapped {bits.sum()} / {pages} pages = {100 * bits.sum() / pages:.2f} %; "
      f"smaps Rss {d['Rss:'] // 1024} MiB of {d['Size:'] // 1024} MiB")
if missing.size:
    gaps = np.diff(missing)
    runs = int(1 + (gaps > 1).sum())
    print(f"missing {missing.size} pages in {runs} runs; first pages: {missing[:12].tolist()}")
    print(f"missing pages mod 16 (position in the 64 KiB block): {np.bincount(missing % 16, minlength=16).tolist()}")
    print(f"missing pages mod 512 (position in the 2 MiB region): first 32: {np.bincount(missing % 512, minlength=512)[:32].tolist()}")
    print(f"run lengths: max {int(gaps.argmax() + 1 if gaps.size else 0)}, block index of missing // 16: {np.unique(missing // 16).size} blocks")
