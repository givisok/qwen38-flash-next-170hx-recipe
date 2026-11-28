#!/usr/bin/env python3
"""Page-cache state of the model dir + a deterministic PLE warm (CT 101, stdlib).

usage: ple_resident.py                 # summary only (read-only)
       ple_resident.py --drop-weights  # fadvise DONTNEED the non-PLE shards, then summary
       ple_resident.py --warm          # read the PLE table into the page cache, then summary
       ple_resident.py --drop-weights --warm

Why --drop-weights: model loading touches every weight page twice (mmap fault
+ CPU copy to GPU), which promotes them to the active file LRU. They then
outlive the boot and the kernel reclaims the once-read PLE pages instead, so
plain `cat` plateaus around 57% after a reboot. The weight pages are
read-once-into-VRAM and nothing reads them again, so dropping them is free.
"""
import ctypes
import glob
import os
import sys
import time

MODEL = "/home/models/qwen38fn-awq-g32"
PLE = sorted(glob.glob(MODEL + "/official-fp8-ple-model-*-of-00131.safetensors"))
PAGE = 4096
PROT_READ, MAP_SHARED = 1, 1
MAP_FAILED = ctypes.c_void_p(-1).value
GIB = float(1 << 30)

libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                      ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]


def resident(path):
    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = libc.mmap(None, size, PROT_READ, MAP_SHARED, fd, 0)
        if addr == MAP_FAILED:
            raise OSError(ctypes.get_errno(), "mmap", path)
        try:
            npages = (size + PAGE - 1) // PAGE
            vec = (ctypes.c_ubyte * npages)()
            if libc.mincore(addr, size, vec) != 0:
                raise OSError(ctypes.get_errno(), "mincore", path)
            res = sum(1 for i in range(npages) if vec[i] & 1)
        finally:
            libc.munmap(addr, size)
    finally:
        os.close(fd)
    return res * PAGE, size


def scan(files):
    tot = res = 0
    per = []
    for p in files:
        r, s = resident(p)
        tot += s
        res += r
        per.append((r, s, os.path.basename(p)))
    return tot, res, per


def summary():
    ple_set = set(PLE)
    allst = sorted(glob.glob(MODEL + "/*.safetensors") + glob.glob(MODEL + "/mtp-fp8/*.safetensors"))
    others = [p for p in allst if p not in ple_set]
    pt, pr, pper = scan(PLE)
    ot, or_, oper = scan(others)
    mi = {}
    for line in open("/proc/meminfo"):
        k, _, v = line.partition(":")
        if k in ("MemTotal", "MemAvailable", "Cached", "Shmem"):
            mi[k] = int(v.split()[0]) / 1048576
    worst = min(pper, key=lambda x: x[0] / x[1] if x[1] else 1)
    print(
        f"PLE files={len(PLE)} resident={pr / GIB:.2f}/{pt / GIB:.2f}GiB "
        f"({100 * pr / pt if pt else 0:.1f}%) least={worst[2]} {100 * worst[0] / worst[1] if worst[1] else 0:.0f}% | "
        f"OTHER shards files={len(others)} resident={or_ / GIB:.2f}GiB of {ot / GIB:.1f} | "
        f"MemTotal={mi['MemTotal']:.1f} MemAvailable={mi['MemAvailable']:.1f} Cached={mi['Cached']:.1f} "
        f"Shmem={mi['Shmem']:.1f} GiB"
    )
    if "-v" in sys.argv:
        for r, s, n in sorted(oper, reverse=True)[:10]:
            print(f"    other resident {r / GIB:6.2f} GiB of {s / GIB:5.2f}  {n}")


def drop_weights():
    ple_set = set(PLE)
    files = [p for p in glob.glob(MODEL + "/*.safetensors") if p not in ple_set]
    files += glob.glob(MODEL + "/mtp-fp8/*.safetensors")
    tot = 0
    for p in files:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            tot += os.fstat(fd).st_size
        finally:
            os.close(fd)
    print(f"fadvise DONTNEED on {len(files)} non-PLE shards ({tot / GIB:.1f} GiB)")


def warm():
    t0 = time.time()
    tot = 0
    for p in PLE:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
            while True:
                b = os.read(fd, 64 << 20)
                if not b:
                    break
                tot += len(b)
        finally:
            os.close(fd)
    print(f"warm: read {tot / GIB:.2f} GiB of PLE in {time.time() - t0:.1f}s")


if "--drop-weights" in sys.argv:
    drop_weights()
if "--warm" in sys.argv:
    warm()
summary()
