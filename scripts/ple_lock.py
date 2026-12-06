#!/usr/bin/env python3
"""ple_lock.py - keep the PLE table unevictable: mlock it (CT 101, stdlib).

usage: ple_lock.py            # status only, read-only: held or not, by whom, residency
       ple_lock.py --hold     # the daemon behind ple-lock.service: warm what is missing,
                             # lock the whole table, keep the mappings, re-check, guard
       ple_lock.py --once     # warm + lock + report + release: a test of the path, no daemon
       ple_lock.py --unlock   # the systemd unit stopped, or a manual holder asked to stop

Why (2026-12-06): the 47.68 GiB table is plain page cache of 33 files. The reader
mmaps them and nothing pinned them, and that day 48.8 of the container's 50.9 GiB of
file cache sat on the kernel's INACTIVE file list - the first thing reclaim takes
when the container reaches its memory limit. After an hour of test traffic at a
72 GiB limit the table was at 99.5 % (0.5 % evicted = 2.5-2.8 % slower cold prefill
until a re-warm). Locked pages are unevictable: at the limit the kernel takes only
the other file pages (weight shards a tool read, libraries, logs) and the table
stays at 100 % under any load. That is what lets the limit be 72 GiB instead of 78.

How: one PROT_READ MAP_SHARED mapping per file, held by this process - a lock lives
as long as a locked mapping does. Pages that are not resident are read first (64 MiB
chunks through the read path: full readahead, the speed of ple_resident.py --warm),
then mlocked. Nothing is written; the server is not touched. memlock: the
container's limit is unlimited (lxc.prlimit.memlock) and its root may lock without
CAP_IPC_LOCK - tested 2026-12-06.

The guard. With the table locked, memory the processes need beyond (limit - table -
kernel - shmem) can no longer come out of the table: that would be an OOM kill of
the server instead of a slower prefill. So the holder watches the container's anon
pages and releases the whole lock when they pass anon_max = MemTotal - table -
kernel - shmem - MARGIN (about 18 GiB at a 72 GiB limit; the server holds 11.7-13),
and takes it again when they fall 2 GiB below. An eviction costs 2.5-2.8 % of the
cold prefill until the autowarm; an OOM costs a restart.

To run an experiment on a cold table, stop the holder first: fadvise DONTNEED cannot
evict a locked page. Rollback: systemctl disable --now ple-lock.service (the lock
ends with the process; ple-autowarm.service then covers the table again).
"""
import ctypes
import glob
import os
import signal
import subprocess
import sys
import time

MODEL = "/home/models/qwen38fn-awq-g32"
RUN = os.environ.get("PLE_LOCK_RUN", "/root/qwen38fn")
STATUS = RUN + "/runs/nd/ple-lock.status"
STOP = RUN + "/runs/nd/ple-lock.stop"
LOG = RUN + "/runs/ple-lock.log"
CHUNK = 64 << 20
PAGE = 4096
PROT_READ, MAP_SHARED = 1, 1
MAP_FAILED = ctypes.c_void_p(-1).value
GIB = float(1 << 30)
CHECK_S = float(os.environ.get("PLE_LOCK_CHECK_S", "30"))
MARGIN_GIB = float(os.environ.get("PLE_LOCK_MARGIN_GIB", "4"))

libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                      ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]

held = []   # [path, fd, addr, size, sig]


def files():
    return sorted(glob.glob(MODEL + "/official-fp8-ple-model-*-of-00131.safetensors"))


def fsig(path):   # a replaced model must be noticed
    st = os.stat(path)
    return (st.st_dev, st.st_ino, st.st_size)


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg):
    line = f"{now()} {msg}"
    print(line, flush=True)
    try:
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        with open(LOG, "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


def mem():   # the container's own numbers (the cgroup namespace of its services)
    d = {}
    for ln in open("/sys/fs/cgroup/memory.stat"):
        k, v = ln.split()
        d[k] = int(v)
    d["total"] = 0
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemTotal:"):
            d["total"] = int(ln.split()[1]) * 1024
    return d


def table_bytes():
    return sum(os.path.getsize(p) for p in files())


def missing(addr, size):   # bytes not resident in a mapping
    n = (size + PAGE - 1) // PAGE
    vec = (ctypes.c_ubyte * n)()   # mincore writes 1 (resident) or 0 exactly
    if libc.mincore(addr, size, vec) != 0:
        raise OSError(ctypes.get_errno(), "mincore")
    return bytes(vec).count(0) * PAGE


def residency(path):   # (resident bytes, size) of a file by a short-lived mapping
    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = libc.mmap(None, size, PROT_READ, MAP_SHARED, fd, 0)
        if addr == MAP_FAILED:
            raise OSError(ctypes.get_errno(), "mmap", path)
        try:
            return size - missing(addr, size), size
        finally:
            libc.munmap(addr, size)
    finally:
        os.close(fd)


def lock_all():   # warm what is missing, lock everything; (bytes, read, seconds)
    t0 = time.time()
    tot = rd = 0
    for p in files():
        size = os.path.getsize(p)
        fd = os.open(p, os.O_RDONLY)
        addr = libc.mmap(None, size, PROT_READ, MAP_SHARED, fd, 0)
        if addr == MAP_FAILED:
            os.close(fd)
            raise OSError(ctypes.get_errno(), "mmap", p)
        try:
            off = 0
            while off < size:
                n = min(CHUNK, size - off)
                if missing(addr + off, n):
                    got = 0   # the read path: readahead at the disk's speed
                    while got < n:
                        b = os.pread(fd, n - got, off + got)
                        if not b:
                            break
                        got += len(b)
                    rd += got
                if libc.mlock(addr + off, n) != 0:
                    e = ctypes.get_errno()
                    raise OSError(e, "mlock", p, off, n)
                off += n
        except BaseException:
            libc.munmap(addr, size)
            os.close(fd)
            unlock_all()
            raise
        held.append([p, fd, addr, size, fsig(p)])
        tot += size
    return tot, rd, time.time() - t0


def unlock_all():
    while held:
        p, fd, addr, size, _ = held.pop()
        libc.munlock(addr, size)
        libc.munmap(addr, size)
        os.close(fd)


def write_status(state, **kw):
    d = {"state": state, "pid": os.getpid() if state != "stopped" else 0, "at": now()}
    d.update(kw)
    tmp = STATUS + ".tmp"
    os.makedirs(os.path.dirname(STATUS), exist_ok=True)
    with open(tmp, "w") as f:
        for k, v in d.items():
            f.write(f"{k}={v}\n")
    os.replace(tmp, STATUS)


def read_status():
    d = {}
    try:
        for ln in open(STATUS):
            k, _, v = ln.strip().partition("=")
            d[k] = v
    except OSError:
        pass
    return d


def anon_max_gib(m, table):
    return (m["total"] - table - m["kernel"] - m["shmem"]) / GIB - MARGIN_GIB


def show():
    m = mem()
    st = read_status()
    table = table_bytes()
    res = sum(residency(p)[0] for p in files())
    pid = int(st.get("pid", 0) or 0)
    alive = pid > 0 and os.path.isdir(f"/proc/{pid}")
    who = f"HELD by pid {pid} ({st.get('state', '?')}) since {st.get('since', st.get('at', '?'))}" if alive else "not held"
    print(
        f"PLE lock: {who} | unevictable {m['unevictable'] / GIB:.2f} GiB | "
        f"table resident {res / GIB:.2f}/{table / GIB:.2f} GiB ({100 * res / table if table else 0:.1f}%) | "
        f"limit {m['total'] / GIB:.1f} GiB, anon {m['anon'] / GIB:.2f}, kernel {m['kernel'] / GIB:.2f}, shmem {m['shmem'] / GIB:.2f} GiB; "
        f"anon_max {anon_max_gib(m, table):.1f} GiB (margin {MARGIN_GIB:g})"
    )
    return 0 if (alive and m["unevictable"] >= table - (1 << 20)) else 3


def hold():
    signal.signal(signal.SIGTERM, lambda *_: (unlock_all(), write_status("stopped"), sys.exit(0)))
    signal.signal(signal.SIGINT, lambda *_: (unlock_all(), write_status("stopped"), sys.exit(0)))
    try:
        os.nice(10)
    except OSError:
        pass
    locked = False
    since = ""
    tot = 0
    log("holder started")
    while True:
        if locked and os.path.exists(STOP):
            os.remove(STOP)
            unlock_all()
            locked = False
            log(f"released on request ({STOP}); exiting")
            write_status("stopped")
            return 0
        try:
            m = mem()
            table = table_bytes()
            amax = anon_max_gib(m, table)
            if locked and [h[4] for h in held] != [fsig(p) for p in files()]:
                log("the table's files changed under the lock: releasing and taking the new ones")
                unlock_all()
                locked = False
            if locked and m["anon"] / GIB > amax:
                log(f"GUARD: anon {m['anon'] / GIB:.2f} GiB > anon_max {amax:.2f} - the lock is released "
                    f"so that the kernel evicts the table instead of killing the server")
                unlock_all()
                locked = False
                write_status("released by the guard", anon=round(m["anon"] / GIB, 2), anon_max=round(amax, 2))
            if not locked and m["anon"] / GIB <= amax - 2:
                tot, rd, dt = lock_all()
                locked = True
                since = now()
                log(f"locked {tot / GIB:.2f} GiB in {dt:.1f}s (read {rd / GIB:.2f} GiB of what was missing); "
                    f"limit {m['total'] / GIB:.1f} GiB, anon {m['anon'] / GIB:.2f}, anon_max {amax:.2f} GiB")
            miss = sum(missing(h[2], h[3]) for h in held) if locked else 0
            write_status("locked" if locked else "released", since=since, locked_gib=round(tot / GIB, 2),
                         resident_gib=round((tot - miss) / GIB, 2), anon=round(m["anon"] / GIB, 2),
                         anon_max=round(amax, 2), unevictable=round(m["unevictable"] / GIB, 2),
                         limit=round(m["total"] / GIB, 1))
            if locked and miss:
                log(f"{miss / GIB:.3f} GiB of the locked table not resident - impossible while locked; relocking")
                unlock_all()
                locked = False
        except OSError as e:
            log(f"error: {e!r}; releasing")
            unlock_all()
            locked = False
            write_status("error", error=repr(e)[:200])
        time.sleep(CHECK_S)


def unlock():
    active = subprocess.run(["systemctl", "is-active", "--quiet", "ple-lock.service"]).returncode == 0
    if active:
        subprocess.run(["systemctl", "stop", "ple-lock.service"], check=False)
        time.sleep(2)
        log("ple-lock.service stopped on request")
        return 0 if not os.path.exists(f"/proc/{int(read_status().get('pid', 0) or 0)}") else 4
    st = read_status()
    pid = int(st.get("pid", 0) or 0)
    if pid > 0 and os.path.isdir(f"/proc/{pid}"):
        open(STOP, "w").close()
        for _ in range(300):
            time.sleep(0.5)
            if not os.path.isdir(f"/proc/{pid}"):
                log(f"holder {pid} released on request")
                return 0
        print(f"holder {pid} did not stop in 150 s", file=sys.stderr)
        return 4
    return 0


def once():
    tot, rd, dt = lock_all()
    miss = sum(missing(h[2], h[3]) for h in held)
    m = mem()
    print(f"locked {tot / GIB:.2f} GiB in {dt:.1f}s (read {rd / GIB:.2f} GiB of what was missing); "
          f"not resident after the lock {miss / GIB:.3f} GiB; unevictable {m['unevictable'] / GIB:.2f} GiB; "
          f"limit {m['total'] / GIB:.1f} GiB, anon {m['anon'] / GIB:.2f}, anon_max {anon_max_gib(m, tot):.2f} GiB")
    unlock_all()
    time.sleep(0.5)
    m = mem()
    print(f"released; unevictable {m['unevictable'] / GIB:.2f} GiB")
    return 0 if miss == 0 else 5


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.exit({"": show, "--hold": hold, "--once": once, "--unlock": unlock}.get(mode, show)())
