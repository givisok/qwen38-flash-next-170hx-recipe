#!/usr/bin/env python3
# Repo copy of the rig's runs/nd/fix/place.py (2026-12-06); sib() reads every entry
# of thread_siblings_list - the rig's copy read only the first one.
"""place.py <seconds> [api pid] - while something runs beside: which CPUs the
API process's threads use (every thread that used CPU in the last 40 ms),
and which other CPUs were busy in the same moment. Printed per thread: name,
samples busy, the CPUs it ran on; then the CPU topology; then, per CPU, the
busy threads seen on it and on its hyperthread sibling."""
import os
import sys
import time

dur = float(sys.argv[1])
pid = sys.argv[2] if len(sys.argv) > 2 else None
if pid is None:
    for p in os.listdir("/proc"):
        try:
            cl = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ")
        except OSError:
            continue
        if cl.startswith(b"/usr/bin/python3 /usr/local/bin/vllm serve"):
            pid = p
            break
assert pid, "api process not found"


def sib(c):
    # thread_siblings_list is "7,25" or ranges "0-17,18-35": read every entry.
    out = []
    try:
        t = open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read().strip()
        for r in t.split(","):
            if "-" in r:
                a, b = r.split("-")
                out += range(int(a), int(b) + 1)
            elif r.strip().isdigit():
                out.append(int(r))
    except (OSError, ValueError):
        return []
    return [x for x in out if x != c]


def threads():
    out = {}
    for tid in os.listdir(f"/proc/{pid}/task"):
        try:
            s = open(f"/proc/{pid}/task/{tid}/stat").read()
            comm = s[s.index("(") + 1 : s.rindex(")")]
            f = s[s.rindex(")") + 2 :].split()
            out[tid] = (comm, int(f[11]) + int(f[12]), int(f[36]))  # utime+stime, processor
        except (OSError, IndexError, ValueError):
            continue
    return out


def cpustat():
    out = {}
    for ln in open("/proc/stat"):
        if ln.startswith("cpu") and ln[3].isdigit():
            f = ln.split()
            idle = int(f[4]) + int(f[5])
            out[int(f[0][3:])] = (sum(int(x) for x in f[1:]), idle)
    return out


prev_t = threads()
prev_c = cpustat()
busy_threads = {}
cpu_busy = {}
cpu_samples = 0
t0 = time.time()
while time.time() - t0 < dur:
    time.sleep(0.04)
    cur_t = threads()
    cur_c = cpustat()
    busy_cpus = set()
    for c, (tot, idle) in cur_c.items():
        pt, pi = prev_c.get(c, (tot, idle))
        if tot > pt and (tot - pt - (idle - pi)) / (tot - pt) > 0.5:
            busy_cpus.add(c)
    cpu_samples += 1
    for c in busy_cpus:
        cpu_busy[c] = cpu_busy.get(c, 0) + 1
    for tid, (comm, t, cpu) in cur_t.items():
        pt = prev_t.get(tid)
        if pt and t > pt[1]:
            e = busy_threads.setdefault(tid, {"comm": comm, "n": 0, "cpus": {}, "sibbusy": 0})
            e["n"] += 1
            e["cpus"][cpu] = e["cpus"].get(cpu, 0) + 1
            if any(s in busy_cpus and s != cpu for s in sib(cpu)):
                e["sibbusy"] += 1
    prev_t, prev_c = cur_t, cur_c
print(f"api pid {pid}; {cpu_samples} samples of 40 ms; CPUs busy > 50 % in a sample, counted:")
print("  " + ", ".join(f"cpu{c}:{n}" for c, n in sorted(cpu_busy.items())))
print("threads of the API process that used CPU (samples busy | share of them with a busy hyperthread sibling | CPUs used):")
for tid, e in sorted(busy_threads.items(), key=lambda kv: -kv[1]["n"])[:14]:
    cpus = ", ".join(f"cpu{c}:{n}" for c, n in sorted(e["cpus"].items(), key=lambda kv: -kv[1])[:6])
    print(f"  {tid:>8s} {e['comm'][:28]:28s} {e['n']:4d} | {100 * e['sibbusy'] / max(e['n'], 1):3.0f}% | {cpus}")
topo = {}
for c in sorted(cpu_busy)[:36] or range(36):
    topo[c] = sib(c)
print("siblings: " + ", ".join(f"cpu{c}<-{s}" for c, s in list(topo.items())[:8]))
