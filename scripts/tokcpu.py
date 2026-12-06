#!/usr/bin/env python3
# Repo copy of the rig's runs/nd/fix/tokcpu.py (2026-12-06); its two CPU numbers
# are printed in ms here - the rig's copy printed them x1,000 too large.
"""tokcpu.py <n> - the long cached turn n times, with the API process's threads'
CPU time around it: for the threads that used CPU, the CPU milliseconds per
request against the wall milliseconds per request (the same: the work is
slower on the core; much less: the thread is waiting or pushed off the core),
and the cores seen above 3,400 MHz, sampled every 100 ms."""
import os
import statistics
import subprocess
import sys
import threading
import time

n = int(sys.argv[1])
pid = None
for p in os.listdir("/proc"):
    try:
        cl = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ")
    except OSError:
        continue
    if cl.startswith(b"/usr/bin/python3 /usr/local/bin/vllm serve"):
        pid = p
        break
assert pid
HZ = os.sysconf("SC_CLK_TCK")


def threads():
    out = {}
    for tid in os.listdir(f"/proc/{pid}/task"):
        try:
            s = open(f"/proc/{pid}/task/{tid}/stat").read()
            comm = s[s.index("(") + 1 : s.rindex(")")]
            f = s[s.rindex(")") + 2 :].split()
            out[tid] = (comm, (int(f[11]) + int(f[12])) * 1000 / HZ, int(f[36]))
        except (OSError, IndexError, ValueError):
            continue
    return out


clocks = {}


def sample_clocks(stop):
    while not stop.is_set():
        try:
            mhz, c = {}, None
            for ln in open("/proc/cpuinfo"):
                if ln.startswith("processor"):
                    c = int(ln.split()[-1])
                elif ln.startswith("cpu MHz"):
                    mhz[c] = float(ln.split()[-1])
            for c, v in mhz.items():
                if v > 3400:
                    clocks.setdefault(c, []).append(v)
        except (OSError, ValueError):
            pass
        time.sleep(0.1)


a = threads()
stop = threading.Event()
th = threading.Thread(target=sample_clocks, args=(stop,))
th.start()
t0 = time.time()
r = subprocess.run([sys.executable, "/root/qwen38fn/runs/nd/pub/long_resends.py", str(n)], capture_output=True, text=True)
wall = time.time() - t0
stop.set()
th.join()
sys.stdout.write(r.stdout)
sys.stderr.write(r.stderr[-400:])
b = threads()
rows = []
for tid, (comm, t, cpu) in b.items():
    if tid in a:
        d = t - a[tid][1]
        if d > 0.05:
            rows.append((d, tid, comm, cpu))
rows.sort(reverse=True)
print(f"TC | {n} long resends in {wall:.2f} s wall")
for d, tid, comm, cpu in rows[:6]:
    print(f"TC | thread {tid} {comm[:24]:24s} CPU {d:7.0f} ms = {d / n:6.1f} ms per request (last on cpu{cpu})")
print("TC | cores seen above 3,400 MHz: " + ", ".join(f"cpu{c}:{statistics.mean(v):.0f}" for c, v in sorted(clocks.items())))
