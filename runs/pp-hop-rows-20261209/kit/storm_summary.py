#!/usr/bin/env python3
"""storm_summary.py <draws dir> - one line per draw of a storm probe (mix_run.py):
the storm's TTFT and prefill rate, the decoders' rates before, during and after
it, the engine steps of the control window, the errors."""

import json
import sys

out = sys.argv[1]
for d in (1, 2, 3):
    try:
        with open(f"{out}/d{d}/summary.json", encoding="utf-8") as f:
            s = json.load(f)
    except OSError:
        print(f"d{d}: no summary")
        continue
    r = s["decoder_rate_mean"]
    m = s["metrics"]
    ctl = m["c1"].get("iteration_count", 0) - m["c0"].get("iteration_count", 0)
    ctl_ms = 1000 * s["window_ctl_s"] / ctl if ctl else None
    st = m["s1"].get("iteration_count", 0) - m["s0"].get("iteration_count", 0)
    st_ms = 1000 * s["window_storm_s"] / st if st else None

    def rnd(x, n=1):
        return None if x is None else round(x, n)

    print(
        f"d{d} K={s['k']}: storm TTFT {rnd(s['storm_ttft_s'], 2)} s, prefill "
        f"{rnd(s['storm_prefill_tok_s'])} tok/s; decoders tok/s before "
        f"{rnd(r['A_pure_before'])}, during {rnd(r['B_storm'])}, after "
        f"{rnd(r['C_after'])}; control {ctl} engine steps in "
        f"{s['window_ctl_s']:.2f} s = {rnd(ctl_ms)} ms/step; storm {st} steps = "
        f"{rnd(st_ms)} ms/step; errors storm={s['storm_error']} "
        f"decoders={len(s['decoder_errors'])}"
    )
