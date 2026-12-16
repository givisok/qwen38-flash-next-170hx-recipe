#!/usr/bin/env python3
"""dc-by-step.py <a.json> <b.json> - two readings of decode-consistency.py
against each other, split by the step that computed each position (the
reading rule's point 8 of the trial of 2026-12-17). A teacher-forced gate
sees whole-prompt steps; a conversation runs short prefill steps too - a
prompt's tail after a cached prefix, a chunk of a few tokens - and a
candidate can match production in the first and compute another function in
the second (runs/diag-65-20261215.txt). This reads both, apart.

What is compared, prompt by prompt (the same prompts: a salt base is never
used twice on a server, so a and b carry the same salts):

  the rows along the greedy continuation (the teacher-forced reading of the
  prompt with its generated tokens behind it): the prediction for the token
  at index p is computed in the step that holds position p - 1 - a
  whole-prompt step, or the prompt's own tail (the last 1-16 tokens, by
  scripts/chunk_plan_rule.py: cp = 16 x ((n - 1) // 16), the tail is
  [cp, n)). The teacher-forced readings (`pre`) of the two files against
  each other in each kind; the decoded readings (`dec`) along the common
  greedy path, written down as they are (two readings that start from
  different cache states part in them).

  the chunk table (the Hermes prompt): the same positions read by prefill
  chunks of 1 to 64 tokens after a cached prefix (`short` - every one a short
  prefill step) and in the full prefill of the salted prompt (`full` - whole
  or the salted prompt's own tail, by the same rule).

Every line ends with what the rule asks: a count above the bound, the
largest difference, the argmax disagreements. The last line, BY-STEP, is the
same for the reader of a trial. Nothing is decided here.

Read on the evidence of 2026-12-15 (the fix tree against production's
reference): the short chunks 30 of 64 above 0.01 (23 above 0.05, the largest
2.50, three disagreements), the salted tail 12 of 40 (the largest 8.05, a
flip), the whole-prompt steps equal to 1e-4 - tests/dc-by-step-mock-test.sh.
"""

import json
import sys

EQ = 1e-4      # "equal": the print of one float on two boots
B1, B2 = 0.01, 0.05


def plan(n):
    """(cp, the tail's length) of a prompt of n tokens."""
    cp = 16 * ((n - 1) // 16)
    return cp, n - cp


def step_of(pos, n):
    """The step that computes the prediction for the token at index pos in a prompt of n tokens."""
    cp, _ = plan(n)
    return "tail" if pos - 1 >= cp else "whole"


def stats(diffs):
    """(of, above 0.01, above 0.05, the largest) of a list of absolute differences."""
    if not diffs:
        return 0, 0, 0, float("nan")
    return len(diffs), sum(d > B1 for d in diffs), sum(d > B2 for d in diffs), max(diffs)


def eqstats(diffs):
    """(of, equal within EQ, the largest)."""
    if not diffs:
        return 0, 0, float("nan")
    return len(diffs), sum(d <= EQ for d in diffs), max(diffs)


def f4(v):
    return "nan" if v != v else f"{v:.4f}"


def rows_part(name, ra, rb):
    ids = ra["prompt_tokens"]
    xa, xb = ra["rows"], rb["rows"]
    common = 0
    for x, y in zip(xa, xb):
        if x["chosen"] != y["chosen"]:
            break
        common += 1
    same = common == len(xa) == len(rb["rows"])
    print(f"== {name}: {ids} prompt tokens; generated {len(xa)} / {len(xb)}, the same greedy path for {common} positions"
          f"{'' if same else ' - IT PARTS HERE'}")
    if not same:
        print(f"   a answers: {ra['text_head']!r}")
        print(f"   b answers: {rb['text_head']!r}")
    if common == 0:
        return "rows: nothing common"
    n = ids + common
    cp, tail = plan(n)
    pre = {"whole": [], "tail": []}
    dec = []
    for j in range(common):
        x, y = xa[j], xb[j]
        kind = step_of(ids + j, n)
        if x["pre"] is not None and y["pre"] is not None:
            pre[kind].append(abs(x["pre"] - y["pre"]))
        dec.append(abs(x["dec"] - y["dec"]))
    out = []
    for kind in ("whole", "tail"):
        o, e, m = eqstats(pre[kind])
        a1 = sum(d > B1 for d in pre[kind])
        out.append(f"rows {kind} {o - e}/{o} above {EQ} max {f4(m)}")
        print(f"   teacher-forced, a against b, {'the whole-prompt steps' if kind == 'whole' else f'the prompt\'s own tail of {tail} tokens ([{cp} | {tail}])'}: "
              f"{e} of {o} equal within {EQ}; above 0.01: {a1}; the largest {f4(m)}")
    o, a1, a2, m = stats(dec)
    flips = sum(xa[j]["dec_top"] != xb[j]["dec_top"] for j in range(common))
    out.append(f"decoded {a1}/{o} above 0.01 max {f4(m)} flips {flips}")
    print(f"   decoded along the common path, a against b (written down): {o} positions; above 0.01: {a1}, above 0.05: {a2}; "
          f"the largest {f4(m)}; argmax disagreements {flips}")
    return " | ".join(out)


def chunk_part(name, ra, rb):
    ca, cb = ra.get("chunk"), rb.get("chunk")
    if not ca or not cb:
        return None
    if ca["salt_base"] != cb["salt_base"]:
        print(f"== {name}: the chunk readings are of different prompts (salt bases {ca['salt_base']} and {cb['salt_base']}) - no reading")
        return "chunks: different salt bases - no reading"
    rbmap = {(x["i"], x["c"]): x for x in cb["rows"]}
    pairs = [(x, rbmap[(x["i"], x["c"])]) for x in ca["rows"] if (x["i"], x["c"]) in rbmap]
    if not pairs:
        print(f"== {name}: no chunk reading of the same position and size on both sides")
        return "chunks: no common reading"
    ids = ra["prompt_tokens"]
    # the short prefill steps: every chunk reading
    ds = [abs(x["short"] - y["short"]) for x, y in pairs]
    o, a1, a2, m = stats(ds)
    worst = pairs[ds.index(m)] if ds and m > B1 else None   # where it parts, when it parts
    dis = sum(x["short_top"] != y["short_top"] for x, y in pairs)
    print(f"== {name}: {o} chunk readings of the same position and size on both sides (salt base {ca['salt_base']})")
    print(f"   SHORT prefill steps (a chunk of c tokens after a cached prefix): above 0.01: {a1} of {o}, above 0.05: {a2}; "
          f"the largest {f4(m)}" + (f" at prompt position {worst[0]['i']}, chunk {worst[0]['c']}" if worst else "") + f"; argmax disagreements {dis}")
    for lo in (1, 17, 33, 49):
        sel = [abs(x["short"] - y["short"]) for x, y in pairs if lo <= x["c"] <= lo + 15]
        o2, b1, b2, m2 = stats(sel)
        d2 = sum(x["short_top"] != y["short_top"] for x, y in pairs if lo <= x["c"] <= lo + 15)
        print(f"      chunks of {lo:2d} to {lo + 15:2d} tokens: {b1} of {o2} above 0.01, {b2} above 0.05; the largest {f4(m2)}; disagreements {d2}")
    line = [f"short {a1}/{o} above 0.01 max {f4(m)} disagreements {dis}"]
    # the full prefill of the salted prompt: whole-prompt steps and its own tail, by the plan rule
    for s in ca["salt_lengths"]:
        n = s + ids
        cp, tail = plan(n)
        whole = [(x, y) for x, y in pairs if step_of(s + x["i"], n) == "whole"]
        tails = [(x, y) for x, y in pairs if step_of(s + x["i"], n) == "tail"]
        dw = [abs(x["full"] - y["full"]) for x, y in whole]
        ow, ew, mw = eqstats(dw)
        dt = [abs(x["full"] - y["full"]) for x, y in tails]
        ot, at1, at2, mt = stats(dt)
        dist = sum(x["full_top"] != y["full_top"] for x, y in tails)
        print(f"   the salted prompt of {n} tokens (a salt of {s}) = [{cp} | {tail}]:")
        print(f"      WHOLE-prompt steps, the full reading a against b: {ew} of {ow} equal within {EQ}; the largest {f4(mw)}")
        print(f"      the prompt's OWN TAIL of {tail} tokens, the full reading a against b: above 0.01: {at1} of {ot}, above 0.05: {at2}; "
              f"the largest {f4(mt)}; argmax disagreements {dist}")
        line.append(f"full whole {ow - ew}/{ow} above {EQ} max {f4(mw)}")
        line.append(f"full tail {at1}/{ot} above 0.01 max {f4(mt)} disagreements {dist}")
    return " | ".join(line)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = (json.load(open(p)) for p in sys.argv[1:3])
    print(f"## a: {sys.argv[1]}: {a['stack']}, read {a['when']}")
    print(f"## b: {sys.argv[2]}: {b['stack']}, read {b['when']}")
    parts = []
    for name in a["prompts"]:
        if name not in b["prompts"]:
            continue
        parts.append(rows_part(name, a["prompts"][name], b["prompts"][name]))
        c = chunk_part(name, a["prompts"][name], b["prompts"][name])
        if c:
            parts.append(c)
    print("BY-STEP: " + " || ".join(parts))


if __name__ == "__main__":
    main()
