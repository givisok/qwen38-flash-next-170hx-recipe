#!/usr/bin/env python3
"""Recall-your-own-reply gate v2 (live server), paired WITHIN one boot.

Turn 1 (thinking on) makes the model write a LONG answer that spans several
1728-token blocks and contains secret codes it invents. Turn 2 uses the exact
history (reasoning_content + content passed back as a client does) and the same
template settings, so it lands wherever the server resumes it.

Every turn-2 question is asked TWICE on identical tokens:
  resume  - the normal request (prefix cache hit; on the patched server it
            lands on a block boundary inside the reply)
  cold    - the same request with a cache salt: a full prefill (cached = 0)
The cold answer is the reference. Hard check: the codes listed must be exactly
the codes present in turn 1's reply (no hallucinated, none missing). Soft
check: a summary answer is compared by word overlap.

usage: python3 ab_recall.py <tag> [conversations] [min_words] [max_tokens]
"""
import json
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, "/root/qwen38fn/tools")
import ab_batt as m  # noqa: E402

CODE = re.compile(r"CODE-([A-Z])-(\d{5})")
STOP = set("the a an of to and in is are that this it for on with as by be was were or at from".split())


def chat(messages, max_tokens, *, thinking=True, salt=None, effort="low"):
    body = {
        "model": m.MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking, "reasoning_effort": effort},
    }
    if salt:
        body["cache_salt"] = salt
    req = urllib.request.Request(
        m.BASE + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"), headers=m.hdr(sse=True)
    )
    t0 = time.time()
    ttft = None
    usage, content, reasoning, finish, err = {}, [], [], None, None
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace")
                if not line.startswith("data: "):
                    continue
                payload = line[6:].strip()
                if payload == "[DONE]":
                    break
                try:
                    d = json.loads(payload)
                except ValueError:
                    continue
                if d.get("usage"):
                    usage = d["usage"]
                    continue
                ch = d.get("choices")
                if not ch:
                    continue
                if ch[0].get("finish_reason"):
                    finish = ch[0]["finish_reason"]
                delta = ch[0].get("delta") or {}
                txt = delta.get("content") or ""
                rsn = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (txt or rsn) and ttft is None:
                    ttft = time.time()
                content.append(txt)
                reasoning.append(rsn)
    except urllib.error.HTTPError as e:
        err = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:160]}"
    det = usage.get("prompt_tokens_details") or {}
    return {
        "text": "".join(content),
        "reasoning": "".join(reasoning),
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": det.get("cached_tokens", 0) or 0,
        "completion_tokens": usage.get("completion_tokens"),
        "finish": finish,
        "ttft": (ttft - t0) if ttft else None,
        "total": time.time() - t0,
        "error": err,
    }


def codes_of(text):
    return sorted({f"CODE-{a}-{b}" for a, b in CODE.findall(text)})


def overlap(a, b):
    wa = {w for w in re.findall(r"[a-z0-9]+", a.lower()) if w not in STOP}
    wb = {w for w in re.findall(r"[a-z0-9]+", b.lower()) if w not in STOP}
    return len(wa & wb) / max(1, len(wa | wb))


TOPICS = [
    "designing and auditing the inventory system of a large warehouse",
    "building an observability stack for a fleet of edge servers",
    "how a modern optimizing compiler decides what to inline and reorder",
    "planning routes and hubs for a regional parcel delivery network",
    "the trade-offs between B-trees, LSM-trees and hash indexes in databases",
    "curating data and running evaluation for a small language model",
]
Q_CODES = (
    "Look only at your own previous answer. List every secret access code of the form "
    "CODE-<LETTER>-<FIVE DIGITS> that appeared in it, one per line, nothing else. "
    "Do not invent codes that were not there."
)
Q_SUM = (
    "In five short bullet points, summarise the main arguments of your own previous answer. "
    "Then end with two lines: 'FIRST: <the secret code that appeared first in that answer>' "
    "and 'LAST: <the secret code that appeared last in that answer>'."
)


def both(msgs, max_tokens, label):
    """The same request three times: resume (cache hit), cold, cold again
    (two different salts). cold vs cold2 is the stack's own run-to-run
    variability, the band resume must sit in."""
    resume = chat(msgs, max_tokens)
    cold = chat(msgs, max_tokens, salt=f"cold-{tag}-{label}-a-{time.time_ns()}")
    cold2 = chat(msgs, max_tokens, salt=f"cold-{tag}-{label}-b-{time.time_ns()}")
    return resume, cold, cold2


def norm(text):
    return " ".join(re.findall(r"[A-Za-z0-9]+", text.lower()))


def quoted_exactly(answer, reply):
    """True if the normalised answer is part of the normalised reply."""
    a = norm(answer)
    return len(a) >= 20 and a in norm(reply)


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "recall"
    n_convs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    min_words = int(sys.argv[3]) if len(sys.argv) > 3 else 3500
    max_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 9000
    globals()["tag"] = tag  # both() salts the cold controls with it
    m.wait_quiet()
    rows = []
    print(
        f"== {tag}: recall-your-own-reply gate v2, {n_convs} conversations, turn 1 >= {min_words} words; "
        f"each turn-2 question asked twice on identical tokens (resume vs cold)",
        flush=True,
    )
    print(
        "  conv | reply tok | cached/seq_end    | tail re-pref | ttft res/cold | codes | resume ok+hall+miss | "
        "cold ok+hall+miss | same ans | summ ovl | FIRST/LAST res,cold",
        flush=True,
    )
    for i in range(n_convs):
        msgs = [
            {
                "role": "user",
                "content": (
                    f"[session {tag}-{i}] Write a long, well-structured technical report (at least {min_words} words, "
                    "plain paragraphs, no markdown headings) about " + TOPICS[i % len(TOPICS)] + ". While writing, invent "
                    "SIX secret access codes of the form CODE-<LETTER>-<FIVE DIGITS> (for example CODE-K-48215), each "
                    "with a different letter A-F and different digits, and mention each code exactly twice somewhere in "
                    "the running text. Do not put the codes in a list and do not summarise them at the end."
                ),
            }
        ]
        r1 = chat(msgs, max_tokens)
        assistant = {"role": "assistant", "content": r1["text"]}
        if r1["reasoning"]:
            assistant["reasoning_content"] = r1["reasoning"]
        msgs.append(assistant)
        body_codes = codes_of(r1["text"])
        order = [f"CODE-{a}-{b}" for a, b in CODE.findall(r1["text"])]
        first, last = (order[0], order[-1]) if order else (None, None)
        seq_end = r1["prompt_tokens"] + (r1["completion_tokens"] or 0)

        # the question caps grew on 2026-12-06 (900 and 400 before): a reasoning that counts every
        # occurrence of every code ran out of tokens and the answer came back empty or cut
        res_c, cold_c, _ = both(msgs + [{"role": "user", "content": Q_CODES}], 2000, f"{i}-codes")
        res_s, cold_s, cold2_s = both(msgs + [{"role": "user", "content": Q_SUM}], 1800, f"{i}-sum")
        # exact quotation of the sentence around a code (first and a middle code)
        quotes = []
        pick = sorted(set(order[:1] + order[len(order) // 2 : len(order) // 2 + 1]))
        for code in pick:
            q = (
                f"In your own previous answer, find the sentence that contains the secret code {code}. "
                "Repeat that one sentence exactly as it was written, with nothing else."
            )
            r_q, c_q, c2_q = both(msgs + [{"role": "user", "content": q}], 1000, f"{i}-q-{code}")
            quotes.append(
                {
                    "code": code,
                    "resume": quoted_exactly(r_q["text"], r1["text"]),
                    "cold": quoted_exactly(c_q["text"], r1["text"]),
                    "cold2": quoted_exactly(c2_q["text"], r1["text"]),
                }
            )

        def check(r):
            ans = set(codes_of(r["text"]))
            return {"ok": len(ans & set(body_codes)), "hall": len(ans - set(body_codes)), "miss": len(set(body_codes) - ans)}

        def fl(text):
            f = re.search(r"FIRST:\s*(CODE-[A-Z]-\d{5})", text)
            l = re.search(r"LAST:\s*(CODE-[A-Z]-\d{5})", text)
            return (f.group(1) if f else None, l.group(1) if l else None)

        cc, hc, flr, flc = check(res_c), check(cold_c), fl(res_s["text"]), fl(cold_s["text"])
        row = {
            "conv": i,
            "reply_tokens": r1["completion_tokens"],
            "reply_finish": r1["finish"],
            "prompt1": r1["prompt_tokens"],
            "seq_end": seq_end,
            "codes_in_reply": body_codes,
            "first_last_expected": [first, last],
            "codes_resume": {"cached": res_c["cached_tokens"], "ttft": res_c["ttft"], **cc, "err": res_c["error"]},
            "codes_cold": {"cached": cold_c["cached_tokens"], "ttft": cold_c["ttft"], **hc, "err": cold_c["error"]},
            "codes_identical": res_c["text"].strip() == cold_c["text"].strip(),
            "summary_resume": {"cached": res_s["cached_tokens"], "ttft": res_s["ttft"], "first_last": flr},
            "summary_cold": {"cached": cold_s["cached_tokens"], "ttft": cold_s["ttft"], "first_last": flc},
            "summary_overlap": overlap(res_s["text"], cold_s["text"]),
            "summary_overlap_cold_cold2": overlap(cold_s["text"], cold2_s["text"]),
            "summary_overlap_resume_cold2": overlap(res_s["text"], cold2_s["text"]),
            "summary_identical": res_s["text"].strip() == cold_s["text"].strip(),
            "quotes": quotes,
        }
        rows.append(row)
        print(
            f"  {i:4d} | {row['reply_tokens']:9d} | {res_c['cached_tokens']:6d}/{seq_end:6d} | {seq_end - res_c['cached_tokens']:12d} | "
            f"{res_c['ttft']:5.2f}/{cold_c['ttft']:5.2f}  | {len(body_codes):5d} | {cc['ok']}+{cc['hall']}+{cc['miss']}             | "
            f"{hc['ok']}+{hc['hall']}+{hc['miss']}            | {str(row['codes_identical']):8s} | {row['summary_overlap']:8.2f} | "
            f"{str(flr == (first, last)):5s},{str(flc == (first, last)):5s} | "
            f"quotes exact res/cold/cold2: {' '.join(str(int(q['resume'])) + '/' + str(int(q['cold'])) + '/' + str(int(q['cold2'])) for q in quotes)} "
            f"| ovl cold-cold2 {row['summary_overlap_cold_cold2']:.2f}",
            flush=True,
        )
        time.sleep(2)


    def agg(key):
        return (
            sum(r[key]["ok"] for r in rows),
            sum(r[key]["hall"] for r in rows),
            sum(r[key]["miss"] for r in rows),
        )


    landed = [r for r in rows if r["seq_end"] - r["codes_resume"]["cached"] < 1728]
    print(
        f"\nSUMMARY {tag}: conversations {len(rows)}; landed on a block boundary (re-prefilled < 1728 tok): {len(landed)}\n"
        f"  codes  resume ok/hall/miss {agg('codes_resume')} | cold {agg('codes_cold')} | codes in replies "
        f"{sum(len(r['codes_in_reply']) for r in rows)}\n"
        f"  identical answers resume==cold: codes {sum(r['codes_identical'] for r in rows)}/{len(rows)}, summary "
        f"{sum(r['summary_identical'] for r in rows)}/{len(rows)}; summary word overlap mean "
        f"{sum(r['summary_overlap'] for r in rows) / max(1, len(rows)):.3f}\n"
        f"  FIRST/LAST both correct: resume "
        f"{sum(1 for r in rows if tuple(r['summary_resume']['first_last']) == tuple(r['first_last_expected']))}/{len(rows)}, cold "
        f"{sum(1 for r in rows if tuple(r['summary_cold']['first_last']) == tuple(r['first_last_expected']))}/{len(rows)}\n"
        f"  exact sentence quotation (resume / cold / cold2): "
        f"{sum(q['resume'] for r in rows for q in r['quotes'])} / {sum(q['cold'] for r in rows for q in r['quotes'])} / "
        f"{sum(q['cold2'] for r in rows for q in r['quotes'])} of {sum(len(r['quotes']) for r in rows)}\n"
        f"  summary word overlap: resume-cold {sum(r['summary_overlap'] for r in rows) / max(1, len(rows)):.3f}, "
        f"cold-cold2 {sum(r['summary_overlap_cold_cold2'] for r in rows) / max(1, len(rows)):.3f}, "
        f"resume-cold2 {sum(r['summary_overlap_resume_cold2'] for r in rows) / max(1, len(rows)):.3f}\n"
        f"  ttft codes resume {[round(r['codes_resume']['ttft'], 2) for r in rows]} cold {[round(r['codes_cold']['ttft'], 2) for r in rows]}",
        flush=True,
    )
    with open(f"/root/qwen38fn/runs/mnbt-ab/{tag}-recall.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
