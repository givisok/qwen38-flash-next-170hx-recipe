#!/usr/bin/env python3
"""dbg-stream.py <mode> - the serving parser chain (ParserManager: the
reasoning pass + the tool pass) on the text a streamed request brings. Run
inside the test image with a fork tree: dbg-stream.sh <tree> <file> <mode>.

  body     one model output, from env BODY (the whole output), token by
           token: every delta it produces
  corpus   the model's own raw continuations (a hermes-raw-<tag>.json of
           hermes-lp.sh): every body that is not the same complete call
           whole, token by token and in 7-char pieces is printed, then the
           counts by shape
  replay   captured engine chunks (ptrace2.sh's file): the arguments of each
           run against the forced body; "replay cross" applies the captured
           chunk boundaries to the built-in bodies
  matrix   the built-in bodies token by token and in 7-char pieces, with and
           without the closing tag in the last piece
  splits   every cut of a built-in body's token sequence into single tokens
           and one tail chunk of 2..k tokens
  tokens   the last tokens of the built-in bodies

env TRACE=1 (any mode): the engine's converter, flush and tool-end calls.
"""

import json
import os
import sys
from types import SimpleNamespace

import vllm
from transformers import AutoTokenizer

from vllm.entrypoints.generate.base.protocol import FunctionDefinition
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionToolsParam
from vllm.parser import ParserManager

print(f"package: {vllm.__file__}")

TOK = AutoTokenizer.from_pretrained("/models/qwen38fn-awq-g32")
TOOLS = [
    ChatCompletionToolsParam(
        type="function",
        function=FunctionDefinition(
            name="get_weather",
            description="Get the current weather for a city.",
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name."},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "unit"],
            },
        ),
    ),
    ChatCompletionToolsParam(
        type="function",
        function=FunctionDefinition(
            name="search_docs",
            description="Search the product documentation.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        ),
    ),
]
REQ = SimpleNamespace(tools=TOOLS, tool_choice="auto", include_reasoning=True)
WANT = '{"city": "Paris", "unit": "celsius"}'
BODIES = {
    "canonical": (
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris",'
        ' "unit": "celsius"}}\n</tool_call>'
    ),
    "tool-key": (
        '<tool_call>\n{"get_weather": {"city": "Paris", "unit": "celsius"}}\n'
        "</tool_call>"
    ),
}


def chain():
    """A fresh chain parser, as the serving layer builds one per request."""
    factory = ParserManager.get_parser(
        tool_parser_name="qwen3_xml",
        reasoning_parser_name="qwen3",
        enable_auto_tools=True,
        model_name="qwen3.8",
    )
    return factory(TOK, TOOLS, chat_template_kwargs={"enable_thinking": False})


def feed(parser, pieces, prompt_token_ids=None):
    """pieces: [(text, token ids)] -> every tool-call delta as
    (piece no, text, call index, name, arguments)."""
    out = []
    for n, (piece, pids) in enumerate(pieces):
        d = parser.parse_delta(
            delta_text=piece,
            delta_token_ids=pids,
            request=REQ,
            prompt_token_ids=prompt_token_ids if n == 0 else None,
            finished=n == len(pieces) - 1,
        )
        for tc in (d.tool_calls if d is not None else None) or []:
            f = tc.function
            out.append(
                (n, piece, tc.index, f.name if f else None, f.arguments if f else None)
            )
    return out


def assemble(deltas):
    """[(index, name, arguments)] as a client merges the deltas of a call."""
    calls: dict[int, list[str]] = {}
    for _, _, idx, name, args in deltas:
        seen = calls.setdefault(idx, ["", ""])
        seen[0] += name or ""
        seen[1] += args or ""
    return [(i, c[0], c[1]) for i, c in sorted(calls.items())]


def token_ids(text):
    return TOK.encode(text, add_special_tokens=False)


def by_token(text):
    return [(TOK.decode([t]), [t]) for t in token_ids(text)]


def by_chars(text, width=7):
    return [(text[i : i + width], []) for i in range(0, len(text), width)]


def instrument():
    """Print the engine's converter, flush and tool-end calls."""
    from vllm.parser.engine import parser_engine as pe

    def wrap(meth):
        orig = getattr(pe.ParserEngine, meth)

        def inner(self, *a, **k):
            slot = None
            if meth in ("_compute_arg_delta", "_flush_arg_converter"):
                slot = self._tool_slots[a[0]] if a[0] < len(self._tool_slots) else None
            elif meth == "_handle_tool_end":
                idx = a[0].tool_index
                slot = self._tool_slots[idx] if idx < len(self._tool_slots) else None
            r = orig(self, *a, **k)
            if slot is not None:
                print(
                    f"           {meth}({a[1:]!r}) name={slot.name!r} "
                    f"sent={slot.name_sent} args={len(slot.args)}:{slot.args[-16:]!r} "
                    f"streamed={len(slot.streamed_json)} "
                    f"extend={slot.extend_open_value is not None} -> {r!r}"
                )
            return r

        setattr(pe.ParserEngine, meth, inner)

    for m in ("_compute_arg_delta", "_flush_arg_converter"):
        wrap(m)
    orig_end = pe.ParserEngine._handle_tool_end

    def on_end(self, event, deltas):
        print(
            f"           _handle_tool_end type={event.type} idx={event.tool_index} value={event.value!r}"
        )
        orig_end(self, event, deltas)
        print(
            f"           _handle_tool_end -> {[(tc.function.name, tc.function.arguments) for tc in deltas]}"
        )

    pe.ParserEngine._handle_tool_end = on_end
    orig_arg = pe.ParserEngine._handle_arg_chunk

    def on_arg(self, event, deltas):
        print(f"           ARG_CHUNK value={event.value!r} idx={event.tool_index}")
        orig_arg(self, event, deltas)

    pe.ParserEngine._handle_arg_chunk = on_arg


if os.environ.get("TRACE") == "1":
    instrument()

mode = sys.argv[1] if len(sys.argv) > 1 else "matrix"
FILE = os.environ.get("CHUNKS", "/chunks.json")


def load_texts():
    """The corpus: [{"text": ..., ...}, ...] or plain strings."""
    data = json.load(open(FILE))
    if isinstance(data, dict):
        data = data.get("texts") or data.get("runs") or []
    texts = [t.get("text") if isinstance(t, dict) else t for t in data]
    return [t for t in texts if isinstance(t, str)]


if mode == "bench":
    # host cost of the chain per delta: the same bodies token by token on two
    # trees (the tree before a parser change and the one after) - what the
    # change costs where it lives, without a server
    import statistics
    import time

    long_args = {
        f"field_{i:02d}": f"value number {i} of a fairly long argument list"
        for i in range(40)
    }
    plain = " ".join(f"Word{i} of a plain answer without any tool call." for i in range(120))
    texts = {
        "plain answer, no call": plain,
        "canonical call, 2 KB args": '<tool_call>\n{"name": "get_weather", "arguments": '
        + json.dumps(long_args)
        + "}\n</tool_call>",
        "tool-key call, 2 KB args": '<tool_call>\n{"get_weather": '
        + json.dumps(long_args)
        + "}\n</tool_call>",
        "xml call, 40 parameters": '<tool_call>\n<function=get_weather>\n'
        + "".join(
            f"<parameter=field_{i:02d}>\nvalue number {i}\n</parameter>\n"
            for i in range(40)
        )
        + "</function>\n</tool_call>",
    }
    for name, text in texts.items():
        pieces = by_token(text)
        times = []
        for _ in range(15):
            parser = chain()
            t0 = time.perf_counter()
            feed(parser, pieces)
            times.append(time.perf_counter() - t0)
        med = statistics.median(times)
        print(
            f"== {name:<27} {len(pieces):4d} deltas: {med * 1e3:7.2f} ms per run,"
            f" {med / len(pieces) * 1e6:6.1f} us per delta (median of 15)"
        )
    raise SystemExit

if mode == "body":
    text = os.environ["BODY"]
    pieces = by_token(text)
    deltas = feed(chain(), pieces)
    per: dict[int, list] = {}
    for n, _, idx, name, args in deltas:
        per.setdefault(n, []).append((idx, name, args))
    for n, (piece, _) in enumerate(pieces):
        print(f"  {n:3d} {piece!r:<26} {per.get(n, '')}")
    calls = assemble(deltas)
    print(f"== calls as a client assembles them: {calls}")
    args = calls[0][2] if calls else ""
    try:
        parsed = json.loads(args)
    except json.JSONDecodeError:
        parsed = None
    print(
        f"== arguments joined: {'OK ' + repr(parsed) if parsed is not None else 'NOT JSON ' + repr(args)}"
    )
    raise SystemExit

if mode == "corpus":
    import collections

    counts: dict[tuple[str, str], int] = collections.Counter()
    texts = load_texts()
    problems = 0

    def verdict(calls) -> str:
        if not calls:
            return "NO CALL"
        name, args = calls[0][1], calls[0][2]
        try:
            obj = json.loads(args or "")
        except json.JSONDecodeError:
            return "CUT " + repr(args[-24:])
        if name != "get_weather" or not isinstance(obj, dict) or "city" not in obj:
            return "call, wrong args: " + repr(args[:60])
        return "ok"

    for text in texts:
        body = text.split("<tool_call>\n", 1)[-1]
        if body.startswith('{"name"'):
            kind = "canonical"
        elif body.startswith('{"get_weather": {'):
            kind = "name-as-key"
        elif body.startswith('{"get_weather>'):
            kind = "name>"
        elif "<function=" in body:
            kind = "xml"
        else:
            kind = "other"

        _, _, tool_calls = chain().parse(
            text, REQ, enable_auto_tools=True, model_output_token_ids=token_ids(text)
        )
        whole = [
            (0, "", i, c.name, c.arguments) for i, c in enumerate(tool_calls or [])
        ]
        outcomes = [verdict(assemble(whole))]
        for pieces in (by_token(text), by_chars(text)):
            outcomes.append(verdict(assemble(feed(chain(), pieces))))
        same = len(set(outcomes)) == 1
        counts[(kind, outcomes[0] if same else "DIFFERS between the ways")] += 1
        if outcomes[0] != "ok" or not same:
            problems += 1
            if problems <= 70:
                print(f"{kind:<11} {' | '.join(outcomes)}  body={body[:120]!r}")
    print(
        f"== {len(texts)} raw continuations; {problems} not a complete call every way"
    )
    print("== by shape (whole output / token by token / 7-char pieces):")
    for (kind, v), n in sorted(counts.items()):
        print(f"  {n:3d} x {kind:<12} {v}")
    raise SystemExit

if mode == "replay":
    data = json.load(open(FILE))
    for run in data["runs"]:
        chunks = run["chunks"]
        pieces = [(c, TOK.encode(c, add_special_tokens=False)) for c in chunks]
        out = [
            (n, name, args)
            for n, _, _, name, args in feed(chain(), pieces, data["prompt_ids"])
        ]
        args = "".join(o[2] or "" for o in out)
        want = (
            '{"city": "Rome", "unit": "fahrenheit"}' if "rome" in run["name"] else WANT
        )
        ok = args == want
        print(
            f"== {run['name']} run {run['rep']}: {len(chunks)} chunks, finish={run['finish']}, args {'OK' if ok else 'WRONG ' + repr(args)}"
        )
        for n, nm, a in out:
            print(f"       chunk {n} {chunks[n][-24:]!r}: name={nm!r} arguments={a!r}")
        if not ok:
            print("       chunks:", json.dumps(chunks, ensure_ascii=False))
    if len(sys.argv) > 2 and sys.argv[2] == "cross":
        # the captured chunk boundaries (in tokens) applied to the built-in
        # bodies - only where the token counts allow it
        captured = [r for r in data["runs"] if r["name"] == "tool-key"][0]["chunks"]
        bounds, acc = [], 0
        for c in captured:
            acc += len(TOK.encode(c, add_special_tokens=False))
            bounds.append(acc)
        for name, text in BODIES.items():
            ids = TOK.encode(text, add_special_tokens=False)
            if len(ids) != acc:
                print(
                    f"== {name}: {len(ids)} tokens, the captured chunking has {acc}: skipped"
                )
                continue
            pieces, prev = [], 0
            for b in bounds:
                pieces.append((TOK.decode(ids[prev:b]), ids[prev:b]))
                prev = b
            got = assemble(feed(chain(), pieces))[0][2]
            print(
                f"== {name} under the split-end-tag chunking {json.dumps([p[0] for p in pieces[-3:]])}: args {'OK' if got == WANT else 'WRONG ' + repr(got)}"
            )
    raise SystemExit

if mode == "splits":
    # speculative decoding hands the serving layer 1-5 tokens per step: every
    # way of cutting the token sequence into single tokens and ONE tail chunk
    # of 2..k tokens (the tail carries the finish)
    for name, text in BODIES.items():
        ids = TOK.encode(text, add_special_tokens=False)
        n = len(ids)
        bad = 0
        for k in range(2, n + 1):
            for start in range(0, n - k + 1):
                pieces = [(TOK.decode([t]), [t]) for t in ids[:start]]
                pieces.append(
                    (TOK.decode(ids[start : start + k]), ids[start : start + k])
                )
                pieces += [(TOK.decode([t]), [t]) for t in ids[start + k :]]
                calls = assemble(feed(chain(), pieces))
                args = calls[0][2] if calls else ""
                if args != WANT:
                    bad += 1
                    if bad <= 6:
                        print(
                            f"== {name}: tail of {k} tokens from #{start} {TOK.decode(ids[start : start + k])!r}: args {args!r}"
                        )
                        for _, nm, a in calls:
                            print(f"       name={nm!r} arguments={a!r}")
        print(
            f"== {name}: {bad} bad chunkings of {sum(n - k + 1 for k in range(2, n + 1))}"
        )
    raise SystemExit

if mode == "tokens":
    for name, text in BODIES.items():
        print(name, [p[0] for p in by_token(text)][-9:])
    raise SystemExit

# matrix
for name, text in BODIES.items():
    for cut in ("token", "7ch"):
        for drop in (False, True):
            pieces = by_token(text) if cut == "token" else by_chars(text)
            if drop:
                pieces = [(p.replace("</tool_call>", ""), i) for p, i in pieces]
            parser = chain()
            deltas = feed(parser, pieces)
            args = assemble(deltas)[0][2] if assemble(deltas) else ""
            ok = args == WANT
            print(
                f"== {name} {cut} drop_stop={drop}: args {len(args)} chars {'OK' if ok else 'WRONG ' + repr(args)}"
            )
            for n, piece, _, fname, fargs in deltas:
                print(f"     piece {n} {piece!r}: name={fname!r} arguments={fargs!r}")
