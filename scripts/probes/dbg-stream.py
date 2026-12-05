#!/usr/bin/env python3
"""dbg-stream.py - where a streamed tool-key body loses the tail of its
arguments: the serving chain (ParserManager), the live tools and body, fed
token by token and in 7-char pieces, with and without the closing tag in the
last piece (a stop string is cut from the text the server hands on)."""
import json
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
                "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["query"],
            },
        ),
    ),
]
REQ = SimpleNamespace(tools=TOOLS, tool_choice="auto", include_reasoning=True)
TRACE = False
BODIES = {
    "canonical": '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}\n</tool_call>',
    "tool-key": '<tool_call>\n{"get_weather": {"city": "Paris", "unit": "celsius"}}\n</tool_call>',
}


def run(text, mode, drop_stop):
    factory = ParserManager.get_parser(
        tool_parser_name="qwen3_xml",
        reasoning_parser_name="qwen3",
        enable_auto_tools=True,
        model_name="qwen3.8",
    )
    parser = factory(TOK, TOOLS, chat_template_kwargs={"enable_thinking": False})
    ids = TOK.encode(text, add_special_tokens=False)
    pieces = (
        [(TOK.decode([t]), [t]) for t in ids]
        if mode == "token"
        else [(text[i : i + 7], []) for i in range(0, len(text), 7)]
    )
    if drop_stop:
        pieces = [(p.replace("</tool_call>", ""), i) for p, i in pieces]
    out = []
    for n, (piece, pids) in enumerate(pieces):
        d = parser.parse_delta(
            delta_text=piece,
            delta_token_ids=pids,
            request=REQ,
            prompt_token_ids=None,
            finished=n == len(pieces) - 1,
        )
        for tc in (d.tool_calls if d is not None else None) or []:
            f = tc.function
            out.append((n, piece, f.name if f else None, f.arguments if f else None))
        if TRACE:
            print(f"     piece {n} {piece!r} -> {d!r}"[:230])
    return out, "".join(o[3] or "" for o in out)


if len(sys_argv := __import__("sys").argv) > 1 and sys_argv[1] == "trace":
    TRACE = True
    print(type(ParserManager.get_parser(tool_parser_name="qwen3_xml", reasoning_parser_name="qwen3", enable_auto_tools=True, model_name="qwen3.8")))
    run(BODIES["canonical"], "token", False)
    raise SystemExit

def run_pieces(pieces):
    """pieces: [(text, finished)] fed to the chain parser one by one."""
    factory = ParserManager.get_parser(
        tool_parser_name="qwen3_xml",
        reasoning_parser_name="qwen3",
        enable_auto_tools=True,
        model_name="qwen3.8",
    )
    parser = factory(TOK, TOOLS, chat_template_kwargs={"enable_thinking": False})
    out = []
    for piece, fin in pieces:
        d = parser.parse_delta(
            delta_text=piece, delta_token_ids=[], request=REQ, prompt_token_ids=None, finished=fin
        )
        for tc in (d.tool_calls if d is not None else None) or []:
            f = tc.function
            out.append((f.name if f else None, f.arguments if f else None))
    return out, "".join(o[1] or "" for o in out)


WANT = '{"city": "Paris", "unit": "celsius"}'

if len(sys_argv := __import__("sys").argv) > 1 and sys_argv[1] == "replay":
    import os

    if os.environ.get("TRACE") == "1":
        from vllm.parser.engine import parser_engine as _pe

        def _wrap(meth):
            orig = getattr(_pe.ParserEngine, meth)

            def inner(self, *a, **k):
                slot = None
                if meth in ("_compute_arg_delta", "_flush_arg_converter"):
                    slot = self._tool_slots[a[0]] if a[0] < len(self._tool_slots) else None
                elif meth == "_handle_tool_end":
                    slot = self._tool_slots[event_idx] if (event_idx := a[0].tool_index) < len(self._tool_slots) else None
                r = orig(self, *a, **k)
                if slot is not None:
                    print(
                        f"           {meth}({a[1:]!r}) name={slot.name!r} sent={slot.name_sent} "
                        f"args={len(slot.args)}:{slot.args[-16:]!r} streamed={len(slot.streamed_json)} "
                        f"extend={slot.extend_open_value is not None} -> {r!r}"
                    )
                return r

            setattr(_pe.ParserEngine, meth, inner)

        for m in ("_compute_arg_delta", "_flush_arg_converter"):
            _wrap(m)
        _orig_end = _pe.ParserEngine._handle_tool_end

        def _end(self, event, deltas):
            print(f"           _handle_tool_end type={event.type} idx={event.tool_index} value={event.value!r}")
            _orig_end(self, event, deltas)
            print(f"           _handle_tool_end -> {[(tc.function.name, tc.function.arguments) for tc in deltas]}")

        _pe.ParserEngine._handle_tool_end = _end
        _orig_arg = _pe.ParserEngine._handle_arg_chunk

        def _arg(self, event, deltas):
            print(f"           ARG_CHUNK value={event.value!r} idx={event.tool_index}")
            _orig_arg(self, event, deltas)

        _pe.ParserEngine._handle_arg_chunk = _arg

    data = json.load(open(os.environ.get("CHUNKS", "/chunks.json")))
    for run in data["runs"]:
        factory = ParserManager.get_parser(
            tool_parser_name="qwen3_xml",
            reasoning_parser_name="qwen3",
            enable_auto_tools=True,
            model_name="qwen3.8",
        )
        parser = factory(TOK, TOOLS, chat_template_kwargs={"enable_thinking": False})
        chunks = run["chunks"]
        out = []
        for n, piece in enumerate(chunks):
            d = parser.parse_delta(
                delta_text=piece,
                delta_token_ids=TOK.encode(piece, add_special_tokens=False),
                request=REQ,
                prompt_token_ids=data["prompt_ids"] if n == 0 else None,
                finished=n == len(chunks) - 1,
            )
            for tc in (d.tool_calls if d is not None else None) or []:
                f = tc.function
                out.append((n, f.name if f else None, f.arguments if f else None))
        args = "".join(o[2] or "" for o in out)
        want = BODIES["canonical"] if run["name"] == "canonical" else BODIES["tool-key"]
        want = '{"city": "Paris", "unit": "celsius"}' if "rome" not in run["name"] else '{"city": "Rome", "unit": "fahrenheit"}'
        print(f"== {run['name']} run {run['rep']}: {len(chunks)} chunks, finish={run['finish']}, args {'OK' if args == want else 'WRONG ' + repr(args)}")
        for n, nm, a in out:
            print(f"       chunk {n} {chunks[n][-24:]!r}: name={nm!r} arguments={a!r}")
        if args != want:
            print("       chunks:", json.dumps(chunks, ensure_ascii=False))
    # the same chunk boundaries (in tokens) applied to the OTHER bodies: is it
    # the body or the split end tag that breaks the stream?
    if len(sys_argv) > 2 and sys_argv[2] == "cross":
        captured = [r for r in data["runs"] if r["name"] == "tool-key"][0]["chunks"]
        bounds, acc = [], 0
        for c in captured:
            acc += len(TOK.encode(c, add_special_tokens=False))
            bounds.append(acc)
        for name, text in BODIES.items():
            ids = TOK.encode(text, add_special_tokens=False)
            if len(ids) != acc:
                print(f"== {name}: {len(ids)} tokens, the captured chunking has {acc}: skipped")
                continue
            pieces, prev = [], 0
            for b in bounds:
                pieces.append(TOK.decode(ids[prev:b]))
                prev = b
            out = []
            factory = ParserManager.get_parser(
                tool_parser_name="qwen3_xml",
                reasoning_parser_name="qwen3",
                enable_auto_tools=True,
                model_name="qwen3.8",
            )
            parser = factory(TOK, TOOLS, chat_template_kwargs={"enable_thinking": False})
            for n, piece in enumerate(pieces):
                d = parser.parse_delta(
                    delta_text=piece,
                    delta_token_ids=TOK.encode(piece, add_special_tokens=False),
                    request=REQ,
                    prompt_token_ids=None,
                    finished=n == len(pieces) - 1,
                )
                for tc in (d.tool_calls if d is not None else None) or []:
                    f = tc.function
                    out.append((f.name if f else None, f.arguments if f else None))
            got = "".join(o[1] or "" for o in out)
            print(f"== {name} under the split-end-tag chunking {json.dumps(pieces[-3:])}: args {'OK' if got == WANT else 'WRONG ' + repr(got)}")
    raise SystemExit

if len(sys_argv := __import__("sys").argv) > 1 and sys_argv[1] == "splits":
    # speculative decoding hands the serving layer 1-5 tokens per step: every
    # way of cutting the token sequence into single tokens and ONE tail chunk
    # of 2..k tokens (the tail carries the finish)
    for name, text in BODIES.items():
        ids = TOK.encode(text, add_special_tokens=False)
        n = len(ids)
        bad = 0
        for k in range(2, n + 1):
            for start in range(0, n - k + 1):
                pieces = [(TOK.decode([t]), False) for t in ids[:start]]
                pieces.append((TOK.decode(ids[start : start + k]), start + k == n))
                pieces += [(TOK.decode([t]), t_i == n - 1) for t_i, t in list(enumerate(ids))[start + k :]]
                out, args = run_pieces(pieces)
                if args != WANT:
                    bad += 1
                    if bad <= 6:
                        print(f"== {name}: tail of {k} tokens from #{start} {TOK.decode(ids[start:start+k])!r}: args {args!r}")
                        for nm, a in out:
                            print(f"       name={nm!r} arguments={a!r}")
        print(f"== {name}: {bad} bad chunkings of {sum(n - k + 1 for k in range(2, n + 1))}")
    raise SystemExit

if len(sys_argv := __import__("sys").argv) > 1 and sys_argv[1] == "tokens":
    for name, text in BODIES.items():
        ids = TOK.encode(text, add_special_tokens=False)
        print(name, [TOK.decode([t]) for t in ids][-9:])
    raise SystemExit

for name, text in BODIES.items():
    for mode in ("token", "7ch"):
        for drop in (False, True):
            out, args = run(text, mode, drop)
            ok = args == '{"city": "Paris", "unit": "celsius"}'
            print(f"== {name} {mode} drop_stop={drop}: args {len(args)} chars {'OK' if ok else 'WRONG ' + repr(args)}")
            for n, piece, fname, fargs in out:
                print(f"     piece {n} {piece!r}: name={fname!r} arguments={fargs!r}")
