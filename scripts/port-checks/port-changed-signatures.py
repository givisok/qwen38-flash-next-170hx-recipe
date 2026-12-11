#!/usr/bin/env python3
"""Which upstream signatures the port changes; `ast` only, nothing is imported.

For every file the staged diff MODIFIES (not adds), the definitions of the
work tree's HEAD and of the staged tree are compared by qualified name:
  CHANGED  a definition whose parameter list differs;
  REMOVED  a definition of HEAD that the staged tree no longer has.
For every CHANGED and REMOVED name the net diff of the upstream range is
read and the lines upstream ADDED that call it are listed: a new caller of
a signature the port changed is found here, not on the rig. (`git log -G`
is not used: in a blob:none clone the pickaxe with a pathspec returns
nothing and says nothing.) The list is for reading by eye.

usage: port-changed-signatures.py <work tree> <upstream range from> [<to>]
  <from> is the fork's base (production's), <to> the nightly; default HEAD
"""

import ast
import os
import re
import subprocess
import sys

CALL_RE = "(?<!\\w){name}\\("
MAX_SHOWN_PER_NAME = 6


def defs(src: str) -> dict[str, tuple[int, str]]:
    """qualified name -> (line, parameter list) of every def."""
    out: dict[str, tuple[int, str]] = {}
    stack: list[str] = []

    def visit(body):
        for node in body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                stack.append(node.name)
                if not isinstance(node, ast.ClassDef):
                    out[".".join(stack)] = (node.lineno, params(node))
                visit(node.body)
                stack.pop()

    visit(ast.parse(src).body)
    return out


def params(fn: ast.FunctionDef) -> str:
    a = fn.args
    names = [p.arg for p in a.posonlyargs + a.args]
    defaults = [ast.unparse(d) for d in a.defaults]
    first_default = len(names) - len(defaults)
    sig = ", ".join(
        n if i < first_default else f"{n}={defaults[i - first_default]}"
        for i, n in enumerate(names)
    )
    if a.vararg:
        sig += f", *{a.vararg.arg}"
    if a.kwonlyargs:
        sig += (", " if a.vararg else ", *, ") + ", ".join(
            p.arg
            + ("" if a.kw_defaults[i] is None else f"={ast.unparse(a.kw_defaults[i])}")
            for i, p in enumerate(a.kwonlyargs)
        )
    if a.kwarg:
        sig += f", **{a.kwarg.arg}"
    return "(" + sig + ")"


def main() -> int:
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    root = os.path.abspath(sys.argv[1])
    since = sys.argv[2]
    until = sys.argv[3] if len(sys.argv) > 3 else "HEAD"

    def git(*args: str) -> str:
        return subprocess.run(
            args, cwd=root, capture_output=True, text=True, check=True
        ).stdout

    files = [
        f
        for f in git("git", "diff", "--cached", "--name-only", "--diff-filter=M").split(
            "\n"
        )
        if f.endswith(".py")
    ]
    changed: list[tuple[str, str, str, str]] = []
    removed: list[tuple[str, str, int, str]] = []
    for path in files:
        before = defs(git("git", "show", f"HEAD:{path}"))
        with open(os.path.join(root, path), encoding="utf-8") as f:
            after = defs(f.read())
        changed += [
            (path, q, before[q][1], after[q][1])
            for q in before
            if q in after and before[q][1] != after[q][1]
        ]
        removed += [
            (path, q, before[q][0], before[q][1]) for q in before if q not in after
        ]
    for path, q, b, a in changed:
        print(f"CHANGED  {path}  {q}")
        print(f"         base  {b}")
        print(f"         port  {a}")
    for path, q, line, b in removed:
        print(f"REMOVED  {path}  {q}  (base line {line}) {b}")

    names = {q.split(".")[-1] for _, q, *_ in changed + removed}
    names = {n for n in names if not n.startswith("__")}
    net = git("git", "diff", "-U0", f"{since}..{until}", "--", "vllm", "tests").split(
        "\n"
    )
    where = ""
    added: dict[str, list[tuple[str, str]]] = {}
    for line in net:
        if line.startswith("+++ b/"):
            where = line[6:]
        elif line.startswith("+") and not line.startswith("+++"):
            body = line[1:].lstrip()
            if body.startswith(("def ", "async def ")):
                continue  # a definition, not a call
            for n in names:
                if re.search(CALL_RE.format(name=re.escape(n)), line):
                    added.setdefault(n, []).append((where, line[:150]))
    for n in sorted(names):
        places = added.get(n, [])
        if not places:
            continue
        print(f"upstream added {len(places)} call line(s) of {n}( in {since}..{until}:")
        for file, line in places[:MAX_SHOWN_PER_NAME]:
            print(f"         {file}")
            print(f"             {line}")
        if len(places) > MAX_SHOWN_PER_NAME:
            print(f"         ... {len(places) - MAX_SHOWN_PER_NAME} more")
    print(
        f"files modified {len(files)}; signatures changed {len(changed)}; "
        f"definitions removed {len(removed)}; "
        f"names of them {len(names)}; with call lines added upstream "
        f"{sum(1 for n in names if n in added)} ({sum(len(v) for v in added.values())} lines)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
