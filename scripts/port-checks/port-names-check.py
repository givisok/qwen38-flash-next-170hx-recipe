#!/usr/bin/env python3
"""Static name check of a staged port: nothing of vllm is imported.

On the ADDED lines of the staged diff (git diff --cached) in a work tree:
  1. every name imported from a vllm.* module (absolute or relative) exists
     in the merged tree - a rename upstream shows at run time otherwise;
  2. every `envs.NAME` read exists in the merged vllm/envs.py;
  3. every VLLM_* string literal is listed with its status: defined in both
     envs.py files, the port's own knob, or GONE - the fork's base defined
     it, the new base does not any more (the port reads it, nobody listens).
     GONE is printed, it does not change the exit status: read it by eye.
`ast` only: the tree needs torch, the workstation does not have it.
Exit status 1 when a name of 1 or 2 is missing.

usage: port-names-check.py <work tree> [<fork base commit>]
  <fork base commit> is the main commit the fork's increment was written on
  (production's base). Without it every knob counts as the port's own.
"""

import ast
import os
import re
import subprocess
import sys

ENV_RE = re.compile(r"^VLLM_[A-Z0-9_]+$")


def env_names(tree: ast.AST) -> set[str]:
    """Names importable from a module: top-level definitions and assignments
    (also inside `if TYPE_CHECKING:` and guarded imports), the strings of
    `__all__` (a lazy attribute such as vllm.platforms.current_platform), and
    for a vllm/envs.py the knobs it keeps as dict keys."""
    names: set[str] = set()
    targets: list[list[ast.expr]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(a.asname or a.name.split(".")[0] for a in node.names)
        else:
            if isinstance(node, ast.Assign):
                targets.append(node.targets)
            elif isinstance(node, ast.AnnAssign):
                targets.append([node.target])
            elif isinstance(node, (ast.If, ast.Try, ast.With)):
                for sub in ast.walk(node):
                    if isinstance(
                        sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                    ):
                        names.add(sub.name)
                    elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                        names.update(
                            a.asname or a.name.split(".")[0] for a in sub.names
                        )
                    elif isinstance(sub, ast.Assign):
                        targets.append(sub.targets)
                    elif isinstance(sub, ast.AnnAssign):
                        targets.append([sub.target])
    for group in targets:
        for t in group:
            names.update(n.id for n in ast.walk(t) if isinstance(n, ast.Name))
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            if ENV_RE.match(n.value):
                names.add(n.value)
        elif (
            isinstance(n, ast.Assign)
            and isinstance(n.value, (ast.List, ast.Tuple))
            and any(isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets)
        ):
            names.update(
                e.value
                for e in n.value.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            )
    return names


def main() -> int:
    root = os.path.abspath(sys.argv[1])
    fork_base = sys.argv[2] if len(sys.argv) > 2 else ""

    def git(*args: str) -> str:
        return subprocess.run(
            args, cwd=root, capture_output=True, text=True, check=True
        ).stdout

    files = [
        f
        for f in git("git", "diff", "--cached", "--name-only").split("\n")
        if f.endswith(".py")
    ]
    ranges: dict[str, list[tuple[int, int]]] = {}
    cur = None
    for line in git("git", "diff", "--cached", "-U0", "--", *files).split("\n"):
        if line.startswith("+++ b/"):
            cur = line[6:]
            ranges[cur] = []
        m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)
        if m and cur is not None:
            start = int(m.group(1))
            n = int(m.group(2)) if m.group(2) is not None else 1
            if n:
                ranges[cur].append((start, start + n - 1))

    def in_added(path: str, lineno: int) -> bool:
        return any(a <= lineno <= b for a, b in ranges.get(path, ()))

    def module_file(modname: str) -> tuple[str | None, bool]:
        """(the module's file, whether it is a package)."""
        base = os.path.join(root, *modname.split("."))
        if os.path.isfile(base + ".py"):
            return base + ".py", False
        if os.path.isfile(os.path.join(base, "__init__.py")):
            return os.path.join(base, "__init__.py"), True
        return None, False

    cache: dict[str, set[str] | None] = {}

    def top_names(path: str) -> set[str] | None:
        if path not in cache:
            try:
                with open(path, encoding="utf-8") as f:
                    cache[path] = env_names(ast.parse(f.read()))
            except (SyntaxError, UnicodeDecodeError, OSError):
                cache[path] = None
        return cache[path]

    def dotted(path: str) -> str:
        rel = os.path.relpath(path, root).removesuffix(".py").replace(os.sep, ".")
        return rel.removesuffix(".__init__")

    envs_path, _ = module_file("vllm.envs")
    envs_names = top_names(envs_path) if envs_path else set()
    base_envs: set[str] = set()
    if fork_base:
        base_commit = git("git", "rev-parse", fork_base).strip()
        src = git("git", "show", f"{base_commit}:vllm/envs.py")
        base_envs = env_names(ast.parse(src))
    # the knobs the port itself adds to envs.py
    port_envs = envs_names - base_envs if isinstance(envs_names, set) else set()

    problems = 0
    checked = 0
    added_literals: dict[str, list[str]] = {}
    read_directly: set[str] = set()
    for path in files:
        full = os.path.join(root, path)
        with open(full, encoding="utf-8") as f:
            src = f.read()
        lines = src.split("\n")
        tree = ast.parse(src)
        mine = dotted(full)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and in_added(path, node.lineno):
                if node.level:
                    pkg = mine.split(".")[:-1]
                    parts = pkg[: len(pkg) - (node.level - 1)]
                    if node.module:
                        parts += node.module.split(".")
                    modname = ".".join(parts)
                else:
                    modname = node.module or ""
                if not (modname == "vllm" or modname.startswith("vllm.")):
                    continue
                mfile, is_pkg = module_file(modname)
                if mfile is None:
                    problems += 1
                    print(f"MISSING MODULE  {path}:{node.lineno}  {modname}")
                    continue
                names = top_names(mfile)
                for a in node.names:
                    checked += 1
                    if names is None or a.name in names:
                        continue
                    if is_pkg and module_file(modname + "." + a.name)[0]:
                        continue  # a submodule
                    problems += 1
                    print(
                        f"MISSING NAME    {path}:{node.lineno}  {a.name} in {modname}"
                    )
            elif isinstance(node, ast.Import) and in_added(path, node.lineno):
                for a in node.names:
                    if a.name == "vllm" or a.name.startswith("vllm."):
                        checked += 1
                        if module_file(a.name)[0] is None:
                            problems += 1
                            print(f"MISSING MODULE  {path}:{node.lineno}  {a.name}")
        for a, b in ranges.get(path, ()):
            for ln in range(a, b + 1):
                if ln > len(lines):
                    continue
                text = lines[ln - 1]
                for m in re.finditer(r"\benvs\.([A-Z][A-Z0-9_]+)", text):
                    checked += 1
                    if not isinstance(envs_names, set) or m.group(1) not in envs_names:
                        problems += 1
                        print(f"MISSING ENV     {path}:{ln}  envs.{m.group(1)}")
                for m in re.finditer(r"\bVLLM_[A-Z0-9_]+", text):
                    where = f"{path}:{ln}"
                    places = added_literals.setdefault(m.group(0), [])
                    if where not in places:
                        places.append(where)
                m = re.search(
                    r"""os\.(?:environ\.get\(|getenv\(|environ\[)\s*['"]([A-Z_0-9]+)['"]""",
                    text,
                )
                if m:
                    read_directly.add(m.group(1))

    print(f"files {len(files)}; names checked {checked}; problems {problems}")
    both = sorted(n for n in added_literals if n in envs_names and n in base_envs)
    own = sorted(n for n in added_literals if n not in base_envs)
    gone = sorted(n for n in added_literals if n not in envs_names and n in base_envs)
    print(f"VLLM_* on added lines: {len(added_literals)}")
    print(f"  defined in both envs.py: {len(both)}  {' '.join(both)}")
    print(f"  the port's own knobs: {len(own)}")
    for n in own:
        how = "its envs.py" if n in port_envs else "os.environ"
        print(f"    own   {n}  via {how}  ({added_literals[n][0]})")
    print(
        f"  GONE: in the fork base's envs.py ({fork_base or 'not given'}), "
        f"not in the new one: {len(gone)}"
    )
    for n in gone:
        for where in added_literals[n]:
            read = ", read by the port itself" if n in read_directly else ""
            print(f"    GONE  {n}  ({where}{read})")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
