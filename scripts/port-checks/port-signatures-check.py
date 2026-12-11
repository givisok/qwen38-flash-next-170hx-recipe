#!/usr/bin/env python3
"""Static signature check of a staged port; `ast` only, nothing is imported.

On the ADDED lines of the staged diff (git diff --cached) in a work tree:
  A. a call whose callee resolves through the file's imports to a
     module-level function or a class of the merged tree: the positional
     count, the required parameters and the keyword names are checked
     against the definition;
  B. a method of a class the port wrote or put a hand into, overriding a
     method of a base resolved in the merged tree: every parameter of the
     base's method must be accepted - upstream's own code calls the base's
     signature on the port's instance;
  C. a `super().m(...)` call: checked against the first base in the tree
     that defines `m`.
What does not resolve (self.*, third-party bases) is skipped, so the summary
line says how much was seen: a part that resolved nothing has checked
nothing. Every line printed is a suspect to read by eye, not a verdict.
Exit status is always 0.

usage: port-signatures-check.py <work tree>
"""

import ast
import os
import re
import subprocess
import sys

ROOT_PREFIXES = ("vllm", "tests")
SKIP_BASES = {"object", "nn.Module", "Module", "ABC", "Enum"}
HUNK_RE = re.compile(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


class Sig:
    """The parameter list of a def; `drop_first` removes `self`/`cls`."""

    def __init__(self, fn: ast.FunctionDef, drop_first: bool):
        a = fn.args
        pos = [p.arg for p in a.posonlyargs + a.args]
        n_required = len(pos) - len(a.defaults)
        if drop_first and pos:
            # `self` has no default: dropping it moves nothing but the count
            pos = pos[1:]
            n_required -= 1
        self.pos = pos
        self.n_required = max(0, n_required)
        self.kw_required = {
            p.arg for p, d in zip(a.kwonlyargs, a.kw_defaults, strict=True) if d is None
        }
        self.kw_optional = {
            p.arg
            for p, d in zip(a.kwonlyargs, a.kw_defaults, strict=True)
            if d is not None
        }
        self.vararg = a.vararg is not None
        self.kwarg = a.kwarg is not None

    def generic(self) -> bool:
        """`(*args, **kwargs)`: CustomOp's dispatcher, it names no parameter."""
        return self.vararg and self.kwarg and not self.pos


def head(sig: Sig) -> str:
    s = ", ".join(
        sig.pos[: sig.n_required] + [f"{p}=…" for p in sig.pos[sig.n_required :]]
    )
    if sig.vararg:
        s += ", *args"
    if sig.kw_required:
        s += (", " if sig.vararg else ", *, ") + ", ".join(sorted(sig.kw_required))
    if sig.kw_optional:
        s += (", " if sig.vararg or sig.kw_required else ", *, ") + ", ".join(
            sorted(sig.kw_optional)
        )
    if sig.kwarg:
        s += ", **kwargs"
    return "(" + s.lstrip(", ") + ")"


def call_problems(call: ast.Call, sig: Sig) -> list[str]:
    pos_args = [x for x in call.args if not isinstance(x, ast.Starred)]
    has_star = len(pos_args) != len(call.args)
    kws = {k.arg for k in call.keywords if k.arg}
    has_dstar = any(k.arg is None for k in call.keywords)
    bad: list[str] = []
    if not has_star and len(pos_args) > len(sig.pos) and not sig.vararg:
        bad.append(f"{len(pos_args)} positional, the definition takes {len(sig.pos)}")
    if not has_star and not has_dstar:
        given = set(sig.pos[: len(pos_args)]) | kws
        lost = [p for p in sig.pos[: sig.n_required] if p not in given]
        lost += sorted(sig.kw_required - kws)
        if lost:
            bad.append("not given: " + ", ".join(lost))
    if not sig.kwarg and not has_dstar:
        unknown = sorted(
            k
            for k in kws
            if k not in sig.pos
            and k not in sig.kw_required
            and k not in sig.kw_optional
        )
        if unknown:
            bad.append("no such keyword: " + ", ".join(unknown))
    return bad


def decorators(fn: ast.FunctionDef) -> str:
    return " ".join(ast.unparse(d) for d in fn.decorator_list)


def is_stub(fn: ast.FunctionDef) -> bool:
    """A docstring and a raise: it says nothing about how it is called."""
    body = [
        s
        for s in fn.body
        if not (
            isinstance(s, ast.Expr)
            and isinstance(s.value, ast.Constant)
            and isinstance(s.value.value, str)
        )
    ]
    return len(body) == 1 and isinstance(body[0], ast.Raise)


def walk_with_class(body, cls):
    """Every node with the class it is written in."""
    for node in body:
        if isinstance(node, ast.ClassDef):
            yield node, cls
            yield from walk_with_class(node.body, node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node, cls
            yield from walk_with_class(node.body, cls)
        else:
            yield node, cls
            yield from walk_with_class(ast.iter_child_nodes(node), cls)


class Port:
    def __init__(self, root: str):
        self.root = root
        files = self.git("git", "diff", "--cached", "--name-only").split("\n")
        self.files = [f for f in files if f.endswith(".py")]
        self.new_files = {
            f
            for f in self.git(
                "git", "diff", "--cached", "--name-only", "--diff-filter=A"
            ).split("\n")
            if f
        }
        self.ranges: dict[str, list[tuple[int, int]]] = {}
        cur = None
        for line in self.git("git", "diff", "--cached", "-U0", "--", *self.files).split(
            "\n"
        ):
            if line.startswith("+++ b/"):
                cur = line[6:]
                self.ranges[cur] = []
            m = HUNK_RE.match(line)
            if m and cur is not None:
                start = int(m.group(1))
                n = int(m.group(2)) if m.group(2) is not None else 1
                if n:
                    self.ranges[cur].append((start, start + n - 1))
        self._trees: dict[str, ast.Module | None] = {}
        self._tops: dict[str, dict[str, ast.stmt]] = {}
        self._binds: dict[str, dict[str, tuple[str, str, str | None]]] = {}

    def git(self, *args: str) -> str:
        return subprocess.run(
            args, cwd=self.root, capture_output=True, text=True, check=True
        ).stdout

    # ---- what the port touched ----
    def in_added(self, path: str, lineno: int) -> bool:
        if path in self.new_files:
            return True
        return any(a <= lineno <= b for a, b in self.ranges.get(path, ()))

    def touches_added(self, path: str, node: ast.AST) -> bool:
        """The node, or a line inside it, stands on an added line."""
        if path in self.new_files:
            return True
        return any(
            self.in_added(path, ln) for ln in range(node.lineno, node.end_lineno + 1)
        )

    # ---- the merged tree ----
    def tree_of(self, path: str) -> ast.Module | None:
        if path not in self._trees:
            try:
                with open(path, encoding="utf-8") as f:
                    self._trees[path] = ast.parse(f.read())
            except (SyntaxError, UnicodeDecodeError, OSError):
                self._trees[path] = None
        return self._trees[path]

    def top_of(self, path: str) -> dict[str, ast.stmt]:
        if path not in self._tops:
            t = self.tree_of(path)
            self._tops[path] = (
                {
                    n.name: n
                    for n in t.body
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                }
                if t
                else {}
            )
        return self._tops[path]

    def module_file(self, modname: str) -> str | None:
        base = os.path.join(self.root, *modname.split("."))
        if os.path.isfile(base + ".py"):
            return base + ".py"
        if os.path.isfile(os.path.join(base, "__init__.py")):
            return os.path.join(base, "__init__.py")
        return None

    def dotted(self, path: str) -> str:
        rel = os.path.relpath(path, self.root).removesuffix(".py").replace(os.sep, ".")
        return rel.removesuffix(".__init__")

    def bindings_of(self, path: str) -> dict[str, tuple[str, str, str | None]]:
        """local name -> ("name", module, original) | ("mod", module, None)."""
        if path in self._binds:
            return self._binds[path]
        out: dict[str, tuple[str, str, str | None]] = {}
        mine = self.dotted(path).split(".")
        for node in ast.walk(
            self.tree_of(path) or ast.Module(body=[], type_ignores=[])
        ):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = mine[:-1][: len(mine[:-1]) - (node.level - 1)]
                    if node.module:
                        parts += node.module.split(".")
                    modname = ".".join(parts)
                else:
                    modname = node.module or ""
                if modname.split(".")[0] in ROOT_PREFIXES:
                    for a in node.names:
                        out[a.asname or a.name] = ("name", modname, a.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] in ROOT_PREFIXES:
                        out[a.asname or a.name.split(".")[0]] = ("mod", a.name, None)
        self._binds[path] = out
        return out

    def resolve(self, path: str, expr: ast.expr) -> tuple[str, str] | None:
        """expr -> (module file, top-level name); a subscripted base is its class."""
        if isinstance(expr, ast.Subscript):
            expr = expr.value
        b = self.bindings_of(path)
        if isinstance(expr, ast.Name) and expr.id in b:
            kind, m, n = b[expr.id]
            mf = self.module_file(m) if kind == "name" and n else None
            if mf and n in self.top_of(mf):
                return mf, n
        if (
            isinstance(expr, ast.Attribute)
            and isinstance(expr.value, ast.Name)
            and expr.value.id in b
        ):
            kind, m, n = b[expr.value.id]
            mf = self.module_file(m if kind == "mod" else f"{m}.{n}")
            if mf and expr.attr in self.top_of(mf):
                return mf, expr.attr
        return None

    def signature(
        self, path: str, name: str
    ) -> tuple[ast.FunctionDef, str, bool] | None:
        """(def, where, is a class): a function, or a class's own __init__."""
        node = self.top_of(path)[name]
        where = f"{os.path.relpath(path, self.root)}:{node.lineno}"
        if isinstance(node, ast.FunctionDef):
            if not decorators(node).endswith("overload"):
                return node, f"{where} def {name}", False
            return None
        inits = [
            n
            for n in node.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "__init__"
            and not decorators(n).endswith("overload")
        ]
        if len(inits) != 1:
            return None
        return inits[0], f"{where} class {name}", True

    def base_method(self, path: str, cls_name: str, method: str, depth: int = 0):
        """(def, where) of `method` in class `cls_name` of `path` or its bases."""
        if depth > 6 or path is None or cls_name not in self.top_of(path):
            return None
        node = self.top_of(path)[cls_name]
        if not isinstance(node, ast.ClassDef):
            return None
        for n in node.body:
            if isinstance(n, ast.FunctionDef) and n.name == method:
                if is_stub(n) or decorators(n).endswith("overload"):
                    break  # it says nothing: look further up
                return (
                    n,
                    f"{os.path.relpath(path, self.root)}:{n.lineno} {cls_name}.{method}",
                )
        for b in node.bases:
            if ast.unparse(b) in SKIP_BASES:
                continue
            target = self.resolve(path, b)
            if target is not None:
                found = self.base_method(target[0], target[1], method, depth + 1)
                if found is not None:
                    return found
        return None

    def report(
        self,
        kind: str,
        path: str,
        line: int,
        what: str,
        bad: list[str],
        where: str,
        sig: Sig,
    ) -> None:
        print(f"  {kind} {path}:{line}  {what}")
        for b in bad:
            print(f"          {b}")
        print(f"          defined {where}{head(sig)}")

    # ---- A ----
    def check_calls(self) -> tuple[int, int, int]:
        seen = resolved = suspects = 0
        print("A. calls on added lines")
        for path in self.files:
            full = os.path.join(self.root, path)
            tree = self.tree_of(full)
            if tree is None:
                continue
            for node in ast.walk(tree):
                if not (
                    isinstance(node, ast.Call) and self.in_added(path, node.lineno)
                ):
                    continue
                seen += 1
                target = self.resolve(full, node.func)
                if target is None:
                    continue
                resolved += 1
                got = self.signature(*target)
                if got is None:
                    continue
                fn, where, is_class = got
                sig = Sig(fn, drop_first=is_class)
                bad = call_problems(node, sig)
                if bad:
                    suspects += 1
                    self.report(
                        "SUSPECT",
                        path,
                        node.lineno,
                        f"{ast.unparse(node.func)}(...)",
                        bad,
                        where,
                        sig,
                    )
        print(f"  calls {seen}; resolved to the tree {resolved}; suspects {suspects}")
        return seen, resolved, suspects

    # ---- B ----
    def check_overrides(self) -> tuple[int, int, int]:
        classes = overrides = suspects = 0
        print("B. methods of the port's classes that override a resolved base")
        for path in self.files:
            full = os.path.join(self.root, path)
            tree = self.tree_of(full)
            if tree is None:
                continue
            for node, _ in walk_with_class(tree.body, None):
                if not (
                    isinstance(node, ast.ClassDef)
                    and (
                        self.in_added(path, node.lineno)
                        or self.touches_added(path, node)
                    )
                ):
                    continue
                bases = []
                for b in node.bases:
                    if ast.unparse(b) in SKIP_BASES:
                        continue
                    target = self.resolve(full, b)
                    if target is not None:
                        bases.append((ast.unparse(b), target))
                if not bases:
                    continue
                classes += 1
                for m in node.body:
                    if not isinstance(m, ast.FunctionDef) or m.name.startswith(
                        "__init"
                    ):
                        # a constructor of the port's class is called by the
                        # port alone; what upstream calls is compared in C
                        continue
                    found = None
                    for _, target in bases:
                        found = self.base_method(target[0], target[1], m.name)
                        if found is not None:
                            break
                    if found is None:
                        continue
                    overrides += 1
                    base_fn, where = found
                    base_sig = Sig(base_fn, drop_first=True)
                    own = Sig(m, drop_first=True)
                    own_dec, base_dec = decorators(m), decorators(base_fn)
                    if base_sig.generic() or own_dec != base_dec:
                        # a dispatcher names no parameter; another kind of
                        # method (property, classmethod) is not compared
                        continue
                    bad: list[str] = []
                    if not own.vararg and own.n_required > len(base_sig.pos):
                        bad.append(
                            "requires what the base does not: "
                            + ", ".join(own.pos[: own.n_required][len(base_sig.pos) :])
                        )
                    if (
                        not own.vararg
                        and not own.kwarg
                        and len(own.pos) < base_sig.n_required
                    ):
                        bad.append(
                            f"takes {len(own.pos)} positional, the base needs {base_sig.n_required}"
                        )
                    if not own.kwarg:
                        accepted = set(own.pos) | own.kw_required | own.kw_optional
                        named = base_sig.kw_required | base_sig.kw_optional
                        if not own.vararg:
                            named |= set(base_sig.pos)
                        if named - accepted:
                            bad.append(
                                "does not accept: "
                                + ", ".join(sorted(named - accepted))
                            )
                    if bad:
                        suspects += 1
                        self.report(
                            "OVERRIDE",
                            path,
                            m.lineno,
                            f"{node.name}.{m.name}{head(own)}",
                            bad,
                            f"base {where}",
                            base_sig,
                        )
        print(
            f"  classes with a resolved base {classes}; overrides seen {overrides}; suspects {suspects}"
        )
        return classes, overrides, suspects

    # ---- C ----
    def check_super(self) -> tuple[int, int, int]:
        seen = resolved = suspects = 0
        print("C. super() calls on added lines")
        for path in self.files:
            full = os.path.join(self.root, path)
            tree = self.tree_of(full)
            if tree is None:
                continue
            for node, cls in walk_with_class(tree.body, None):
                if not isinstance(node, ast.Call) or not self.in_added(
                    path, node.lineno
                ):
                    continue
                f = node.func
                if not (
                    cls is not None
                    and isinstance(f, ast.Attribute)
                    and isinstance(f.value, ast.Call)
                    and isinstance(f.value.func, ast.Name)
                    and f.value.func.id == "super"
                    and not f.value.args
                    and not f.value.keywords
                ):
                    continue
                seen += 1
                found = None
                for b in cls.bases:
                    target = self.resolve(full, b)
                    if target is not None:
                        found = self.base_method(target[0], target[1], f.attr, 1)
                        if found is not None:
                            break
                if found is None:
                    continue
                resolved += 1
                fn, where = found
                sig = Sig(fn, drop_first=True)
                bad = call_problems(node, sig)
                if bad:
                    suspects += 1
                    self.report(
                        "SUSPECT",
                        path,
                        node.lineno,
                        f"super().{f.attr}(...)",
                        bad,
                        where,
                        sig,
                    )
        print(
            f"  super() calls {seen}; resolved to the tree {resolved}; suspects {suspects}"
        )
        return seen, resolved, suspects


def main() -> int:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    port = Port(os.path.abspath(sys.argv[1]))
    print(f"python files in the staged diff: {len(port.files)}")
    port.check_calls()
    port.check_overrides()
    port.check_super()
    return 0


if __name__ == "__main__":
    sys.exit(main())
