"""Conflict resolvers of jump-build-develop.sh.

  both  <tree> <path> <branch>   keep both sides of every hunk (in order);
                                 a side that ends inside a parenthesized
                                 dict entry is closed first
  model <tree>                   the two relative imports of the Qwen4Exp
                                 model module, pp_hop before precision
"""

import sys


def read(p):
    with open(p) as f:
        return f.read()


def write(p, s):
    with open(p, "w") as f:
        f.write(s)


def both(tree, path, branch):
    p = f"{tree}/{path}"
    s = read(p)
    n = 0
    while "<<<<<<< HEAD\n" in s:
        a = s.index("<<<<<<< HEAD\n")
        b = s.index("=======\n", a)
        m = s.index(f">>>>>>> {branch}\n", b)
        c = m + len(f">>>>>>> {branch}\n")
        ours = s[a + len("<<<<<<< HEAD\n") : b]
        theirs = s[b + len("=======\n") : m]
        if ours.rstrip("\n").endswith('("1", "true")'):
            ours = ours.rstrip("\n") + "\n    ),\n"
        s = s[:a] + ours + theirs + s[c:]
        n += 1
    assert ">>>>>>>" not in s and "<<<<<<<" not in s, p
    write(p, s)
    print(f"resolved {n} hunk(s) in {path}")


def model(tree):
    p = f"{tree}/vllm/models/qwen4_exp/nvidia/model.py"
    s = read(p)
    a = s.index("<<<<<<< HEAD\n")
    b = s.index("=======\n", a)
    m = s.index(">>>>>>> jump/feat/pp-int8-hop\n", b)
    c = m + len(">>>>>>> jump/feat/pp-int8-hop\n")
    ours = s[a + len("<<<<<<< HEAD\n") : b]
    theirs = s[b + len("=======\n") : m]
    assert ours.startswith("from .precision") and theirs.startswith("from .pp_hop")
    s = s[:a] + theirs + ours + s[c:]
    assert "<<<<<<<" not in s
    write(p, s)
    print("resolved the model imports")


if __name__ == "__main__":
    cmd, tree = sys.argv[1], sys.argv[2]
    if cmd == "both":
        both(tree, sys.argv[3], sys.argv[4])
    elif cmd == "model":
        model(tree)
    else:
        sys.exit(__doc__)
