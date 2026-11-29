#!/usr/bin/env python3
"""Build the three texts deep-logprob.sh sends (stdlib only).

  scripts/deep-corpora.py --repo /path/to/this/repo [--tree /path/to/vllm] --out DIR

  corpus-code.txt   the Python sources of a vLLM tree, in path order, each
                    behind a `# ---- path ----` line, up to 2.75 MB (~670k
                    tokens): long enough for the depth bands
  corpus-prose.txt  this repo's runs/*.txt (~68k tokens), English prose
  corpus-ru.txt     this repo's README.ru.md (~16k tokens)

--tree defaults to the first of vllm/ or ../vllm/ that exists. The texts are
not kept in the repo; two runs are comparable only on identical texts, and
deep_logprob.py --compare refuses two runs whose token ids differ, so rebuild
them before a comparison with an earlier run, or keep the directory the
earlier run used (on CT 101: /root/qwen38fn/tools/corpora).
"""

import argparse
import glob
import os


def code(tree, limit=2_750_000):
    files = sorted(glob.glob(os.path.join(tree, "**", "*.py"), recursive=True))
    out, total = [], 0
    for path in files:
        if os.path.getsize(path) < 200 or os.path.getsize(path) > 120_000:
            continue
        with open(path, encoding="utf-8") as f:
            text = f.read()
        chunk = f"# ---- {os.path.relpath(path, tree)} ----\n{text}\n\n"
        out.append(chunk)
        total += len(chunk)
        if total >= limit:
            break
    return "".join(out), len(out)


def prose(repo):
    out = []
    for path in sorted(glob.glob(os.path.join(repo, "runs", "*.txt"))):
        with open(path, encoding="utf-8") as f:
            out.append(f"# ---- {os.path.basename(path)} ----\n{f.read()}\n\n")
    return "".join(out), len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--tree")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tree = args.tree or next((p for p in ("vllm", "../vllm") if os.path.isdir(p)), None)
    os.makedirs(args.out, exist_ok=True)
    text, n = code(tree) if tree and os.path.isdir(tree) else ("", 0)
    with open(os.path.join(args.out, "corpus-code.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print(f"corpus-code.txt  {n} files, {len(text) / 1e6:.2f} MB" + ("" if n else "  (no vLLM tree: pass --tree)"))
    text, n = prose(args.repo)
    with open(os.path.join(args.out, "corpus-prose.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print(f"corpus-prose.txt {n} files, {len(text) / 1e3:.0f} KB")
    with open(os.path.join(args.repo, "README.ru.md"), encoding="utf-8") as f:
        text = f.read()
    with open(os.path.join(args.out, "corpus-ru.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print(f"corpus-ru.txt    {len(text) / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
