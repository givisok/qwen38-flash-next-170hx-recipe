#!/usr/bin/env python3
"""upstream-check.py - one tick of the upstream watch (the workstation; the rig
is not touched): what moved in vLLM's main since production's base, what of it
is the rig's, whether the fork's increment still merges cleanly onto the newest
nightly, and the verdict.

usage
  upstream-check.py              the tick: fetch main, the newest nightly, the
                                 lanes, the watch-list, the dry run, the
                                 verdict; the report and the state are written
  upstream-check.py --json       the same, plus one JSON line (the last line)
                                 for the scheduled run
  upstream-check.py --no-fetch   no network: what the clone and the state hold
  upstream-check.py --preflight  after a "pull": the merged tree made real - the
                                 on-main diff, py_compile, ruff, a scan for
                                 secrets; the state's "preflight"
  upstream-check.py --mark-tested ok|failed|aborted
                                 after the rig's run: what became of the
                                 pending pull ("aborted" leaves it pending)
  upstream-check.py --force      the verdict is "pull" whatever the rule says
  upstream-check.py --selftest   the fixture tests (tests/test_upstream_check.py)

The rule. "pull" (prepare and test on the rig, scripts/upstream-prep.sh) when
the dry run is clean and
  a PR of scripts/upstream-watchlist.txt is merged in the nightly, or
  EVERY_DAYS (7) passed since the last tested base, or nothing was tested yet.
A nightly that was tested is not tested again until the fork's increment
changes. A conflict is "port-by-hand": nothing goes to the rig - unless a
hand settled exactly this nightly (scripts/upstream-handport.py: a record in
<watch dir>/ports/ whose commit is the nightly's child; hand_port below):
the dry run then goes on with that tree. And when the nightly has no port of
its own, the newest hand's port for an older nightly it descends from is
carried onto it by the three-way merge while that is clean (auto_carry; the
newest by the time its record was made, never by its name; a conflict is
still "port-by-hand").

How it reads: production's base is the default of BASE in
scripts/run-qwen38fn-jump.sh (checked against docker/jump-test.Dockerfile);
the fork's increment is the newest patches/jump-increment-*.diff; the fork
commit for the dry run is that patch applied to the base in a temporary index
(the same way the pre-flights of 2026-12-05/06 were made), and the dry run is
`git merge-tree --write-tree --merge-base=<base> <nightly> <fork commit>`: the
real merge, nothing beside it.

Nothing here is committed. The state, the reports and the diffs live outside
the repository, in UPSTREAM_WATCH_DIR (default ~/Projects/vllm/upstream-watch).
The clone is the blobless one of the rebase pre-flight, UPSTREAM_CLONE (default
~/Projects/vllm/rebase-rc0/upstream.git).
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CLONE = Path(os.environ.get("UPSTREAM_CLONE", str(Path.home() / "Projects/vllm/rebase-rc0/upstream.git")))
WATCH_DIR = Path(os.environ.get("UPSTREAM_WATCH_DIR", str(Path.home() / "Projects/vllm/upstream-watch")))
HUB = ("https://hub.docker.com/v2/repositories/vllm/vllm-openai/tags"
       "?name=nightly-&ordering=last_updated&page_size=100")
EVERY_DAYS = int(os.environ.get("UPSTREAM_EVERY_DAYS", "7"))
AUTO_CARRY = os.environ.get("UPSTREAM_AUTO_CARRY", "1") != "0"   # a hand's port carried onto a new nightly by the tick
NIGHTLY = re.compile(r"nightly-[0-9a-f]{40}")
RUFF_DEFAULT = "0.17.2"

# The lanes of the hand-made sweeps (sweep-20261203/tools/lane.py), in their
# order: the first lane whose pattern matches a path has the path. Files under
# tests/ and docs/ and files that are not code do not count.
LANES = [
    ("qwen4_exp", r"^vllm/models/qwen4_exp/"),
    ("mamba/gdn", r"mamba|^vllm/model_executor/layers/fla/|gated_delta|kda"),
    ("spec/mtp/ngram", r"spec_decode|speculative|ngram|/mtp"),
    ("sched/core", r"^vllm/v1/core/|^vllm/v1/executor/|kv_cache"),
    ("runner/worker", r"^vllm/v1/worker/|model_runner|input_batch|attention_metadata|common_attention"),
    ("attention", r"^vllm/v1/attention/"),
    ("moe/marlin/quant", r"fused_moe|marlin|quantization/|quant/|moe_align|awq|linear\.py$|quant_utils|wna16|oracle"),
    ("pp/dist", r"^vllm/distributed/|pipeline|pp_hop|pp_"),
    ("ple/embed", r"ple|embedding|lm_head|logits"),
    ("parser", r"^vllm/parser/"),
    ("env/config", r"^vllm/envs\.py$|^vllm/config/|arg_utils"),
    ("warmup/jit/compile", r"warmup|jit|^vllm/compilation/|csrc/|^cmake/|setup\.py$|pyproject\.toml$|requirements/|docker/Dockerfile$|^Dockerfile$"),
    ("entry/openai", r"^vllm/entrypoints/"),
]
# The commit hook's patterns (against the added lines of the on-main diff), and
# the shapes of a key no hook lists. The hook's KEY= pattern takes any name of
# 20 characters as a value, so the line of the fork's parser that assigns a
# tool key from a call (its value is `_qwen3_tool_key_body`, a name and not a
# secret) would stop every pre-flight: here a value is a quoted string, or a
# bare word of 24 characters that is not a call.
SECRET = [
    ("api-key", re.compile(r"api-key:\s*[0-9a-f]{10,}", re.IGNORECASE)),
    ("KEY= / TOKEN=", re.compile(
        r"(KEY|TOKEN|SECRET|PASSWORD)\s*=\s*(?:[\"'][0-9a-zA-Z._-]{20,}[\"']|[0-9a-zA-Z._-]{24,}(?![\w.\-])(?!\s*\())", re.IGNORECASE)),
    ("bearer", re.compile(r"bearer\s+[0-9a-z._-]{20,}", re.IGNORECASE)),
    ("private address", re.compile(r"\b(192\.168|10\.\d{1,3}|172\.(1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b")),
    ("sk- key", re.compile(r"\bsk-[A-Za-z0-9]{20,}")),
    ("private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]


# ----------------------------------------------------------------- git
def git(repo, *args, check=True, env=None):
    e = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    if env:
        e.update(env)
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, env=e, check=False)
    if check and r.returncode:
        sys.exit(f"git {' '.join(args)} failed ({r.returncode}):\n"
                 f"{r.stderr.decode(errors='replace')[-1200:]}")
    return r


def out(r):
    return r.stdout.decode(errors="replace").strip()


# ------------------------------------------------------------ what is read
def prod_base():
    """Production's upstream base: the launcher's default, checked against the
    Dockerfile's. -> (sha, note or None)"""
    launcher = (REPO / "scripts" / "run-qwen38fn-jump.sh").read_text()
    m = re.search(r"^BASE=\$\{BASE:-([0-9a-f]{40})\}", launcher, re.MULTILINE)
    if not m:
        sys.exit("upstream-check: no `BASE=${BASE:-<sha>}` default in scripts/run-qwen38fn-jump.sh")
    sha = m.group(1)
    note = None
    d = re.search(r"^ARG BASE=vllm/vllm-openai:nightly-([0-9a-f]{40})",
                  (REPO / "docker" / "jump-test.Dockerfile").read_text(), re.MULTILINE)
    if not d or d.group(1) != sha:
        note = "the Dockerfile's ARG BASE and the launcher's BASE default differ; the launcher's is used"
    return sha, note


def fork_patch():
    """The newest of patches/jump-increment-*.diff: the fork's increment onto the base."""
    ps = sorted(REPO.glob("patches/jump-increment-*.diff"),
                key=lambda p: re.sub(r"\D", "", p.name))
    if not ps:
        sys.exit("upstream-check: no patches/jump-increment-*.diff")
    return ps[-1]


def fork_files(patch):
    """The paths a patch touches, in its order: the b/ side, or the a/ side of
    a deleted file."""
    paths, gone = [], ""
    for ln in patch.read_text(errors="replace").splitlines():
        m = re.match(r"^\+\+\+ b/(.+)$", ln)
        if m:
            paths.append(m.group(1))
        elif ln.startswith("+++ /dev/null") and gone:
            paths.append(gone)
        else:
            m = re.match(r"^--- a/(.+)$", ln)
            if m:
                gone = m.group(1)
    seen, out_ = set(), []
    for p in paths:
        if p not in seen:
            seen.add(p)
            out_.append(p)
    return out_


def lane_of(path):
    if path.startswith(("tests/", "docs/")) or path.endswith((".md", ".yaml", ".json")):
        return None
    for name, pat in LANES:
        if re.search(pat, path):
            return name
    return None


def lanes_of(files):
    lanes = {}
    for f in files:
        ln = lane_of(f)
        if ln:
            lanes.setdefault(ln, []).append(f)
    return lanes


def pr_of(subject):
    m = re.search(r"\(#(\d+)\)\s*$", subject)
    return int(m.group(1)) if m else None


def read_watchlist(path):
    """{PR number: comment} - one number per line, the rest of the line is its note."""
    wl = {}
    for ln in path.read_text().splitlines():
        m = re.match(r"^(\d+)\s*(?:#\s*(.*))?$", ln)
        if m and not ln.startswith("#"):
            wl[int(m.group(1))] = (m.group(2) or "").strip()
    return wl


def commit_range(repo, base, tip):
    """The commits base..tip, newest first: sha, date, subject, files, PR."""
    raw = git(repo, "log", "--format=%x1e%H%x1f%cI%x1f%s", "--name-only", f"{base}..{tip}").stdout
    commits = []
    for rec in raw.decode(errors="replace").split("\x1e"):
        lines = [ln for ln in rec.split("\n") if ln]
        if not lines:
            continue
        sha, date, subject = lines[0].split("\x1f", 2)
        commits.append({"sha": sha, "date": date, "subject": subject,
                        "files": lines[1:], "pr": pr_of(subject)})
    return commits


def pick_nightly(items):
    """The newest plain nightly of a Docker Hub tag list: `nightly-<sha>` only
    (not efa-nightly-, cu135-nightly-, the aarch64 one), by last_updated."""
    best = None
    for it in items:
        if not NIGHTLY.fullmatch(it.get("name", "")):
            continue
        if best is None or it["last_updated"] > best["last_updated"]:
            best = it
    if best is None:
        return None
    size = 0
    for im in best.get("images") or []:
        if im.get("architecture") == "amd64":
            size = max(size, im.get("size") or 0)
    return {"sha": best["name"][len("nightly-"):], "tag": best["name"],
            "last_updated": best["last_updated"], "size": size or best.get("full_size", 0)}


def newest_nightly():
    last = None
    for _ in range(3):
        try:
            req = urllib.request.Request(HUB, headers={"User-Agent": "upstream-watch"})
            with urllib.request.urlopen(req, timeout=30) as r:
                got = pick_nightly(json.loads(r.read())["results"])
            if got:
                return got
            last = "no plain nightly tag in the tag list"
        except Exception as e:  # network
            last = repr(e)[:200]
        time.sleep(5)
    sys.exit(f"upstream-check: Docker Hub tag list failed: {last}")


# ------------------------------------------------------------- the dry run
def parse_merge_tree(text):
    """merge-tree --write-tree's output: (tree, [conflicted paths], [messages])."""
    lines = text.split("\n")
    tree = lines[0].strip()
    paths, i = [], 1
    while i < len(lines) and lines[i] != "":
        p = lines[i].split("\t", 1)[-1]
        if p and p not in paths:
            paths.append(p)
        i += 1
    msgs = [m for m in lines[i + 1:] if m.strip()]
    return tree, paths, msgs


WHO = {"GIT_AUTHOR_NAME": "upstream-watch", "GIT_AUTHOR_EMAIL": "upstream-watch@localhost",
       "GIT_COMMITTER_NAME": "upstream-watch", "GIT_COMMITTER_EMAIL": "upstream-watch@localhost"}


def dry_run(repo, base, patch, target):
    """The real merge of the fork's increment onto <target>, in a temporary
    index and a throwaway commit: nothing is checked out, the repository gains
    two objects (a tree and a commit without a reference). -> clean, tree (the
    merged tree: the merge's own, or the resolution below), conflicts, messages.
    A conflict that is of the known kind (known_kind) is resolved in "tree" and
    marked so."""
    with tempfile.TemporaryDirectory() as d:
        idx = {"GIT_INDEX_FILE": os.path.join(d, "index")}
        git(repo, "read-tree", base, env=idx)
        git(repo, "apply", "--cached", "--whitespace=nowarn", str(patch), env=idx)
        fork_tree = out(git(repo, "write-tree", env=idx))
    fork = out(git(repo, "commit-tree", fork_tree, "-p", base,
                   "-m", f"the fork's increment on {base[:10]} (dry run)", env=WHO))
    r = git(repo, "merge-tree", "--write-tree", f"--merge-base={base}", target, fork,
            check=False, env=WHO)
    if r.returncode not in (0, 1):
        sys.exit(f"git merge-tree failed ({r.returncode}):\n{r.stderr.decode(errors='replace')[-1200:]}")
    mtree, paths, msgs = parse_merge_tree(r.stdout.decode(errors="replace"))
    res = {"clean": r.returncode == 0, "tree": mtree, "conflicts": paths, "messages": msgs,
           "fork_commit": fork, "known_kind": False, "why": None, "hand_port": False, "hand": None}
    if not res["clean"]:
        k = known_kind(repo, base, target, fork, paths)
        res.update(known_kind=k["ok"], why=k["why"])
        if k["ok"]:
            res["tree"] = k["tree"]
    if not res["clean"] and not res["known_kind"]:
        # the known kind does not cover it: a hand's port for exactly this nightly
        h = hand_port(repo, patch, target)
        if not h["ok"] and h.get("none") and AUTO_CARRY:
            # none for this nightly: the newest hand's port for an older nightly is carried onto it
            a = auto_carry(repo, target, fork_files(patch))
            h = a if a["ok"] else {"ok": False, "why": f"{h['why']}; {a['why']}"}
        if h["ok"]:
            res.update(hand_port=True, tree=h["tree"], hand=h["record"], why=None)
        else:
            res["hand_why"] = h["why"]
    return res


def known_kind(repo, base, target, fork, paths):
    """Can the conflict be resolved without a hand? One kind only, the one the
    pre-flight of 2026-12-06 settled by hand (hyperconnection.py: upstream's
    #71906 landed where the fork's own SM80 branch goes, and the fork already
    carried it): with the fork's side preferred nothing conflicts, in every
    conflicted file the result is production's file (the fork's), and upstream's
    change to that file since the base is already carried by the fork - every
    line it added is in the fork's file, every line it removed is gone from it.
    Such a resolution loses no upstream line. Anything else needs a hand.
    -> {"ok": bool, "tree": the resolved tree, "why": the reason when not}"""
    r = git(repo, "merge-tree", "--write-tree", f"--merge-base={base}", "-X", "theirs", target, fork,
            check=False, env=WHO)
    tree, left, _ = parse_merge_tree(r.stdout.decode(errors="replace"))
    if r.returncode != 0 or left:
        return {"ok": False, "tree": None, "why": f"the fork's side preferred still conflicts: {fmt_list(left, 6)}"}

    def lines(rev, p):
        return git(repo, "show", f"{rev}:{p}").stdout.decode(errors="replace").splitlines()
    for p in paths:
        if out(git(repo, "rev-parse", f"{tree}:{p}")) != out(git(repo, "rev-parse", f"{fork}:{p}")):
            return {"ok": False, "tree": None, "why": f"{p}: the fork's side preferred is not production's file"}
        b, t, f = lines(base, p), lines(target, p), set(lines(fork, p))
        lack = [ln for ln in t if ln not in set(b) and ln not in f]
        kept = [ln for ln in b if ln not in set(t) and ln in f]
        if lack or kept:
            return {"ok": False, "tree": None, "why": (
                f"{p}: upstream's change is not carried by the fork "
                f"({len(lack)} line(s) it added are not in the fork's file, {len(kept)} it removed still are)")}
    return {"ok": True, "tree": tree, "why": None}


# ------------------------------------------------------------ a hand's port
def check_hand_port(repo, rec, target, inc):
    """Why a hand port's record cannot be used for <target> (None when it can).
    inc: the fork's increment's paths."""
    if not isinstance(rec, dict):
        return "the record is not an object"
    for k in ("target", "commit", "tree", "made"):
        if not isinstance(rec.get(k), str):
            return f"the record's {k!r} is not text"
    for k in ("files", "extra"):
        if not isinstance(rec.get(k), list) or not all(isinstance(x, str) for x in rec[k]):
            return f"the record's {k!r} is not a list of paths"
    try:
        dt.datetime.fromisoformat(rec["made"])
    except ValueError:
        return "the record's 'made' is not a time"
    if rec["target"] != target:
        return "it was made for another nightly"
    if git(repo, "cat-file", "-e", rec["commit"] + "^{commit}", check=False).returncode:
        return f"commit {str(rec['commit'])[:10]} is not in the clone"
    if out(git(repo, "rev-parse", rec["commit"] + "^@")).split() != [target]:
        return "the commit's parent is not the nightly alone"
    if out(git(repo, "rev-parse", rec["commit"] + "^{tree}")) != rec["tree"]:
        return "the commit's tree is not the recorded one"
    names = [n for n in git(repo, "diff", "--name-only", "-z", target, rec["tree"]).stdout.decode(errors="replace").split("\0") if n]
    if sorted(names) != sorted(rec["files"]):
        unlisted = sorted(set(names) - set(rec["files"]))
        return (f"against the nightly the tree changes {len(names)} path(s), the record lists {len(rec['files'])}"
                + (": unlisted " + fmt_list(unlisted, 4) if unlisted else ""))
    outside = sorted(set(names) - set(inc) - set(rec["extra"]))
    if outside:
        return "path(s) outside the increment and the extra list: " + fmt_list(outside, 6)
    return None


def port_records(d, pattern="hand-*.json"):
    """The hand's ports in <d>/ports, the newest first: by the time each record
    says it was made, then by its name. By name alone is not the order - a
    record's name begins with its nightly's sha, which says nothing about which
    port is newer (on 2026-12-16 the older port's name sorted first, its
    conflict ended the search before the newest port, the one that carried, was
    tried). A record that says no time that reads keeps the place its name's
    stamp gives it; a file that is not read is kept, to be refused by name.
    -> [(when, path, record | None, why it was not read | None)]"""
    recs = []
    for p in (sorted(d.glob(pattern), reverse=True) if d.is_dir() else []):
        rec, err = None, None
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError) as e:
            err = str(e)
        t = None
        if isinstance(rec, dict):
            try:
                t = dt.datetime.fromisoformat(rec["made"]) if isinstance(rec.get("made"), str) else None
            except ValueError:
                t = None
        if t is None:
            try:
                t = dt.datetime.strptime(p.stem[14:], "%Y%m%dT%H%M%SZ")   # hand-<sha8>-<stamp>.json
            except ValueError:
                t = dt.datetime.min
        recs.append((t.replace(tzinfo=dt.UTC) if t.tzinfo is None else t, p, rec, err))
    return sorted(recs, key=lambda x: (x[0], x[1].name), reverse=True)


def hand_port(repo, patch, target, watch_dir=None):
    """A conflict that a hand settled for exactly this nightly. scripts/upstream-handport.py
    writes a record into <watch dir>/ports/hand-<sha8>-<stamp>.json: the nightly,
    a commit whose only parent is the nightly and whose tree is the ported one,
    the paths the port changes against the nightly, and those of them that lie
    outside the fork's increment ("extra", named by the hand). The record is
    trusted only as far as git can check it (check_hand_port): the commit is the
    nightly's child, its tree is the recorded one, the paths it changes are
    exactly the listed ones, and none lies outside the increment's files and the
    extra list - a port cannot carry a change that nobody listed. Whether the
    port is right is for the rig's suites to say. The newest record is the one
    read (port_records); when it does not hold, an older one is not fallen back to.
    -> {"ok": True, "tree", "record", "path"} or {"ok": False, "why"}"""
    d = (watch_dir or WATCH_DIR) / "ports"
    recs = port_records(d, f"hand-{target[:8]}-*.json")
    if not recs:
        return {"ok": False, "why": "no hand port recorded for this nightly", "none": True}
    _, p, rec, err = recs[0]
    if err is not None:
        return {"ok": False, "why": f"{p.name}: not read ({err})"}
    if not isinstance(rec, dict):
        return {"ok": False, "why": f"{p.name}: the record is not an object"}
    why = check_hand_port(repo, rec, target, fork_files(patch))
    if why:
        return {"ok": False, "why": f"{p.name}: {why}"}
    return {"ok": True, "tree": rec["tree"], "record": rec, "path": str(p)}


class PortRefused(Exception):
    """A port's record that cannot be made; the message is the reason."""


def merge_port(repo, old, port, new):
    """The real three-way merge of a port made on <old> onto <new>: base <old>,
    ours <new>, theirs <port> (a commit whose only parent is <old>). Nothing is
    checked out. -> (tree, conflicted paths, messages)"""
    r = git(repo, "merge-tree", "--write-tree", f"--merge-base={old}", new, port, check=False, env=WHO)
    if r.returncode not in (0, 1):
        sys.exit(f"git merge-tree failed ({r.returncode}):\n{r.stderr.decode(errors='replace')[-1200:]}")
    return parse_merge_tree(r.stdout.decode(errors="replace"))


def changed_paths(repo, a, b):
    return sorted(n for n in git(repo, "diff", "--name-only", "-z", a, b).stdout.decode(errors="replace").split("\0") if n)


def port_record(repo, new, tree, inc, extra, note, watch_dir=None, **how):
    """The nightly's child over <tree>, and the record of it in the watch's
    ports/ (what hand_port reads back). inc: the fork's increment's paths;
    extra: the changed paths outside it, every one named. Refused (PortRefused)
    when a path outside the increment is not in extra, when extra names a path
    the port does not change, or when the record would not hold.
    -> (record, path)"""
    tree = out(git(repo, "rev-parse", tree + "^{tree}"))
    names = changed_paths(repo, new, tree)
    if not names:
        raise PortRefused("the tree is the nightly itself, nothing to record")
    outside = sorted(set(names) - set(inc))
    extra = [p for p in extra if p]
    unknown = sorted(set(extra) - set(names))
    lacking = sorted(set(outside) - set(extra))
    if unknown or lacking:
        raise PortRefused("; ".join(x for x in (
            f"--extra names path(s) the port does not change: {unknown}" if unknown else "",
            f"path(s) outside the increment not in --extra: {lacking}" if lacking else "") if x))
    now = dt.datetime.now(dt.UTC)
    rec = {"target": new, "commit": out(git(repo, "commit-tree", tree, "-p", new,
                                           "-m", f"hand port: the fork's increment on {new[:8]}", env=WHO)),
           "tree": tree, "files": names, "extra": outside, "made": now.isoformat(timespec="seconds"), **how, "note": note}
    why = check_hand_port(repo, rec, new, inc)
    if why:
        raise PortRefused(f"the record would not hold: {why}")
    d = (watch_dir or WATCH_DIR) / "ports"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"hand-{new[:8]}-{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    path.write_text(json.dumps(rec, indent=1) + "\n")
    return rec, path


def auto_carry(repo, target, inc, watch_dir=None):
    """This nightly has no port of its own and the dry run conflicts: the newest
    hand's port for an older nightly that this one descends from is carried
    onto it by the real three-way merge (merge_port). Clean, and changing
    exactly the paths the hand's port changed: the result is this nightly's
    port, recorded like a hand's (carried: True, from: the old nightly, root:
    the nightly the hand worked on). The ports are taken newest first
    (port_records), and only the newest that holds and that this nightly
    descends from is tried: when it needs a hand, an older port is not used in
    its place (it lacks what the hand settled later). A conflict, another set
    of paths, or nothing to carry from: nothing is written.
    -> as hand_port"""
    d = (watch_dir or WATCH_DIR) / "ports"
    for _, p, rec, _ in port_records(d):
        if not isinstance(rec, dict):
            continue
        old = rec.get("target")
        if not isinstance(old, str) or old == target:
            continue
        if check_hand_port(repo, rec, old, inc) is not None:
            continue   # not carried from: a record that does not hold is for a hand to look at
        if git(repo, "merge-base", "--is-ancestor", old, target, check=False).returncode:
            continue   # this nightly does not descend from the port's nightly
        made = msk(dt.datetime.fromisoformat(rec["made"]))
        mtree, paths, _ = merge_port(repo, old, rec["commit"], target)
        if paths:
            return {"ok": False, "why": (f"the hand port of {old[:8]} ({made} MSK) does not carry onto {target[:8]} without a hand: "
                                         f"{len(paths)} conflicting file(s): {fmt_list(paths, 6)}")}
        names = changed_paths(repo, target, mtree)
        if names != sorted(rec["files"]):
            other = sorted(set(names) ^ set(rec["files"]))
            return {"ok": False, "why": (f"the hand port of {old[:8]} carried onto {target[:8]} would change other path(s) "
                                         f"than it did: {fmt_list(other, 6)}")}
        now = msk(dt.datetime.now(dt.UTC))
        try:
            rec2, path = port_record(repo, target, mtree, inc, rec["extra"],
                                     f"carried from {old[:8]} by the three-way merge at the tick of {now} MSK, no conflict "
                                     f"(the hand's port of {made} MSK)", watch_dir,
                                     **{"from": old, "carried": True, "root": rec.get("root") or old, "diff": rec.get("diff")})
        except PortRefused as e:
            return {"ok": False, "why": f"the hand port of {old[:8]} carried onto {target[:8]} is not recorded: {e}"}
        return {"ok": True, "tree": mtree, "record": rec2, "path": str(path)}
    return {"ok": False, "why": "no hand port to carry from"}


# ------------------------------------------------------------ the pre-flight
def scan_secrets(diff_text):
    """The hook's patterns against the added lines: [(kind, path, line number)]
    - the line number as in the new file (removed lines do not count)."""
    hits, path, n = [], "", 0
    for ln in diff_text.splitlines():
        if ln.startswith(("+++", "---", "@@", "diff ")):
            if ln.startswith("+++ "):
                path, n = ln[6:], 0
            continue
        if ln.startswith("-"):
            continue
        n += 1
        if not ln.startswith("+"):
            continue
        for kind, pat in SECRET:
            if pat.search(ln[1:]):
                hits.append((kind, path, n))
    return hits


def ruff_version(tree_dir):
    """The ruff the tree's own pre-commit pins (.pre-commit-config.yaml), or
    the last version known to be there."""
    cfg = tree_dir / ".pre-commit-config.yaml"
    if cfg.exists():
        m = re.search(r"astral-sh/ruff-pre-commit\s*\n\s*rev:\s*\S+\s*(?:#\s*(?:frozen:\s*)?v?([0-9][0-9.]*))?",
                      cfg.read_text(errors="replace"))
        if m and m.group(1):
            return m.group(1)
    return RUFF_DEFAULT


def preflight(repo, base, patch, target, dry, watch_dir):
    """After a clean dry run: the merged tree as the patch the rig will apply
    (the diff against the nightly), and what can be checked without the rig:
    every changed Python file compiles, ruff (the tree's own version), and no
    secret or private address in what the patch adds."""
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d")
    sha8 = target[:8]
    (watch_dir / "diffs").mkdir(parents=True, exist_ok=True)
    diff = git(repo, "diff", "--binary", target, dry["tree"]).stdout
    diff_path = watch_dir / "diffs" / f"on-main-{sha8}-{stamp}.diff"
    diff_path.write_bytes(diff)
    text = diff.decode(errors="replace")
    numstat, deleted = [], []
    for ln in out(git(repo, "diff", "--numstat", target, dry["tree"])).splitlines():
        a, b, p = ln.split("\t", 2)
        numstat.append(p)
        if a == "0" and b != "0":
            deleted.append(p)
    plus = sum(1 for ln in text.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
    minus = sum(1 for ln in text.splitlines() if ln.startswith("-") and not ln.startswith("---"))

    who = dict(WHO)
    commit = out(git(repo, "commit-tree", dry["tree"], "-p", target,
                     "-m", f"pre-flight: the fork's increment on {sha8} ({stamp})", env=who))
    wt = watch_dir / "wt" / f"on-main-{sha8}-{stamp}"
    if wt.exists():
        git(repo, "worktree", "remove", "--force", str(wt), check=False)
    git(repo, "worktree", "add", "--detach", str(wt), commit)
    try:
        import py_compile
        pys = [p for p in numstat if p.endswith(".py") and p not in deleted]
        broken = []
        for p in pys:
            try:
                py_compile.compile(str(wt / p), doraise=True)
            except py_compile.PyCompileError as e:
                broken.append(f"{p}: {str(e).splitlines()[0][:120]}")
        stock = [p for p in pys if not git(repo, "cat-file", "-e", f"{target}:{p}", check=False).returncode]
        new = [p for p in pys if p not in stock]

        def ruff(*args):
            # uvx when it is on the PATH, else pipx with the same pinned
            # version: on 2026-12-09 uvx was gone from the workstation and the
            # pre-flight stopped with FileNotFoundError before it said a word.
            if shutil.which("uvx"):
                cmd = ["uvx", f"ruff@{ver}", *args]
            elif shutil.which("pipx"):
                cmd = ["pipx", "run", f"ruff=={ver}", *args]
            else:
                raise RuntimeError("neither uvx nor pipx is on the PATH: ruff cannot run")
            r = subprocess.run(cmd, cwd=wt, capture_output=True, check=False)
            return r.returncode, r.stdout.decode(errors="replace")
        ver = ruff_version(wt)
        _, o = ruff("check", "--no-cache", "--output-format", "concise", *pys) if pys else (0, "")
        findings = [ln for ln in o.splitlines() if re.match(r"^[^:]+:\d+:\d+: ", ln)]
        bad = {ln.split(":")[0] for ln in findings}
        bad_stock = sorted(p for p in bad if p in stock)
        bad_new = sorted(p for p in bad if p in new)
        _, fo = ruff("format", "--check", "--no-cache", *pys) if pys else (0, "")
        # ruff 0.17 prints "unformatted: File would be reformatted", "--> path:line:col" and
        # a diff per file; the versions before printed "Would reformat: path".
        would_format = sorted({ln.strip()[4:].rsplit(":", 2)[0] for ln in fo.splitlines() if ln.strip().startswith("--> ")}
                              | {ln.split(": ", 1)[1] for ln in fo.splitlines() if ln.startswith("Would reformat: ")})
        secrets = scan_secrets(text)
    finally:
        git(repo, "worktree", "remove", "--force", str(wt), check=False)
        git(repo, "worktree", "prune")
    res = {
        "diff": str(diff_path), "target": target, "date": stamp,
        "files": len(numstat), "plus": plus, "minus": minus, "deleted": deleted,
        "py_files": len(pys), "py_compile_broken": broken,
        "stock_py_files": len(stock), "new_py_files": len(new),
        "ruff_version": ver, "ruff_findings": len(findings),
        "ruff_stock_files_with_findings": bad_stock, "ruff_new_files_with_findings": bad_new,
        "ruff_format_would_rewrite": len(would_format),
        "secrets": [f"{k} at {p}:{n}" for k, p, n in secrets],
    }
    res["ready"] = not broken and not secrets
    return res


# ----------------------------------------------------------------- the rule
def days_between(a, b):
    da = dt.date.fromisoformat(a[:10])
    db = dt.date.fromisoformat(b[:10])
    return (db - da).days


def port_note(reason, dry, verdict):
    """A pull's reason with the hand's port named - once: the reason a pending
    pull keeps in the state already carries it."""
    h = dry.get("hand") or {}
    if not (verdict == "pull" and dry.get("hand_port") and h):
        return reason
    note = (" (the fork's increment by the hand port of " + msk(dt.datetime.fromisoformat(h["made"])) + " MSK"
            + (", carried onto this nightly by the three-way merge" if h.get("carried") else "") + ")")
    return reason if note in reason else reason + note


def decide(nightly, dry, watch_hits, last_tested, patch_sha, today, pending=None,
           every_days=EVERY_DAYS, force=False):
    """-> (verdict, reason). The rule, in one place, so that it can be tested."""
    if last_tested and last_tested["sha"] == nightly and last_tested.get("patch_sha256") == patch_sha:
        r = last_tested.get("result", "?")
        return "tested", f"this nightly was tested on {last_tested['date']}: {r}"
    if not (dry["clean"] or dry.get("known_kind") or dry.get("hand_port")):
        return "port-by-hand", (f"{len(dry['conflicts'])} conflicting file(s): "
                                + ", ".join(dry["conflicts"][:6])
                                + (f" ({dry.get('why')})" if dry.get("why") else ""))
    if force:
        return "pull", "forced (the user's word)"
    if pending and pending.get("sha") == nightly:
        return "pull", f"pending since {pending['since']}: {pending.get('reason', '')}"
    if watch_hits:
        return "pull", "watch-list PR(s) merged: " + ", ".join(f"#{n}" for n in watch_hits)
    if not last_tested:
        return "pull", "no base tested yet"
    d = days_between(last_tested["date"], today)
    if d >= every_days:
        return "pull", f"{d} days since the last tested base {last_tested['sha'][:8]}"
    return "wait", (f"{d} day(s) since the last tested base {last_tested['sha'][:8]}; "
                    f"no watch-list merge (every {every_days} days)")


# ------------------------------------------------------------------ the state
def state_path():
    return WATCH_DIR / "state.json"


def load_state():
    p = state_path()
    return json.loads(p.read_text()) if p.exists() else {}


def save_state(state):
    WATCH_DIR.mkdir(parents=True, exist_ok=True)
    tmp = state_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1) + "\n")
    os.replace(tmp, state_path())


def msk(now):
    return (now + dt.timedelta(hours=3)).strftime("%Y-%m-%d %H:%M")


def fmt_list(items, n=8):
    items = list(items)
    return ", ".join(items[:n]) + (f" (+{len(items) - n})" if len(items) > n else "")


# -------------------------------------------------------------------- the tick
def tick(ns):
    now = dt.datetime.now(dt.UTC)
    today = now.strftime("%Y-%m-%d")
    state = load_state()
    WATCH_DIR.mkdir(parents=True, exist_ok=True)
    base, base_note = prod_base()
    patch = fork_patch()
    patch_sha = hashlib.sha256(patch.read_bytes()).hexdigest()
    if not ns.no_fetch:
        git(CLONE, "fetch", "--filter=blob:none", "--quiet", "origin", "main")
        nightly = newest_nightly()
    else:
        nightly = state.get("nightly") or {}
    if not nightly or not nightly.get("sha"):
        sys.exit("upstream-check: no nightly known (run without --no-fetch first)")
    main = out(git(CLONE, "rev-parse", "origin/main"))

    lines, res = [], {}
    lines.append(f"Upstream watch, {now:%Y-%m-%dT%H:%M:%SZ} = {msk(now)} MSK")
    lines.append(f"production's base {base[:10]} (from the launcher's default"
                 + (f"; NOTE {base_note}" if base_note else "") + f"); the fork's increment {patch.name}")
    res.update(base=base, patch=patch.name, patch_sha256=patch_sha, main=main, nightly=nightly)

    # the nightly's commit: on main, and it descends from production's base
    if git(CLONE, "cat-file", "-e", f"{nightly['sha']}^{{commit}}", check=False).returncode:
        git(CLONE, "fetch", "--filter=blob:none", "--quiet", "origin", nightly["sha"], check=False)
    if git(CLONE, "cat-file", "-e", f"{nightly['sha']}^{{commit}}", check=False).returncode:
        verdict, reason = "wait", "the nightly's commit is not on GitHub's main yet"
        lines.append(f"nightly {nightly['tag']} ({nightly['last_updated']}): commit not found on main")
        return finish(ns, state, lines, res, verdict, reason, now)
    nsha = nightly["sha"]
    if git(CLONE, "merge-base", "--is-ancestor", base, nsha, check=False).returncode:
        verdict, reason = "wait", "the nightly does not descend from production's base"
        lines.append(f"nightly {nsha[:10]}: does not descend from {base[:10]}")
        return finish(ns, state, lines, res, verdict, reason, now)

    commits = commit_range(CLONE, base, nsha)
    past = commit_range(CLONE, nsha, main)
    fl = set(fork_files(patch))
    wl = read_watchlist(REPO / "scripts" / "upstream-watchlist.txt")
    lane_commits, fork_hits = {}, {}
    for c in commits:
        for ln in lanes_of(c["files"]):
            lane_commits.setdefault(ln, []).append(c)
        for f in c["files"]:
            if f in fl:
                fork_hits.setdefault(f, []).append(c["pr"])
    last = state.get("last_tested")
    # what is new since the last tested base (a merged watch-list PR counts
    # once); production's base when nothing was tested, or when it moved past it
    since = base
    if last and not git(CLONE, "merge-base", "--is-ancestor", base, last["sha"], check=False).returncode:
        since = last["sha"]
    fresh = commits if since == base else commit_range(CLONE, since, nsha)
    watch_hits = sorted({c["pr"] for c in fresh if c["pr"] in wl})
    watch_main = [c["pr"] for c in past if c["pr"] in wl and c["pr"] not in watch_hits]

    lines.append(f"main {main[:10]}; nightly {nsha[:10]} ({nightly['last_updated'].replace('T', ' ').replace('Z', ' Z')} = "
                 f"{msk(dt.datetime.fromisoformat(nightly['last_updated']))} MSK), "
                 f"{nightly['size'] / 2**30:.1f} GiB compressed)")
    lines.append(f"{len(commits)} commits past production's base in the nightly; main is {len(past)} past the nightly")
    lines.append(f"fork files touched upstream since the base: {len(fork_hits)} of {len(fl)}"
                 + (": " + fmt_list(f"{f} ({'#' + ', #'.join(str(p) for p in prs)})" for f, prs in sorted(fork_hits.items())) if fork_hits else ""))
    lines.append("by lane (commits past the base in the nightly): "
                 + (", ".join(f"{ln} {len(cs)}" for ln, cs in sorted(lane_commits.items(), key=lambda x: -len(x[1]))) or "none"))
    lines.append("watch-list: " + ("in the nightly: " + fmt_list(f"#{n} {wl[n][:60]}" for n in watch_hits) if watch_hits else "none in the nightly")
                 + ("; on main past the nightly: " + fmt_list(f"#{n}" for n in watch_main) if watch_main else ""))
    lines.append("the lane commits, newest first (a commit is listed once, with its lanes):")
    titles = []
    for c in commits:
        ls = sorted(lanes_of(c["files"]))
        if not ls and not set(c["files"]) & fl:
            continue
        t = (f"  #{c['pr']} {c['sha'][:10]} {c['date'][5:16]} {c['subject'][:112]}"
             + (f" [{', '.join(ls)}]" if ls else "") + (" FORK-FILE" if set(c["files"]) & fl else "")
             + (" WATCH" if c["pr"] in watch_hits else ""))
        titles.append(t)
        lines.append(t)
    res.update(commits=len(commits), past=len(past), lanes={ln: len(cs) for ln, cs in lane_commits.items()},
               fork_files_touched={f: prs for f, prs in fork_hits.items()}, watch_in_nightly=watch_hits,
               watch_on_main=sorted(set(watch_main)), lane_titles=titles)

    t0 = time.time()
    dry = dry_run(CLONE, base, patch, nsha)
    res["dry_run"] = {"clean": dry["clean"], "known_kind": dry["known_kind"], "conflicts": dry["conflicts"],
                      "why": dry.get("why"), "messages": len(dry["messages"]), "tree": dry["tree"],
                      "hand_port": dry["hand_port"],
                      "hand": ({k: dry["hand"].get(k) for k in ("made", "from", "diff", "extra", "note", "carried", "root")}
                               if dry["hand"] else None)}
    if dry["clean"]:
        how = "CLEAN"
    elif dry["known_kind"]:
        how = (f"{len(dry['conflicts'])} conflict(s) OF THE KNOWN KIND - resolved as production's file, "
               f"upstream's change to it already carried by the fork: {fmt_list(dry['conflicts'], 20)}")
    elif dry["hand_port"]:
        h = dry["hand"]
        how = (f"{len(dry['conflicts'])} conflict(s) SETTLED BY A HAND PORT"
               + (" CARRIED ONTO THIS NIGHTLY BY THE THREE-WAY MERGE" if h.get("carried") else "")
               + f" of "
               f"{msk(dt.datetime.fromisoformat(h['made']))} MSK - {len(h['files'])} file(s) against the nightly, "
               f"{len(h['extra'])} of them outside the increment"
               + (f", carried from {str(h.get('from'))[:8]}" if h.get("from") else "")
               + (f" ({h['note']})" if h.get("note") else "") + f": {fmt_list(dry['conflicts'], 20)}")
    else:
        how = (f"CONFLICTS THAT NEED A HAND: {fmt_list(dry['conflicts'], 20)} ({dry.get('why')}); "
               f"no hand port to use: {dry.get('hand_why')}")
    lines.append(f"dry run (merge-tree of the fork's increment onto the nightly, {time.time() - t0:.0f} s): " + how
                 + (f"; {len(dry['messages'])} informational message(s)" if dry["messages"] else ""))

    verdict, reason = decide(nsha, dry, watch_hits, last, patch_sha, today, state.get("pending"), EVERY_DAYS, ns.force)
    reason = port_note(reason, dry, verdict)
    if last:
        lines.append(f"last tested: {last['sha'][:10]} on {last['date']} ({last.get('result', '?')})")
    return finish(ns, state, lines, res, verdict, reason, now)


def finish(ns, state, lines, res, verdict, reason, now):
    """The verdict, the state, the report, the output."""
    n = res.get("nightly") or {}
    prev = (state.get("nightly") or {}).get("sha")
    unchanged = bool(n) and n.get("sha") == prev
    lines.append(f"VERDICT: {verdict} - {reason}")
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    (WATCH_DIR / "reports").mkdir(parents=True, exist_ok=True)
    report = WATCH_DIR / "reports" / f"{stamp}.txt"
    report.write_text("\n".join(lines) + "\n")
    entry = {"at": stamp, "verdict": verdict, "reason": reason, "nightly": n.get("sha", "")[:10],
             "commits": res.get("commits"), "conflicts": len(res.get("dry_run", {}).get("conflicts", []))}
    state.setdefault("ticks", []).append(entry)
    state["ticks"] = state["ticks"][-40:]
    if res.get("base"):
        state.update(base=res["base"], fork_patch={"path": res["patch"], "sha256": res["patch_sha256"]},
                     main=res["main"])
    if n:
        first = (state.get("nightly") or {}).get("first_seen") if unchanged else stamp
        state["nightly"] = {"sha": n["sha"], "tag": n["tag"], "last_updated": n["last_updated"],
                            "size": n.get("size", 0), "first_seen": first or stamp}
    if verdict == "pull":
        old = state.get("pending") or {}
        same = old.get("sha") == n["sha"]
        # the first reason and the first moment stay: a retry does not pile up "pending since"
        state["pending"] = {"sha": n["sha"], "since": old.get("since") if same else stamp,
                            "reason": old.get("reason") if same else reason}
    elif verdict == "port-by-hand" or verdict == "tested":
        state["pending"] = None
    save_state(state)
    text = "\n".join(lines)
    print(text)
    if ns.json:
        res.update(verdict=verdict, reason=reason, report=str(report), nightly_unchanged=unchanged,
                   pending=state.get("pending"), last_tested=state.get("last_tested"))
        print(json.dumps(res, ensure_ascii=False))
    return 0


def run_preflight(ns):
    """--preflight: only what a "pull" asks for, a dry run that went on (clean,
    of the known kind, or settled by a hand port)."""
    state = load_state()
    base, _ = prod_base()
    patch = fork_patch()
    n = state.get("pending") or (state.get("nightly") or {})
    if not n.get("sha"):
        sys.exit("upstream-check --preflight: nothing pending; run the tick first")
    target = n["sha"]
    dry = dry_run(CLONE, base, patch, target)
    if not (dry["clean"] or dry["known_kind"] or dry["hand_port"]):
        sys.exit(f"upstream-check --preflight: the dry run on {target[:10]} conflicts: {dry['conflicts']} ({dry.get('why')})")
    res = preflight(CLONE, base, patch, target, dry, WATCH_DIR)
    res["hand_port"] = dry["hand_port"]
    res["hand"] = dry["hand"]
    state["preflight"] = res
    save_state(state)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0 if res["ready"] else 1


def mark_tested(result):
    state = load_state()
    p = state.get("pending") or {}
    if result == "aborted":
        state.setdefault("aborts", []).append({"sha": p.get("sha", "")[:10], "at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")})
        save_state(state)
        print(f"marked aborted: {p.get('sha', '?')[:10]} stays pending")
        return 0
    if not p.get("sha"):
        sys.exit("upstream-check --mark-tested: nothing is pending")
    state["last_tested"] = {"sha": p["sha"], "date": dt.datetime.now(dt.UTC).strftime("%Y-%m-%d"),
                            "result": result, "patch_sha256": (state.get("fork_patch") or {}).get("sha256"),
                            "patch": (state.get("fork_patch") or {}).get("path")}
    state["pending"] = None
    save_state(state)
    print(f"marked {result}: {p['sha'][:10]} is the last tested base")
    return 0


def main():
    ap = argparse.ArgumentParser(description="one tick of the upstream watch")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--mark-tested", choices=("ok", "failed", "aborted"))
    ap.add_argument("--selftest", action="store_true")
    ns = ap.parse_args()
    if ns.selftest:
        import unittest
        sys.dont_write_bytecode = True   # the test module leaves no __pycache__ in the repository
        sys.path.insert(0, str(REPO / "tests"))
        suite = unittest.defaultTestLoader.loadTestsFromName("test_upstream_check")
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if ns.mark_tested:
        return mark_tested(ns.mark_tested)
    if ns.preflight:
        return run_preflight(ns)
    return tick(ns)


if __name__ == "__main__":
    sys.exit(main())
