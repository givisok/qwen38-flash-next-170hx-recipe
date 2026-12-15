#!/usr/bin/env python3
"""upstream-handport.py - the hand's port of the fork's increment onto one
nightly, recorded for the upstream watch (scripts/upstream-check.py, hand_port).

When the check's dry run conflicts in files the known kind does not cover, the
verdict is "port-by-hand" and nothing goes to the rig until a port exists for
exactly that nightly. Two ways to make one, both ending in a record
<watch dir>/ports/hand-<sha8>-<stamp>.json:

  upstream-handport.py --carry --from <sha> --diff <file.diff> [--to <sha>]
        the port that was made on an older nightly (<from>: the increment as
        a diff against it - a trial tree's, for instance) is carried onto the
        new one by the real three-way merge: base <from>, ours <to>, theirs
        <from> + the diff. Clean: the commit (the merged tree, the nightly its
        only parent) is made in the clone and recorded. Conflicting: nothing
        is written and the files are named - that one needs a hand.
  upstream-handport.py --record --tree <sha> --to <sha> --note "..."
        a tree a hand settled (the nightly plus the increment, the conflicts
        resolved by hand) is made the nightly's child and recorded.

The same two steps - the three-way merge and the record - are the check's
(merge_port, port_record): when a new nightly has no port of its own, the tick
carries the newest hand's port onto it by itself while that merge is clean
(upstream-check.py, auto_carry; UPSTREAM_AUTO_CARRY=0 turns it off).

Either way the paths the port changes against the nightly are listed in the
record, and every one of them outside the fork's increment (the newest
patches/jump-increment-*.diff) must be named in --extra p1,p2 - the record is
refused otherwise. upstream-check.py reads the record only as far as git can
check it (check_hand_port); whether the port is right is for the rig's suites.

  upstream-handport.py --check     every record against the clone: which hold

--to defaults to the nightly of the watch's state (the pending one, else the
newest seen). Nothing is committed: the clone gains one commit without a
reference, the record lives outside the repository (UPSTREAM_WATCH_DIR/ports).
Exit status: 0 recorded, 1 refused, 2 the carry conflicts (a hand needed).
"""

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("upstream_check", REPO / "scripts" / "upstream-check.py")
uc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(uc)


def target_sha(to):
    if to:
        return to
    st = uc.load_state()
    n = st.get("pending") or st.get("nightly") or {}
    if not n.get("sha"):
        sys.exit("upstream-handport: no --to and no nightly in the watch's state (run scripts/upstream-check.py first)")
    return n["sha"]


def full(repo, sha):
    r = uc.git(repo, "rev-parse", "--verify", sha + "^{commit}", check=False)
    if r.returncode:
        sys.exit(f"upstream-handport: {sha} is not a commit in the clone")
    return uc.out(r)


def carry(repo, old, diff_path, new):
    """The port made on <old> onto <new>: the real three-way merge.
    -> (tree, conflicted paths, messages)"""
    with tempfile.TemporaryDirectory() as d:
        idx = {"GIT_INDEX_FILE": os.path.join(d, "index")}
        uc.git(repo, "read-tree", old, env=idx)
        r = uc.git(repo, "apply", "--cached", "--whitespace=nowarn", str(diff_path), env=idx, check=False)
        if r.returncode:
            sys.exit(f"upstream-handport: the diff {diff_path.name} does not apply to {old[:10]} "
                     f"(it is a port made on another nightly?):\n{r.stderr.decode(errors='replace')[-600:].strip()}")
        tree = uc.out(uc.git(repo, "write-tree", env=idx))
    theirs = uc.out(uc.git(repo, "commit-tree", tree, "-p", old,
                           "-m", f"the port on {old[:8]} ({diff_path.name}), to carry", env=uc.WHO))
    return uc.merge_port(repo, old, theirs, new)   # the same merge the tick's auto_carry makes


def record(repo, new, tree, extra, note, **how):
    """The nightly's child over <tree>, and the record of it (uc.port_record:
    the one implementation, the tick's auto_carry uses it too)."""
    try:
        return uc.port_record(repo, new, tree, set(uc.fork_files(uc.fork_patch())), extra, note, **how)
    except uc.PortRefused as e:
        sys.exit(f"upstream-handport: refused - {e}")


def check_all(repo):
    inc = set(uc.fork_files(uc.fork_patch()))
    d = uc.WATCH_DIR / "ports"
    recs = sorted(d.glob("hand-*.json")) if d.is_dir() else []
    bad = 0
    for p in recs:
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError) as e:
            print(f"{p.name}: not read ({e})")
            bad += 1
            continue
        why = uc.check_hand_port(repo, rec, rec.get("target"), inc)
        print(f"{p.name}: " + (f"holds for {str(rec.get('target'))[:10]}" if why is None else f"DOES NOT HOLD: {why}"))
        bad += why is not None
    if not recs:
        print("no hand port recorded")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description="a hand's port of the fork's increment onto one nightly, recorded for the upstream watch")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--carry", action="store_true", help="carry a port made on an older nightly onto the new one")
    g.add_argument("--record", action="store_true", help="record a tree a hand settled")
    g.add_argument("--check", action="store_true", help="every record against the clone")
    ap.add_argument("--from", dest="old", help="the nightly the port was made on (--carry)")
    ap.add_argument("--diff", help="the port as a diff against --from (--carry)")
    ap.add_argument("--to", help="the new nightly (default: the watch's state)")
    ap.add_argument("--tree", help="the settled tree (--record)")
    ap.add_argument("--extra", default="", help="comma-separated paths the port changes outside the fork's increment")
    ap.add_argument("--note", default="", help="a line for the record")
    ns = ap.parse_args()
    repo = uc.CLONE
    if ns.check:
        return check_all(repo)
    new = full(repo, target_sha(ns.to))
    extra = [p.strip() for p in ns.extra.split(",")]
    if ns.carry:
        if not ns.old or not ns.diff:
            sys.exit("upstream-handport --carry needs --from <sha> and --diff <file.diff>")
        # absolute: git runs with -C <clone>, a relative path would be sought there
        diff_path = Path(ns.diff).resolve()
        if not diff_path.is_file():
            sys.exit(f"upstream-handport: no diff at {diff_path}")
        old = full(repo, ns.old)
        tree, paths, msgs = carry(repo, old, diff_path, new)
        if paths:
            print(f"the port made on {old[:10]} does not carry onto {new[:10]} without a hand: "
                  f"{len(paths)} conflicting file(s): {', '.join(paths)}")
            for ln in msgs[:40]:
                print("  " + ln)
            return 2
        how = {"from": old, "diff": diff_path.name,
               "diff_sha256": hashlib.sha256(diff_path.read_bytes()).hexdigest()}
        note = ns.note or f"carried from {old[:8]} by the three-way merge, no conflict"
    else:
        if not ns.tree:
            sys.exit("upstream-handport --record needs --tree <sha>")
        r = uc.git(repo, "cat-file", "-e", ns.tree + "^{tree}", check=False)
        if r.returncode:
            sys.exit(f"upstream-handport: {ns.tree} is not a tree in the clone")
        tree, how, note = ns.tree, {"from": None, "diff": None}, ns.note
    rec, path = record(repo, new, tree, extra, note, **how)
    print(f"recorded {path.name}: the port on {new[:10]} is commit {rec['commit'][:10]}, tree {rec['tree'][:10]}; "
          f"{len(rec['files'])} file(s) against the nightly, {len(rec['extra'])} outside the increment"
          + (f": {', '.join(rec['extra'])}" if rec["extra"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
