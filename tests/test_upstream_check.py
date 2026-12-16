#!/usr/bin/env python3
"""upstream-check.py against a small fixture repository (the workstation,
stdlib only): scripts/upstream-check.py --selftest, or
  python3 -m unittest tests/test_upstream_check.py

The fixture is one upstream repository with production's base, four commits of
main after it (a docs commit, a commit in a lane that touches a fork file
cleanly, a watch-list PR, a commit that lands in the fork's own lines) and a
fork branch whose diff from the base is the increment.
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("upstream_check", HERE.parent / "scripts" / "upstream-check.py")
uc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(uc)


def run(*args, cwd=None):
    r = subprocess.run([str(a) for a in args], cwd=cwd, capture_output=True, check=False)
    if r.returncode:
        raise AssertionError(f"{args} failed ({r.returncode}):\n{r.stderr.decode()}")
    return r.stdout.decode()


HC = "vllm/models/qwen4_exp/nvidia/hyperconnection.py"


class Fixture:
    def __init__(self, tmp, fork_hc=None):
        self.r = tmp / "up"
        self.patch = tmp / "increment.diff"
        r = self.r
        run("git", "init", "-q", r)
        self.put({
            "vllm/v1/core/sched/scheduler.py": "".join(f"S{i}\n" for i in range(1, 11)),
            HC: "".join(f"H{i}\n" for i in range(1, 11)),
            "vllm/renderers/hf.py": "".join(f"R{i}\n" for i in range(1, 11)),
            "vllm/entrypoints/x.py": "E\n",
            "docs/x.md": "d\n",
        })
        self.base = self.commit("base")
        run("git", "checkout", "-q", "-b", "fork", self.base, cwd=r)
        self.fork_hc = fork_hc or "".join(f"H{i}\n" for i in range(1, 6)) + "FORK_H\n" + "".join(f"H{i}\n" for i in range(7, 11))
        self.put({
            "vllm/renderers/hf.py": "".join(f"R{i}\n" for i in range(1, 6)) + "FORK_A\n" + "".join(f"R{i}\n" for i in range(7, 11)),
            HC: self.fork_hc,
            "vllm/renderers/prefix_token_cache.py": "\"a file new to the fork\"\n",
        })
        self.fork = self.commit("fork: the increment")
        self.patch.write_bytes(subprocess.run(
            ["git", "-C", str(r), "diff", self.base, self.fork], capture_output=True, check=True).stdout)
        run("git", "checkout", "-q", "-b", "main", self.base, cwd=r)
        self.put({"docs/x.md": "d2\n"})
        self.c_docs = self.commit("docs: touch (#70001)")
        self.put({"vllm/v1/core/sched/scheduler.py": "".join(f"S{i}\n" for i in range(1, 9)) + "UPSTREAM_S\nS10\n"})
        self.c_clean = self.commit("[Bugfix][Core] a scheduler change (#70002)")
        self.put({"vllm/models/qwen4_exp/ops/hc.py": "\"a file upstream adds\"\n"})
        self.c_watch = self.commit("[Perf][Qwen4Exp] a watch-list PR (#72080)")
        self.put({HC: "".join(f"H{i}\n" for i in range(1, 6)) + "UPSTREAM_H\n" + "".join(f"H{i}\n" for i in range(7, 11))})
        self.c_conflict = self.commit("[Perf][Qwen4Exp] upstream lands in the fork's lines (#70004)")
        self.put({HC: "H0\n" + self.r.joinpath(HC).read_text()})
        self.c_plus = self.commit("[Perf][Qwen4Exp] and a line elsewhere in the same file (#70005)")

    def put(self, files):
        for p, c in files.items():
            f = self.r / p
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(c)

    def commit(self, msg):
        run("git", "-C", self.r, "add", "-A")
        run("git", "-C", self.r, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", msg)
        return run("git", "-C", self.r, "rev-parse", "HEAD").strip()


class Reads(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(Path(self._tmp.name))

    def tearDown(self):
        self._tmp.cleanup()

    def test_fork_files(self):
        self.assertEqual(uc.fork_files(self.fx.patch), [
            "vllm/models/qwen4_exp/nvidia/hyperconnection.py",
            "vllm/renderers/hf.py",
            "vllm/renderers/prefix_token_cache.py"])   # the patch's order
        # a deleted file is named by its a/ side
        gone = Path(self._tmp.name) / "gone.diff"
        gone.write_text("--- a/vllm/old.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n")
        self.assertEqual(uc.fork_files(gone), ["vllm/old.py"])

    def test_lanes(self):
        self.assertEqual(uc.lane_of("vllm/v1/core/sched/scheduler.py"), "sched/core")
        self.assertEqual(uc.lane_of("vllm/models/qwen4_exp/nvidia/hyperconnection.py"), "qwen4_exp")
        self.assertIsNone(uc.lane_of("vllm/renderers/hf.py"))
        self.assertIsNone(uc.lane_of("docs/x.md"))
        self.assertIsNone(uc.lane_of("tests/v1/core/test_scheduler.py"))
        self.assertIsNone(uc.lane_of("vllm/config/x.json"))
        self.assertEqual(uc.lane_of("vllm/entrypoints/openai/serving_chat.py"), "entry/openai")
        self.assertEqual(uc.lanes_of(["vllm/v1/core/sched/scheduler.py", "vllm/entrypoints/x.py", "docs/x.md"]),
                         {"sched/core": ["vllm/v1/core/sched/scheduler.py"], "entry/openai": ["vllm/entrypoints/x.py"]})

    def test_pr_of(self):
        self.assertEqual(uc.pr_of("[Bugfix][Core] a change (#70002)"), 70002)
        self.assertEqual(uc.pr_of("[Bugfix][Core] a change (#70002) (#70009)"), 70009)
        self.assertIsNone(uc.pr_of("a commit without a number"))

    def test_commit_range(self):
        cs = uc.commit_range(self.fx.r, self.fx.base, self.fx.c_conflict)
        self.assertEqual([c["pr"] for c in cs], [70004, 72080, 70002, 70001])   # newest first
        self.assertEqual(cs[2]["files"], ["vllm/v1/core/sched/scheduler.py"])
        self.assertRegex(cs[0]["date"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:?\d\d$")
        self.assertEqual(cs[1]["subject"], "[Perf][Qwen4Exp] a watch-list PR (#72080)")

    def test_pick_nightly(self):
        a = "a" * 40
        b = "b" * 40
        items = [
            {"name": "efa-nightly-" + b, "last_updated": "2026-12-07T08:00:00Z"},
            {"name": "nightly-" + a, "last_updated": "2026-12-07T07:08:33Z", "images": [{"architecture": "amd64", "size": 11}]},
            {"name": "cu135-nightly-" + b, "last_updated": "2026-12-07T08:00:00Z"},
            {"name": "nightly-aarch64-" + b, "last_updated": "2026-12-07T08:00:00Z"},
            {"name": "v0.35.0", "last_updated": "2026-12-07T09:00:00Z"},
        ]
        got = uc.pick_nightly(items)
        self.assertEqual((got["sha"], got["tag"], got["size"]), (a, "nightly-" + a, 11))
        items.append({"name": "nightly-" + b, "last_updated": "2026-12-07T07:30:00Z"})
        self.assertEqual(uc.pick_nightly(items)["sha"], b)
        self.assertIsNone(uc.pick_nightly([{"name": "latest", "last_updated": "2026-12-07T09:00:00Z"}]))

    def test_watchlist(self):
        p = Path(self._tmp.name) / "wl.txt"
        p.write_text("# a comment\n72080    # Split-K HC (touches x)\n70958\n\n#70001 not a line\n")
        self.assertEqual(uc.read_watchlist(p), {72080: "Split-K HC (touches x)", 70958: ""})


class DryRun(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(Path(self._tmp.name))

    def tearDown(self):
        self._tmp.cleanup()

    def test_clean(self):
        d = uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, self.fx.c_watch)
        self.assertTrue(d["clean"], d)
        self.assertEqual(d["conflicts"], [])
        self.assertEqual(len(d["tree"]), 40)
        # the merged tree is the nightly plus the increment: three files differ, none of them scheduler.py
        names = run("git", "-C", self.fx.r, "diff", "--name-only", self.fx.c_watch, d["tree"]).split()
        self.assertEqual(sorted(names), ["vllm/models/qwen4_exp/nvidia/hyperconnection.py",
                                         "vllm/renderers/hf.py", "vllm/renderers/prefix_token_cache.py"])
        hf = run("git", "-C", self.fx.r, "show", d["tree"] + ":vllm/v1/core/sched/scheduler.py")
        self.assertIn("UPSTREAM_S", hf)

    def test_conflict_that_needs_a_hand(self):
        # upstream's new line is not in the fork's file: nothing may resolve it
        d = uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, self.fx.c_conflict)
        self.assertFalse(d["clean"])
        self.assertFalse(d["known_kind"])
        self.assertEqual(d["conflicts"], [HC])
        self.assertIn("not carried by the fork", d["why"])

    def test_conflict_of_the_known_kind(self):
        # a fork that already carries upstream's new line inside its own change of the same lines
        # (hyperconnection.py and #71906, 2026-12-05/06): resolved as production's file
        fx = Fixture(Path(self._tmp.name) / "k", fork_hc="H1\nH2\nH3\nH4\nFORK_A\nUPSTREAM_H\nFORK_B\nH8\nH9\nH10\n")
        d = uc.dry_run(fx.r, fx.base, fx.patch, fx.c_conflict)
        self.assertFalse(d["clean"])
        self.assertTrue(d["known_kind"], d)
        self.assertEqual(d["conflicts"], [HC])
        self.assertEqual(run("git", "-C", fx.r, "show", f"{d['tree']}:{HC}"), fx.fork_hc)
        names = run("git", "-C", fx.r, "diff", "--name-only", fx.c_conflict, d["tree"]).split()
        self.assertEqual(sorted(names), [HC, "vllm/renderers/hf.py", "vllm/renderers/prefix_token_cache.py"])
        # upstream adds a line elsewhere in the same file: the result would not be production's file
        d2 = uc.dry_run(fx.r, fx.base, fx.patch, fx.c_plus)
        self.assertFalse(d2["known_kind"])
        self.assertIn("not production's file", d2["why"])

    def test_the_repository_gains_no_reference(self):
        before = run("git", "-C", self.fx.r, "for-each-ref").split()
        uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, self.fx.c_watch)
        uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, self.fx.c_conflict)
        self.assertEqual(run("git", "-C", self.fx.r, "for-each-ref").split(), before)
        self.assertEqual(run("git", "-C", self.fx.r, "status", "--porcelain").strip(), "")


class Rule(unittest.TestCase):
    clean: ClassVar[dict] = {"clean": True, "conflicts": [], "known_kind": False}
    known: ClassVar[dict] = {"clean": False, "conflicts": ["vllm/x.py"], "known_kind": True, "why": None}
    dirty: ClassVar[dict] = {"clean": False, "conflicts": ["vllm/x.py", "vllm/y.py"], "known_kind": False, "why": "a reason"}

    def test_a_known_kind_conflict_goes_on(self):
        self.assertEqual(uc.decide("n1", self.known, [], None, "p", "2026-12-07"), ("pull", "no base tested yet"))

    def test_nothing_tested_yet(self):
        self.assertEqual(uc.decide("n1", self.clean, [], None, "p", "2026-12-07"), ("pull", "no base tested yet"))

    def test_conflict_is_a_port_by_hand(self):
        v, r = uc.decide("n1", self.dirty, [72080], None, "p", "2026-12-07")
        self.assertEqual(v, "port-by-hand")
        self.assertEqual(r, "2 conflicting file(s): vllm/x.py, vllm/y.py (a reason)")

    def test_days(self):
        last = {"sha": "o1", "date": "2026-12-04", "patch_sha256": "p"}
        self.assertEqual(uc.decide("n1", self.clean, [], last, "p", "2026-12-07")[0], "wait")
        self.assertEqual(uc.decide("n1", self.clean, [], last, "p", "2026-12-11")[0], "pull")

    def test_watch_list(self):
        last = {"sha": "o1", "date": "2026-12-06", "patch_sha256": "p"}
        v, r = uc.decide("n1", self.clean, [72080, 67044], last, "p", "2026-12-07")
        self.assertEqual(v, "pull")
        self.assertEqual(r, "watch-list PR(s) merged: #72080, #67044")

    def test_tested(self):
        last = {"sha": "n1", "date": "2026-12-07", "patch_sha256": "p", "result": "ok"}
        self.assertEqual(uc.decide("n1", self.clean, [], last, "p", "2026-12-07")[0], "tested")
        # the increment changed since: the same nightly is worth the suites again
        self.assertEqual(uc.decide("n1", self.clean, [], last, "q", "2026-12-07")[0], "wait")

    def test_pending_is_pulled_again(self):
        last = {"sha": "o1", "date": "2026-12-06", "patch_sha256": "p"}
        v, r = uc.decide("n1", self.clean, [], last, "p", "2026-12-07", {"sha": "n1", "since": "20261206T1015Z", "reason": "x"})
        self.assertEqual(v, "pull")
        self.assertEqual(r, "pending since 20261206T1015Z: x")
        self.assertEqual(uc.decide("n2", self.clean, [], last, "p", "2026-12-07", {"sha": "n1"})[0], "wait")

    def test_force(self):
        last = {"sha": "o1", "date": "2026-12-07", "patch_sha256": "p"}
        self.assertEqual(uc.decide("n1", self.clean, [], last, "p", "2026-12-07", force=True), ("pull", "forced (the user's word)"))
        self.assertEqual(uc.decide("n1", self.dirty, [], last, "p", "2026-12-07", force=True)[0], "port-by-hand")


class Secrets(unittest.TestCase):
    def test_added_lines_only(self):
        # The samples are joined from parts: this file must not itself carry a
        # private address, an api-key line or a KEY=value form - the commit hook
        # and the key scan read the repository, and the address of the first form
        # was a real one (2026-12-08).
        api = "api-" + "key: "
        host = ".".join(str(n) for n in (192, 168, 0, 2))   # a private address, nobody's
        word = "abcdefghijklmnopqrstuvwxyz0123"
        text = (f"diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1,3 @@\n"
                f"-{api}fedcba9876543210\n"
                f"+    {api}<set-on-server>\n"
                f'+H = "{host}"\n'
                f'+TOKEN = "{word}"\n'
                "+ok = 1\n"
                "--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-sk-abcdefghijklmnopqrstuvwxyz\n")
        self.assertEqual(uc.scan_secrets(text), [
            ("private address", "x.py", 2), ("KEY= / TOKEN=", "x.py", 3)])
        # the hook's own pattern would stop on these; none is a secret
        code = ("+++ b/vllm/parser/qwen3.py\n@@ -0,0 +1,3 @@\n"
                "+        tool_key" + " = _qwen3_tool_key_body(parsed, is_tool_name)\n"
                "+LOOKUP = \"a,b,c,d,e,f,g,h\"\n"
                "+X = os.environ.get(\"QWEN38FN_API_KEY\", \"\")\n")
        self.assertEqual(uc.scan_secrets(code), [])
        bare = "+++ b/cfg.env\n@@ -0,0 +1 @@\n+TO" + f"KEN={word}\n"
        self.assertEqual(uc.scan_secrets(bare), [("KEY= / TOKEN=", "cfg.env", 1)])

    def test_pre_flight_of_the_fixture(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        fx = Fixture(Path(tmp.name))
        d = uc.dry_run(fx.r, fx.base, fx.patch, fx.c_watch)
        res = uc.preflight(fx.r, fx.base, fx.patch, fx.c_watch, d, Path(tmp.name) / "watch")
        self.assertTrue(res["ready"], res)
        self.assertEqual(res["files"], 3)
        self.assertEqual(res["py_files"], 3)
        self.assertEqual((res["stock_py_files"], res["new_py_files"]), (2, 1))
        self.assertEqual(res["secrets"], [])
        self.assertEqual(res["py_compile_broken"], [])
        self.assertTrue(Path(res["diff"]).exists())
        self.assertEqual(run("git", "-C", fx.r, "worktree", "list").strip().splitlines().__len__(), 1)  # the scratch worktree is gone
        self.assertEqual(json.loads(json.dumps(res))["diff"], res["diff"])


INC = ["vllm/models/qwen4_exp/nvidia/hyperconnection.py", "vllm/renderers/hf.py", "vllm/renderers/prefix_token_cache.py"]
HANDPORT = HERE.parent / "scripts" / "upstream-handport.py"


def commit_tree(r, tree, parent, msg="a commit"):
    return run("git", "-C", r, "-c", "user.name=t", "-c", "user.email=t@t", "commit-tree", tree, "-p", parent, "-m", msg).strip()


def theirs_tree(r, base, target, fork):
    """What the merge gives with the fork's side preferred (a conflict settled crudely)."""
    out = subprocess.run(["git", "-C", str(r), "merge-tree", "--write-tree", f"--merge-base={base}", "-X", "theirs", target, fork],
                         capture_output=True, check=True).stdout.decode()
    return out.split("\n", 1)[0].strip()


class HandPortBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.fx = Fixture(self.tmp / "f")
        self.watch = self.tmp / "watch"
        self._wd, uc.WATCH_DIR = uc.WATCH_DIR, self.watch   # dry_run reads the records from here
        self.addCleanup(setattr, uc, "WATCH_DIR", self._wd)


class HandPort(HandPortBase):
    """A conflict a hand settled for exactly one nightly: a record in the watch's
    ports/ directory; the check believes it as far as git can verify it."""

    def setUp(self):
        super().setUp()
        # the nightly: upstream lands in the fork's own lines - a conflict the known kind does not cover
        self.nightly = self.fx.c_conflict
        self.tree = theirs_tree(self.fx.r, self.fx.base, self.nightly, self.fx.fork)
        self.commit = commit_tree(self.fx.r, self.tree, self.nightly, "a hand's port")
        self.good = {"target": self.nightly, "commit": self.commit, "tree": self.tree, "files": INC, "extra": [],
                     "made": "2026-12-15T10:04:45+00:00", "from": None, "diff": None, "note": "settled by hand"}

    def write(self, name, **rec):
        (self.watch / "ports").mkdir(parents=True, exist_ok=True)
        p = self.watch / "ports" / name
        p.write_text(json.dumps(rec))
        return p

    def test_without_a_record_nothing_settles_it(self):
        d = uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, self.nightly)
        self.assertFalse(d["clean"])
        self.assertFalse(d["known_kind"])
        self.assertFalse(d["hand_port"])
        self.assertEqual(d["hand_why"], "no hand port recorded for this nightly; no hand port to carry from")
        self.assertEqual(uc.decide("n1", d, [72080], None, "p", "2026-12-15")[0], "port-by-hand")

    def test_a_record_settles_it_and_the_pull_goes_on(self):
        self.write(f"hand-{self.nightly[:8]}-20261215T100445Z.json", **self.good)
        d = uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, self.nightly)
        self.assertFalse(d["clean"])
        self.assertFalse(d["known_kind"])
        self.assertTrue(d["hand_port"], d)
        self.assertEqual((d["tree"], d["conflicts"], d["why"]), (self.tree, [HC], None))
        self.assertEqual(d["hand"]["commit"], self.commit)
        # the dry run of a nightly without a conflict is not touched by a record made for another
        self.assertFalse(uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, self.fx.c_watch)["hand_port"])
        # the pre-flight makes the on-main diff from the hand's tree, as from a clean one
        res = uc.preflight(self.fx.r, self.fx.base, self.fx.patch, self.nightly, d, self.watch)
        self.assertTrue(res["ready"], res)
        self.assertEqual(res["files"], 3)
        self.assertEqual(run("git", "-C", self.fx.r, "status", "--porcelain").strip(), "")
        self.assertEqual(uc.decide("n1", d, [72080], None, "p", "2026-12-15"), ("pull", "watch-list PR(s) merged: #72080"))

    def test_the_record_is_believed_as_far_as_git_can_check_it(self):
        chk = lambda rec, inc=INC: uc.check_hand_port(self.fx.r, rec, self.nightly, inc)
        self.assertIsNone(chk(self.good))
        other = commit_tree(self.fx.r, self.tree, self.fx.c_watch)
        self.assertIn("the commit's parent is not the nightly alone", chk({**self.good, "commit": other}))
        self.assertIn("it was made for another nightly", chk({**self.good, "target": self.fx.c_watch}))
        self.assertIn("is not in the clone", chk({**self.good, "commit": "1" * 40}))
        self.assertIn("the commit's tree is not the recorded one", chk({**self.good, "tree": self.fx.fork + "^{tree}"}))
        short = {**self.good, "files": INC[:2]}
        why = chk(short)
        self.assertIn("changes 3 path(s), the record lists 2", why)
        self.assertIn("unlisted vllm/renderers/prefix_token_cache.py", why)
        # a path outside the increment must be in the extra list by name
        why = chk(self.good, INC[:1])
        self.assertIn("path(s) outside the increment and the extra list: vllm/renderers/hf.py, vllm/renderers/prefix_token_cache.py", why)
        self.assertIsNone(chk({**self.good, "extra": INC[1:]}, INC[:1]))
        for lack in ("target", "commit", "tree", "made"):
            self.assertIn(f"the record's '{lack}' is not text", chk({k: v for k, v in self.good.items() if k != lack}))
        for lack in ("files", "extra"):
            self.assertIn(f"the record's '{lack}' is not a list of paths", chk({k: v for k, v in self.good.items() if k != lack}))
        # a spoiled record is refused, never a crash of the tick
        self.assertIn("is not an object", chk([]))
        self.assertIn("'made' is not a time", chk({**self.good, "made": "yesterday"}))
        self.assertIn("'files' is not a list of paths", chk({**self.good, "files": "vllm/renderers/hf.py"}))
        self.assertIn("'commit' is not text", chk({**self.good, "commit": None}))
        # the tree is the nightly itself: nothing a record could stand for
        night_tree = run("git", "-C", self.fx.r, "rev-parse", self.nightly + "^{tree}").strip()
        c = commit_tree(self.fx.r, night_tree, self.nightly)
        self.assertIn("changes 0 path(s), the record lists 3", chk({**self.good, "commit": c, "tree": night_tree}))

    def test_the_reason_names_the_port_once(self):
        dry = {"hand_port": True, "hand": {"made": "2026-12-15T10:04:45+00:00"}}
        first = uc.port_note("watch-list PR(s) merged: #72080", dry, "pull")
        self.assertEqual(first, "watch-list PR(s) merged: #72080 (the fork's increment by the hand port of 2026-12-15 13:04 MSK)")
        # the reason a pending pull keeps in the state already has it: a retry does not say it twice
        self.assertEqual(uc.port_note(f"pending since 20261215T100503Z: {first}", dry, "pull"), f"pending since 20261215T100503Z: {first}")
        tested = "this nightly was tested on 2026-12-16: ok"
        self.assertEqual(uc.port_note(tested, dry, "tested"), tested)
        self.assertEqual(uc.port_note("watch-list PR(s) merged: #72080", {"clean": True}, "pull"), "watch-list PR(s) merged: #72080")

    def test_the_newest_record_is_read_and_not_fallen_back_from(self):
        sha8 = self.nightly[:8]
        self.write(f"hand-{sha8}-20261215T100000Z.json", **self.good)
        self.write(f"hand-{sha8}-20261215T110000Z.json", **{**self.good, "files": INC[:1]})
        d = uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, self.nightly)
        self.assertFalse(d["hand_port"])
        self.assertIn("the record lists 1", d["hand_why"])
        self.assertTrue(d["hand_why"].startswith(f"hand-{sha8}-20261215T110000Z.json: "))

    def test_a_record_that_says_no_time_keeps_the_place_its_name_gives(self):
        # the records are ordered by the time each says it was made; one that says no time
        # that reads is placed by its name's stamp - and is still refused by that name
        sha8 = self.nightly[:8]
        self.write(f"hand-{sha8}-20261215T100000Z.json", **self.good)
        self.write(f"hand-{sha8}-20261215T110000Z.json", **{**self.good, "made": "yesterday"})
        d = uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, self.nightly)
        self.assertFalse(d["hand_port"])
        self.assertTrue(d["hand_why"].startswith(f"hand-{sha8}-20261215T110000Z.json: the record's 'made' is not a time"), d["hand_why"])
        # a file that is not read at all, the newest by its name: refused by it, the older one is not fallen back to
        (self.watch / "ports" / f"hand-{sha8}-20261215T120000Z.json").write_text("{not json")
        d = uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, self.nightly)
        self.assertFalse(d["hand_port"])
        self.assertTrue(d["hand_why"].startswith(f"hand-{sha8}-20261215T120000Z.json: not read ("), d["hand_why"])
        # the time said decides before the name: the record named earlier, made later, is the one read
        (self.watch / "ports" / f"hand-{sha8}-20261215T120000Z.json").unlink()
        self.write(f"hand-{sha8}-20261215T100000Z.json", **{**self.good, "made": "2026-12-16T10:00:00+00:00"})
        d = uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, self.nightly)
        self.assertTrue(d["hand_port"], d)
        self.assertEqual(d["hand"]["made"], "2026-12-16T10:00:00+00:00")


class HandPortScript(HandPortBase):
    """scripts/upstream-handport.py: a port carried onto a newer nightly by the
    three-way merge - clean, refused, and the extra list."""

    def setUp(self):
        super().setUp()
        r = self.fx.r
        self.env = {**os.environ, "UPSTREAM_CLONE": str(r), "UPSTREAM_WATCH_DIR": str(self.watch)}
        # a port on the first nightly (the clean merge there), as a diff against it
        self.first = self.fx.c_watch
        self.ported = uc.dry_run(r, self.fx.base, self.fx.patch, self.first)["tree"]
        self.p1 = self.tmp / "p1.diff"
        self.p1.write_bytes(subprocess.run(["git", "-C", str(r), "diff", "--binary", self.first, self.ported],
                                           capture_output=True, check=True).stdout)
        # the new nightly: two commits after the first, in files the port does not touch
        run("git", "-C", r, "checkout", "-q", "-B", "n2", self.first)
        self.fx.put({"docs/x.md": "d3\n"})
        self.fx.commit("docs: again (#70006)")
        self.fx.put({"vllm/entrypoints/x.py": "E2\n"})
        self.new = self.fx.commit("[Bugfix] an entrypoint change (#70007)")

    def hp(self, *args, cwd=None):
        return subprocess.run(["python3", "-I", str(HANDPORT), *args], cwd=cwd, env=self.env, capture_output=True, text=True)

    def records(self, sha):
        d = self.watch / "ports"
        return sorted(d.glob(f"hand-{sha[:8]}-*.json")) if d.is_dir() else []

    def test_a_port_carries_onto_a_nightly_that_left_its_lines_alone(self):
        refs = run("git", "-C", self.fx.r, "for-each-ref").split()
        heads = run("git", "-C", self.fx.r, "log", "--all", "--format=%H").split()
        r = self.hp("--carry", "--from", self.first, "--diff", str(self.p1), "--to", self.new)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rec = json.loads(self.records(self.new)[0].read_text())
        self.assertEqual((rec["target"], rec["from"], rec["diff"]),
                         (self.new, self.first, "p1.diff"))
        self.assertEqual(rec["note"], f"carried from {self.first[:8]} by the three-way merge, no conflict")
        self.assertEqual(rec["diff_sha256"], hashlib.sha256(self.p1.read_bytes()).hexdigest())
        self.assertEqual((rec["files"], rec["extra"]), (INC, []))
        # the commit is the nightly's child; its tree is the nightly plus the port and nothing else
        self.assertEqual(run("git", "-C", self.fx.r, "rev-parse", rec["commit"] + "^@").split(), [self.new])
        self.assertEqual(run("git", "-C", self.fx.r, "diff", "--name-only", self.new, rec["tree"]).split(), INC)
        self.assertEqual(run("git", "-C", self.fx.r, "show", f"{rec['tree']}:{HC}"), run("git", "-C", self.fx.r, "show", f"{self.ported}:{HC}"))
        self.assertEqual(run("git", "-C", self.fx.r, "show", f"{rec['tree']}:vllm/entrypoints/x.py"), "E2\n")
        # upstream's lines that came after the first nightly are in: the port did not put an old file back
        self.assertEqual(run("git", "-C", self.fx.r, "show", f"{rec['tree']}:docs/x.md"), "d3\n")
        # the clone gains no reference, no reachable commit and no working-tree change; --check holds
        self.assertEqual(run("git", "-C", self.fx.r, "for-each-ref").split(), refs)
        self.assertEqual(run("git", "-C", self.fx.r, "log", "--all", "--format=%H").split(), heads)
        self.assertNotIn(rec["commit"], heads)
        self.assertEqual(run("git", "-C", self.fx.r, "status", "--porcelain").strip(), "")
        c = self.hp("--check")
        self.assertEqual(c.returncode, 0, c.stdout + c.stderr)
        self.assertIn("holds for " + self.new[:10], c.stdout)

    def test_the_new_nightly_comes_from_the_state_when_to_is_not_given(self):
        self.watch.mkdir(parents=True)
        (self.watch / "state.json").write_text(json.dumps({"pending": {"sha": self.new}}))
        r = self.hp("--carry", "--from", self.first, "--diff", "p1.diff", cwd=self.tmp)   # a relative path, read where the caller stands
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len(self.records(self.new)), 1)
        r = self.hp("--check")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_a_port_that_would_land_in_upstreams_new_lines_is_refused(self):
        # c_conflict comes after the first nightly and lands in the fork's own lines
        r = self.hp("--carry", "--from", self.first, "--diff", str(self.p1), "--to", self.fx.c_conflict)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("does not carry onto", r.stdout)
        self.assertIn(HC, r.stdout)
        self.assertEqual(self.records(self.fx.c_conflict), [])
        # a diff that does not apply to --from (upstream's line stands where the port's was) is refused, not written
        r = self.hp("--carry", "--from", self.fx.c_conflict, "--diff", str(self.p1), "--to", self.new)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn(f"does not apply to {self.fx.c_conflict[:10]}", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertEqual(self.records(self.new), [])

    def test_a_path_outside_the_increment_needs_extra(self):
        # a second port that also touches a file outside the increment: one upstream added before
        # the first nightly and left alone since (the script measures "outside" by the repository's
        # own patches/jump-increment-*.diff, which holds the fixture's other paths)
        op = "vllm/models/qwen4_exp/ops/hc.py"
        self.assertNotIn(op, uc.fork_files(uc.fork_patch()))
        r = self.fx.r
        run("git", "-C", r, "checkout", "-q", "-B", "p2", self.first)
        self.fx.put({op: self.fx.r.joinpath(op).read_text() + "PORT_OP\n"})
        run("git", "-C", r, "add", op)
        blob = run("git", "-C", r, "rev-parse", f":{op}").strip()   # the changed file's blob, from the index
        run("git", "-C", r, "read-tree", self.ported)
        run("git", "-C", r, "update-index", "--cacheinfo", f"100644,{blob},{op}")
        self.p2 = self.tmp / "p2.diff"
        self.p2.write_bytes(subprocess.run(["git", "-C", str(r), "diff", "--binary", self.first, run("git", "-C", r, "write-tree").strip()],
                                           capture_output=True, check=True).stdout)
        run("git", "-C", r, "read-tree", "HEAD")   # the index back to the branch
        run("git", "-C", r, "checkout", "-q", "--", ".")
        base = ["--carry", "--from", self.first, "--diff", str(self.p2), "--to", self.new]
        r1 = self.hp(*base)
        self.assertEqual(r1.returncode, 1, r1.stdout + r1.stderr)
        self.assertIn(f"path(s) outside the increment not in --extra: ['{op}']", r1.stderr)
        r2 = self.hp(*base, "--extra", f"{op},docs/x.md")
        self.assertEqual(r2.returncode, 1, r2.stdout + r2.stderr)
        self.assertIn("--extra names path(s) the port does not change: ['docs/x.md']", r2.stderr)
        self.assertEqual(self.records(self.new), [])
        r3 = self.hp(*base, "--extra", op)
        self.assertEqual(r3.returncode, 0, r3.stdout + r3.stderr)
        rec = json.loads(self.records(self.new)[0].read_text())
        self.assertEqual((rec["extra"], rec["files"]), ([op], sorted(INC + [op])))
        # the record holds for the check: the nightly plus the port, upstream's lines kept
        self.assertEqual(run("git", "-C", r, "show", f"{rec['tree']}:{op}").splitlines()[-2:], ["\"a file upstream adds\"", "PORT_OP"])
        c = self.hp("--check")
        self.assertEqual((c.returncode, c.stdout.count("holds for")), (0, 1))

    def test_record_a_tree_a_hand_settled_then_the_check_uses_it(self):
        night = self.fx.c_conflict
        tree = theirs_tree(self.fx.r, self.fx.base, night, self.fx.fork)
        r = self.hp("--record", "--tree", tree, "--to", night, "--note", "settled by hand")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rec = json.loads(self.records(night)[0].read_text())
        self.assertEqual((rec["note"], rec["from"], rec["diff"]), ("settled by hand", None, None))
        d = uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, night)
        self.assertTrue(d["hand_port"], d)
        self.assertEqual((d["tree"], d["hand_port"]), (tree, True))
        self.assertEqual(uc.decide("n1", d, [], {"sha": "o", "date": "2026-12-14", "patch_sha256": "p"}, "p", "2026-12-15"),
                         ("wait", "1 day(s) since the last tested base o; no watch-list merge (every 7 days)"))
        bad = self.hp("--record", "--tree", "0" * 40, "--to", night)
        self.assertEqual(bad.returncode, 1)
        self.assertIn("is not a tree in the clone", bad.stderr)


H1_5 = "".join(f"H{i}\n" for i in range(1, 6))
H7_10 = "".join(f"H{i}\n" for i in range(7, 11))
FORK_FILES = {
    "vllm/renderers/hf.py": "".join(f"R{i}\n" for i in range(1, 6)) + "FORK_A\n" + "".join(f"R{i}\n" for i in range(7, 11)),
    "vllm/renderers/prefix_token_cache.py": "\"a file new to the fork\"\n",
}


class AutoCarry(HandPortBase):
    """A nightly with no port of its own: the hand's port for an older nightly it
    descends from is carried onto it by the three-way merge (offer 76)."""

    def setUp(self):
        super().setUp()
        self.night = self.fx.c_conflict          # upstream's line where the fork's goes
        r = self.fx.r
        run("git", "-C", r, "checkout", "-q", "-B", "hand", self.night)
        self.fx.put({HC: H1_5 + "UPSTREAM_H\nFORK_H\n" + H7_10, **FORK_FILES})
        self.hand = self.fx.commit("a hand's port: upstream's line kept, the fork's beside it")
        _, self.path = uc.port_record(r, self.night, self.hand, INC, [], "settled by hand", **{"from": None, "diff": None})
        self.new = self.fx.c_plus                # a later nightly: a line elsewhere in the same file

    def clear(self):
        for p in (self.watch / "ports").glob("*.json"):
            p.unlink()

    def records(self, sha):
        return sorted((self.watch / "ports").glob(f"hand-{sha[:8]}-*.json"))

    def test_a_new_nightly_takes_the_hands_port_forward_when_the_merge_is_clean(self):
        r = self.fx.r
        d = uc.dry_run(r, self.fx.base, self.fx.patch, self.new)
        self.assertTrue(d["hand_port"], d)
        self.assertEqual((d["conflicts"], d["clean"], d["known_kind"]), ([HC], False, False))
        h = d["hand"]
        self.assertEqual((h["carried"], h["from"], h["target"], h["root"]), (True, self.night, self.new, self.night))
        self.assertTrue(h["note"].startswith(f"carried from {self.night[:8]} by the three-way merge at the tick of "), h["note"])
        # the tree: the new nightly plus the hand's settlement - upstream's later line kept, the files it added kept
        self.assertEqual(run("git", "-C", r, "show", f"{d['tree']}:{HC}"), "H0\n" + H1_5 + "UPSTREAM_H\nFORK_H\n" + H7_10)
        self.assertEqual(run("git", "-C", r, "show", f"{d['tree']}:vllm/models/qwen4_exp/ops/hc.py"), '"a file upstream adds"\n')
        self.assertEqual(uc.changed_paths(r, self.new, d["tree"]), INC)
        # the record is written once and holds; the next tick reads it and carries nothing
        self.assertEqual(len(self.records(self.new)), 1)
        self.assertIsNone(uc.check_hand_port(r, json.loads(self.records(self.new)[0].read_text()), self.new, INC))
        d2 = uc.dry_run(r, self.fx.base, self.fx.patch, self.new)
        self.assertEqual((d2["tree"], d2["hand"]["commit"]), (d["tree"], h["commit"]))   # the record read back, nothing carried again
        self.assertEqual(len(self.records(self.new)), 1)
        # the verdict, the reason and the pre-flight go on as for a hand's port
        self.assertEqual(uc.decide("n1", d, [72080], None, "p", "2026-12-16"), ("pull", "watch-list PR(s) merged: #72080"))
        note = uc.port_note("watch-list PR(s) merged: #72080", d, "pull")
        self.assertTrue(note.startswith("watch-list PR(s) merged: #72080 (the fork's increment by the hand port of "), note)
        self.assertTrue(note.endswith(" MSK, carried onto this nightly by the three-way merge)"), note)
        res = uc.preflight(r, self.fx.base, self.fx.patch, self.new, d, self.watch)
        self.assertTrue(res["ready"], res)
        self.assertEqual(res["files"], 3)

    def test_upstream_landing_in_the_ports_lines_again_needs_a_hand(self):
        # a port recorded for the first nightly only; the new nightly lands upstream's line where the fork's goes
        self.clear()
        first = self.fx.c_watch
        tree = uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, first)["tree"]   # clean there
        commit_tree(self.fx.r, tree, first)
        uc.port_record(self.fx.r, first, tree, INC, [], "a hand's port on the first nightly", **{"from": None, "diff": None})
        d = uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, self.night)
        self.assertFalse(d["hand_port"])
        why = d["hand_why"]
        self.assertTrue(why.startswith(f"no hand port recorded for this nightly; the hand port of {first[:8]} ("), why)
        self.assertTrue(why.endswith(f" MSK) does not carry onto {self.night[:8]} without a hand: 1 conflicting file(s): {HC}"), why)
        self.assertEqual(self.records(self.night), [])
        self.assertEqual(uc.decide("n1", d, [72080], None, "p", "2026-12-16")[0], "port-by-hand")

    def two_records(self, a_is_newer):
        """Two hand's ports under the names they had on 2026-12-16, where `hand-5443de9e-…`
        sorts before `hand-243ad344-…`: a, a port on the first nightly (it does not carry onto a
        later nightly), and b, the port of setUp on the conflicting nightly (it carries).
        a_is_newer: a is the newer by the time it says it was made (the guard case); else b is,
        as it was."""
        r = self.fx.r
        first = self.fx.c_watch
        tree = uc.dry_run(r, self.fx.base, self.fx.patch, first)["tree"]   # clean there
        commit_tree(r, tree, first)
        _, p_a = uc.port_record(r, first, tree, INC, [], "a hand's port on the first nightly", **{"from": None, "diff": None})
        a, b = json.loads(p_a.read_text()), json.loads(self.path.read_text())
        old, new = "2026-12-15T10:04:45", "2026-12-15T23:16:51"
        a_made, b_made = (new, old) if a_is_newer else (old, new)
        for name, rec, made in (("hand-5443de9e-", a, a_made), ("hand-243ad344-", b, b_made)):
            (self.watch / "ports" / f"{name}{made}Z.json").write_text(json.dumps({**rec, "made": made + "+00:00"}))
        p_a.unlink()
        self.path.unlink()
        return first

    def test_the_newest_port_is_carried_whatever_the_records_names(self):
        # 2026-12-16: the older port's name began with a sha that sorts after the newer's; taken by
        # name it was tried first, its conflict ended the search before the newest port - the one
        # that carries - was tried. The time each record says it was made is the order.
        self.two_records(a_is_newer=False)
        d = uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, self.new)
        self.assertTrue(d["hand_port"], d)
        h = d["hand"]
        self.assertEqual((h["carried"], h["from"], h["target"], h["root"]), (True, self.night, self.new, self.night))
        self.assertTrue(h["note"].startswith(f"carried from {self.night[:8]} by the three-way merge at the tick of "), h["note"])
        self.assertTrue(h["note"].endswith(" MSK, no conflict (the hand's port of 2026-12-16 02:16 MSK)"), h["note"])
        # the tree: the new nightly plus the newest hand's settlement, not the older port's
        self.assertEqual(run("git", "-C", self.fx.r, "show", f"{d['tree']}:{HC}"), "H0\n" + H1_5 + "UPSTREAM_H\nFORK_H\n" + H7_10)
        self.assertEqual(uc.changed_paths(self.fx.r, self.new, d["tree"]), INC)
        self.assertEqual(len(self.records(self.new)), 1)
        self.assertEqual(len(list((self.watch / "ports").glob("*.json"))), 3)

    def test_an_older_port_is_not_used_when_the_newest_needs_a_hand(self):
        # the other way round: the newest by its time is the port that does not carry; the older
        # one, which would, is not taken in its place - it lacks what the hand settled later
        first = self.two_records(a_is_newer=True)
        d = uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, self.new)
        self.assertFalse(d["hand_port"])
        self.assertEqual(d["hand_why"], f"no hand port recorded for this nightly; the hand port of {first[:8]} "
                                        f"(2026-12-16 02:16 MSK) does not carry onto {self.new[:8]} without a hand: "
                                        f"1 conflicting file(s): {HC}")
        self.assertEqual(self.records(self.new), [])

    def test_nothing_is_carried_from_a_nightly_this_one_does_not_descend_from(self):
        self.clear()
        r = self.fx.r
        run("git", "-C", r, "checkout", "-q", "-B", "side", self.fx.base)
        self.fx.put({"docs/x.md": "side\n"})
        side = self.fx.commit("a line main did not take")   # docs only, from the base
        self.fx.put({HC: H1_5 + "FORK_H\n" + H7_10, **FORK_FILES})
        uc.port_record(r, side, self.fx.commit("a port on that line"), INC, [], "settled by hand", **{"from": None, "diff": None})
        d = uc.dry_run(r, self.fx.base, self.fx.patch, self.night)
        self.assertFalse(d["hand_port"])
        self.assertEqual(d["hand_why"], "no hand port recorded for this nightly; no hand port to carry from")
        self.assertEqual(self.records(self.night), [])

    def test_a_record_that_does_not_hold_is_not_carried_from(self):
        rec = json.loads(self.path.read_text())
        self.path.write_text(json.dumps({**rec, "files": INC[:2]}))
        d = uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, self.new)
        self.assertFalse(d["hand_port"])
        self.assertEqual(d["hand_why"], "no hand port recorded for this nightly; no hand port to carry from")
        self.assertEqual(self.records(self.new), [])

    def test_a_spoiled_newest_record_for_this_nightly_stops_the_carry_too(self):
        # the newest record for this nightly exists but does not hold: not carried past it, a hand looks
        rec = json.loads(self.path.read_text())
        (self.watch / "ports" / f"hand-{self.new[:8]}-20261216T090000Z.json").write_text(json.dumps({**rec, "target": self.new}))
        d = uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, self.new)
        self.assertFalse(d["hand_port"])
        self.assertTrue(d["hand_why"].endswith("the commit's parent is not the nightly alone"), d["hand_why"])
        self.assertNotIn("no hand port to carry from", d["hand_why"])
        self.assertEqual(len(self.records(self.new)), 1)

    def test_the_carry_can_be_switched_off(self):
        old, uc.AUTO_CARRY = uc.AUTO_CARRY, False
        self.addCleanup(setattr, uc, "AUTO_CARRY", old)
        d = uc.dry_run(self.fx.r, self.fx.base, self.fx.patch, self.new)
        self.assertFalse(d["hand_port"])
        self.assertEqual(d["hand_why"], "no hand port recorded for this nightly")
        self.assertEqual(self.records(self.new), [])


if __name__ == "__main__":
    unittest.main()
