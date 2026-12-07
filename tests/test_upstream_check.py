#!/usr/bin/env python3
"""upstream-check.py against a small fixture repository (the workstation,
stdlib only): scripts/upstream-check.py --selftest, or
  python3 -m unittest tests/test_upstream_check.py

The fixture is one upstream repository with production's base, four commits of
main after it (a docs commit, a commit in a lane that touches a fork file
cleanly, a watch-list PR, a commit that lands in the fork's own lines) and a
fork branch whose diff from the base is the increment.
"""
import importlib.util
import json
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


if __name__ == "__main__":
    unittest.main()
