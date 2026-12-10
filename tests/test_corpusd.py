"""tests/test_corpusd.py - scripts/corpusd.py on two synthetic .bin files
(stdlib only; no server, no key)."""

import array
import math
import os
import shutil
import subprocess
import tempfile
import unittest

# python3 from the PATH, not sys.executable: under a harness that runs its
# commands through a wrapper, sys.executable is the wrapper, not Python
PYTHON = shutil.which("python3") or "python3"

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "corpusd.py")


def write(path, lps, top1, ids=None):
    n = len(lps)
    with open(path, "wb") as f:
        array.array("i", [n]).tofile(f)
        array.array("i", list(ids) if ids is not None else list(range(n))).tofile(f)
        array.array("f", lps).tofile(f)
        array.array("i", top1).tofile(f)


def run(*args):
    return subprocess.run(
        [PYTHON, "-I", SCRIPT, *args], capture_output=True, text=True
    )


class Corpusd(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = self._tmp.name
        # 10,000 positions: +0.5 on 1,000 of the first band, -0.06 on 1,000 of
        # the second, one position missing in the new file
        old = [-1.0] * 10000
        new = [-1.0] * 10000
        new[100:1100] = [-0.5] * 1000
        new[6000:7000] = [-1.06] * 1000
        new[3000] = math.nan
        self.a = os.path.join(self.d, "old-lp-x.corpus-x.bin")
        self.b = os.path.join(self.d, "new-lp-x.corpus-x.bin")
        write(self.a, old, [1] * 10000)
        write(self.b, new, [1] * 9999 + [2])

    def tearDown(self):
        self._tmp.cleanup()

    def test_the_corpus_mean_counts_every_position_once(self):
        out = run(self.a, self.b, "--band", "5000", "--all")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("positions 9999 of 10000", out.stdout)
        # (1000 x 0.5 - 1000 x 0.06) / 9999
        self.assertIn("signed mean d +0.04400 nat/token", out.stdout)

    def test_top1_and_flips(self):
        out = run(self.a, self.b, "--band", "5000")
        self.assertIn("top-1 0.01% -> 0.01% (+0.00 points)", out.stdout)
        self.assertIn("flips 0.01%", out.stdout)

    def test_bands(self):
        out = run(self.a, self.b, "--band", "5000", "--all")
        lines = [" ".join(l.split()) for l in out.stdout.splitlines()]
        self.assertIn("@ 0-5000 n=4999 mean d +0.1000 (sum +500 nats) top-1 0.0% -> 0.0%", lines)
        self.assertIn("@ 5000-10000 n=5000 mean d -0.0120 (sum -60 nats) top-1 0.0% -> 0.0%", lines)

    def test_without_all_a_quiet_band_is_not_listed(self):
        # bands of 2,500: 0-2,500 carries +500 nats, 5,000-7,500 carries -60,
        # the other two are still
        def lines(out):
            return [" ".join(l.split()) for l in out.stdout.splitlines()]

        quiet = lines(run(self.a, self.b, "--band", "2500"))
        self.assertIn("bands of 2500 with |mean d| > 0.010:", quiet)
        self.assertIn("@ 0-2500 n=2500 mean d +0.2000 (sum +500 nats) top-1 0.0% -> 0.0%", quiet)
        self.assertIn("@ 5000-7500 n=2500 mean d -0.0240 (sum -60 nats) top-1 0.0% -> 0.0%", quiet)
        self.assertFalse(any(l.startswith("@ 2500-5000") for l in quiet), quiet)
        self.assertFalse(any(l.startswith("@ 7500-10000") for l in quiet), quiet)
        every = lines(run(self.a, self.b, "--band", "2500", "--all"))
        self.assertIn("bands of 2500:", every)
        self.assertIn("@ 2500-5000 n=2499 mean d +0.0000 (sum +0 nats) top-1 0.0% -> 0.0%", every)
        self.assertIn("@ 7500-10000 n=2500 mean d +0.0000 (sum +0 nats) top-1 0.0% -> 0.0%", every)

    def test_two_sides(self):
        out = run(self.a, self.b)
        self.assertIn("up 1000 (mean +0.5000), down 1000 (mean -0.0600), equal 7999", out.stdout)

    def test_the_default_band_is_50000(self):
        out = run(self.a, self.b)
        self.assertIn("bands of 50000", out.stdout)
        self.assertIn("@      0-50000", out.stdout)

    def test_refuses_files_whose_token_ids_differ(self):
        c = os.path.join(self.d, "other.corpus-x.bin")
        write(c, [-1.0] * 10000, [1] * 10000, ids=range(1, 10001))
        out = run(self.a, c)
        self.assertEqual(out.returncode, 1)
        self.assertIn("refusing", out.stderr)


if __name__ == "__main__":
    unittest.main()
