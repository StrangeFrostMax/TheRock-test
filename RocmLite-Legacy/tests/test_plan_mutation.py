"""Mutation tests for the launch plan: prove `conv_plan_check` fails when the plan lies.

`tests/conv_plan_check.cpp` passing is only worth something if it can fail. This file edits the
header into three broken versions -- the kind of breakage that would otherwise be found by a GPU
producing a tensor with a garbage row in it -- and requires the check to catch each one.

Every mutation is the same realistic defect: a grid that is one block short because the division
truncates instead of rounding up. That leaves whole output rows (or channels, or filter elements)
unwritten -- a tensor with garbage in it, from a kernel that returned success. The plan's shapes in
`conv_plan_check.cpp` are chosen not to divide evenly precisely so this is visible.

The other half of the divergence story -- a *kernel* walking a different tile than the grid -- is
guarded by `tests/test_kernel_static.py`, which refuses a kernel that takes no tile or recomputes
one; a tile mismatch inside the plan would be self-consistent and is not this file's subject.

Each is applied to a temporary copy of the header. The real header is never modified.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COMPAT = ROOT / "compat"
CONV = COMPAT / "rocmlite" / "conv.hpp"


def compiler() -> str | None:
    return shutil.which("g++") or shutil.which("c++")


#: (name, old text, new text). Each rewrites one line of `rllConvPlanPass`.
MUTATIONS = [
    (
        "forward grid truncates instead of rounding up",
        "plan->gridY = static_cast<unsigned>((mTotal + plan->t.bm - 1) / plan->t.bm);",
        "plan->gridY = static_cast<unsigned>(mTotal / plan->t.bm);",
    ),
    (
        "dgrad grid truncates instead of rounding up",
        "plan->gridY = static_cast<unsigned>((inPixels + plan->t.bm - 1) / plan->t.bm);",
        "plan->gridY = static_cast<unsigned>(inPixels / plan->t.bm);",
    ),
    (
        "wgrad grid truncates instead of rounding up",
        "plan->gridX = static_cast<unsigned>((nWidth + plan->t.bn - 1) / plan->t.bn);",
        "plan->gridX = static_cast<unsigned>(nWidth / plan->t.bn);",
    ),
    (
        "forward column grid truncates",
        "plan->gridX = static_cast<unsigned>((plan->g.k_per_group + plan->t.bn - 1) / plan->t.bn);",
        "plan->gridX = static_cast<unsigned>(plan->g.k_per_group / plan->t.bn);",
    ),
]


class PlanMutationTests(unittest.TestCase):
    def setUp(self):
        if not compiler():
            self.skipTest("no host C++ compiler (g++) available")
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _build_and_run(self, conv_text: str) -> subprocess.CompletedProcess:
        compat = self.work / "compat" / "rocmlite"
        compat.mkdir(parents=True, exist_ok=True)
        (compat / "conv.hpp").write_text(conv_text)
        shutil.copy2(COMPAT / "rocmlite" / "numeric.hpp", compat / "numeric.hpp")
        # the shim every header reaches for: `numeric.hpp` includes it, so a copy of one header
        # outside its directory needs a copy of this too
        shutil.copy2(COMPAT / "rocmlite" / "portable.hpp", compat / "portable.hpp")
        binary = self.work / "plan_check"
        build = subprocess.run(
            [compiler(), "-std=c++17", "-O2", f"-I{self.work / 'compat'}",
             str(HERE / "conv_plan_check.cpp"), "-o", str(binary)],
            capture_output=True, text=True,
        )
        self.assertEqual(build.returncode, 0, build.stderr)
        return subprocess.run([str(binary)], capture_output=True, text=True)

    def test_the_unmutated_plan_passes(self):
        run = self._build_and_run(CONV.read_text())
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertIn("PASSED", run.stdout)

    def test_every_mutation_is_caught(self):
        original = CONV.read_text()
        for name, old, new in MUTATIONS:
            with self.subTest(mutation=name):
                self.assertIn(old, original, f"the mutation anchor moved: {name}")
                run = self._build_and_run(original.replace(old, new, 1))
                self.assertNotEqual(run.returncode, 0,
                                    f"the plan check passed a broken plan: {name}")
                self.assertIn("FAIL ", run.stdout, "a failure must name what failed")
                self.assertIn("FAILED", run.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
