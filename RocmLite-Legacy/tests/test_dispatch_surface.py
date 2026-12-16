"""The dispatch-surface check, and the four defects it exists to catch.

`tools/dispatch_surface.py` compares what the fallback's sources *mention* against what
`data/rocblaslt-abi.json` *declares*, and the reason it earns a test of its own is that its whole
value is in failing. So each check here plants a defect in a temporary copy of the sources and
requires the tool to name it:

  * a field read the pin does not declare;
  * a `case` label from the wrong enum -- the historical bug, where `HIPBLASLT_EPILOGUE_*` labels
    sat in a switch over a `rocblaslt_epilogue` field;
  * a `case` for a constant no recorded enum defines;
  * a switch that declines values with no `default:` to decline them in.

The last test is the one that keeps the tool honest in the other direction: a build macro whose
name happens to start with an ABI prefix (`ROCBLASLT_NONWMMA_VERBOSE`) must be ignored, or the
check cries wolf on the real tree and gets deleted by the first person who runs it.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TOOL = ROOT / "tools" / "dispatch_surface.py"
POLICY = ROOT / "runtime" / "non_wmma_policy.hpp"
ABI = ROOT / "data" / "rocblaslt-abi.json"


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOL), *args],
                          capture_output=True, text=True, cwd=ROOT)


class DispatchSurfaceTests(unittest.TestCase):
    def test_the_tree_is_consistent_with_the_recorded_abi(self) -> None:
        result = run("--check")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("dispatch surface: OK", result.stdout)

    def test_the_report_names_the_switches_and_their_declines(self) -> None:
        result = run("--report")
        self.assertEqual(result.returncode, 0, result.stderr)
        text = result.stdout
        # The epilogue switch is the one with a history, so it must be resolved to its real type.
        self.assertIn("switch(in)  -> rocblaslt_epilogue", text)
        self.assertIn("switch(matD->batch_mode)  -> hipblasLtBatchMode_t", text)
        # ...and the values it declines must be listed, not summarised away.
        self.assertIn("declined: ROCBLASLT_EPILOGUE_DGELU", text)
        self.assertIn("declined: HIPBLASLT_ORDER_COL16_4R32", text)

    def _mutated(self, old: str, new: str) -> Path:
        """A copy of the policy header with one substring replaced, in a temp dir."""
        tmp = Path(tempfile.mkdtemp(prefix="dispatch-surface-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        text = POLICY.read_text(encoding="utf-8")
        self.assertIn(old, text, "the mutation target moved; update this test")
        target = tmp / POLICY.name
        target.write_text(text.replace(old, new, 1), encoding="utf-8")
        return target

    def test_a_field_the_pin_does_not_declare_is_named(self) -> None:
        mutated = self._mutated("matD->batch_offset", "matD->batch_offsets")
        result = run("--check", "--source", str(mutated))
        self.assertEqual(result.returncode, 1)
        self.assertIn("batch_offsets", result.stderr)
        self.assertIn("does not declare", result.stderr)

    def test_a_case_label_from_the_wrong_enum_is_named(self) -> None:
        """The bug this whole tool exists for: right-looking label, wrong enum family."""
        mutated = self._mutated(
            "case ROCBLASLT_EPILOGUE_GELU:",
            "case HIPBLASLT_EPILOGUE_GELU:")
        result = run("--check", "--source", str(mutated))
        self.assertEqual(result.returncode, 1)
        self.assertIn("HIPBLASLT_EPILOGUE_GELU", result.stderr)
        self.assertIn("hipblasLtEpilogue_t", result.stderr)
        self.assertIn("rocblaslt_epilogue", result.stderr)

    def test_a_case_for_a_constant_no_enum_defines_is_named(self) -> None:
        mutated = self._mutated(
            "case ROCBLASLT_EPILOGUE_GELU:",
            "case ROCBLASLT_EPILOGUE_GELU_NOWITHBIAS:")
        result = run("--check", "--source", str(mutated))
        self.assertEqual(result.returncode, 1)
        self.assertIn("ROCBLASLT_EPILOGUE_GELU_NOWITHBIAS", result.stderr)

    def test_a_switch_that_declines_nothing_is_named(self) -> None:
        """With no `default:`, a value the pin declares reaches no case and no refusal."""
        # Turn the `default:` into one more case label: the switch now covers nine values and
        # declines the other sixteen nowhere. Also a compile error if it were built, which is the
        # point -- the tool has to see the *shape* of the switch, not a valid translation unit.
        mutated = self._mutated(
            "    default:\n        // Auxiliary outputs",
            "    case ROCBLASLT_EPILOGUE_CLAMP_EXT:\n        // Auxiliary outputs")
        result = run("--check", "--source", str(mutated))
        self.assertEqual(result.returncode, 1)
        self.assertIn("no `default:`", result.stderr)

    def test_a_build_macro_that_shares_an_abi_prefix_is_ignored(self) -> None:
        """`ROCBLASLT_NONWMMA_VERBOSE` is an env-var macro, not an enum value."""
        text = (ROOT / "runtime" / "non_wmma_dispatch.cpp").read_text(encoding="utf-8")
        self.assertIn("ROCBLASLT_NONWMMA_VERBOSE", text)
        result = run("--check")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("NONWMMA_VERBOSE", result.stderr)

    def test_a_missing_source_is_an_error_not_a_pass(self) -> None:
        result = run("--check", "--source", str(ROOT / "runtime" / "nope.hpp"))
        self.assertEqual(result.returncode, 2)
        self.assertIn("missing source", result.stderr)

    def test_the_transcript_it_reads_is_the_checked_in_one(self) -> None:
        self.assertTrue(ABI.is_file(), "the recorded ABI is missing")
        result = run("--check")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("field(s)", result.stdout)


if __name__ == "__main__":
    unittest.main()
