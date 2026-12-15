"""The fused dequantise-and-multiply operator: executed on the host, and shown to be catchable.

`runtime/gguf_gemm.hpp` is the one kernel in this edition that exists because of the *format*
rather than the ISA: no card in scope can multiply a 4-bit number, so the only real choice is
what the weights are unpacked into before the multiply. That choice is the rung, and this file
tests the ladder three ways:

  * the checks in `gguf_gemm_check.cpp` run and pass, with and without the opt-in Q4_K decode;
  * the documented ladder in `docs/arch-ladder.md` names every rung that executes, so a doc
    cannot describe a path nothing runs;
  * two mutations of the shipped header -- a swapped nibble order and a dropped block scale --
    each make the run fail, and fail at the check that names the thing they broke. Without that
    last part a green run only proves the arithmetic and the reference agree on this input.

Skipped when no host C++ compiler is present.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNTIME = ROOT / "runtime"
HEADER = RUNTIME / "gguf_gemm.hpp"
SOURCE = HERE / "gguf_gemm_check.cpp"

sys.path.insert(0, str(ROOT / "tools"))

import sdk_plan  # noqa: E402


def compiler() -> str | None:
    return shutil.which("g++") or shutil.which("c++")


def _build(binary: Path, flags: tuple = (), include: Path | None = None) -> subprocess.CompletedProcess:
    cmd = [compiler(), "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
           f"-I{include or RUNTIME}", *flags, str(SOURCE), "-o", str(binary)]
    return subprocess.run(cmd, capture_output=True, text=True)


class GgufOperatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not compiler():
            raise unittest.SkipTest("no host C++ compiler (g++) available")

    def _run(self, flags: tuple = (), include: Path | None = None) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "check"
            build = _build(binary, flags, include)
            self.assertEqual(build.returncode, 0, f"compile failed:\n{build.stderr}")
            return subprocess.run([str(binary)], capture_output=True, text=True,
                                  env={**os.environ, "ROCMLITE_CHECK_NAMES": "1"})

    def test_every_rung_passes(self) -> None:
        run = self._run()
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("PASSED", run.stdout)
        self.assertIn("0 failures", run.stdout)

    def test_the_q4k_decode_is_exercised_when_opted_in(self) -> None:
        run = self._run(("-DRLL_GGUF_EXPERIMENTAL_Q4K=1",))
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        names = [l[len("CHECK "):] for l in run.stdout.splitlines() if l.startswith("CHECK ")]
        self.assertTrue(any("Q4_K" in n for n in names), names)
        # Off by default: without the define there must be nothing claiming to have checked it.
        default = self._run()
        self.assertNotIn("Q4_K", default.stdout)

    def test_the_ladder_in_the_docs_is_the_ladder_that_runs(self) -> None:
        """A rung name in the plan and in the header must be a check that executes."""
        doc = (ROOT / "docs" / "arch-ladder.md").read_text(encoding="utf-8")
        for rung in sdk_plan.QUANTISED_RUNG_DOC:
            if rung != "unknown":
                self.assertIn(rung, doc, f"docs/arch-ladder.md does not mention rung {rung}")
        for fmt in ("Q4_0", "Q8_0", "Q4_K"):
            self.assertIn(fmt, doc, f"docs/arch-ladder.md does not mention {fmt}")

        names = [l[len("CHECK "):] for l in self._run().stdout.splitlines()
                 if l.startswith("CHECK ")]
        for rung, index in (("Q4_0", 0), ("Q4_0", 1), ("Q4_0", 2),
                            ("Q8_0", 0), ("Q8_0", 1), ("Q8_0", 2)):
            needle = f"{rung} rung {index}"
            self.assertTrue(any(n.startswith(needle) for n in names), f"no executing check for {needle}")

    def test_the_rung_names_match_the_capability_table(self) -> None:
        names = {l[len("CHECK "):] for l in self._run().stdout.splitlines() if l.startswith("CHECK ")}
        for target, rung in (("gfx1031", "I8"), ("gfx906", "I8"), ("gfx803", "FMA")):
            self.assertIn(rung, sdk_plan.QUANTISED_RUNG_DOC, target)
        # The header exposes the same decision as a function of two booleans; the checks above
        # pin its order, and this pins that the names exist at all.
        header = HEADER.read_text(encoding="utf-8")
        for rung in ("FMA", "F16", "I8"):
            self.assertIn(f"RLL_GGUF_RUNG_{rung}", header)
        self.assertTrue(any("rung choice" in n for n in names), names)

    def test_a_swapped_nibble_order_fails_the_decode_check(self) -> None:
        """A mutation on the shipped header, at a needle that has to be there."""
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Path(tmp) / "runtime"
            shutil.copytree(RUNTIME, runtime)
            target = runtime / "gguf_gemm.hpp"
            text = target.read_text(encoding="utf-8")
            needle = (
                "        out[j]             = d * static_cast<float>(static_cast<int>(b.qs[j] & 0x0Fu) - 8);\n"
                "        out[j + RLL_QK4_0 / 2] = d * static_cast<float>(static_cast<int>(b.qs[j] >> 4) - 8);"
            )
            self.assertEqual(text.count(needle), 1, "the mutation site moved")
            mutated = needle.replace("qs[j] & 0x0Fu", "qs[j] >> 4").replace(
                "static_cast<int>(b.qs[j] >> 4) - 8", "static_cast<int>(b.qs[j] & 0x0Fu) - 8")
            target.write_text(text.replace(needle, mutated), encoding="utf-8")
            binary = Path(tmp) / "mutant"
            build = _build(binary, include=runtime)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0, "the mutant passed: the decode is not checked")
            self.assertIn("low nibble is element j", run.stdout)

    def test_a_dropped_block_scale_fails_the_i8_rung(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Path(tmp) / "runtime"
            shutil.copytree(RUNTIME, runtime)
            target = runtime / "gguf_gemm.hpp"
            text = target.read_text(encoding="utf-8")
            needle = (
                "        for(int k = 0; k < RLL_QK8_0; k += 4)\n"
                "            acc = rllGgufSdot4(rllGgufPack4(b.qs, k), rllGgufPack4(qx, k), acc);\n"
                "        return static_cast<float>(acc) * d * sx;"
            )
            self.assertEqual(text.count(needle), 1, "the mutation site moved")
            # Halve the scale rather than drop it: dropping it leaves `sx` unused, which -Werror
            # turns into a compile failure -- a mutant that never runs proves nothing.
            target.write_text(text.replace(needle, needle.replace("* d * sx", "* d * (sx * 0.5f)")),
                              encoding="utf-8")
            binary = Path(tmp) / "mutant"
            build = _build(binary, include=runtime)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0, "the mutant passed: rung 2's scale is unchecked")
            self.assertIn("Q8_0 rung 2", run.stdout)

    def test_the_header_is_ascii(self) -> None:
        HEADER.read_bytes().decode("ascii")


if __name__ == "__main__":
    unittest.main(verbosity=2)
