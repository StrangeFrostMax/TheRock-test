"""Run the convolution kernels on the host, and prove the harness can fail them.

`tests/kernel_emul_check.cpp` compiles the literal kernel bodies for the CPU (the stub HIP runtime
in `tests/hip_stub` gives it `threadIdx`, `blockIdx`, `__syncthreads()` and a flat LDS buffer), runs
one `std::thread` per lane, and compares the results against references written from the definition
of a convolution. That is the only place in this repository where the device code *executes*.

It is not a GPU. There is no wavefront, no LDS banking, no instruction scheduler, and the barrier is
stronger than the hardware's; a race that only a wavefront could lose will not appear here. What it
can prove is that the kernels compute the right numbers for the shapes below, that they stay inside
the LDS they asked for, and -- under ThreadSanitizer -- that the double-buffered hand-off does not
have two threads touching one buffer.

Passing that is only worth something if the harness can fail, so three mutations below are applied
to a *copy* of `compat/rocmlite/` and the run must then report exactly the failures they cause.

Skipped when no host C++ compiler is present.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COMPAT = ROOT / "compat"
HIP_STUB = HERE / "hip_stub"
SOURCE = HERE / "kernel_emul_check.cpp"

#: The emulator's own defines. `__HIPCC__` is what selects the device path inside conv.hpp; without
#: it the file compiles the host algorithms instead and the test would grade the wrong code.
EMUL_FLAGS = ("-DRLL_HIP_EMULATE", "-D__HIPCC__", "-pthread")


def compiler() -> str | None:
    return shutil.which("g++") or shutil.which("c++")


def _compile(binary: Path, includes: list, extra: tuple = (), source: Path = SOURCE,
             optimize: str = "-O2") -> subprocess.CompletedProcess:
    cmd = [compiler(), "-std=c++17", optimize, "-Wall", "-Wextra", "-Werror",
           *EMUL_FLAGS, *extra, *[f"-I{i}" for i in includes], str(source), "-o", str(binary)]
    return subprocess.run(cmd, capture_output=True, text=True)


def _counts(stdout: str) -> tuple[int, int]:
    match = re.search(r"(PASSED|FAILED): (\d+) checks, (\d+) failures", stdout)
    if not match:
        return -1, -1
    return int(match.group(2)), int(match.group(3))


class KernelEmulationTests(unittest.TestCase):
    """The kernels, executed. Named "emulated" everywhere, because that is what it is."""

    @classmethod
    def setUpClass(cls):
        if not compiler():
            raise unittest.SkipTest("no host C++ compiler (g++) available")

    def _run(self, includes: list, extra: tuple = ()) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "emul"
            build = _compile(binary, includes, extra)
            self.assertEqual(build.returncode, 0, f"compile failed:\n{build.stderr}")
            return subprocess.run([str(binary)], capture_output=True, text=True, timeout=1800)

    def _mutant(self, needle: str, replacement: str) -> tuple[int, int, str]:
        """Patch a copy of compat/rocmlite, then build and run the emulator against it."""
        with tempfile.TemporaryDirectory() as tmp:
            compat = Path(tmp) / "compat"
            shutil.copytree(COMPAT, compat)
            target = compat / "rocmlite" / "conv.hpp"
            text = target.read_text()
            self.assertGreaterEqual(text.count(needle), 1, f"the mutation site is gone: {needle!r}")
            target.write_text(text.replace(needle, replacement))
            binary = Path(tmp) / "emul"
            build = _compile(binary, [HIP_STUB, compat])
            self.assertEqual(build.returncode, 0, f"compile failed:\n{build.stderr}")
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=1800)
            return (*_counts(run.stdout), run.stdout + run.stderr)

    def _mutant_case(self, needle: str, replacement: str) -> tuple[int, int, str]:
        """Patch a copy of the harness's own case list, then build and run it."""
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "kernel_emul_check.cpp"
            text = SOURCE.read_text()
            self.assertGreaterEqual(text.count(needle), 1, f"the case is gone: {needle!r}")
            source.write_text(text.replace(needle, replacement))
            binary = Path(tmp) / "emul"
            build = _compile(binary, [HIP_STUB, COMPAT], source=source)
            self.assertEqual(build.returncode, 0, f"compile failed:\n{build.stderr}")
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=1800)
            return (*_counts(run.stdout), run.stdout + run.stderr)

    def test_the_kernels_execute_and_match_the_reference(self):
        """Forward, fp16, dgrad and wgrad, on every shape the harness lists, both wave sizes.

        The tolerance is absolute at 1e-4 against a double-precision reference: the cases stay in
        the range where a float32 accumulation over a few dozen terms is that close.
        """
        run = self._run([HIP_STUB, COMPAT])
        checks, failures = _counts(run.stdout)
        self.assertGreaterEqual(checks, 130, f"the harness ran too little:\n{run.stdout}")
        self.assertEqual(failures, 0, run.stdout)
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_the_lds_request_is_what_the_kernel_touches(self):
        """`plan.shared` is a promise to the driver, and this is the only place it can be checked.

        On hardware a kernel that indexes past its dynamic LDS scribbles on the next resident
        block's memory, silently. The harness poisons the stub's whole LDS buffer, runs, and fails
        if anything past the requested size changed -- for the fp32 kernels at `plan.shared` and
        for the fp16 kernel at `plan.shared16`.
        """
        run = self._run([HIP_STUB, COMPAT])
        self.assertNotIn("LDS overrun", run.stdout, run.stdout)
        self.assertIn("fp16 LDS overrun", SOURCE.read_text(),
                      "the fp16 side of the check was dropped")

        # And the check is live: one float staged past the request must fail it.
        checks, failures, output = self._mutant(
            "    rllConvStageFwd(params, g, t, grp, mBase, nBase, 0, in, filt, rllConvBufA(lds, t, 0),\n"
            "                    rllConvBufB(lds, t, 0), tid);\n    __syncthreads();",
            "    rllConvStageFwd(params, g, t, grp, mBase, nBase, 0, in, filt, rllConvBufA(lds, t, 0),\n"
            "                    rllConvBufB(lds, t, 0), tid);\n    __syncthreads();\n"
            "    if(tid == 0)\n"
            "        lds[2 * (t.bm * (t.bk + 1) + t.bk * (t.bn + 1))] = 0.0f;",
        )
        self.assertGreater(failures, 0, "a write past the plan's LDS request went unnoticed")
        self.assertGreater(checks, 0, output)
        self.assertIn("LDS overrun", output)

    def test_a_read_of_unstaged_lds_shouts(self):
        """The LDS is filled before the run, so an operand the stage never wrote is not a small number.

        Mutation: the A staging loop stops one element short, so the MAC multiplies an unstaged
        slot. The partner in the other tile is a real value there, so the result is off by ~1e30 and
        the numeric checks fail -- the poison is not decorative.

        The limit of this, which the harness comment states and `docs/conv.md` repeats: a slot the
        stage forgot to *zero* pairs with a zero the B staging did write, and 1e30 * 0 stays 0. That
        hole is not closable by a poison value.
        """
        checks, failures, output = self._mutant(
            "    for(int idx = tid; idx < t.bm * t.bk; idx += 256)",
            "    for(int idx = tid; idx < t.bm * t.bk - 1; idx += 256)",
        )
        self.assertGreater(checks, 0, output)
        self.assertGreater(failures, 0, "an operand read from unstaged LDS changed nothing")
        self.assertIn("e+30", output, "the unstaged operand did not come back as the poison")

    def test_the_epilogue_paths_are_exercised(self):
        """Bias is indexed by the *global* output channel; regressing that is invisible without groups.

        Mutation: the kernel reads `bias[ko]` with `ko` the within-group channel. On the grouped
        case that is a different bias, so exactly one check must fail -- and on an ungrouped case it
        would not, which is why the harness carries a grouped bias+relu case.
        """
        checks, failures, output = self._mutant(
            "const float b = has_bias ? bias[grp * g.k_per_group + ko] : 0.0f;",
            "const float b = has_bias ? bias[ko] : 0.0f;",
        )
        self.assertGreater(checks, 0, output)
        self.assertEqual(failures, 1, output)
        self.assertIn("groups = 2, bias + relu", output)

    def test_a_removed_barrier_changes_the_answer(self):
        """The double-buffered schedule rests on the barrier between staging and multiplying.

        Mutation: drop it. The emulator's threads then race and the numbers come out wrong, which is
        how a wrong schedule is supposed to announce itself -- on hardware the same removal is a race
        that may or may not be lost.
        """
        checks, failures, output = self._mutant(
            "        __syncthreads();\n        cur ^= 1;",
            "        cur ^= 1;",
        )
        self.assertGreater(failures, 0, "removing the barrier between the two buffers changed nothing")
        self.assertGreater(checks, 0, output)
        self.assertIn("FAIL", output)

    def test_the_schedule_is_race_free_under_thread_sanitizer(self):
        """ThreadSanitizer over the emulated grid: no thread touches a buffer another is using.

        ThreadSanitizer's own start-up fails on some kernels/sandboxes (`unexpected memory mapping`)
        without running anything, so an environment failure is skipped rather than reported as a
        defect -- but a reported race is a failure.
        """
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "emul_tsan"
            build = _compile(binary, [HIP_STUB, COMPAT], ("-fsanitize=thread", "-O1", "-g"))
            if build.returncode != 0:
                self.skipTest(f"no ThreadSanitizer available: {build.stderr.splitlines()[:2]}")
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=1800)
            output = run.stdout + run.stderr
            if "unexpected memory mapping" in output or "FATAL: ThreadSanitizer" in output:
                self.skipTest("ThreadSanitizer cannot start in this environment")
            self.assertNotIn("data race", output, output)
            checks, failures = _counts(run.stdout)
            self.assertGreaterEqual(checks, 130, output)
            self.assertEqual(failures, 0, output)

    def test_a_case_that_never_reaches_a_kernel_is_a_failure(self):
        """The harness had two silent skips: an invalid shape, and a refused plan.

        Both `return`ed, so a case could sit in the list looking like coverage while never running
        -- and three of mine did, including a "depthwise" case with C=4 and K=8. Mutation: make a
        case's K indivisible by its groups, which the shape check rejects.
        """
        checks, failures, output = self._mutant_case(
            '{mk(1, 8, 8, 8, 8, 1, 1, 0, 1, 1), "1x1"}',
            '{mk(1, 8, 8, 8, 7, 1, 1, 0, 1, 2), "1x1"}',
        )
        self.assertGreater(checks, 0, output)
        self.assertGreater(failures, 0, "a case with an impossible shape was skipped silently")
        self.assertIn("is a valid problem", output)

    def test_the_references_do_not_call_the_code_under_test(self):
        """A reference that used `rllConvInputIndex` would agree with a bug in it.

        That is not hypothetical here: the first version of this harness reported five kernel
        failures that were its own layout-blind comparisons, and the index helpers were the shared
        opinion of both sides. The references below the marker must stand on their own arithmetic.
        """
        text = SOURCE.read_text()
        start = text.index("independent references")
        end = text.index("the LDS is a promise")
        references = text[start:end]
        self.assertGreater(len(references), 1500, "the reference section came back too small")
        for leaked in ("rllConvInputIndex", "rllConvOutIndex", "rllConvFilterIndex",
                       "rllConvFilterNchwToNhwc", "rllConvShape", "rllConvForward", "ConvGemmShape"):
            self.assertNotIn(leaked, references,
                             f"a reference uses {leaked}, so it shares the kernel's opinion")
        self.assertIn("double", references, "the references are not in double precision")


if __name__ == "__main__":
    unittest.main()
