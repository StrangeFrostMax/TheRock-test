"""Compile and run the C++ fallback checks (the only executed code in this project).

compat/rocmlite/{numeric,sparse24}.hpp are plain C++ and wmma.hpp has a host mode, so g++
can verify the arithmetic and the tile algorithm against independent references. That makes
these checks real evidence, unlike everything else in the repo, which is either structural or
awaiting a GPU.

Skipped when no host C++ compiler is present.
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

CASES = (
    # (source, extra flags, what it verifies)
    ("numeric_check.cpp", [], "fp8/bf16/double-float/2:4 codecs vs independent references"),
    ("wmma_check.cpp", ["-DROCMLITE_WMMA_HOST_MODE"], "WMMA-over-VALU tile algorithm vs a reference GEMM"),
    ("kernel_model_check.cpp", ["-I", str(ROOT / "runtime")], "fp16 dot2 and int8/int4 dot models, with mutation checks"),
    ("gguf_gemm_check.cpp", ["-I", str(ROOT / "runtime")], "fused dequant GEMM: three rungs, each inside its own bound"),
    ("packed_int_check.cpp", ["-I", str(ROOT / "runtime")], "the 580's integer engine: binary, 2-bit, 4-bit, int8, SAD"),
    ("polaris_gemv_check.cpp", ["-I", str(ROOT / "compat" / "rocmlite")],
     "the gfx803 quantised matvec: fp16 scales, both weight layouts, the row, the SAD retrieval kernel"),
    ("polaris_tile_check.cpp", ["-I", str(ROOT / "compat" / "rocmlite")],
     "the gfx803 eight-row tile: against a double GEMM and against the matvec, both layouts"),
    ("polaris_lds_check.cpp", ["-I", str(ROOT / "compat" / "rocmlite")],
     "the reduction tree and the LDS bank arithmetic: both modelled on the host, both executed"),
    ("polaris_wgtile_check.cpp", ["-I", str(ROOT / "compat" / "rocmlite")],
     "the workgroup tile that spans waves: 32 rows, one accumulator per lane, a cross-wave reduction"),
    ("kv_lru_check.cpp", ["-I", str(ROOT / "compat" / "rocmlite")],
     "the paged-KV directory: LRU against an ordered-list reference, the arithmetic, and a prefetch plan"),
    ("attention_check.cpp", ["-DROCMLITE_ATTENTION_HOST"],
     "every attention variant against a double-precision reference"),
    ("attention_tile_check.cpp", ["-DROCMLITE_ATTENTION_HOST"],
     "tiled attention (K/V staged in LDS) against the untiled kernel that ships, plus its read counts"),
    ("conv_check.cpp", ["-DROCMLITE_CONV_HOST"],
     "implicit-GEMM convolution (no MIOpen) against a direct double reference, with mutations"),
    ("conv_plan_check.cpp", [],
     "the launch plan: grid coverage, LDS request, refusals, and the wave table"),
    ("navi_gemv_check.cpp", ["-I", str(ROOT / "compat")],
     "the 6700 XT's wave32 matvec: both lane mappings, the 5-step tree, the int4 rung and its bound"),
    ("policy_check.cpp", ["-I", str(HERE / "rocblaslt_stub"), "-I", str(ROOT / "runtime")],
     "the dispatcher's descriptor decisions, against the recorded rocBLASLt ABI"),
    ("gemm_emul_check.cpp", ["-DRLL_HIP_EMULATE", "-D__HIPCC__", "-I", str(HERE / "hip_stub"),
                             "-I", str(HERE / "rocblaslt_stub"), "-I", str(ROOT / "runtime"),
                             "-Wno-unknown-pragmas", "-pthread"],
     "the fallback's GEMM kernel executed on the host: both output orders, epilogues, partial tiles"),
)


def compiler() -> str | None:
    return shutil.which("g++") or shutil.which("c++")


class FallbackCompileTests(unittest.TestCase):
    def setUp(self):
        if not compiler():
            self.skipTest("no host C++ compiler (g++) available")

    def _build_and_run(self, source: str, flags: list) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "check"
            cmd = [compiler(), "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                   f"-I{COMPAT}", *flags, str(HERE / source), "-o", str(binary)]
            build = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, f"compile failed:\n{build.stderr}")
            return subprocess.run([str(binary)], capture_output=True, text=True)

    def test_device_code_parses(self):
        """The kernels are inside `#if defined(__HIPCC__)`, so every other test preprocesses them
        away and a typo there costs a GPU session to find. `device_syntax_check.cpp` defines just
        enough HIP to parse them -- not to run them -- and this compiles it with `-fsyntax-only`.

        This proves the device code is syntactically valid and that the names it uses exist. It
        proves nothing about what the kernels do.
        """
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [compiler(), "-std=c++17", "-fsyntax-only", f"-I{HERE / 'hip_stub'}", f"-I{COMPAT}",
                   str(HERE / "device_syntax_check.cpp")]
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)

    def test_the_launch_path_type_checks(self):
        """The convolution's HIP entry point, parsed against a stub API.

        `runtime/conv_launch.cpp` cannot be built without hipcc, and it is the one file where a
        mistake is a wrong argument: a grid sized for one tile and a kernel walking another, or a
        parameter list that no longer matches the kernel's. `tests/hip_stub` provides just enough
        HIP for the compiler to check both, with `RLL_CONV_LAUNCH` expanding to a plain call so the
        argument list is type-checked against the real signature.

        It proves the argument lists agree. It proves nothing about what the kernel computes, and
        nothing at all about the launch succeeding.
        """
        for source in (ROOT / "runtime" / "conv_launch.cpp", ROOT / "verify" / "gate2_conv.cpp"):
            with self.subTest(source=source.name):
                cmd = [compiler(), "-std=c++17", "-fsyntax-only", "-Wall", "-Wextra",
                       "-Werror", "-D__HIPCC__", "-DRLL_CONV_LAUNCH_HOST_CHECK",
                       f"-I{HERE / 'hip_stub'}", f"-I{COMPAT}", f"-I{ROOT / 'runtime'}",
                       str(source)]
                run = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)

    def test_the_dispatcher_compiles_and_runs(self):
        """`runtime/non_wmma_dispatch.cpp` against the two stand-ins: the recorded rocBLASLt ABI and
        the stub HIP runtime.

        This is the translation unit that could not be compiled in any earlier round -- it needs the
        library's own headers -- so its three `// ADAPT` blocks had never met a compiler. Now they
        have, and the binary runs: the reject paths, the counters, and one 1x1xK problem end to end
        with the stub reporting a gfx1031, which is what catches a wrong kernel argument or a flag
        derived from the wrong convention.

        It proves the file compiles and that its decisions and plumbing are right. It proves nothing
        about hipcc accepting it (gate 0's compile step is that) and nothing about a GPU.
        """
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "dispatch_check"
            cmd = [compiler(), "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                   "-D__HIPCC__", "-DRLL_HIP_EMULATE", "-DRLL_HIP_STATIC_SHARED",
                   "-DRLL_NONWMMA_LAUNCH_HOST_CHECK", "-Wno-unknown-pragmas",
                   f"-I{HERE / 'hip_stub'}", f"-I{HERE / 'rocblaslt_stub'}",
                   f"-I{ROOT / 'runtime'}",
                   str(HERE / "dispatch_check.cpp"), str(ROOT / "runtime" / "non_wmma_dispatch.cpp"),
                   "-o", str(binary), "-pthread"]
            build = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("PASSED", run.stdout)
            count = int(run.stdout.strip().split(":")[1].split()[0])
            self.assertGreaterEqual(count, 50, "the dispatcher check lost checks")

    def test_all_checks_pass(self):
        for source, flags, what in CASES:
            with self.subTest(source=source):
                run = self._build_and_run(source, flags)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertIn("PASSED", run.stdout)
                self.assertIn("0 failures", run.stdout)
                self.assertNotIn("FAIL ", run.stdout, what)

    def test_checks_are_not_vacuous(self):
        """A sanity floor: a suite that stops asserting should not quietly 'pass'."""
        run = self._build_and_run("numeric_check.cpp", [])
        count = int(run.stdout.strip().split(":")[1].split()[0])
        self.assertGreaterEqual(count, 700, "numeric suite lost most of its checks")
        run = self._build_and_run("wmma_check.cpp", ["-DROCMLITE_WMMA_HOST_MODE"])
        count = int(run.stdout.strip().split(":")[1].split()[0])
        self.assertGreaterEqual(count, 6, "wmma suite lost checks")
        run = self._build_and_run("kernel_model_check.cpp", ["-I", str(ROOT / "runtime")])
        count = int(run.stdout.strip().split(":")[1].split()[0])
        self.assertGreaterEqual(count, 25, "kernel model suite lost checks")
        run = self._build_and_run("polaris_gemv_check.cpp", ["-I", str(ROOT / "compat" / "rocmlite")])
        count = int(run.stdout.strip().split(":")[1].split()[0])
        self.assertGreaterEqual(count, 200, "the 580 matvec suite lost checks")
        run = self._build_and_run("polaris_tile_check.cpp", ["-I", str(ROOT / "compat" / "rocmlite")])
        count = int(run.stdout.strip().split(":")[1].split()[0])
        self.assertGreaterEqual(count, 1200, "the 580 tile suite lost checks")
        run = self._build_and_run("polaris_lds_check.cpp", ["-I", str(ROOT / "compat" / "rocmlite")])
        count = int(run.stdout.strip().split(":")[1].split()[0])
        self.assertGreaterEqual(count, 250, "the LDS suite lost checks")
        run = self._build_and_run("attention_check.cpp", ["-DROCMLITE_ATTENTION_HOST"])
        count = int(run.stdout.strip().split(":")[1].split()[0])
        self.assertGreaterEqual(count, 40, "attention suite lost checks")
        run = self._build_and_run("navi_gemv_check.cpp", ["-I", str(ROOT / "compat")])
        count = int(run.stdout.strip().split(":")[1].split()[0])
        self.assertGreaterEqual(count, 350, "the wave32 matvec suite lost checks")
        run = self._build_and_run("policy_check.cpp", ["-I", str(HERE / "rocblaslt_stub"),
                                                       "-I", str(ROOT / "runtime")])
        count = int(run.stdout.strip().split(":")[1].split()[0])
        self.assertGreaterEqual(count, 100, "the policy suite lost checks")
        run = self._build_and_run("gemm_emul_check.cpp",
                                  ["-DRLL_HIP_EMULATE", "-D__HIPCC__", "-I", str(HERE / "hip_stub"),
                                   "-I", str(HERE / "rocblaslt_stub"), "-I", str(ROOT / "runtime"),
                                   "-Wno-unknown-pragmas", "-pthread"])
        count = int(run.stdout.strip().split(":")[1].split()[0])
        self.assertGreaterEqual(count, 50, "the emulated GEMM suite lost checks")

    def test_the_dot_instruction_paths_are_executed_not_just_compiled(self):
        """The `_best` branches are guarded by `__has_builtin`, which is false here.

        A guard whose taken branch never runs anywhere proves nothing -- the header says as much
        ("a guard that is only ever compiled on a machine nobody has is not tested at all"), and
        until now that was true of the int8 and int4 dot paths: the fake-builtin build existed but
        nothing in the suite invoked it. This builds the same source with an independent
        implementation of `sdot4`/`udot4`/`sdot2`/`udot2` substituted for the builtins and runs
        all 45 checks through the instruction paths, so the branch the 6700 XT would take is
        executed on this CPU.
        """
        run = self._build_and_run("packed_int_check.cpp",
                                  ["-I", str(ROOT / "runtime"),
                                   "-DROCMLITE_CHECK_WITH_DOT4", "-DROCMLITE_CHECK_WITH_DOT2"])
        self.assertIn("PASSED", run.stdout)
        self.assertIn("0 failures", run.stdout)
        count = int(run.stdout.strip().split(":")[1].split()[0])
        self.assertGreaterEqual(count, 40, "the packed-int suite lost checks")

    def test_every_documented_attention_capability_has_a_named_check(self):
        """A pass count is not a list of what ran (AMD-Ecosystem/moat, references/validation.md).

        The suite prints each check's name on request, so this asserts that the capabilities
        `docs/attention.md` claims are each exercised by a check that actually executes. Writing
        it found a real gap: GQA and MQA were only checked structurally -- the head-mapping
        function -- and nothing compared a multi-head result against the reference. Both now have
        end-to-end cases, which is why the count went 45 -> 47.
        """
        import os
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "check"
            cmd = [compiler(), "-std=c++17", "-O2", f"-I{COMPAT}",
                   "-DROCMLITE_ATTENTION_HOST", str(HERE / "attention_check.cpp"), "-o",
                   str(binary)]
            build = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True,
                                 env={**os.environ, "ROCMLITE_CHECK_NAMES": "1"})
        names = {line[len("CHECK "):] for line in run.stdout.splitlines()
                 if line.startswith("CHECK ")}
        required = [
            "MHA, no mask", "MHA, causal", "MHA, sliding window", "ALiBi",
            "decode (q_len=1)", "chunked prefill",
            "paged KV with a scrambled block table", "paged KV with a partial last block",
            "GQA numerics", "MQA numerics", "GQA maps each query head",
            "int8 KV, causal", "int4 KV, causal", "int4 low-nibble-first packing",
            "zero point", "custom mask", "fully masked row is zero",
            "large scores stay finite", "mutation: dropping the causal mask",
            "mutation: dropping the scale",
        ]
        missing = [r for r in required if not any(r in n for n in names)]
        self.assertEqual(missing, [], f"capabilities with no executing check: {missing}")

    def test_every_documented_convolution_capability_has_a_named_check(self):
        """Same rule as the attention suite: a count is not a list (docs/gates.md)."""
        import os
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "check"
            cmd = [compiler(), "-std=c++17", "-O2", f"-I{COMPAT}", "-DROCMLITE_CONV_HOST",
                   str(HERE / "conv_check.cpp"), "-o", str(binary)]
            build = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True,
                                 env={**os.environ, "ROCMLITE_CHECK_NAMES": "1"})
        names = {line[len("CHECK "):] for line in run.stdout.splitlines()
                 if line.startswith("CHECK ")}
        required = [
            # fp16 factors, the double-buffered schedule, and the filter conversion
            "fp16 forward runs", "fp16 factors: matches a double reference of the decoded operands",
            "fp16 factors: the error against the originals obeys the 2^-10 bound",
            "fp16 forward handles an odd reduction length",
            "an odd reduction length still matches the decoded reference",
            "double-buffered schedule, 27-step reduction",
            "double-buffered schedule, 72-step reduction",
            "double-buffered schedule, reduction shorter than one K tile",
            "the filter conversion makes the two layouts agree",
            "the register-blocked tile MAC matches a direct sum",
            "the fp16 pair MAC matches a direct sum, odd K tile included",
            "1x1 convolution", "3x3 pad 1", "3x3 stride 2", "3x3 dilation 2",
            "non-square 3x5 filter", "1x7 filter", "7x1 filter", "groups = 2", "depthwise",
            "batch 2", "bias is added per output channel", "ReLU", "padding is zero",
            "int8 conv", "mutation: a transposed filter", "mutation: a clamped border",
            "mutation: ignoring dilation", "mutation: mis-assigning the bias",
            # NHWC and the int8 packing claim
            "NHWC 3x3 pad 1", "NHWC 3x3 stride 2", "NHWC depthwise",
            "NCHW and NHWC compute the same convolution",
            "NHWC: four consecutive reduction steps are four contiguous bytes",
            "NCHW: four consecutive reduction steps are NOT four contiguous bytes",
            # the tile chooser
            "wave64 takes a 128-row tile", "trims the N tile to 16",
            "the wave32 and wave64 tiles agree element for element",
            # backward passes and the adjoint identity
            "dgrad matches the direct reference", "wgrad matches the direct reference",
            "dgrad with stride 2", "NHWC dgrad matches the reference",
            "adjoint identity, stride 1, NCHW", "adjoint identity, stride 2, NHWC",
        ]
        missing = [r for r in required if not any(r in n for n in names)]
        self.assertEqual(missing, [], f"capabilities with no executing check: {missing}")

    def test_convolution_is_clean_under_sanitizers(self):
        """The gather reads caller memory at computed offsets: ASan is the only thing that sees
        an off-by-one in the index arithmetic, since a wrong pixel still produces a number."""
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "check"
            cmd = [compiler(), "-std=c++17", "-O1", "-g", "-fsanitize=address,undefined",
                   f"-I{COMPAT}", "-DROCMLITE_CONV_HOST", str(HERE / "conv_check.cpp"), "-o",
                   str(binary)]
            build = subprocess.run(cmd, capture_output=True, text=True)
            if build.returncode != 0:
                self.skipTest("compiler does not support -fsanitize=address,undefined")
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("PASSED", run.stdout)
            self.assertNotIn("runtime error", run.stderr)

    def test_attention_survives_every_contraction_setting(self):
        """FMA contraction is a build flag, not a property of our source (moat: faults-numerics).

        clang and nvcc both default to `-ffp-contract=fast`, and `fast` lets the backend fuse
        differently in two copies of one expression. The reference here is double precision, so a
        fuse changes the last bits of a float -- the question is whether the documented tolerance
        still holds. It does, under all three settings, and that is measured rather than assumed.
        """
        import subprocess
        for setting in ("off", "on", "fast"):
            with self.subTest(setting=setting):
                with tempfile.TemporaryDirectory() as tmp:
                    binary = Path(tmp) / "check"
                    cmd = [compiler(), "-std=c++17", "-O2", f"-ffp-contract={setting}",
                           f"-I{COMPAT}", "-DROCMLITE_ATTENTION_HOST",
                           str(HERE / "attention_check.cpp"), "-o", str(binary)]
                    build = subprocess.run(cmd, capture_output=True, text=True)
                    if build.returncode != 0:
                        self.skipTest(f"compiler does not accept -ffp-contract={setting}")
                    run = subprocess.run([str(binary)], capture_output=True, text=True)
                self.assertIn("PASSED", run.stdout, run.stdout + run.stderr)

    def test_attention_is_clean_under_sanitizers(self):
        """An out-of-bounds scale read passed 45 checks and only ASan found it: keep a run.

        Both the fp32 and the quantised path dereference caller-supplied buffers, so a build that
        trips ASan or UBSan here is a real defect, not noise.
        """
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "check"
            cmd = [compiler(), "-std=c++17", "-O1", "-g", "-fsanitize=address,undefined",
                   f"-I{COMPAT}", "-DROCMLITE_ATTENTION_HOST",
                   str(HERE / "attention_check.cpp"), "-o", str(binary)]
            build = subprocess.run(cmd, capture_output=True, text=True)
            if build.returncode != 0:
                self.skipTest("compiler does not support -fsanitize=address,undefined")
            run = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("PASSED", run.stdout)
            self.assertNotIn("runtime error", run.stderr)

    def test_headers_are_ascii(self):
        """Cheap guard: a stray non-ASCII byte in a kernel header is a nasty surprise."""
        for path in sorted(COMPAT.rglob("*.hpp")):
            raw = path.read_bytes()
            try:
                raw.decode("ascii")
            except UnicodeDecodeError as exc:
                self.fail(f"{path.relative_to(ROOT)} is not ASCII: {exc}")

    def test_headers_compile_standalone(self):
        """Each header must be self-sufficient and include-guarded."""
        for path in sorted(COMPAT.rglob("*.hpp")):
            if path.name == "wmma.hpp":
                flags = ["-DROCMLITE_WMMA_HOST_MODE"]
            else:
                flags = []
            with tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp) / "one.cpp"
                src.write_text(f'#include "{path.name}"\nint main() {{ return 0; }}\n')
                build = subprocess.run(
                    [compiler(), "-std=c++17", "-fsyntax-only", f"-I{COMPAT}",
                     f"-I{path.parent}", *flags, str(src)],
                    capture_output=True, text=True,
                )
                self.assertEqual(build.returncode, 0,
                                 f"{path.relative_to(ROOT)} does not compile alone:\n{build.stderr}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
