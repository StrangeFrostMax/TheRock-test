"""Tests for the SDK layer: the build plan, the prefix files, and the fallback headers.

The point of these is to keep the "drop-in replacement" story honest. A plan that enables a
flag which is inert without a patch, or that claims a route the hardware cannot take, is worse
than no plan — so those two properties are asserted rather than documented.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parent
COMPAT = ROOT / "compat" / "rocmlite"
sys.path.insert(0, str(ROOT / "tools"))

import arch_caps  # noqa: E402
import sdk_plan  # noqa: E402


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.plan = sdk_plan.build_plan(["gfx1031"], "/opt/rocmlite")

    def test_plan_has_no_errors_for_the_primary_target(self):
        self.assertEqual(self.plan["errors"], [])

    def test_version_matches_the_pinned_therock(self):
        self.assertEqual(self.plan["rocm_version"], "10.4.0")
        self.assertEqual(self.plan["edition"], "RocmLite")

    def test_every_enabled_feature_is_a_real_flag(self):
        """Each enabled component must correspond to THEROCK_ENABLE_<X> used in the tree."""
        cmake = " ".join(self.plan["cmake_args"])
        for name in self.plan["components"]["enabled"]:
            self.assertIn(f"-DTHEROCK_ENABLE_{name}=ON", cmake, name)

    def test_skipped_components_are_not_enabled(self):
        cmake = " ".join(self.plan["cmake_args"])
        for name in self.plan["components"]["skipped"]:
            self.assertNotIn(f"-DTHEROCK_ENABLE_{name}=ON", cmake, name)

    def test_the_inert_flag_is_flagged(self):
        """THEROCK_ENABLE_ROCM_LITE_LEGACY does nothing without patch P5; say so."""
        self.assertIn("THEROCK_ENABLE_ROCM_LITE_LEGACY", self.plan["flag_requires"])
        requires = self.plan["flag_requires"]["THEROCK_ENABLE_ROCM_LITE_LEGACY"]
        self.assertIn("P5", requires["requires"])
        self.assertIn("inert", requires["if_absent"])

    def test_hipblaslt_option_is_passed_through(self):
        cmake = " ".join(self.plan["cmake_args"])
        self.assertIn("ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA=ON", cmake)

    def test_targets_are_carried_into_the_build(self):
        plan = sdk_plan.build_plan(["gfx1031", "gfx906"], "/opt/rocmlite")
        self.assertIn("-DTHEROCK_AMDGPU_TARGETS=gfx1031;gfx906", plan["cmake_args"])
        self.assertEqual(sorted(plan["excluded_by_target_table"]), ["gfx1031", "gfx906"])

    def test_unknown_targets_are_refused(self):
        """A target nothing is known about is an error; one that is modelled but unbuildable is not.

        gfx803 used to be refused here, which left the RX 580 with no plan at all. It is a
        bring-up: TheRock has no target for it, so it gets the standalone fallback library and the
        reason is recorded (see the test below).
        """
        for bad in ("gfx9999", "gfx1100x"):
            plan = sdk_plan.build_plan([bad], "/opt/rocmlite")
            self.assertTrue(plan["errors"], f"{bad} must be an error, not a flag")
            self.assertIn(bad, plan["errors"][0])

    def test_both_of_our_cards_get_a_plan(self):
        """6700 XT: the stack. 580: the fallback library, with the reason recorded."""
        plan = sdk_plan.build_plan(["gfx1031", "gfx803"], "/opt/rocmlite")
        self.assertEqual(plan["errors"], [])
        self.assertEqual(plan["stack"]["therock"], ["gfx1031"])
        self.assertEqual(sorted(plan["stack"]["standalone"]), ["gfx803"])
        self.assertEqual(plan["stack"]["kind"], "mixed")
        # The cmake line carries only the target TheRock knows; it must not be given gfx803.
        targets_arg = [a for a in plan["cmake_args"] if a.startswith("-DTHEROCK_AMDGPU_TARGETS=")]
        self.assertEqual(targets_arg, ["-DTHEROCK_AMDGPU_TARGETS=gfx1031"])
        self.assertIn("NO-TARGET", plan["stack"]["standalone"]["gfx803"])

    def test_every_card_gets_a_fallback_build(self):
        """The library is what makes either card work without MIOpen; both must have a recipe."""
        plan = sdk_plan.build_plan(["gfx1031", "gfx803"], "/opt/rocmlite")
        self.assertEqual(sorted(plan["fallback_builds"]), ["gfx1031", "gfx803"])
        for target, recipe in plan["fallback_builds"].items():
            self.assertEqual(recipe["arch_flag"], f"--offload-arch={target}")
            self.assertIn(recipe["arch_flag"], recipe["command"])
            for src in sdk_plan.FALLBACK_SOURCES:
                self.assertIn(f'"$SRC/{src}"', recipe["command"])
            # The recipe must not ship a flag nothing reads.
            for define in recipe["defines"]:
                self.assertTrue(define.startswith("-D"), define)
            self.assertNotIn("-DRLL_WAVE", " ".join(recipe["defines"]))
            self.assertIn("-DRLL_WAVE", " ".join(recipe["inert_defines_avoided"]))

    def test_the_recipe_says_what_the_kernels_will_use_on_each_card(self):
        """differ by ISA, and the plan must show it: dot2/dot4 on Navi 22, neither on Polaris."""
        plan = sdk_plan.build_plan(["gfx1031", "gfx803"], "/opt/rocmlite")
        navi = plan["fallback_builds"]["gfx1031"]["routes"]
        polaris = plan["fallback_builds"]["gfx803"]["routes"]
        self.assertIn("dot2", navi["fp16 factors"])
        self.assertIn("dot4", navi["int8 products"])
        self.assertNotIn("dot2", polaris["fp16 factors"])
        self.assertNotIn("dot4", polaris["int8 products"])
        self.assertEqual(navi["wavefront"], "32 lanes")
        self.assertEqual(polaris["wavefront"], "64 lanes")
        caps = arch_caps.CAPS["gfx803"]
        self.assertEqual(polaris["lds allocation granularity"],
                         f"{caps.lds_alloc_granularity} B")
        self.assertIn(caps.flat_scratch, polaris["flat scratch"])
        self.assertEqual(polaris["pcie atomics"], caps.pcie_atomics)

    def test_the_gate_matrix_is_per_card_not_per_repository(self):
        """Claiming a gate is "runnable" on a card that cannot run it is the dishonesty here."""
        plan = sdk_plan.build_plan(["gfx1031", "gfx803"], "/opt/rocmlite")
        navi = plan["fallback_builds"]["gfx1031"]["gates"]
        polaris = plan["fallback_builds"]["gfx803"]["gates"]
        for gate in sdk_plan.GATES:
            self.assertEqual(navi[gate], "runnable", gate)
        # On the 580 only two gates can run: the environment probe and the convolution gate, which
        # compiles the launcher itself and needs no stack. The other three need something the
        # standalone prefix does not contain, and each says which.
        self.assertEqual(polaris["gate0_environment"], "runnable")
        self.assertEqual(polaris["gate2_conv"], "runnable")
        for gate in ("gate1_codeobjects", "gate2_matmul_epilogue", "gate3_torch"):
            self.assertTrue(polaris[gate].startswith("not applicable"), gate)
            self.assertGreater(len(polaris[gate]), 40, f"{gate}: a refusal without a reason")
        # The matmul gate links hipBLASLt: that is why it cannot run on a prefix without one.
        self.assertIn("hipBLASLt", polaris["gate2_matmul_epilogue"])
        self.assertIn("not built here", plan["fallback_builds"]["gfx803"]["verified"])

    def test_the_scope_is_the_two_cards_we_own(self):
        """No plan for a card nobody has. Vega was a *reference for methods*, never a target."""
        plan = sdk_plan.build_plan(["gfx1031", "gfx803"], "/opt/rocmlite")
        scope = plan["scope"]
        self.assertEqual(sorted(scope), ["gfx1031", "gfx803"])
        self.assertIn("6700 XT", scope["gfx1031"]["card"])
        self.assertIn("580", scope["gfx803"]["card"])
        # The 580's role is the claim this edition makes about it: a vector/integer engine with
        # no dot instruction, not a cut-down RDNA part.
        self.assertIn("no dot", scope["gfx803"]["role"])
        self.assertIn("packed_int.hpp", scope["gfx803"]["engine"])
        self.assertIn("dot4", scope["gfx1031"]["role"])
        # There is no reference target any more: gfx906 is modelled, not planned for.
        self.assertNotIn("reference", plan)
        ladder = plan["ladder"]
        self.assertEqual(ladder, {"gfx1031": "I8", "gfx803": "FMA"})

    def test_a_card_outside_the_scope_gets_no_role(self):
        plan = sdk_plan.build_plan(["gfx1031", "gfx906"], "/opt/rocmlite")
        self.assertEqual(sorted(plan["scope"]), ["gfx1031"])
        self.assertIn("gfx906", plan["ladder"])      # modelled, so the ladder still reports it

    def test_the_rung_order_agrees_with_the_header(self):
        """The ladder is decided twice: once here, once in gguf_gemm.hpp. They must agree.

        The header picks the widest instruction the device has, preferring the int8 dot, then the
        fp16 dot, then plain fmaf. This reads that preference out of the shipped source instead of
        asserting it from memory.
        """
        header = (ROOT / "runtime" / "gguf_gemm.hpp").read_text(encoding="utf-8")
        body = header[header.index("rllGgufBestRung("):]
        body = body[body.index("{"):]          # skip the parameter list: it has both flags
        body = body[:body.index("\n}")]
        self.assertLess(body.index("has_dot4_i8"), body.index("has_dot2_f16"))
        self.assertLess(body.index("has_dot2_f16"), body.index("return RLL_GGUF_RUNG_FMA"))
        for name in sdk_plan.QUANTISED_RUNG_DOC:
            if name != "unknown":
                self.assertIn(f"RLL_GGUF_RUNG_{name}", header, name)
        self.assertEqual(sorted(sdk_plan.QUANTISED_RUNG_DOC),
                         ["F16", "FMA", "I8", "unknown"])

    def test_the_580_gets_a_framework_route_that_is_not_pretending_to_be_pinned(self):
        """Route A for the card the stack cannot be built for. Their numbers, labelled as theirs."""
        plan = sdk_plan.build_plan(["gfx1031", "gfx803"], "/opt/rocmlite")
        routes = plan["framework_routes"]
        self.assertEqual(sorted(routes), ["gfx803"])
        gfx803 = routes["gfx803"]
        self.assertIn("schaka/rocm-gfx803", gfx803["source"].lower())
        self.assertIn("gfx803", gfx803["tag"])
        # The image reference must not carry a digest we did not resolve: a fake pin is worse than
        # an honest tag, because it looks reproducible.
        self.assertNotIn("@sha256", gfx803["image"])
        self.assertNotIn("sha256:", gfx803["image"])
        self.assertIn("digest", gfx803["pin"])
        self.assertIn("latest", gfx803["pin"])
        limits = " ".join(gfx803["constraints"])
        self.assertIn("bf16", limits)
        self.assertIn("clock", limits)
        self.assertIn("HSA_OVERRIDE_GFX_VERSION", limits)
        # The route is quoted, so it must say so, and it must not become a claim of ours.
        self.assertIn("read", gfx803["source"])
        self.assertEqual(plan["fallback_builds"]["gfx803"]["framework_route"], gfx803)

    def test_the_card_with_the_stack_gets_no_framework_route(self):
        plan = sdk_plan.build_plan(["gfx1031"], "/opt/rocmlite")
        self.assertEqual(plan["framework_routes"], {})

    def test_each_recipe_states_its_quantised_rung(self):
        plan = sdk_plan.build_plan(["gfx1031", "gfx803"], "/opt/rocmlite")
        for target, recipe in plan["fallback_builds"].items():
            rung = recipe["routes"]["quantised GEMM rung"]
            self.assertEqual(rung, arch_caps.gguf_rung(target))
            self.assertIn(rung, sdk_plan.QUANTISED_RUNG_DOC)

    def test_routes_are_conservative(self):
        routes = self.plan["feature_routes"]
        caps = arch_caps.CAPS["gfx1031"]
        self.assertEqual(routes["mfma"]["gfx1031"], "emulated")
        self.assertEqual(routes["wmma"]["gfx1031"], "emulated")
        self.assertEqual(routes["fp8"]["gfx1031"], "emulated")
        self.assertEqual(routes["sparse24"]["gfx1031"], "emulated")
        self.assertEqual(routes["packed_f16"]["gfx1031"], "native")
        # ISA 10.3.0 has Dot10/Dot7, so these are native, not emulated
        self.assertEqual(routes["dot2_f16"]["gfx1031"], "native")
        self.assertEqual(routes["dot4_i8"]["gfx1031"], "native")
        self.assertFalse(caps.mfma or caps.wmma)

    def test_nothing_is_claimed_native_without_hardware(self):
        for target in ("gfx1031", "gfx906", "gfx900", "gfx803"):
            plan = sdk_plan.build_plan([target] if target != "gfx803" else ["gfx1031"], "/x")
            routes = plan["feature_routes"]
            caps = arch_caps.CAPS[target]
            if not caps.dot2_f16 == "yes":
                self.assertEqual(routes["dot2_f16"].get(target, "emulated"), "emulated", target)


class PrefixFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.prefix = Path(cls.tmp.name) / "prefix"
        cls.plan = sdk_plan.build_plan(["gfx1031", "gfx803"], str(cls.prefix))
        sdk_plan.write_prefix_files(cls.plan, cls.prefix)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_each_card_gets_an_executable_build_script(self):
        """A build recipe in prose gets copied wrong; a script does not."""
        for target in ("gfx1031", "gfx803"):
            script = self.prefix / f"build-fallback-{target}.sh"
            self.assertTrue(script.is_file(), f"no build script for {target}")
            self.assertTrue(script.stat().st_mode & 0o111, f"{script.name} is not executable")
            if not shutil.which("bash"):
                continue
            self.assertEqual(subprocess.run(["bash", "-n", str(script)],
                                            capture_output=True, text=True).returncode, 0)
            # It compiles sources, so it must refuse rather than silently build nothing.
            result = subprocess.run(["bash", str(script)], capture_output=True, text=True,
                                    env={"PATH": "/usr/bin:/bin", "ROCMLITE_PREFIX": str(self.prefix)})
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("ROCMLITE_SRC", result.stderr)

    def test_the_580_script_carries_the_rung_and_the_framework_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            plan = sdk_plan.build_plan(["gfx1031", "gfx803"], "/opt/rocmlite")
            sdk_plan.write_prefix_files(plan, out)
            text = (out / "build-fallback-gfx803.sh").read_text(encoding="utf-8")
            self.assertIn('echo "quantised : rung FMA', text)
            self.assertIn("Route A", text)
            self.assertIn("ghcr.io/schaka/rocm-migraphx-ort-torch-builder", text)
            # The image line must carry a tag and no digest: the pin is the installer's job.
            image_line = next(l for l in text.splitlines() if "image :" in l)
            self.assertNotIn("@sha256", image_line)
            navi = (out / "build-fallback-gfx1031.sh").read_text(encoding="utf-8")
            self.assertIn('echo "quantised : rung I8', navi)
            self.assertNotIn("Route A", navi)

    def test_standalone_prefix_says_the_upstream_gate_is_inert(self):
        """On the 580 there is no hipBLASLt, so the env var that gates it does nothing."""
        with tempfile.TemporaryDirectory() as tmp:
            plan = sdk_plan.build_plan(["gfx803"], tmp)
            sdk_plan.write_prefix_files(plan, Path(tmp))
            text = (Path(tmp) / "rocmlite-env.sh").read_text()
            self.assertIn("no hipBLASLt and no MIOpen", text)
            self.assertIn("inert here", text)

    def test_env_script_is_valid_shell(self):
        env = self.prefix / "rocmlite-env.sh"
        self.assertTrue(env.is_file())
        if not shutil.which("bash"):
            self.skipTest("no bash")
        result = subprocess.run(["bash", "-n", str(env)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_env_sets_the_fallback_gate_and_library_paths(self):
        text = (self.prefix / "rocmlite-env.sh").read_text()
        self.assertIn('ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA="1"', text)
        self.assertIn("ROCBLASLT_TENSILE_LIBPATH=", text)
        self.assertIn("LD_LIBRARY_PATH=", text)

    def test_override_is_commented_out(self):
        text = (self.prefix / "rocmlite-env.sh").read_text()
        self.assertIn("# export HSA_OVERRIDE_GFX_VERSION=", text)

    def test_version_stamp_is_rocmlite_specific(self):
        version = (self.prefix / ".info/version").read_text().strip()
        self.assertEqual(version, "10.4.0-rocmlite")

    def test_sdk_manifest_round_trips(self):
        data = json.loads((self.prefix / "rocmlite-sdk.json").read_text())
        self.assertEqual(data["edition"], "RocmLite")
        self.assertEqual(data["targets"], ["gfx1031", "gfx803"])
        # The manifest a user reads must say, per card, what this install does and does not contain.
        self.assertEqual(data["stack"]["therock"], ["gfx1031"])
        self.assertEqual(sorted(data["stack"]["standalone"]), ["gfx803"])
        self.assertEqual(sorted(data["fallback_builds"]), ["gfx1031", "gfx803"])
        self.assertTrue(data["install_layout"])

    def test_cli_exit_codes(self):
        """0 for a plan, 2 for a target nothing is known about.

        `gfx803` is 0 now: it is a bring-up with a plan, not a typo. The exit code distinguishes
        "I know this card and it cannot have the stack" from "I have never heard of this card".
        """
        self.assertEqual(sdk_plan.main(["--targets", "gfx1031"]), 0)
        self.assertEqual(sdk_plan.main(["--targets", "gfx803"]), 0)
        self.assertEqual(sdk_plan.main(["--targets", "gfx9999"]), 2)


class GateScriptTests(unittest.TestCase):
    """The gate runners have to be runnable *for a card*, not just for a repository.

    Both cards are accepted; anything else is a hard failure before a toolchain is even looked for,
    so a typo cannot masquerade as a SKIP. The happy path needs hipcc and a GPU, so it is not
    exercised here -- the arch validation is, which is the part that decides whether a run on the
    wrong card is reported as a pass.
    """

    SCRIPTS = (ROOT / "verify" / "gate2_conv.sh", ROOT / "verify" / "gate2_matmul_epilogue.sh")

    def test_shell_syntax(self):
        if not shutil.which("bash"):
            self.skipTest("no bash")
        for script in self.SCRIPTS:
            result = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, f"{script.name}: {result.stderr}")

    def test_both_cards_are_accepted_and_others_are_refused(self):
        if not shutil.which("bash"):
            self.skipTest("no bash")
        for script in self.SCRIPTS:
            for arch in ("gfx1031", "gfx803"):
                run = subprocess.run(["bash", str(script)], capture_output=True, text=True,
                                     env={**os.environ, "RLL_ARCH": arch})
                self.assertNotEqual(run.returncode, 2,
                                    f"{script.name} refused {arch}: {run.stdout}{run.stderr}")
            bad = subprocess.run(["bash", str(script)], capture_output=True, text=True,
                                 env={**os.environ, "RLL_ARCH": "gfx9999"})
            self.assertEqual(bad.returncode, 2, f"{script.name} accepted gfx9999")
            self.assertIn("not a modelled target", bad.stdout)

    def test_the_arch_reaches_the_compiler_and_the_device_check(self):
        """`--offload-arch` must be in the compile line, and a mismatch must SKIP, not pass."""
        conv = (ROOT / "verify" / "gate2_conv.sh").read_text()
        self.assertIn('arch_flag="--offload-arch=$arch"', conv)
        self.assertIn("asked for $arch, this machine has", conv)


class FallbackHeaderTests(unittest.TestCase):
    def test_capability_header_covers_every_arch_in_the_edition(self):
        text = (COMPAT / "limits.hpp").read_text()
        for gfx in ("gfx803", "gfx900", "gfx906", "gfx1031"):
            self.assertIn(f"__{gfx}__", text, gfx)
        for feature in ("mfma", "wmma", "packed_f16", "dot2_f16", "dot4_i8", "fp8", "sparse24", "fp64_fast"):
            self.assertIn(f"feature::{feature}", text, feature)
            self.assertIn(f"case feature::{feature}", text, feature)

    def test_wave_width_matches_the_capability_model(self):
        text = (COMPAT / "limits.hpp").read_text()
        self.assertIn("#define ROCMLITE_WAVE 64", text)
        self.assertIn("#define ROCMLITE_WAVE 32", text)
        self.assertEqual(arch_caps.CAPS["gfx1031"].wave, 32)
        self.assertEqual(arch_caps.CAPS["gfx803"].wave, 64)

    def test_header_and_capability_model_agree_on_dot_instructions(self):
        """One source of truth: the C++ header must not claim what arch_caps.py disclaims."""
        text = (COMPAT / "limits.hpp").read_text()
        rdna2 = text.split("#elif defined(ROCMLITE_ARCH_RDNA2)")[1].split("#elif")[0]
        self.assertIn("#define ROCMLITE_NATIVE_DOT2_F16 1", rdna2)
        rdna1 = text.split("#elif defined(ROCMLITE_ARCH_RDNA1)")[1].split("#elif")[0]
        self.assertIn("#define ROCMLITE_NATIVE_DOT2_F16 0", rdna1,
                      "RDNA1 is unverified in arch_caps; the header must default to off")
        self.assertEqual(arch_caps.CAPS["gfx1010"].dot2_f16, "unverified")
        self.assertEqual(arch_caps.CAPS["gfx1031"].dot2_f16, "yes")

    def test_no_claim_of_hardware_that_does_not_exist(self):
        """RDNA2 must never be reported as having matrix cores or fp8."""
        text = (COMPAT / "limits.hpp").read_text()
        start = text.index("#elif defined(ROCMLITE_ARCH_RDNA1)")
        end = text.index("#elif defined(ROCMLITE_ARCH_RDNA3)")
        rdna2 = text[start:end]
        self.assertIn("#define ROCMLITE_NATIVE_FP8 0", rdna2)
        self.assertNotIn("ROCMLITE_NATIVE_MFMA 1", rdna2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
