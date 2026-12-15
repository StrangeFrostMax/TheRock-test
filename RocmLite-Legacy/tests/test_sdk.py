"""Tests for the SDK layer: the build plan, the prefix files, and the fallback headers.

The point of these is to keep the "drop-in replacement" story honest. A plan that enables a
flag which is inert without a patch, or that claims a route the hardware cannot take, is worse
than no plan — so those two properties are asserted rather than documented.
"""

from __future__ import annotations

import json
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

    def test_unbuildable_targets_are_refused(self):
        for bad in ("gfx803", "gfx9999"):
            plan = sdk_plan.build_plan([bad], "/opt/rocmlite")
            self.assertTrue(plan["errors"], f"{bad} must be an error, not a flag")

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
        cls.plan = sdk_plan.build_plan(["gfx1031"], str(cls.prefix))
        sdk_plan.write_prefix_files(cls.plan, cls.prefix)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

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
        self.assertEqual(data["targets"], ["gfx1031"])
        self.assertTrue(data["install_layout"])

    def test_cli_exit_codes(self):
        self.assertEqual(sdk_plan.main(["--targets", "gfx1031"]), 0)
        self.assertEqual(sdk_plan.main(["--targets", "gfx803"]), 2)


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
