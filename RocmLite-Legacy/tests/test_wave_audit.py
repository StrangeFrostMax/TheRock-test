"""The wave-width audit must actually catch things, and our model must agree with the hardware.

A checker that returns zero findings is worth nothing on its own, so half of this file is a
self-test: plant the constructs MOAT documents as cross-width failures into a scratch file and
require the audit to report them. The other half asserts the interesting property directly --
that this project's device sources contain none of them, on any width.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tools"))

import arch_caps  # noqa: E402
import wave_audit  # noqa: E402


class ScanTests(unittest.TestCase):
    def test_our_device_sources_have_no_width_assumption(self):
        findings = wave_audit.scan([ROOT / "runtime", ROOT / "compat"])
        fatal = [f for f in findings if f.severity == "fatal"]
        review = [f for f in findings if f.severity == "review"]
        self.assertEqual(fatal, [], "a width-dependent construct entered the kernels")
        self.assertEqual(review, [], "lane arithmetic appeared; it needs a per-width review")

    def test_the_scan_catches_the_faults_it_claims_to(self):
        source = """
        __global__ void bad(const float* in) {
            int lane = threadIdx.x % 32;                 // hardcoded width
            float v = __shfl_down_sync(0xFFFFFFFF, in[0], 1);
            if (threadIdx.x < warpSize) { }
            unsigned m = __ballot_sync(0xFFFFFFFF, v > 0.0f);
            // warpSize is mentioned in a comment and must not be reported
        }
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "planted.cpp"
            path.write_text(source)
            findings = wave_audit.scan([path])
        rules = [f.rule for f in findings]
        joined = " | ".join(rules)
        self.assertTrue(any("warpSize" in r for r in rules), joined)
        self.assertTrue(any("shuffle" in r for r in rules), joined)
        self.assertTrue(any("masks" in r for r in rules), joined)
        self.assertTrue(any("lane arithmetic" in r for r in rules), joined)
        self.assertEqual(sum(1 for f in findings if "warpSize" in f.rule), 1,
                         "the commented-out mention was counted as a use")

    def test_clean_source_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clean.cpp"
            path.write_text("__global__ void ok(float* p) { p[threadIdx.x] = 1.0f; }\n")
            self.assertEqual(wave_audit.scan([path]), [])


class ArchWidthTests(unittest.TestCase):
    """MOAT's family rule (gfx8/gfx9 = 64, gfx10+ = 32) as an oracle for arch_caps.py."""

    EXPECTED = {
        "gfx803": 64,   # GCN4, Polaris
        "gfx900": 64,   # GCN5, Vega 10
        "gfx902": 64,   # Raven Ridge
        "gfx90c": 64,   # Renoir/Cezanne
        "gfx906": 64,   # GCN5.1, Vega 20 (MI50)
        "gfx1010": 32,  # RDNA1
        "gfx1030": 32,  # RDNA2, Navi 21
        "gfx1031": 32,  # RDNA2, Navi 22 - our primary target
        "gfx1100": 32,  # RDNA3
    }

    def test_model_matches_expected_widths(self):
        for gfx, want in self.EXPECTED.items():
            if gfx not in arch_caps.CAPS:
                continue    # a target this edition does not model
            self.assertEqual(arch_caps.CAPS[gfx].wave, want, gfx)

    def test_family_rule_and_model_agree_everywhere(self):
        self.assertEqual(wave_audit.check_arches(), [])

    def test_the_rule_refuses_to_guess(self):
        with self.assertRaises(ValueError):
            wave_audit.expected_wave("gfx42")   # unknown family: must be an error, not a default

    def test_rdna2_is_the_wave32_native_generation(self):
        """The answer to "would wave64 be faster here" lives in one assertion."""
        self.assertEqual(arch_caps.CAPS["gfx1031"].wave, 32)
        self.assertEqual(arch_caps.CAPS["gfx906"].wave, 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
