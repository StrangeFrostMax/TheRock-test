"""GCN4 (gfx803) facts, pinned so they cannot quietly drift.

Every assertion here corresponds to something that was read out of a primary source: LLVM's
GCNFeatures.td for the instruction set, or the pinned rocm-libraries tree for upstream support.
The point is not that these numbers are interesting -- it is that the last time a capability was
remembered instead of checked, the project claimed a dot2 instruction the card did not have and
switched off one it did.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tools"))

import arch_caps  # noqa: E402
import edition_matrix  # noqa: E402

DOC = ROOT / "docs" / "gcn4.md"


class InstructionSetTests(unittest.TestCase):
    def test_gfx803_has_no_vop3p_so_no_packed_math_and_no_dots(self):
        c = arch_caps.CAPS["gfx803"]
        self.assertIs(c.vop3p, False, "VOP3P is a GFX9 feature; Polaris does not have it")
        self.assertFalse(c.packed_f16)
        self.assertEqual(c.dot2_f16, "no")
        self.assertFalse(c.dot4_i8)
        self.assertFalse(c.int4_dot8)

    def test_vop3p_appears_with_gfx9_and_is_used_from_gfx906(self):
        self.assertIs(arch_caps.CAPS["gfx900"].vop3p, True)
        self.assertIs(arch_caps.CAPS["gfx906"].vop3p, True)
        self.assertIs(arch_caps.CAPS["gfx1031"].vop3p, True)

    def test_sub_dword_and_cross_lane_primitives_exist_on_gcn4(self):
        c = arch_caps.CAPS["gfx803"]
        self.assertIs(c.sdwa, True, "FeatureSDWA is in FeatureVolcanicIslands")
        self.assertIs(c.dpp, True, "FeatureDPP is in FeatureVolcanicIslands")

    def test_lds_granularity_differs_by_generation(self):
        self.assertEqual(arch_caps.CAPS["gfx803"].lds_alloc_granularity, 512)
        self.assertEqual(arch_caps.CAPS["gfx906"].lds_alloc_granularity, 512)
        self.assertEqual(arch_caps.CAPS["gfx1031"].lds_alloc_granularity, 1024)

    def test_waves_per_cu(self):
        self.assertEqual(arch_caps.CAPS["gfx803"].max_waves_per_eu, 10)
        self.assertEqual(arch_caps.CAPS["gfx1031"].max_waves_per_eu, 16)

    def test_unchecked_is_not_the_same_as_absent(self):
        """None must be reachable, or an unknown capability renders as a 'no'."""
        self.assertIsNone(arch_caps.CAPS["gfx1100"].sdwa,
                          "gfx11 SDWA was never checked; it must not read as a claim either way")
        self.assertEqual(arch_caps.CAPS["gfx906"].max_waves_per_eu, 0,
                         "0 means unmeasured for this row, not zero waves")


class StrategyTests(unittest.TestCase):
    def test_int8_is_scalar_and_slower_than_fp32_without_a_dot4(self):
        verdict = arch_caps.int8_strategy("gfx803")["verdict"]
        self.assertIn("scalar", verdict)
        self.assertIn("slower than fp32", verdict)
        self.assertIn("native dot4", arch_caps.int8_strategy("gfx1031")["verdict"])

    def test_dense_gemm_verdict_for_polaris_claims_no_speedup(self):
        how = arch_caps.matmul_strategy("gfx803")["how"]
        self.assertIn("1x fp32", how)
        self.assertNotIn("dot2", how)


class UpstreamSupportTests(unittest.TestCase):
    """Each string names the artefact it came from, so the claim is checkable."""

    def test_blas_is_ours_because_rocblas_dropped_the_arch(self):
        note = edition_matrix.COMPONENTS["blas"]["gfx803"]
        self.assertIn("6.0", note)
        self.assertIn("fallback", note)

    def test_fft_and_sparse_are_upstream_supported(self):
        self.assertIn("rocFFT", edition_matrix.COMPONENTS["fft"]["gfx803"])
        self.assertIn("supported", edition_matrix.COMPONENTS["fft"]["gfx803"])
        self.assertIn("supported", edition_matrix.COMPONENTS["sparse"]["gfx803"])

    def test_miopen_has_no_polaris_solvers(self):
        note = edition_matrix.COMPONENTS["miopen"]["gfx803"]
        self.assertIn("ALL_GPU_DATABASES", note)
        self.assertIn("not supported", note)

    def test_rccl_is_unavailable_for_two_reasons(self):
        note = edition_matrix.COMPONENTS["rccl"]["gfx803"]
        self.assertIn("gfx906", note, "RCCL's default target list starts there")
        self.assertIn("PCIe atomics", note)


class DocTests(unittest.TestCase):
    def test_the_page_states_the_things_that_matter(self):
        text = DOC.read_text()
        for claim in ("no packed fp16", "dot products", "wavefront width", "rocBLAS",
                      "MIOpen", "RCCL"):
            self.assertIn(claim, text, f"docs/gcn4.md should cover {claim}")

    def test_the_page_does_not_promise_a_speedup_it_cannot_show(self):
        text = DOC.read_text().lower()
        for hype in ("2x faster", "4x faster", "8x faster"):
            self.assertNotIn(hype, text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
