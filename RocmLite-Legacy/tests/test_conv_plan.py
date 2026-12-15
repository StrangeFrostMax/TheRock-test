"""The per-architecture convolution plan: one instruction set, stated per target.

MIOpen has no gfx803 database and no gfx1031 database at 10.4, so on both targets the
convolution is this project's problem -- `compat/rocmlite/conv.hpp`, an implicit GEMM over the
tiling the GEMM fallback already uses. What the two targets can do with it is not the same, and
`arch_caps.conv_strategy` is where that answer lives.

These tests exist because the plan had a real bug: `dot2_f16` is a tri-state string
("yes"/"no"/"unverified") and a non-empty string is truthy, so gfx803 -- which has no dot
instructions at all -- advertised `v_dot2_f32_f16`. The generic test below is the one that
catches that class of mistake rather than the one instance of it.
"""

from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import arch_caps  # noqa: E402


class EveryTargetHasAPlan(unittest.TestCase):
    def test_all_modelled_targets(self) -> None:
        for gfx in arch_caps.CAPS:
            with self.subTest(gfx=gfx):
                plan = arch_caps.conv_strategy(gfx)
                self.assertIn("implicit GEMM", plan["verdict"])
                self.assertNotIn("unknown", plan["verdict"])
                for key in ("how", "inner_product", "matrix_cores", "wave"):
                    self.assertTrue(plan[key], f"{gfx}: empty {key}")

    def test_suffixed_names_resolve(self) -> None:
        self.assertEqual(arch_caps.conv_strategy("gfx1031:sramecc+"),
                         arch_caps.conv_strategy("gfx1031"))

    def test_unknown_target_is_an_error(self) -> None:
        plan = arch_caps.conv_strategy("gfx1201")
        self.assertEqual(plan["verdict"], "unknown target")
        self.assertIn("gfx803", plan["known"])


class ThePlanMatchesTheTable(unittest.TestCase):
    def test_no_plan_claims_an_instruction_the_table_denies(self) -> None:
        """The generic form of the gfx803 bug: text must not mention an instruction the caps say
        is absent. `unverified` is allowed to be mentioned, but only as a non-claim."""
        for gfx, caps in arch_caps.CAPS.items():
            text = arch_caps.conv_strategy(gfx)["how"].lower()
            with self.subTest(gfx=gfx):
                if not caps.dot4_i8:
                    self.assertNotIn("v_dot4", text, f"{gfx} has no v_dot4")
                if caps.dot2_f16 != "yes":
                    self.assertNotIn("for fp16 factors into an fp32 accumulator", text,
                                     f"{gfx}: v_dot2_f32_f16 is {caps.dot2_f16!r}")
                if not caps.packed_f16:
                    self.assertNotIn("v_pk_fma_f16", text, f"{gfx} has no packed fp16")

    def test_no_target_advertises_matrix_cores_for_convolution(self) -> None:
        for gfx in arch_caps.CAPS:
            with self.subTest(gfx=gfx):
                self.assertIn("none", arch_caps.conv_strategy(gfx)["matrix_cores"])


class TheFixedLimits(unittest.TestCase):
    """Two limits were documented as open and are now closed. These tests keep them closed.

    1. "the int8 conv buys less than the int8 GEMM" -- answered by NHWC, where the channel is the
       innermost dimension, so four reduction steps are four contiguous bytes and v_dot4 packs
       from one load. The rule is stated per target and must name both layouts and the condition.
    2. "no NHWC, no dgrad/wgrad" -- both are implemented; the plan must say so rather than leave a
       reader to assume the forward pass is all there is.
    """

    def test_int8_packing_rule_is_stated(self) -> None:
        for gfx, caps in arch_caps.CAPS.items():
            plan = arch_caps.conv_strategy(gfx)
            with self.subTest(gfx=gfx):
                self.assertIn("int8_packing", plan)
                if caps.dot4_i8:
                    self.assertIn("NHWC", plan["int8_packing"])
                    self.assertIn("contiguous", plan["int8_packing"])
                else:
                    self.assertIn("moot", plan["int8_packing"])

    def test_layouts_and_passes_are_stated(self) -> None:
        for gfx in arch_caps.CAPS:
            plan = arch_caps.conv_strategy(gfx)
            with self.subTest(gfx=gfx):
                self.assertIn("NCHW", plan["layouts"])
                self.assertIn("NHWC", plan["layouts"])
                for phase in ("forward", "dgrad", "wgrad"):
                    self.assertIn(phase, plan["passes"])


class TheTwoTargets(unittest.TestCase):
    def test_gfx1031_has_the_dot_family(self) -> None:
        plan = arch_caps.conv_strategy("gfx1031")
        self.assertIn("int8-capable", plan["verdict"])
        self.assertIn("v_dot4_i32_i8", plan["how"])
        self.assertIn("v_dot2_f32_f16", plan["how"])
        self.assertEqual(plan["wave"], "32")

    def test_gfx803_has_none_of_it(self) -> None:
        plan = arch_caps.conv_strategy("gfx803")
        self.assertNotIn("v_dot", plan["how"])
        self.assertIn("scalar", plan["how"])
        self.assertIn("wave64", plan["how"])
        # ... but it is not helpless: the gather's bytes and the cross-lane sums have instructions.
        self.assertIn("sdwa", plan["how"].lower())
        self.assertIn("dpp", plan["how"].lower())

    def test_gcn5_targets_differ_from_each_other(self) -> None:
        """gfx900/gfx90c have packed fp16 and no dots; gfx906 has both. Identity is per target."""
        self.assertIn("v_pk_fma_f16", arch_caps.conv_strategy("gfx900")["how"])
        self.assertIn("v_dot4_i32_i8", arch_caps.conv_strategy("gfx906")["how"])
        self.assertNotEqual(arch_caps.conv_strategy("gfx900"), arch_caps.conv_strategy("gfx906"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
