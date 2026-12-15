"""Static guards over the HIP sources: the defects that a CPU test cannot reach.

The kernel needs hipcc and a GPU, so nothing here compiles it. What these checks can do is
refuse the specific mistakes that were found in the six-way audit and would otherwise return
silently wrong answers or fail to build:

  * a builtin name that does not exist in clang (`__builtin_amdgcn_fdot2_f32_f16`);
  * B staged row-major and packed along N, so the dot product sums the wrong operands;
  * the packed kernel not being launched at all (dead kernel);
  * a device whitelist that omits the targets this project generates logic for;
  * a leftover LDS helper whose arithmetic no longer matches the kernel it describes.

These are textual assertions on reviewed source, not behaviour. They are cheap, and every one
of them corresponds to a defect that was actually present.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KERNEL = ROOT / "runtime" / "non_wmma_fallback.hpp"
DISPATCH = ROOT / "runtime" / "non_wmma_dispatch.cpp"
DISPATCH_HPP = ROOT / "runtime" / "non_wmma_dispatch.hpp"
COMPAT = ROOT / "compat" / "rocmlite"

def strip_comments(text: str) -> str:
    """Prose may name a builtin that must not be called; only code counts."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


#: Builtins verified to exist in clang, with the LLVM feature that gates each one.
ALLOWED_BUILTINS = {
    "__builtin_amdgcn_fdot2": "dot10-insts (v_dot2_f32_f16 / v_dot2acc_f32_f16)",
}


class BuiltinTests(unittest.TestCase):
    def test_only_known_amdgpu_builtins_are_used(self):
        sources = [KERNEL, DISPATCH, *sorted(COMPAT.glob("*.hpp"))]
        for path in sources:
            text = strip_comments(path.read_text())
            for name in set(re.findall(r"__builtin_amdgcn_[A-Za-z0-9_]+", text)):
                self.assertIn(
                    name, ALLOWED_BUILTINS,
                    f"{path.name} uses {name}, which is not in the verified builtin table. "
                    "Add it only after checking clang's BuiltinsAMDGPU definitions.",
                )

    def test_the_nonexistent_dot2_builtin_is_not_called(self):
        for path in (KERNEL, DISPATCH):
            self.assertIsNone(re.search(r"__builtin_amdgcn_fdot2_f32_f16\s*\(",
                                        strip_comments(path.read_text())),
                              "this name does not exist in clang; calling it cannot compile")

    def test_dot2_builtin_is_guarded_and_degradable(self):
        text = KERNEL.read_text()
        self.assertIn("__has_builtin(__builtin_amdgcn_fdot2)", text)
        self.assertIn("#define RLL_HAVE_AMDGPU_FDOT2", text)
        # a fallback body must exist for targets without the instruction
        self.assertIn("__half22float2", text)


class Dot2StagingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = KERNEL.read_text()

    def test_b_is_staged_transposed(self):
        self.assertIn("sBt[BLOCK_N][BLOCK_K + 2]", self.text,
                      "B must be staged transposed so a packed pair is two K values")
        self.assertIn("sBt[c][r]", self.text, "store must transpose on the way in")

    def test_packed_registers_read_along_k(self):
        a = re.search(r"aReg\[m\] = \*reinterpret_cast<const __half2\*>\(&sA\[[^\]]+\]\[k\]\)", self.text)
        b = re.search(r"bReg\[n\] = \*reinterpret_cast<const __half2\*>\(&sBt\[[^\]]+\]\[k\]\)", self.text)
        self.assertIsNotNone(a, "A pairs must be read at column k")
        self.assertIsNotNone(b, "B pairs must be read at column k of the transposed tile")

    def test_the_n_wise_pairing_is_absent(self):
        # the original defect: &sB[k][...] reinterpreted as a packed pair
        self.assertIsNone(re.search(r"reinterpret_cast<const __half2\*>\(&sB\[k\]", self.text),
                          "B packed along N is the bug that made the dot sum wrong operands")

    def test_half2_loads_are_aligned_by_construction(self):
        self.assertIn("(BLOCK_K + 2) % 2 == 0", self.text,
                      "an odd padded stride would put half2 loads on 2-byte alignment")


class DispatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = DISPATCH.read_text()

    def test_packed_kernel_is_actually_launched(self):
        self.assertIn("gemmEpilogueKernelH<", self.text,
                      "the fp16 kernel must be launched, not just defined")
        self.assertIn("usePacked", self.text)

    def test_arch_whitelist_covers_every_modelled_legacy_target(self):
        for arch in ("gfx803", "gfx900", "gfx902", "gfx90c", "gfx906",
                     "gfx1010", "gfx1030", "gfx1031", "gfx1032"):
            self.assertIn(f'"{arch}"', self.text, f"{arch} missing from the arch classifier")

    def test_device_is_queried_not_assumed(self):
        self.assertIn("hipGetDevice(&device)", self.text,
                      "a handle on device != 0 must not be classified as device 0")

    def test_dot2_capability_is_decided_per_arch(self):
        self.assertIn("archHasDot2", self.text)
        block = self.text.split("bool archHasDot2", 1)[1].split("}", 1)[0]
        self.assertIn("gcn51", block)
        self.assertIn("rdna2", block)
        self.assertNotIn("gcn4", block, "gfx803 has no dot2 and must not be selected")

    def test_dead_lds_helper_is_gone(self):
        for path in (DISPATCH, DISPATCH_HPP):
            self.assertNotIn("sharedMemBytesForTile", path.read_text(),
                             "the helper was never called and mis-sized the fp16 tile")

    def test_kernel_is_not_compiled_out_by_a_macro(self):
        text = KERNEL.read_text()
        self.assertNotIn("#if defined(RLL_ENABLE_DOT2)", text,
                         "the packed kernel must always compile; availability is a runtime choice")


if __name__ == "__main__":
    unittest.main(verbosity=2)
