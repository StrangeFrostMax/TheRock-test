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

#: Calls that break a HIP graph capture, or that make one impossible to record. A launch path may
#: not contain any of them: capture records stream-ordered work, so an allocation, a barrier or a
#: blocking copy either fails the capture outright or silently serialises the graph.
CAPTURE_HOSTILE = (
    "hipMalloc", "hipFree", "hipHostMalloc", "hipHostFree", "hipMallocManaged",
    "hipDeviceSynchronize", "hipStreamSynchronize", "hipEventSynchronize",
    "hipStreamWaitEvent", "hipMemcpyAsync", "hipMemsetAsync", "hipGraph",
)

def extract_function(text: str, name: str) -> str:
    """Body of a free function, from its definition to the matching closing brace."""
    start = text.find(name + "(")
    if start < 0:
        return ""
    brace = text.find("{", start)
    if brace < 0:
        return ""
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return text[start:]


def strip_comments(text: str) -> str:
    """Prose may name a builtin that must not be called; only code counts."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


#: Builtins verified to exist in clang, with the LLVM feature that gates each one.
ALLOWED_BUILTINS = {
    "__builtin_amdgcn_fdot2": "dot10-insts (v_dot2_f32_f16 / v_dot2acc_f32_f16)",
    "__builtin_amdgcn_sdot4": "dot1-insts (v_dot4_i32_i8)",
    "__builtin_amdgcn_udot4": "dot7-insts (v_dot4_u32_u8)",
    "__builtin_amdgcn_sdot8": "dot1-insts (v_dot8_i32_i4)",
    "__builtin_amdgcn_udot8": "dot7-insts (v_dot8_u32_u4)",
    # __builtin_amdgcn_sudot4/sudot8 (dot8-insts) are absent on purpose: gfx11 only, and this
    # project targets gfx8/gfx9/gfx10. Adding one here without a gfx11 target would be a claim
    # nobody could test.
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
        # The stride only helps if the base is aligned: __half is guaranteed 2-byte alignment
        # only, so a 4-byte half2 load needs the qualifier.
        for decl in ("__align__(16) __half sA", "__align__(16) __half sBt"):
            self.assertIn(decl, self.text, "unaligned base would make every half2 load illegal")


class Int8Tests(unittest.TestCase):
    """The int8 dot4 path: same class of mistake as F02, so the same kind of guard."""

    @classmethod
    def setUpClass(cls):
        cls.kernel = KERNEL.read_text()
        cls.dispatch = DISPATCH.read_text()

    def test_k_step_is_a_multiple_of_four(self):
        self.assertIn("BLOCK_K % 4 == 0", self.kernel,
                      "a dot4 group that straddles the tile boundary would read the next tile")

    def test_dword_loads_stay_aligned(self):
        self.assertIn("(BLOCK_K + 4) % 4 == 0", self.kernel,
                      "the +4 pad must keep every k%4==0 address 4-byte aligned")
        for decl in ("__align__(16) T8 sA", "__align__(16) T8 sBt"):
            self.assertIn(decl, self.kernel,
                          "a byte array is 1-byte aligned by default; dword LDS loads need more")

    def test_b_is_staged_transposed_for_int8_too(self):
        self.assertIn("sBt[c][r]", self.kernel, "int8 B tile must transpose on the way in")
        self.assertIn("&sBt[tx * TN + n][k]", self.kernel,
                      "the packed pair must come from four K values of one column")

    def test_signed_and_unsigned_are_separate_instructions(self):
        self.assertIn("rllSdot4", self.kernel)
        self.assertIn("rllUdot4", self.kernel)
        self.assertIn("std::is_same<T8, signed char>::value", self.kernel)

    def test_dispatcher_refuses_what_it_cannot_do_exactly(self):
        self.assertIn("k % 4 != 0", self.dispatch)
        self.assertIn("alphaI != 1 || betaI != 0", self.dispatch,
                      "integer alpha/beta scaling has no defined rounding here")
        self.assertIn("int8 GEMM needs int32 output", self.dispatch)
        self.assertIn("int8 fallback supports only none/bias/relu/bias+relu", self.dispatch)

    def test_int8_path_is_actually_launched(self):
        self.assertIn("launchInt8<signed char>", self.dispatch)
        self.assertIn("gemmEpilogueKernelI8<", self.dispatch)

    def test_no_mixed_signedness_dot_is_claimed(self):
        for path in (KERNEL, ROOT / "runtime" / "dot_scalar.hpp"):
            self.assertNotIn("sudot4", strip_comments(path.read_text()),
                             "mixed IU dot needs dot8-insts (gfx11); none of our targets have it")


class GraphContractTests(unittest.TestCase):
    """Everything this project launches must be recordable into a HIP graph.

    The contract a capture needs is narrow and checkable: no allocation, no synchronisation, no
    stream creation, no blocking copy, and no dependence on a host pointer that could move. What
    cannot be checked here is that a capture actually succeeded -- that needs a GPU -- so the doc
    says so and the static checks keep the code honest until then.
    """

    def test_launch_path_has_no_capture_hostile_call(self):
        for path in (DISPATCH, DISPATCH_HPP):
            text = strip_comments(path.read_text())
            for call in CAPTURE_HOSTILE:
                self.assertNotIn(call, text, f"{path.name} uses {call}, which cannot be captured")

    def test_kernels_do_no_dynamic_allocation(self):
        device_headers = list((ROOT / "runtime").glob("*.hpp")) + list(COMPAT.glob("*.hpp"))
        for path in sorted(device_headers):
            text = strip_comments(path.read_text())
            for call in ("malloc(", "new ", "hipMalloc", "free("):
                self.assertNotIn(call, text, f"{path.name} allocates while launching")

    def test_failed_queries_clear_the_sticky_error(self):
        """A query HIP cannot answer must not impersonate a failed kernel launch.

        `hipPeekAtLastError()` reports the *stale* error, not this launch's, so every site that
        inspects a query's return value has to clear the error on the failure branch.
        (AMD-Ecosystem/moat, references/platform-limits.md.)
        """
        text = strip_comments((ROOT / "runtime" / "non_wmma_dispatch.cpp").read_text())
        fn = extract_function(text, "classifyPointer")
        self.assertIn("hipPointerGetAttributes", fn)
        self.assertIn("hipGetLastError", fn,
                      "classifyPointer() must clear the error after a failed attribute query")
        fn = extract_function(text, "captureState")
        self.assertIn("hipStreamIsCapturing", fn)
        self.assertIn("hipGetLastError", fn,
                      "captureState() must clear the error after a failed capture query")

    def test_attention_is_pure_cpp_so_it_can_be_tested(self):
        text = (COMPAT / "attention.hpp").read_text()
        for include in ("hip/hip_runtime.h", "hip/hip_fp16.h", "rocwmma"):
            self.assertNotIn(include, text,
                             "attention.hpp must stay HIP-free so the host tests can run it")
        self.assertIn("ROCMLITE_ATTENTION_HOST", text)

    def test_attention_path_has_no_stream_api(self):
        text = strip_comments((COMPAT / "attention.hpp").read_text())
        for call in CAPTURE_HOSTILE:
            self.assertNotIn(call, text, f"attention.hpp uses {call}; the kernel must stay pure")

    def test_convolution_header_is_host_testable_and_allocates_nothing(self):
        """conv.hpp has the same contract as attention.hpp: HIP-free for the host build, and no
        allocation, so the same code that is verified is the code the kernel runs."""
        text = (COMPAT / "conv.hpp").read_text()
        stripped = strip_comments(text)
        for include in ("hip/hip_runtime.h", "hip/hip_fp16.h", "rocwmma", "miopen"):
            self.assertNotIn(include, text)
        self.assertIn("ROCMLITE_CONV_HOST", text)
        self.assertIn("RLL_CONV_HOST_ALGORITHM", stripped)
        for alloc in ("malloc(", "calloc(", "new ", "hipMalloc"):
            self.assertNotIn(alloc, stripped, f"conv.hpp uses {alloc}")
        self.assertIn("__launch_bounds__(256)", stripped)
        for kernel in ("rllConvKernel", "rllConvDgradKernel", "rllConvWgradKernel",
                       "rllConvKernelF16"):
            self.assertIn(kernel, stripped, f"{kernel} is missing: forward, dgrad, wgrad and fp16 ship")
        # Each kernel stages LDS and needs one barrier before its K loop plus one per iteration.
        # That is fine inside a kernel (and is why the graph contract forbids barriers in the
        # *attention* path, which is one thread per row and has no staging at all).
        self.assertEqual(stripped.count("__syncthreads()"), 8, "four kernels, two barriers each")

    def test_convolution_double_buffers_its_lds_tiles(self):
        """The schedule is the point: stage the next K tile while multiplying the current one.

        A single-buffered loop can only be `stage; barrier; MAC; barrier`, so the gather never
        overlaps the arithmetic. What makes the overlap correct is that nothing writes the buffer
        being read -- two buffers, alternating -- and that the tile chooser knows the cost, so a
        tile that fits once but not twice is never picked.
        """
        stripped = strip_comments((COMPAT / "conv.hpp").read_text())
        self.assertIn("extern __shared__ float lds[]", stripped,
                      "the LDS tile must be sized by the launcher, not fixed at compile time")
        self.assertIn("(lds, t, cur ^ 1)", stripped,
                      "the next K tile must be staged into the other buffer")
        self.assertIn("(lds, t, cur)", stripped, "and the current one multiplied")
        self.assertGreaterEqual(stripped.count("cur ^= 1"), 4,
                                "every kernel that stages must alternate its buffers")
        self.assertIn("rllConvPickTile(32, g, 2)", stripped,
                      "a double-buffered kernel must size its tile for two buffers")
        # The old shape, a compile-time tile, is what the picker's budget was removed from.
        self.assertIsNone(re.search(r"float sA\[\d+\]\[\d+\]", stripped),
                          "a fixed tile array cannot follow the chosen tile")

    def test_fp16_convolution_stages_halves_and_folds_pairs(self):
        """v_dot2_f32_f16 multiplies *pairs*: both halves of a pair must come from one K tile."""
        stripped = strip_comments((COMPAT / "conv.hpp").read_text())
        self.assertIn("rllConvStageFwd16", stripped)
        self.assertIn("rllConvMacF16", stripped)
        self.assertIn("if(bk & 1)", stripped,
                      "an odd K tile leaves one unpaired step; it must be handled, not dropped")
        # Nothing in conv.hpp may call the builtin: emitting it needs __half2 from hip_fp16, and
        # that include would make the header unbuildable on the host, where the conv is tested.
        self.assertNotIn("__builtin_amdgcn_fdot2(", stripped,
                         "conv.hpp is host-buildable; the builtin lives in the runtime kernel")

    def test_attention_kernel_needs_no_barrier(self):
        text = strip_comments((COMPAT / "attention.hpp").read_text())
        self.assertNotIn("__syncthreads", text,
                         "one thread per query row: a barrier would mean shared state crept in")
        self.assertNotIn("__shared__", text)

    def test_attention_kernel_declares_its_launch_bound(self):
        text = (COMPAT / "attention.hpp").read_text()
        self.assertIn("__launch_bounds__(64)", text)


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

    def test_int4_dot8_capability_matches_dot4(self):
        self.assertIn("archHasInt4Dot8", self.text)
        block = self.text.split("bool archHasInt4Dot8", 1)[1].split("}", 1)[0]
        self.assertIn("archHasDot4", block)

    def test_dot2_capability_is_decided_per_arch(self):
        self.assertIn("archHasDot2", self.text)
        block = self.text.split("bool archHasDot2", 1)[1].split("}", 1)[0]
        self.assertIn("gcn51", block)
        self.assertIn("rdna2", block)
        self.assertNotIn("gcn4", block, "gfx803 has no dot2 and must not be selected")

    def test_launch_path_is_graph_capture_aware(self):
        """A synchronous D2H copy inside a capture is illegal, and silently serialises anyway."""
        self.assertIn("hipStreamIsCapturing", self.text,
                      "the fallback must know when a stream is being captured")
        self.assertIn("stream capture with device-resident alpha/beta", self.text)

    def test_only_scalar_reads_may_copy_to_the_host(self):
        """Exactly two D2H copies, both of one alpha/beta scalar. A third means a stall crept in."""
        self.assertEqual(self.text.count("hipMemcpy("), 2,
                         "unexpected device-to-host copy in the launch path")

    def test_pointer_classification_is_cached(self):
        self.assertIn("classifyPointer", self.text)
        self.assertIn("kSlots", self.text, "hipPointerGetAttributes must not run per launch")
        self.assertIn("classifyPointer(alpha)", self.text)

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
