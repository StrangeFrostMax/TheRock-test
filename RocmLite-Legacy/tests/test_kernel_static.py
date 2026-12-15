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
CONV_LAUNCH = ROOT / "runtime" / "conv_launch.cpp"
CONV_LAUNCH_HPP = ROOT / "runtime" / "conv_launch.hpp"
GATE2_CONV = ROOT / "verify" / "gate2_conv.cpp"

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
    "__builtin_amdgcn_sdot2": "dot2-insts (v_dot2_i32_i16)",
    "__builtin_amdgcn_udot2": "dot2-insts (v_dot2_u32_u16)",
    "__builtin_amdgcn_sdot4": "dot1-insts (v_dot4_i32_i8)",
    "__builtin_amdgcn_udot4": "dot7-insts (v_dot4_u32_u8)",
    "__builtin_amdgcn_sdot8": "dot1-insts (v_dot8_i32_i4)",
    "__builtin_amdgcn_udot8": "dot7-insts (v_dot8_u32_u4)",
    # __builtin_amdgcn_sudot4/sudot8 (dot8-insts) are absent on purpose: gfx11 only, and this
    # project targets gfx8/gfx9/gfx10. Adding one here without a gfx11 target would be a claim
    # nobody could test.
}


CONV_KERNELS = ("rllConvKernel", "rllConvKernelF16", "rllConvDgradKernel", "rllConvWgradKernel")


def conv_tile_divergence_problems(conv_text: str) -> list:
    """Reasons a convolution kernel could disagree with the launcher's plan.

    This is the rule behind the bug that shipped: each kernel called
    `rllConvPickTile(32, g, 2)` itself, so the launcher's grid was sized for whatever tile *it*
    picked and the kernel walked its own. Both were plausible; the answers were wrong; no test could
    see it. The rule is mechanical, so it is written as a function and then *mutated* in
    `test_the_rule_catches_the_bug_that_shipped` to show it fires.
    """
    conv = strip_comments(conv_text)
    problems = []
    for kernel in CONV_KERNELS:
        signature = re.search(rf"void {kernel}\(([^)]*)\)", conv)
        if signature is None:
            problems.append(f"{kernel} is missing")
            continue
        args = signature.group(1)
        if "ConvTile" not in args:
            problems.append(f"{kernel} does not take the tile from the launcher")
        if "ConvGemmShape" not in args:
            problems.append(f"{kernel} does not take the shape from the launcher")
        body = extract_function(conv, kernel)
        if "rllConvPickTile" in body:
            problems.append(f"{kernel} recomputes the tile instead of using the plan's")
        for offset in ("blockIdx.y * t.bm", "blockIdx.x * t.bn"):
            if offset not in body:
                problems.append(f"{kernel} does not derive its base from the plan ({offset})")
    return problems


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
        # The pair is loaded through `rllLoadHalf2`, which memcpys instead of type-punning: same
        # one dword load on the device, and no aliasing violation on the host compiler that
        # type-checks (and, for the sibling kernel, executes) this file. What must not change is
        # *which* two halves are paired: column k, of the staged tile, so the pair is two K values.
        a = re.search(r"aReg\[m\] = rllLoadHalf2\(&sA\[[^\]]+\]\[k\]\)", self.text)
        b = re.search(r"bReg\[n\] = rllLoadHalf2\(&sBt\[[^\]]+\]\[k\]\)", self.text)
        self.assertIsNotNone(a, "A pairs must be read at column k")
        self.assertIsNotNone(b, "B pairs must be read at column k of the transposed tile")

    def test_the_n_wise_pairing_is_absent(self):
        # The original defect, in its original spelling: `&sB[k][...]` reinterpreted as a packed
        # pair. The comments are stripped first -- the file explains that defect in prose, and a
        # check that forbade saying what went wrong would punish the documentation -- and then
        # neither spelling may appear in the code.
        code = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", self.text, flags=re.S))
        self.assertNotIn("&sB[k]", code,
                         "B packed along N is the bug that made the dot sum wrong operands")
        self.assertNotIn("reinterpret_cast<const __half2*>", code,
                         "a type-punned half2 load is an aliasing violation; use rllLoadHalf2")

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
        self.assertIn("rllConvPickTile(wave, plan->g, 2)", stripped,
                      "the plan must size its tile for two buffers, and the kernels take it from "
                      "there")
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


class ConvLaunchTests(unittest.TestCase):
    """The convolution's launch path: the piece whose absence made the kernels a claim.

    Three things can go wrong here and nothing else can catch them without a GPU: a kernel that is
    never submitted, a grid and a tile that disagree, and a refusal that launches anyway.
    """

    @classmethod
    def setUpClass(cls):
        cls.cpp = strip_comments(CONV_LAUNCH.read_text())
        cls.hpp = strip_comments(CONV_LAUNCH_HPP.read_text())
        cls.conv = strip_comments((COMPAT / "conv.hpp").read_text())

    def test_every_kernel_is_submitted(self):
        for kernel in ("rllConvKernel", "rllConvKernelF16", "rllConvDgradKernel",
                       "rllConvWgradKernel"):
            self.assertIn(f"RLL_CONV_LAUNCH({kernel},", self.cpp,
                          f"{kernel} is defined but nothing launches it")

    def test_the_plan_supplies_the_grid_the_block_and_the_lds(self):
        """Every launch passes the plan's own numbers, so a tile and a grid cannot disagree."""
        launches = re.findall(r"RLL_CONV_LAUNCH\(rllConv[A-Za-z0-9]+,.*?\);", self.cpp, flags=re.S)
        self.assertEqual(len(launches), 4, "one launch per pass")
        for launch in launches:
            for field in ("plan.gridX, plan.gridY, plan.gridZ", "plan.block", "plan.g, plan.t"):
                self.assertIn(field, launch, f"launch does not use {field}")
            # The fp16 kernel stages halves into the same layout, so its request is a different
            # number for the same tile -- see the test below.
            if "rllConvKernelF16" in launch:
                self.assertIn("plan.shared16", launch, "the fp16 launch does not use plan.shared16")
            else:
                self.assertIn("plan.shared,", launch, "launch does not use plan.shared")

    def test_the_fp16_launch_asks_for_the_half_precision_lds_size(self):
        """The fp16 kernel stores halves; asking for the fp32 byte count doubles its footprint.

        This was the bug: `rllConvLdsBytes` priced a tile at four bytes per element and the fp16
        launch passed that straight to the driver, so every fp16 block reserved twice the LDS it
        touched. Nothing computes differently -- no numeric test can see it -- but on a device it
        is resident blocks given away for nothing. The plan now carries both numbers.
        """
        launches = re.findall(r"RLL_CONV_LAUNCH\(rllConv[A-Za-z0-9]+,.*?\);", self.cpp, flags=re.S)
        f16 = [l for l in launches if "rllConvKernelF16" in l]
        self.assertEqual(len(f16), 1, "the fp16 kernel must be launched exactly once")
        self.assertIn("plan.shared16", f16[0])
        for launch in launches:
            if "rllConvKernelF16" not in launch:
                self.assertNotIn("plan.shared16", launch,
                                 "an fp32 launch asks for the half-precision size")

        plan = extract_function(self.conv, "bool rllConvPlanPass")
        self.assertIn("plan->shared16 = static_cast<std::size_t>(rllConvLdsBytes(plan->t, 2, 2))",
                      plan, "the plan does not price the fp16 tile in halves")
        self.assertIn("plan->shared   = static_cast<std::size_t>(rllConvLdsBytes(plan->t, 2))", plan,
                      "the plan does not price the fp32 tile in floats")

    def test_the_kernels_do_not_recompute_the_tile(self):
        """The divergence bug: a kernel picking its own tile would ignore the launcher's plan.

        One version did exactly this -- `rllConvPickTile(32, g, 2)` inside every kernel -- so a
        wave64 launcher would have sized the grid for a 128-row tile while the kernel walked 64.
        """
        for kernel in ("rllConvKernel", "rllConvKernelF16", "rllConvDgradKernel",
                       "rllConvWgradKernel"):
            signature = re.search(rf"void {kernel}\(([^)]*)\)", self.conv)
            self.assertIsNotNone(signature, f"{kernel} not found")
            self.assertIn("ConvTile", signature.group(1),
                          f"{kernel} must take the tile from the launcher")
            self.assertIn("ConvGemmShape", signature.group(1))
            body = extract_function(self.conv, kernel)
            self.assertNotIn("rllConvPickTile", body,
                             f"{kernel} recomputes the tile instead of using the plan")

    def test_the_launch_path_declines_instead_of_guessing(self):
        self.assertIn("rllConvPlanPass", self.cpp)
        self.assertIn("plan->reject", (COMPAT / "conv.hpp").read_text())
        # A null operand, a failed plan and a launch error are all a clean false, never a launch.
        self.assertGreaterEqual(self.cpp.count("fetch_add"), 4,
                                "every refusal path must be counted, or a silent decline is invisible")
        self.assertIn("hipGetLastError() != hipSuccess", self.cpp,
                      "the launch result must be read after the launch")

    def test_the_launch_path_stays_recordable(self):
        """No allocation, no synchronisation, no copy: the same contract as the GEMM path."""
        for call in CAPTURE_HOSTILE:
            self.assertNotIn(call, self.cpp, f"conv_launch.cpp uses {call} inside a launch")
        self.assertIn("streamIsCapturing", self.cpp)
        self.assertIn("hipGetLastError", self.cpp.split("streamIsCapturing")[1][:400],
                      "a failed capture query must clear the sticky error")

    def test_the_device_limit_is_queried_and_has_a_floor(self):
        self.assertIn("hipDeviceAttributeMaxSharedMemoryPerBlock", self.cpp)
        self.assertIn("RLL_CONV_LDS_BUDGET", self.cpp,
                      "a failed LDS query must fall back to the budget, not to the maximum")

    def test_the_wave_comes_from_the_device_not_a_constant(self):
        self.assertIn("gcnArchName", self.cpp)
        self.assertIn("rllConvWaveFromArch", self.cpp)
        # The kernels must not hard-code a wave size either.
        self.assertNotIn("rllConvPickTile(32", self.conv)

    def test_the_block_size_the_plan_launches_is_the_one_the_kernels_declare(self):
        """`__launch_bounds__(N)` and `plan->block` are two statements of one number.

        A plan that launches 256 threads into a kernel written for 512 does not fail; it runs with
        half the threads the staging loops assume, which shows up as unwritten output rather than as
        an error. Pin both to the same value here.
        """
        conv = (COMPAT / "conv.hpp").read_text()
        bounds = set(re.findall(r"__launch_bounds__\((\d+)\)", conv))
        self.assertEqual(bounds, {"256"}, f"the kernels declare uneven launch bounds: {bounds}")
        self.assertIn("plan->block  = 256", conv,
                      "the plan launches a block size the kernels do not declare")

    def test_the_extractor_cannot_silently_return_nothing(self):
        """A helper that returns "" turns every `assertNotIn` on it into a pass.

        That is what happened here: `extract_function(conv, f"void {kernel}(")` searched for
        `void rllConvKernel((` and returned the empty string, so the "does not recompute the tile"
        assertion could never fail. The rule below is only worth its keep if the body it inspects
        is real.
        """
        conv = strip_comments((COMPAT / "conv.hpp").read_text())
        for kernel in CONV_KERNELS:
            body = extract_function(conv, kernel)
            self.assertGreater(len(body), 200, f"{kernel} body came back empty")
            self.assertIn("__syncthreads()", body, f"{kernel} body does not look like a kernel")

    def test_no_kernel_can_disagree_with_the_plan(self):
        problems = conv_tile_divergence_problems((COMPAT / "conv.hpp").read_text())
        self.assertEqual(problems, [], "a kernel can walk a tile the launcher did not size for")

    def test_the_rule_catches_the_bug_that_shipped(self):
        """Mutation: three ways to reintroduce the divergence, each must be reported.

        1. the original defect -- a kernel picking its own tile;
        2. a kernel whose base offsets no longer come from the plan's tile;
        3. a kernel that takes neither the tile nor the shape.
        The real header never changes; the mutations live in strings.
        """
        original = (COMPAT / "conv.hpp").read_text()
        self.assertEqual(conv_tile_divergence_problems(original), [], "the mutations below assume a "
                                                                     "clean starting point")

        recompute = original.replace(
            "    extern __shared__ float lds[];\n",
            "    extern __shared__ float lds[];\n"
            "    const ConvTile t2 = rllConvPickTile(32, g, 2);\n    (void)t2;\n",
            1,
        )
        self.assertNotEqual(recompute, original, "the mutation anchor moved")
        self.assertTrue(conv_tile_divergence_problems(recompute), "a kernel picking its own tile "
                                                                  "must be reported")

        hardcoded = original.replace("const int mBase = blockIdx.y * t.bm;",
                                     "const int mBase = blockIdx.y * 128;", 1)
        self.assertNotEqual(hardcoded, original, "the mutation anchor moved")
        self.assertTrue(conv_tile_divergence_problems(hardcoded), "a hard-coded tile extent must "
                                                                 "be reported")

        untaken = original.replace("Conv2dParams params, ConvGemmShape g,\n"
                                   "                                                     ConvTile t, int has_bias",
                                   "Conv2dParams params, int has_bias", 1)
        if untaken != original:  # the fwd signature spans lines; skip if the layout changed
            self.assertTrue(conv_tile_divergence_problems(untaken),
                            "a kernel that takes no tile must be reported")

    def test_a_gate_runner_actually_calls_it(self):
        """A launch path with no caller is still a claim. Gate 2 is the caller."""
        gate = GATE2_CONV.read_text()
        for call in ("convForward(", "convForwardF16(", "convDgrad(", "convWgrad("):
            self.assertIn(call, gate, f"gate 2 never calls {call}")
        self.assertIn("reference_forward", gate,
                      "the runner must compare against its own reference, not the host algorithm")
        self.assertNotIn("rllConvForward(", gate,
                         "comparing against the header's host algorithm would test one "
                         "implementation against itself")
        self.assertIn("SKIP (no HIP device)", gate)
        runner = ROOT / "verify" / "gate2_conv.sh"
        self.assertTrue(runner.is_file())
        self.assertIn("gate2_conv.sh", (ROOT / "verify" / "run_all.sh").read_text(),
                      "the new gate must be part of run_all.sh, or nobody runs it")


    def test_the_scalar_path_the_580_runs_is_the_one_the_host_tests_run(self):
        """gfx803 has no dot instruction, so it takes the scalar branch -- which must be the tested one.

        `runtime/dot_scalar.hpp` is included by both the shipped fallback and
        `tests/kernel_model_check.cpp`. On the host `__has_builtin(__builtin_amdgcn_sdot4)` is
        false, so the model check exercises exactly the branch a Polaris card executes. If either
        side stopped sharing that header, the RX 580's int8 arithmetic would become an assumption.
        """
        fallback = (ROOT / "runtime" / "non_wmma_fallback.hpp").read_text()
        scalar = (ROOT / "runtime" / "dot_scalar.hpp").read_text()
        self.assertIn('#include "dot_scalar.hpp"', fallback)
        for guard in ("__has_builtin(__builtin_amdgcn_sdot4)", "__has_builtin(__builtin_amdgcn_udot4)"):
            self.assertIn(guard, fallback, f"{guard} is missing: the kernel would not build for gfx803")
        for fn in ("rllScalarSdot4", "rllScalarUdot4", "rllScalarSdot8"):
            self.assertIn(fn, scalar, f"{fn} is not in the shared scalar header")
        model = (HERE / "kernel_model_check.cpp").read_text()
        self.assertIn('#include "dot_scalar.hpp"', model,
                      "the model check no longer shares the shipped scalar path")
        self.assertIn("rllScalarSdot4", model)
        self.assertIn("rllScalarSdot8", model)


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
