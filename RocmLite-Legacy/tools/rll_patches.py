"""The change set.

Every anchor below was copied out of `ROCm/rocm-libraries` @
`702906f4c0383fb294c4963f63a81b7865a71f35` (`projects/hipblaslt/…`) or out of this
repository's TheRock tree, and every one is verified by `apply_patches.py --check` before
it is used. If an anchor is missing, that is a CONFLICT to be resolved by a human who can
read the new source — not something to paper over with a regex.

Additive edits are `INSERT_AFTER` (the anchor survives, the inserted text does not contain
it, so a second run reads as APPLIED). `REPLACE` is used only where the replacement does
not contain the anchor. `patch_engine.Edit` enforces that rule, because the first draft of
this file got it wrong and appended every insertion twice.

Patch ids are stable; `--only <id>` applies exactly one.
"""

from __future__ import annotations

from pathlib import Path

from patch_engine import Edit, Op, Patch

#: Files shipped next to this module that are installed verbatim into the source tree.
_RUNTIME_DIR = Path(__file__).resolve().parent.parent / "runtime"

HIPBLASLT = "hipblaslt"
THEROCK = "therock"


def _runtime(name: str) -> str:
    path = _RUNTIME_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"runtime source missing: {path}")
    return path.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- P1
P1_ARCH_REGISTRATION = Patch(
    id="P1-gfx1031-arch-registration",
    title="Register gfx1031 (ISA 10.3.1) with TensileLite",
    rationale=(
        "SUPPORTED_ISA gates whether the generator will build kernels for an ISA at all, "
        "and architectureMap names the schedule, which decides the Logic/<schedule>/ "
        "directory and the ScheduleName root key. gfx803 is already registered "
        "('r9nano', IsaVersion(8,0,3)); gfx1031 is absent from both tables, so no library "
        "can be generated for a 6700 XT even by hand."
    ),
    sets=(HIPBLASLT,),
    edits=(
        Edit(
            id="P1a-SUPPORTED_ISA",
            path="tensilelite/tensilelite/Common/Architectures.py",
            op=Op.INSERT_AFTER,
            old="    IsaVersion(10, 3, 0),\n",
            new=(
                "    # RocmLite-Legacy: Navi 22 (RX 6700/6750 XT). Same ISA generation as\n"
                "    # gfx1030 with a separate stepping; no matrix cores, wave32.\n"
                "    IsaVersion(10, 3, 1),\n"
            ),
            note="append 10.3.1 to SUPPORTED_ISA",
        ),
        Edit(
            id="P1b-architectureMap",
            path="tensilelite/tensilelite/Common/Architectures.py",
            op=Op.INSERT_AFTER,
            old='    "gfx1030": "navi21",\n',
            new=(
                "    # RocmLite-Legacy: the schedule name doubles as the Logic/ subdirectory\n"
                "    # and as the ScheduleName root key of every generated logic file.\n"
                '    "gfx1031": "navi22",\n'
            ),
            note="map gfx1031 -> navi22 schedule",
        ),
    ),
)


# --------------------------------------------------------------------------- P2
P2_DOT2 = Patch(
    id="P2-gfx1031-dot2-allowlist",
    title="Admit gfx1031 to the VALU v_dot2_f32_f16 allowlist (fp16 only)",
    rationale=(
        "UseDotInstruction is the single switch that makes the non-MI (VALU) kernels use "
        "packed dot2 MACs instead of scalar FMAs. It currently admits ISA 9.4.2 (fp16) and "
        "9.5.0/gfx11* (fp16+bf16). RDNA2 implements v_dot2_f32_f16 and has no bf16 dot2, so "
        "gfx1031 belongs in the fp16-only group. Optional because it changes generated "
        "assembly for a target with no CI coverage in this tree: if rocisa rejects the "
        "instruction spelling for gfx10.3, library creation asserts and the build stops. "
        "Enable it after gate 0 shows the assembler accepts it."
    ),
    optional=True,
    sets=(HIPBLASLT, "dot2"),
    edits=(
        Edit(
            id="P2a-UseDotInstruction",
            path="tensilelite/tensilelite/SolutionStructs/Solution.py",
            op=Op.REPLACE,
            old=(
                '    state["UseDotInstruction"] = (not state["EnableMatrixInstruction"]) \\\n'
                '      and state["ProblemType"]["HighPrecisionAccumulate"] \\\n'
                '      and ((state["ISA"] == IsaVersion(9,4,2) and state["ProblemType"]["DataType"].isHalf()) \\\n'
                '      or ((state["ISA"] == IsaVersion(9,5,0) or state["ISA"][0] == 11) \\\n'
                '          and (state["ProblemType"]["DataType"].isBFloat16() or state["ProblemType"]["DataType"].isHalf())))\n'
            ),
            new=(
                '    # RocmLite-Legacy: gfx10.3 (RDNA2) has v_dot2_f32_f16 but no bf16 dot2,\n'
                '    # so it joins the fp16-only group rather than the gfx950/gfx11 group.\n'
                '    _rllDot2Isa = IsaVersion(10, 3, 1)\n'
                '    state["UseDotInstruction"] = ((not state["EnableMatrixInstruction"])\n'
                '      and state["ProblemType"]["HighPrecisionAccumulate"]\n'
                '      and (((state["ISA"] == IsaVersion(9,4,2) and state["ProblemType"]["DataType"].isHalf())\n'
                '            or ((state["ISA"] == IsaVersion(9,5,0) or state["ISA"][0] == 11)\n'
                '                and (state["ProblemType"]["DataType"].isBFloat16() or state["ProblemType"]["DataType"].isHalf())))\n'
                '           or (state["ISA"] == _rllDot2Isa and state["ProblemType"]["DataType"].isHalf())))\n'
            ),
            note="widen the dot2 allowlist to 10.3.1 for fp16 only",
        ),
    ),
)


# --------------------------------------------------------------------------- P3
P3_LAZY_LOADING = Patch(
    id="P3-gfx1031-lazy-loading",
    title="Map gcnArchName gfx1031 to LazyLoadingInit::gfx1031",
    rationale=(
        "getLazyLoadingArch() jumps from gfx1030 to gfx1100, so a Navi 22 card resolves to "
        "LazyLoadingInit::None and the lazy loader preloads no library at all. The enum "
        "member and its 'TensileLibrary_*_gfx1031' regex already exist in "
        "tensilelite/include/Tensile/PlaceholderLibrary.hpp, so this is purely the missing "
        "branch — no ABI change, no new enum value."
    ),
    sets=(HIPBLASLT,),
    edits=(
        Edit(
            id="P3a-getLazyLoadingArch",
            path="library/src/amd_detail/rocblaslt/src/tensile_host.cpp",
            op=Op.INSERT_AFTER,
            old=(
                '        else if(deviceString.find("gfx1030") != std::string::npos)\n'
                "        {\n"
                "            return TensileLite::LazyLoadingInit::gfx1030;\n"
                "        }\n"
            ),
            new=(
                '        else if(deviceString.find("gfx1031") != std::string::npos)\n'
                "        {\n"
                "            // RocmLite-Legacy: Navi 22 / RX 6700 XT family.\n"
                "            return TensileLite::LazyLoadingInit::gfx1031;\n"
                "        }\n"
            ),
            note="add the gfx1031 branch after gfx1030",
        ),
    ),
)


# --------------------------------------------------------------------------- P4
P4_FALLBACK = Patch(
    id="P4-non-wmma-fallback",
    title="Non-WMMA VALU fallback when Tensile has no solution",
    rationale=(
        "Tensile returns not_implemented / not_supported for problems the catalog cannot "
        "serve — which on a VALU-only target is most exotic epilogues until the bootstrap "
        "library grows. The hook sits immediately after runContractionProblem() in "
        "rocblaslt_matmul_impl(), where m/n/k, leading dims, batch strides, dtypes, "
        "epilogue, alpha, beta and stream are already in scope as function locals, so the "
        "fallback needs no descriptor re-parsing. It runs only after Tensile's own search "
        "fails, so targets with real libraries cannot be affected."
    ),
    sets=(HIPBLASLT,),
    edits=(
        Edit(
            id="P4a-include",
            path="library/src/amd_detail/rocblaslt/src/rocblaslt_mat.cpp",
            op=Op.INSERT_AFTER,
            old='#include "tensile_host.hpp"\n',
            new=(
                "#if defined(ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA)\n"
                '#include "non_wmma_dispatch.hpp"\n'
                "#endif\n"
            ),
            note="include the dispatcher, only in fallback builds",
        ),
        Edit(
            id="P4b-hook",
            path="library/src/amd_detail/rocblaslt/src/rocblaslt_mat.cpp",
            op=Op.INSERT_AFTER,
            old=(
                "    rocblaslt_status st = runContractionProblem(handle, algo, problem, gemmData);\n"
                "    adaptive.reset();\n"
            ),
            new=(
                "\n"
                "#if defined(ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA)\n"
                "    // RocmLite-Legacy: VALU fallback, only after Tensile's own search failed.\n"
                "    // Everything the dispatcher needs is already a local here.\n"
                "    if((st == rocblaslt_status_not_implemented || st == rocblaslt_status_not_supported)\n"
                "       && rocblaslt_nonwmma::tryDispatch(handle,\n"
                "                                        matmul_descr,\n"
                "                                        A,\n"
                "                                        B,\n"
                "                                        C,\n"
                "                                        D,\n"
                "                                        matA,\n"
                "                                        matB,\n"
                "                                        matC,\n"
                "                                        matD,\n"
                "                                        alpha,\n"
                "                                        beta,\n"
                "                                        m,\n"
                "                                        n,\n"
                "                                        k,\n"
                "                                        lda,\n"
                "                                        ldb,\n"
                "                                        ldc,\n"
                "                                        ldd,\n"
                "                                        batch_stride_a,\n"
                "                                        batch_stride_b,\n"
                "                                        batch_stride_c,\n"
                "                                        batch_stride_d,\n"
                "                                        type_a,\n"
                "                                        type_b,\n"
                "                                        type_c,\n"
                "                                        type_d,\n"
                "                                        bias_type,\n"
                "                                        epilogue,\n"
                "                                        stream))\n"
                "    {\n"
                "        st = rocblaslt_status_success;\n"
                "    }\n"
                "#endif\n"
            ),
            note="insert the fallback call after runContractionProblem",
        ),
        Edit(
            id="P4c-cmake-source",
            path="library/src/amd_detail/rocblaslt/src/CMakeLists.txt",
            op=Op.INSERT_AFTER,
            old=(
                "if(HIPBLASLT_ENABLE_LOCAL_KERNELS)\n"
                "    target_sources(hipblaslt\n"
                "        PRIVATE\n"
                '            "${CMAKE_CURRENT_SOURCE_DIR}/local_kernel_store.cpp"\n'
                "    )\n"
                "endif()\n"
            ),
            new=(
                "\n"
                "# RocmLite-Legacy: non-WMMA VALU fallback for targets without matrix cores\n"
                "# (gfx1031 / gfx803). OFF by default so stock builds are unchanged.\n"
                "option(ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA\n"
                '    "Enable the non-WMMA VALU GEMM+epilogue fallback (gfx1031, gfx906, gfx900, gfx803)" OFF)\n'
                "if(ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA)\n"
                "    target_sources(hipblaslt\n"
                "        PRIVATE\n"
                '            "${CMAKE_CURRENT_SOURCE_DIR}/non_wmma_dispatch.cpp"\n'
                "    )\n"
                "    target_compile_definitions(hipblaslt PRIVATE ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA)\n"
                "endif()\n"
            ),
            note="add the dispatcher translation unit behind an OFF-by-default option",
        ),
        Edit(
            id="P4d-header",
            path="library/src/amd_detail/rocblaslt/src/non_wmma_fallback.hpp",
            op=Op.CREATE,
            new=_runtime("non_wmma_fallback.hpp"),
            note="device kernel (corrected)",
        ),
        Edit(
            id="P4e-dispatch-header",
            path="library/src/amd_detail/rocblaslt/src/non_wmma_dispatch.hpp",
            op=Op.CREATE,
            new=_runtime("non_wmma_dispatch.hpp"),
            note="host dispatch declaration",
        ),
        Edit(
            id="P4f2-dot-primitives",
            path="library/src/amd_detail/rocblaslt/src/dot_scalar.hpp",
            op=Op.CREATE,
            new=_runtime("dot_scalar.hpp"),
            note="scalar integer dot fallbacks, included by the kernel header",
        ),
        Edit(
            id="P4f-dispatch-source",
            path="library/src/amd_detail/rocblaslt/src/non_wmma_dispatch.cpp",
            op=Op.CREATE,
            new=_runtime("non_wmma_dispatch.cpp"),
            note="host dispatch implementation",
        ),
    ),
)


# --------------------------------------------------------------------------- P5
P5_THEROCK = Patch(
    id="P5-therock-target-reinclude",
    title="Let a build re-include an excluded target per project (TheRock)",
    rationale=(
        "cmake/therock_amdgpu_targets.cmake excludes hipBLASLt from every gfx103X target "
        "(issue #1062). That exclusion is correct for stock hipBLASLt and must not be "
        "removed from the shared target table. This adds an opt-in include list, consulted "
        "by the two target filters in therock_subproject.cmake, that a gfx1031 build sets "
        "for hipBLASLt only. With nothing set, both filters produce exactly the lists they "
        "produce today."
    ),
    optional=True,
    sets=(THEROCK,),
    edits=(
        Edit(
            id="P5a-new-override-file",
            path="cmake/therock_legacy_target_overrides.cmake",
            op=Op.CREATE,
            new=(
                "# Copyright Advanced Micro Devices, Inc.\n"
                "# SPDX-License-Identifier: MIT\n"
                "#\n"
                "# RocmLite-Legacy: per-project re-inclusion of GPU targets that\n"
                "# therock_amdgpu_targets.cmake excludes by policy (EXCLUDE_TARGET_PROJECTS).\n"
                "#\n"
                "# The exclusion table encodes 'stock <project> cannot serve <target>'. When a\n"
                "# project is patched to serve a target, that is a property of the *build*, not\n"
                "# of the architecture, so it is expressed here and consumed by the two target\n"
                "# filters in therock_subproject.cmake. Unset, behaviour is identical to before.\n"
                "\n"
                "option(THEROCK_ENABLE_ROCM_LITE_LEGACY\n"
                '  "Allow patched projects to opt in to targets they are excluded from" OFF)\n'
                "\n"
                "if(THEROCK_ENABLE_ROCM_LITE_LEGACY)\n"
                "  # hipBLASLt serves gfx1031 once TensileLite can generate a VALU-only\n"
                "  # library for it (see RocmLite-Legacy/). gfx803 stays excluded: this release\n"
                "  # ships no wave64 logic and no gfx803 kernel path.\n"
                "  set_property(GLOBAL APPEND PROPERTY\n"
                "    THEROCK_AMDGPU_PROJECT_TARGET_INCLUDES_hipBLASLt gfx1031)\n"
                "  message(STATUS\n"
                '    "RocmLite-Legacy: hipBLASLt re-included for gfx1031")\n'
                "endif(THEROCK_ENABLE_ROCM_LITE_LEGACY)\n"
            ),
            note="new override file; inert unless THEROCK_ENABLE_ROCM_LITE_LEGACY=ON",
        ),
        Edit(
            id="P5b-include",
            path="CMakeLists.txt",
            op=Op.INSERT_AFTER,
            old="include(therock_amdgpu_targets)\n",
            new="include(therock_legacy_target_overrides)\n",
            note="include the override file right after the target table",
        ),
        Edit(
            id="P5c-filter-honours-includes",
            path="cmake/therock_subproject.cmake",
            op=Op.INSERT_AFTER,
            old=(
                "function(therock_filter_amdgpu_targets out_var project_name)\n"
                "  set(_filtered ${ARGN})\n"
                '  get_property(_excludes GLOBAL PROPERTY "THEROCK_AMDGPU_PROJECT_TARGET_EXCLUDES_${project_name}")\n'
            ),
            new=(
                "  # RocmLite-Legacy: a build may re-include a target for a project it has been\n"
                "  # patched to support (therock_legacy_target_overrides.cmake). Empty by\n"
                "  # default, so the filter below is unchanged for every other build.\n"
                '  get_property(_includes GLOBAL PROPERTY "THEROCK_AMDGPU_PROJECT_TARGET_INCLUDES_${project_name}")\n'
                "  if(_includes)\n"
                "    list(REMOVE_ITEM _excludes ${_includes})\n"
                "  endif()\n"
            ),
            note="honour THEROCK_AMDGPU_PROJECT_TARGET_INCLUDES_<project> at declare time",
        ),
        Edit(
            id="P5d-activate-filter-honours-includes",
            path="cmake/therock_subproject.cmake",
            op=Op.INSERT_AFTER,
            old=(
                "function(_therock_filter_project_gpu_targets out_var target_name)\n"
                '  get_property(_excludes GLOBAL PROPERTY "THEROCK_AMDGPU_PROJECT_TARGET_EXCLUDES_${target_name}")\n'
            ),
            new=(
                "  # RocmLite-Legacy: mirror of the include override in the filter above, so\n"
                "  # that activation agrees with the declare-time decision.\n"
                '  get_property(_includes GLOBAL PROPERTY "THEROCK_AMDGPU_PROJECT_TARGET_INCLUDES_${target_name}")\n'
                "  if(_includes)\n"
                "    list(REMOVE_ITEM _excludes ${_includes})\n"
                "  endif()\n"
            ),
            note="same override during subproject activation",
        ),
    ),
)


ALL_PATCHES = (P1_ARCH_REGISTRATION, P3_LAZY_LOADING, P4_FALLBACK, P2_DOT2, P5_THEROCK)
