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
        Edit(
            id="P1c-Processor-enum",
            path="tensilelite/include/Tensile/AMDGPU.hpp",
            op=Op.INSERT_AFTER,
            old="            gfx1030 = 1030,\n",
            new=(
                "            // RocmLite-Legacy: Navi 22 (RX 6700 XT), ISA 10.3.1.\n"
                "            gfx1031 = 1031,\n"
            ),
            note="add gfx1031 to the C++ AMDGPU::Processor enum",
        ),
        Edit(
            id="P1d-Processor-toProcessor",
            path="tensilelite/include/Tensile/AMDGPU.hpp",
            op=Op.INSERT_AFTER,
            old=(
                '            else if(archName.find("gfx1030") != std::string::npos)\n'
                "            {\n"
                "                return Processor::gfx1030;\n"
                "            }\n"
            ),
            new=(
                '            else if(archName.find("gfx1031") != std::string::npos)\n'
                "            {\n"
                "                return Processor::gfx1031;\n"
                "            }\n"
            ),
            note="map gcnArchName gfx1031 -> Processor::gfx1031",
        ),
        Edit(
            id="P1e-Processor-toString",
            path="tensilelite/include/Tensile/AMDGPU.hpp",
            op=Op.INSERT_AFTER,
            old=(
                "            case AMDGPU::Processor::gfx1030:\n"
                '                return "gfx1030";\n'
            ),
            new=(
                "            case AMDGPU::Processor::gfx1031:\n"
                '                return "gfx1031";\n'
            ),
            note="toString(Processor) spells gfx1031 so SolutionState hardware predicates match",
        ),
        Edit(
            id="P1f-Processor-serialization",
            path="tensilelite/include/Tensile/Serialization/Predicates.hpp",
            op=Op.INSERT_AFTER,
            old='                iot::enumCase(io, value, "gfx1030", AMDGPU::Processor::gfx1030);\n',
            new='                iot::enumCase(io, value, "gfx1031", AMDGPU::Processor::gfx1031);\n',
            note="serialize gfx1031 in the Processor EnumTraits (msgpack/yaml index)",
        ),
        Edit(
            id="P1g-SUPPORTED_ARCHITECTURES",
            path="cmake/tensilelite_supported_architectures.cmake",
            op=Op.INSERT_AFTER,
            old=(
                "set(SUPPORTED_ARCHITECTURES\n"
                '    "gfx908"\n'
                '    "gfx90a"\n'
            ),
            new=(
                "    # RocmLite-Legacy: Navi 22 (RX 6700/6750 XT).\n"
                '    "gfx1031"\n'
            ),
            note="add gfx1031 to the accepted GPU_TARGETS list",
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
            id="P4g-policy-header",
            path="library/src/amd_detail/rocblaslt/src/non_wmma_policy.hpp",
            op=Op.CREATE,
            new=_runtime("non_wmma_policy.hpp"),
            note="layout/epilogue policy header included by the dispatcher",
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


# --------------------------------------------------------------------------- P6
P6_VALU_CODEGEN = Patch(
    id="P6-gfx1031-valu-codegen",
    title="Fix non-MI VALU codegen for gfx1031 (TensileLite allocator, LocalRead, MACs)",
    rationale=(
        "Latest develop's VALU (non-MI) path regressed for the legacy component MACs "
        "and for sub-dword (b16) operands on RDNA2:\n"
        " - KernelWriter computed bpeA/bpeB and c.numVgprValu as floats for fp16 "
        "(0.5), which the nanobind RegisterPool rejects.\n"
        " - LocalReadVALU advanced its destination VGPR with a fractional blockWidth "
        "for DS_READ_U16 (0.5) and formatted it with %%u, collapsing every element "
        "load onto the same register; it also used VectorWidthA for B and for the "
        "LDS offset of B.\n"
        " - The non-MI register allocator sized BF16 operands as packed bytes "
        "(ThreadTile*bpe/4) while LocalReadVALU emits one DS_READ_U16 per element "
        "and FMA_BF16_HPA widened each packed pair in place, writing the second fp32 "
        "slot into the next PLR buffer. RDNA2 has no BF16 ALU/dot2 (the assembler "
        "rejects v_dot2_f32_bf16 for gfx1031; ISA has V_DOT2_F32_F16 only).\n"
        " - Legacy MAC components were not migrated to the current rocisa API "
        "(old __call__ signature, removed Module.addInst, Component.Priority now "
        "returns an SSetPrior item). This patch modernizes MAC_F16, MAC_F16_HPA, "
        "MAC_BF16_HPA, MAC_I8_HPA and MAC_I8X4, rewrites FMA_BF16_HPA for "
        "element-per-register widening (v_lshlrev_b32 dst,16,dst then v_fma_f32), "
        "and fixes the BF16 non-MI operand allocation.\n"
        "Verified on RX 6700 XT: 80/80 numeric hipBLASLt GEMM tests pass "
        "(5 shapes x 4 orientations NN/NT/TN/TT x HHS/HSS/SSS/BBS)."
    ),
    sets=(HIPBLASLT,),
    edits=(
        Edit(
            id="P6-MAC_BF16_HPA-py-imports",
            path="tensilelite/tensilelite/Components/MAC_BF16_HPA.py",
            op=Op.REPLACE,
            old=(
                'from rocisa.code import Module\n'
                'from rocisa.container import vgpr\n'
                'from rocisa.instruction import SSetPrior, VDot2F32BF16, VDot2CF32BF16\n'
                '\n'
                'from rocisa.enum import DataTypeEnum\n'
            ),
            new=(
                'from rocisa.code import Module\n'
                'from rocisa.container import vgpr\n'
                'from rocisa.instruction import SSetPrior, VDot2F32BF16, VDot2CF32BF16, VLShiftLeftB32, VFmaF32\n'
                '\n'
                'from rocisa.enum import DataTypeEnum\n'
            ),
            note="gfx1031 VALU codegen fix (MAC_BF16_HPA-py: imports)",
        ),
        Edit(
            id="P6-MAC_BF16_HPA-py-class-FMA-BF16-HPA",
            path="tensilelite/tensilelite/Components/MAC_BF16_HPA.py",
            op=Op.REPLACE,
            old=(
                'class FMA_BF16_HPA(MAC):\n'
                '    asmCaps = {"v_fma_f32": True}\n'
                '    kernel = {"ProblemType": {"MacDataTypeA": DataType(DataTypeEnum.BFloat16),\n'
                '                              "MacDataTypeB": DataType(DataTypeEnum.BFloat16),\n'
                '                              "HighPrecisionAccumulate": True},\n'
                '              "UseDotInstruction": False,\n'
                '              }\n'
                '\n'
                '    def __call__(self, writer, m, innerUnroll):\n'
                '        kernel = writer.states.kernel\n'
                '        module = Module("FMA_BF16_HPA")\n'
                '        module.addComment(self.commentHeader())\n'
                '        priority = Component.Priority.find(writer)\n'
                '\n'
                '        vars = {}\n'
                '        vars["m"] = m\n'
                '        vars["ThreadTile0"] = kernel["ThreadTile0"]\n'
                '        vars["ThreadTile0Half"] = kernel["ThreadTile0"] // 2\n'
                '\n'
                '        for iui in range(0, innerUnroll):\n'
                '            vars["iui"] = iui\n'
                '            for blockA in range(kernel["ThreadTileA"]//2-1, -1, -1):\n'
                '                vars["blockA"] = blockA\n'
                '                dst = "v[vgprValuA_X{m}_I{iui}+{blockA}*2+1]".format_map(vars)\n'
                '                src = "v[vgprValuA_X{m}_I{iui}+{blockA}]".format_map(vars)\n'
                '                module.addInst("v_and_b32", dst, "0xffff0000", src, "")\n'
                '                dst = "v[vgprValuA_X{m}_I{iui}+{blockA}*2]".format_map(vars)\n'
                '                module.addInst("v_lshlrev_b32", dst, 16, src, "")\n'
                '            for blockB in range(kernel["ThreadTileB"]//2-1, -1, -1):\n'
                '                vars["blockB"] = blockB\n'
                '                dst = "v[vgprValuB_X{m}_I{iui}+{blockB}*2+1]".format_map(vars)\n'
                '                src = "v[vgprValuB_X{m}_I{iui}+{blockB}]".format_map(vars)\n'
                '                module.addInst("v_and_b32", dst, "0xffff0000", src, "")\n'
                '                dst = "v[vgprValuB_X{m}_I{iui}+{blockB}*2]".format_map(vars)\n'
                '                module.addInst("v_and_b32", dst, 16, src, "")\n'
                '\n'
                '        for block1 in range(0, kernel["ThreadTile1"]//2):\n'
                '            vars["block1"] = block1\n'
                '            for block0 in range(0, kernel["ThreadTile0"]//2):\n'
                '                vars["block0"] = block0\n'
                '                if kernel["ProblemType"]["HighPrecisionAccumulate"]:\n'
                '                    # we treat HighPrecisionAccumulate as expanded packed math\n'
                '                    for iui in range(0, innerUnroll):\n'
                '                        vars["iui"] = iui\n'
                '\n'
                '                        vars["blockA"] = block0 if writer.tPB["tile01Idx"] else block1\n'
                '                        vars["blockB"] = block1 if writer.tPB["tile01Idx"] else block0\n'
                '\n'
                '                        aStr0 = "v[vgprValuA_X{m}_I{iui}+{blockA}*2+0]".format_map(vars)\n'
                '                        aStr1 = "v[vgprValuA_X{m}_I{iui}+{blockA}*2+1]".format_map(vars)\n'
                '                        bStr0 = "v[vgprValuB_X{m}_I{iui}+{blockB}*2+0]".format_map(vars)\n'
                '                        bStr1 = "v[vgprValuB_X{m}_I{iui}+{blockB}*2+1]".format_map(vars)\n'
                '\n'
                '                        cidx = block0*2 + block1*kernel["ThreadTile0"]*2 + 0\n'
                '                        cStr = "v[vgprValuC+{block0}*2+{block1}*{ThreadTile0}*2+0*2+0]".format_map(vars)\n'
                '                        module.addInst("v_fma_f32", cStr, aStr0, bStr0, cStr, "ValuC[%u]" % cidx)\n'
                '\n'
                '                        module.add(priority(writer, 1, "Raise priority while processing macs"))\n'
                '\n'
                '                        aStr = aStr1 if writer.tPB["tile01Idx"] else aStr0\n'
                '                        bStr = bStr0 if writer.tPB["tile01Idx"] else bStr1\n'
                '                        cidx = block0*2 + block1*kernel["ThreadTile0"]*2 + 1\n'
                '                        cStr = "v[vgprValuC+{block0}*2+{block1}*{ThreadTile0}*2+0*2+1]".format_map(vars) # *2 b/c of fp32\n'
                '                        module.addInst("v_fma_f32", cStr, aStr, bStr, cStr, "ValuC[%u]" % cidx)\n'
                '\n'
                '                        aStr = aStr0 if writer.tPB["tile01Idx"] else aStr1\n'
                '                        bStr = bStr1 if writer.tPB["tile01Idx"] else bStr0\n'
                '                        cidx = block0*2 + block1*kernel["ThreadTile0"]*2 + kernel["ThreadTile0"] + 0\n'
                '                        cStr = "v[vgprValuC+{block0}*2+{block1}*{ThreadTile0}*2+{ThreadTile0Half}*2+0]".format_map(vars)\n'
                '                        module.addInst("v_fma_f32", cStr, aStr, bStr, cStr, "ValuC[%u]" % cidx)\n'
                '\n'
                '                        cidx = block0*2 + block1*kernel["ThreadTile0"]*2 + kernel["ThreadTile0"] + 1\n'
                '                        cStr = "v[vgprValuC+{block0}*2+{block1}*{ThreadTile0}*2+{ThreadTile0Half}*2+1]".format_map(vars)\n'
                '                        module.addInst("v_fma_f32", cStr, aStr1, bStr1, cStr, "ValuC[%u]" % cidx)\n'
                '                        """\n'
                '                        ignore this, not quite correct for mixed precision\n'
                '                        D.f[31:16] = S0.f[31:16] * S1.f[31:16] + S2.f[31:16]\n'
                '                        D.f[15:00] = S0.f[15:00] * S1.f[15:00] + S2.f[15:00]\n'
                '                        C[0] = A[0]*B[0]+D[0]\n'
                '                        C[1] = A[1]*B[1]+D[1]\n'
                '                        """\n'
                '                        #module.add(self.getBomb(-13))\n'
                '\n'
                '        module.add(priority(writer, 0, "Reset priority after macs"))\n'
                '        return module\n'
                '\n'
            ),
            new=(
                'class FMA_BF16_HPA(MAC):\n'
                '    asmCaps = {"v_fma_f32": True}\n'
                '    kernel = {"ProblemType": {"MacDataTypeA": DataType(DataTypeEnum.BFloat16),\n'
                '                              "MacDataTypeB": DataType(DataTypeEnum.BFloat16),\n'
                '                              "HighPrecisionAccumulate": True},\n'
                '              "UseDotInstruction": False,\n'
                '              }\n'
                '\n'
                '    def __call__(self, writer, tPA, tPB, m, innerUnroll):\n'
                '        kernel = writer.states.kernel\n'
                '        module = Module("FMA_BF16_HPA")\n'
                '        module.addComment(self.commentHeader())\n'
                '\n'
                "        # NOTE: rocisa's vgpr(name) parser (generateRegName in container.cpp)\n"
                "        # splits on '+' and runs std::stoi() on each term. An unevaluated\n"
                '        # expression such as "ValuC+2*2" is silently truncated to offset 2.\n'
                '        # Always evaluate offsets to plain integers before calling vgpr().\n'
                '        def reg(base, off):\n'
                '            return vgpr("%s+%d" % (base, off))\n'
                '\n'
                '        # RDNA2 has no BF16 ALU and no BF16 dot2. LocalReadVALU (VectorWidth=1,\n'
                '        # b16 -> DS_READ_U16) stores each bf16 element in its own VGPR, zero\n'
                '        # extended in bits [15:0]. Widen every element in place to fp32 by\n'
                '        # shifting it into bits [31:16] (bf16 is the upper half of fp32).\n'
                '        ThreadTile0 = kernel["ThreadTile0"]\n'
                '        for iui in range(0, innerUnroll):\n'
                '            aBase = "ValuA_X%d_I%d" % (m, iui)\n'
                '            bBase = "ValuB_X%d_I%d" % (m, iui)\n'
                '            aCount, bCount = kernel["ThreadTileA"], kernel["ThreadTileB"]\n'
                '            for a in range(aCount):\n'
                '                r = reg(aBase, a)\n'
                '                module.add(VLShiftLeftB32(dst=r, shiftHex=16, src=r))\n'
                '            for b in range(bCount):\n'
                '                r = reg(bBase, b)\n'
                '                module.add(VLShiftLeftB32(dst=r, shiftHex=16, src=r))\n'
                '\n'
                '        if kernel["ProblemType"]["HighPrecisionAccumulate"]:\n'
                '            for idx1 in range(0, kernel["ThreadTile1"]):\n'
                '                for idx0 in range(0, ThreadTile0):\n'
                '                    for iui in range(0, innerUnroll):\n'
                '                        aBase = "ValuA_X%d_I%d" % (m, iui)\n'
                '                        bBase = "ValuB_X%d_I%d" % (m, iui)\n'
                '                        a = idx0 if tPB["tile01Idx"] else idx1\n'
                '                        b = idx1 if tPB["tile01Idx"] else idx0\n'
                '                        aStr = reg(aBase, a)\n'
                '                        bStr = reg(bBase, b)\n'
                '                        cIdx = idx0 + idx1*ThreadTile0\n'
                '                        cV = reg("ValuC", cIdx)\n'
                '                        module.add(VFmaF32(dst=cV, src0=aStr, src1=bStr, src2=cV,\n'
                '                                           comment="ValuC[%u]" % cIdx))\n'
                '                        if idx1 == 0 and idx0 == 0 and iui == 0:\n'
                '                            module.add(SSetPrior(prior=1, comment="Raise priority while processing macs"))\n'
                '\n'
                '        module.add(SSetPrior(prior=0, comment="Reset priority after macs"))\n'
                '        return module\n'
                '\n'
            ),
            note="gfx1031 VALU codegen fix (MAC_BF16_HPA-py: class-FMA-BF16-HPA)",
        ),
        Edit(
            id="P6-MAC_F16_HPA-py-imports",
            path="tensilelite/tensilelite/Components/MAC_F16_HPA.py",
            op=Op.REPLACE,
            old=(
                'from rocisa.code import Module\n'
                'from rocisa.container import vgpr\n'
                'from rocisa.enum import DataTypeEnum\n'
                'from rocisa.instruction import SSetPrior, VDot2F32F16, VDot2CF32F16\n'
                '\n'
            ),
            new=(
                'from rocisa.code import Module\n'
                'from rocisa.container import VOP3PModifiers, vgpr\n'
                'from rocisa.enum import DataTypeEnum\n'
                'from rocisa.instruction import SSetPrior, VDot2F32F16, VDot2CF32F16, VFmaMixF32, VMadMixF32\n'
                '\n'
            ),
            note="gfx1031 VALU codegen fix (MAC_F16_HPA-py: imports)",
        ),
        Edit(
            id="P6-MAC_F16_HPA-py-class-FMA-F16-HPA-MAD-MIX",
            path="tensilelite/tensilelite/Components/MAC_F16_HPA.py",
            op=Op.REPLACE,
            old=(
                'class FMA_F16_HPA_MAD_MIX(MAC):\n'
                "    asmCaps = lambda caps: caps['v_mad_mix_f32'] or caps['v_fma_mix_f32']\n"
                '    #archCaps = {}\n'
                '    kernel = {"ProblemType": {"MacDataTypeA": DataType(DataTypeEnum.Half),\n'
                '                              "MacDataTypeB": DataType(DataTypeEnum.Half),\n'
                '                              "HighPrecisionAccumulate": True},\n'
                '              "UseDotInstruction": False,\n'
                '             }\n'
                '\n'
                '    def __call__(self, writer, m, innerUnroll):\n'
                '        kernel = writer.states.kernel\n'
                '\n'
                '        module = Module("FMA_F16_HPA_MAD_MIX")\n'
                '        module.addComment(self.commentHeader())\n'
                '        priority = Component.Priority.find(writer)\n'
                '\n'
                '        vars = {}\n'
                '\n'
                '        if writer.states.asmCaps["v_fma_mix_f32"]:\n'
                '            instruction = "v_fma_mix_f32"\n'
                '        else:\n'
                '            instruction = "v_mad_mix_f32"\n'
                '\n'
                '        vars["m"] = m\n'
                '        vars["kernel"] = kernel\n'
                '\n'
                '        vars["ThreadTile0"] = kernel["ThreadTile0"]\n'
                '        vars["ThreadTile1"] = kernel["ThreadTile1"]\n'
                '\n'
                '        vars["Half_ThreadTile0"] = kernel["ThreadTile0"] // 2\n'
                '        vars["Half_ThreadTile1"] = kernel["ThreadTile1"] // 2\n'
                '\n'
                '        for block1 in range(0, kernel["ThreadTile1"]//2):\n'
                '            for block0 in range(0, kernel["ThreadTile0"]//2):\n'
                '                for iui in range(0, innerUnroll):\n'
                '                    vars["block0"] = block0\n'
                '                    vars["block1"] = block1\n'
                '                    vars["blockA"] = block0 if writer.tPA["tileIdx"] == 0 else block1\n'
                '                    vars["blockB"] = block1 if writer.tPB["tileIdx"] != 0 else block0\n'
                '                    vars["iui"] = iui\n'
                '\n'
                '                    vars["aBase"] = "vgprValuA_X{m}_I{iui}".format_map(vars)\n'
                '                    vars["bBase"] = "vgprValuB_X{m}_I{iui}".format_map(vars)\n'
                '\n'
                '                    vars["cIdxExpr"] = "{block0}*2 + {block1}*{ThreadTile0}*2 + 0*2 + 0".format_map(vars)\n'
                '                    cidx = eval(vars["cIdxExpr"])\n'
                '                    cStr = "v[vgprValuC + {cIdxExpr}]".format_map(vars) # *2 b/c of fp32\n'
                '                    aStr = "v[{aBase}+{blockA}]".format_map(vars)\n'
                '                    bStr = "v[{bBase}+{blockB}]".format_map(vars)\n'
                '                    module.addInst(instruction, cStr, aStr, bStr, cStr, "op_sel:[0,0,0]", "op_sel_hi:[1,1,0]", "ValuC[%u] iui=%u" % (cidx, vars["iui"]))\n'
                '\n'
                '                    module.add(priority(writer, 1, "Raise priority while processing macs"))\n'
                '\n'
                '                    vars["cIdxExpr"] = "{block0}*2 + {block1}*{ThreadTile0}*2 + 0*2 + 1".format_map(vars)\n'
                '                    cidx  = eval(vars["cIdxExpr"])\n'
                '                    cStr  = "v[vgprValuC + {cIdxExpr}]".format_map(vars) # *2 b/c of fp32\n'
                '                    opSel = "op_sel:[1,0,0]" if writer.tPA["tileIdx"] == 0 else "op_sel:[0,1,0]"\n'
                '                    module.addInst(instruction, cStr, aStr, bStr, cStr, opSel, "op_sel_hi:[1,1,0]", "ValuC[%u]" % cidx)\n'
                '\n'
                '                    vars["cIdxExpr"] = "{block0}*2 + {block1}*{ThreadTile0}*2 + {Half_ThreadTile0}*2 + 0".format_map(vars)\n'
                '                    cidx  = eval(vars["cIdxExpr"])\n'
                '                    cStr  = "v[vgprValuC+{cIdxExpr}]".format_map(vars)\n'
                '                    opSel = "op_sel:[0,1,0]" if writer.tPA["tileIdx"] == 0 else "op_sel:[1,0,0]"\n'
                '                    module.addInst(instruction, cStr, aStr, bStr, cStr, opSel, "op_sel_hi:[1,1,0]", "ValuC[%u]" % cidx)\n'
                '\n'
                '                    vars["cIdxExpr"] = "{block0}*2+{block1}*{ThreadTile0}*2+{Half_ThreadTile0}*2+1".format_map(vars)\n'
                '                    cidx = eval(vars["cIdxExpr"])\n'
                '                    cStr = "v[vgprValuC+{cIdxExpr}]".format_map(vars)\n'
                '                    module.addInst(instruction, cStr, aStr, bStr, cStr, "op_sel:[1,1,0]", "op_sel_hi:[1,1,0]", "ValuC[%u]" % cidx)\n'
                '\n'
                '        module.add(priority(writer, 0, "Reset priority after macs"))\n'
                '\n'
                '        return module\n'
            ),
            new=(
                'class FMA_F16_HPA_MAD_MIX(MAC):\n'
                "    asmCaps = lambda caps: caps['v_mad_mix_f32'] or caps['v_fma_mix_f32']\n"
                '    #archCaps = {}\n'
                '    kernel = {"ProblemType": {"MacDataTypeA": DataType(DataTypeEnum.Half),\n'
                '                              "MacDataTypeB": DataType(DataTypeEnum.Half),\n'
                '                              "HighPrecisionAccumulate": True},\n'
                '              "UseDotInstruction": False,\n'
                '             }\n'
                '\n'
                '    def __call__(self, writer, tPA, tPB, m, innerUnroll):\n'
                '        kernel = writer.states.kernel\n'
                '\n'
                '        module = Module("FMA_F16_HPA_MAD_MIX")\n'
                '        module.addComment(self.commentHeader())\n'
                '        priority = Component.Priority.find(writer)\n'
                '\n'
                '        vars = {}\n'
                '\n'
                '        if writer.states.asmCaps["v_fma_mix_f32"]:\n'
                '            instruction = VFmaMixF32\n'
                '        else:\n'
                '            instruction = VMadMixF32\n'
                '\n'
                '        vars["m"] = m\n'
                '        vars["kernel"] = kernel\n'
                '\n'
                '        vars["ThreadTile0"] = kernel["ThreadTile0"]\n'
                '        vars["ThreadTile1"] = kernel["ThreadTile1"]\n'
                '\n'
                '        vars["Half_ThreadTile0"] = kernel["ThreadTile0"] // 2\n'
                '        vars["Half_ThreadTile1"] = kernel["ThreadTile1"] // 2\n'
                '\n'
                '        for block1 in range(0, kernel["ThreadTile1"]//2):\n'
                '            for block0 in range(0, kernel["ThreadTile0"]//2):\n'
                '                for iui in range(0, innerUnroll):\n'
                '                    vars["block0"] = block0\n'
                '                    vars["block1"] = block1\n'
                '                    vars["blockA"] = block0 if tPA["tileIdx"] == 0 else block1\n'
                '                    vars["blockB"] = block1 if tPB["tileIdx"] != 0 else block0\n'
                '                    vars["iui"] = iui\n'
                '\n'
                '                    aStr = vgpr("ValuA_X{m}_I{iui}+{blockA}".format_map(vars))\n'
                '                    bStr = vgpr("ValuB_X{m}_I{iui}+{blockB}".format_map(vars))\n'
                '\n'
                '                    cidx = eval("{block0}*2 + {block1}*{ThreadTile0}*2 + 0*2 + 0".format_map(vars))\n'
                '                    cStr = vgpr("ValuC+%d" % cidx)\n'
                '                    module.add(instruction(dst=cStr, src0=aStr, src1=bStr, src2=cStr,\n'
                '                        vop3=VOP3PModifiers(op_sel=[0,0,0], op_sel_hi=[1,1,0]),\n'
                '                        comment="ValuC[%u] iui=%u" % (cidx, vars["iui"])))\n'
                '\n'
                '                    module.add(SSetPrior(prior=1, comment="Raise priority while processing macs"))\n'
                '\n'
                '                    cidx = eval("{block0}*2 + {block1}*{ThreadTile0}*2 + 0*2 + 1".format_map(vars))\n'
                '                    cStr = vgpr("ValuC+%d" % cidx)\n'
                '                    opSel = [1,0,0] if tPA["tileIdx"] == 0 else [0,1,0]\n'
                '                    module.add(instruction(dst=cStr, src0=aStr, src1=bStr, src2=cStr,\n'
                '                        vop3=VOP3PModifiers(op_sel=opSel, op_sel_hi=[1,1,0]),\n'
                '                        comment="ValuC[%u]" % cidx))\n'
                '\n'
                '                    cidx = eval("{block0}*2 + {block1}*{ThreadTile0}*2 + {Half_ThreadTile0}*2 + 0".format_map(vars))\n'
                '                    cStr = vgpr("ValuC+%d" % cidx)\n'
                '                    opSel = [0,1,0] if tPA["tileIdx"] == 0 else [1,0,0]\n'
                '                    module.add(instruction(dst=cStr, src0=aStr, src1=bStr, src2=cStr,\n'
                '                        vop3=VOP3PModifiers(op_sel=opSel, op_sel_hi=[1,1,0]),\n'
                '                        comment="ValuC[%u]" % cidx))\n'
                '\n'
                '                    cidx = eval("{block0}*2+{block1}*{ThreadTile0}*2+{Half_ThreadTile0}*2+1".format_map(vars))\n'
                '                    cStr = vgpr("ValuC+%d" % cidx)\n'
                '                    module.add(instruction(dst=cStr, src0=aStr, src1=bStr, src2=cStr,\n'
                '                        vop3=VOP3PModifiers(op_sel=[1,1,0], op_sel_hi=[1,1,0]),\n'
                '                        comment="ValuC[%u]" % cidx))\n'
                '\n'
                '        module.add(SSetPrior(prior=0, comment="Reset priority after macs"))\n'
                '\n'
                '        return module\n'
            ),
            note="gfx1031 VALU codegen fix (MAC_F16_HPA-py: class-FMA-F16-HPA-MAD-MIX)",
        ),
        Edit(
            id="P6-MAC_F16-py-imports",
            path="tensilelite/tensilelite/Components/MAC_F16.py",
            op=Op.REPLACE,
            old=(
                'from rocisa.code import Module\n'
                'from rocisa.enum import DataTypeEnum\n'
            ),
            new=(
                'from rocisa.code import Module\n'
                'from rocisa.container import vgpr, VOP3PModifiers\n'
                'from rocisa.enum import DataTypeEnum\n'
                'from rocisa.instruction import SSetPrior, VFmaF16, VFmaPKF16\n'
            ),
            note="gfx1031 VALU codegen fix (MAC_F16-py: imports)",
        ),
        Edit(
            id="P6-MAC_F16-py-class-MAC-F16-Plain",
            path="tensilelite/tensilelite/Components/MAC_F16.py",
            op=Op.REPLACE,
            old=(
                'class MAC_F16_Plain(MAC):\n'
                '    """\n'
                '    Plain MAC instruction implementation\n'
                '    """\n'
                '    asmCaps = {"v_mac_f16": True,\n'
                '               "v_pk_fma_f16": False,\n'
                '               "v_fma_f16": False}\n'
                '    #archCaps = {}\n'
                '    kernel = {"ProblemType": {"MacDataTypeA": DataType(DataTypeEnum.Half),\n'
                '                              "MacDataTypeB": DataType(DataTypeEnum.Half),\n'
                '                              "HighPrecisionAccumulate": False}}\n'
                '\n'
                '    def __call__(self, writer, m, innerUnroll):\n'
                '        kernel = writer.states.kernel\n'
                '\n'
                '        module = Module("MAC_F16_Plain")\n'
                '        module.addComment(self.commentHeader())\n'
                '\n'
                '        priority = Component.Priority.find(writer)\n'
                '\n'
                '        vars = {}\n'
                '\n'
                '        vars["m"] = m\n'
                '        vars["kernel"] = kernel\n'
                '\n'
                '        vars["ThreadTile0"] = kernel["ThreadTile0"]\n'
                '        vars["ThreadTile1"] = kernel["ThreadTile1"]\n'
                '\n'
                '        vars["Half_ThreadTile0"] = kernel["ThreadTile0"] // 2\n'
                '        vars["Half_ThreadTile1"] = kernel["ThreadTile1"] // 2\n'
                '\n'
                '        for blockB in range(0, kernel["ThreadTile1"]//2):\n'
                '            for blockA in range(0, kernel["ThreadTile0"]//2):\n'
                '                for b in range(blockB*2, (blockB+1)*2):\n'
                '                    for a in range(blockA*2, (blockA+1)*2):\n'
                '                        for iui in range(0, innerUnroll):\n'
                '                            vars["blockA"] = blockA\n'
                '                            vars["blockB"] = blockB\n'
                '                            vars["iui"] = iui\n'
                '\n'
                '                            cStr = "v[vgprValuC+{blockA}+{blockB}*{ThreadTile0}+0]".format_map(vars)\n'
                '                            aStr = "v[vgprValuA_X{m}_I{iui}+{blockA}]".format_map(vars)\n'
                '                            bStr = "v[vgprValuB_X{m}_I{iui}+{blockB}]".format_map(vars)\n'
                '                            module.addInst("v_mac_f16", cStr, aStr, bStr, "")\n'
                '                            module.add(priority(writer, 1, "Raise priority while processing macs"))\n'
                '\n'
                '        module.add(priority(writer, 0, "Reset priority after macs"))\n'
                '        return module\n'
                '\n'
                '\n'
            ),
            new=(
                'class MAC_F16_Plain(MAC):\n'
                '    """\n'
                '    Plain MAC instruction implementation\n'
                '    """\n'
                '    asmCaps = {"v_mac_f16": True,\n'
                '               "v_pk_fma_f16": False,\n'
                '               "v_fma_f16": False}\n'
                '    #archCaps = {}\n'
                '    kernel = {"ProblemType": {"MacDataTypeA": DataType(DataTypeEnum.Half),\n'
                '                              "MacDataTypeB": DataType(DataTypeEnum.Half),\n'
                '                              "HighPrecisionAccumulate": False}}\n'
                '\n'
                '    def __call__(self, writer, tPA, tPB, m, innerUnroll):\n'
                '        kernel = writer.states.kernel\n'
                '\n'
                '        module = Module("MAC_F16_Plain")\n'
                '        module.addComment(self.commentHeader())\n'
                '\n'
                '        priority = Component.Priority.find(writer)\n'
                '\n'
                '        vars = {}\n'
                '\n'
                '        vars["m"] = m\n'
                '        vars["kernel"] = kernel\n'
                '\n'
                '        vars["ThreadTile0"] = kernel["ThreadTile0"]\n'
                '        vars["ThreadTile1"] = kernel["ThreadTile1"]\n'
                '\n'
                '        vars["Half_ThreadTile0"] = kernel["ThreadTile0"] // 2\n'
                '        vars["Half_ThreadTile1"] = kernel["ThreadTile1"] // 2\n'
                '\n'
                '        for blockB in range(0, kernel["ThreadTile1"]//2):\n'
                '            for blockA in range(0, kernel["ThreadTile0"]//2):\n'
                '                for b in range(blockB*2, (blockB+1)*2):\n'
                '                    for a in range(blockA*2, (blockA+1)*2):\n'
                '                        for iui in range(0, innerUnroll):\n'
                '                            vars["blockA"] = blockA\n'
                '                            vars["blockB"] = blockB\n'
                '                            vars["iui"] = iui\n'
                '\n'
                '                            cStr = "v[vgprValuC+{blockA}+{blockB}*{ThreadTile0}+0]".format_map(vars)\n'
                '                            aStr = "v[vgprValuA_X{m}_I{iui}+{blockA}]".format_map(vars)\n'
                '                            bStr = "v[vgprValuB_X{m}_I{iui}+{blockB}]".format_map(vars)\n'
                '                            module.addInst("v_mac_f16", cStr, aStr, bStr, "")\n'
                '                            module.add(SSetPrior(prior=1, comment="Raise priority while processing macs"))\n'
                '\n'
                '        module.add(SSetPrior(prior=0, comment="Reset priority after macs"))\n'
                '        return module\n'
                '\n'
                '\n'
            ),
            note="gfx1031 VALU codegen fix (MAC_F16-py: class-MAC-F16-Plain)",
        ),
        Edit(
            id="P6-MAC_F16-py-class-FMA-F16-NonPacked",
            path="tensilelite/tensilelite/Components/MAC_F16.py",
            op=Op.REPLACE,
            old=(
                'class FMA_F16_NonPacked(MAC):\n'
                '    asmCaps = {"v_fma_f16": True,\n'
                '               "v_pk_fma_f16": False}\n'
                '    #archCaps = {}\n'
                '    kernel = {"ProblemType": {"MacDataTypeA": DataType(DataTypeEnum.Half),\n'
                '                              "MacDataTypeB": DataType(DataTypeEnum.Half),\n'
                '                              "HighPrecisionAccumulate": False}}\n'
                '\n'
                '    def __call__(self, writer, m, innerUnroll):\n'
                '        kernel = writer.states.kernel\n'
                '\n'
                '        module = Module("FMA_F16_NonPacked")\n'
                '        module.addComment(self.commentHeader())\n'
                '\n'
                '        priority = Component.Priority.find(writer)\n'
                '\n'
                '        vars = {}\n'
                '\n'
                '        vars["m"] = m\n'
                '        vars["kernel"] = kernel\n'
                '\n'
                '        vars["ThreadTile0"] = kernel["ThreadTile0"]\n'
                '        vars["ThreadTile1"] = kernel["ThreadTile1"]\n'
                '\n'
                '        vars["Half_ThreadTile0"] = kernel["ThreadTile0"] // 2\n'
                '        vars["Half_ThreadTile1"] = kernel["ThreadTile1"] // 2\n'
                '\n'
                '        for blockB in range(0, kernel["ThreadTile1"]//2):\n'
                '            for blockA in range(0, kernel["ThreadTile0"]//2):\n'
                '                for iui in range(0, innerUnroll):\n'
                '                    vars["blockA"] = blockA\n'
                '                    vars["blockB"] = blockB\n'
                '                    vars["iui"] = iui\n'
                '\n'
                '                    cIdxExpr0 = "{blockA} + {blockB}*{ThreadTile0} + 0".format_map(vars)\n'
                '                    cStr0 = "v[vgprValuC + {}]".format(eval(cIdxExpr0))\n'
                '\n'
                "                    # /2 b/c of 2 f16's per 32-bit vgpr\n"
                '                    cIdxExpr1 = "{blockA} + {blockB}*{ThreadTile0} + {Half_ThreadTile0}".format_map(vars)\n'
                '                    cStr1 = "v[vgprValuC + {}]".format(eval(cIdxExpr1))\n'
                '\n'
                '                    aStr = "v[vgprValuA_X{m}_I{iui} + {blockA}]".format_map(vars)\n'
                '                    bStr = "v[vgprValuB_X{m}_I{iui} + {blockB}]".format_map(vars)\n'
                '\n'
                '                    module.addInst("v_fma_f16", cStr0, aStr, bStr, cStr0, "op_sel:[0,0,0,0]", cIdxExpr0)\n'
                '                    module.add(priority(writer, 1, "Raise priority while processing macs"))\n'
                '                    module.addInst("v_fma_f16", cStr1, aStr, bStr, cStr1, "op_sel:[0,1,0,0]", cIdxExpr1)\n'
                '                    module.addInst("v_fma_f16", cStr0, aStr, bStr, cStr0, "op_sel:[1,0,1,1]", cIdxExpr0)\n'
                '                    module.addInst("v_fma_f16", cStr1, aStr, bStr, cStr1, "op_sel:[1,1,1,1]", cIdxExpr1)\n'
                '\n'
                '        module.add(priority(writer, 0, "Reset priority after macs"))\n'
                '        return module\n'
                '\n'
            ),
            new=(
                'class FMA_F16_NonPacked(MAC):\n'
                '    asmCaps = {"v_fma_f16": True,\n'
                '               "v_pk_fma_f16": False}\n'
                '    #archCaps = {}\n'
                '    kernel = {"ProblemType": {"MacDataTypeA": DataType(DataTypeEnum.Half),\n'
                '                              "MacDataTypeB": DataType(DataTypeEnum.Half),\n'
                '                              "HighPrecisionAccumulate": False}}\n'
                '\n'
                '    def __call__(self, writer, tPA, tPB, m, innerUnroll):\n'
                '        kernel = writer.states.kernel\n'
                '\n'
                '        module = Module("FMA_F16_NonPacked")\n'
                '        module.addComment(self.commentHeader())\n'
                '\n'
                '        priority = Component.Priority.find(writer)\n'
                '\n'
                '        vars = {}\n'
                '\n'
                '        vars["m"] = m\n'
                '        vars["kernel"] = kernel\n'
                '\n'
                '        vars["ThreadTile0"] = kernel["ThreadTile0"]\n'
                '        vars["ThreadTile1"] = kernel["ThreadTile1"]\n'
                '\n'
                '        vars["Half_ThreadTile0"] = kernel["ThreadTile0"] // 2\n'
                '        vars["Half_ThreadTile1"] = kernel["ThreadTile1"] // 2\n'
                '\n'
                '        for blockB in range(0, kernel["ThreadTile1"]//2):\n'
                '            for blockA in range(0, kernel["ThreadTile0"]//2):\n'
                '                for iui in range(0, innerUnroll):\n'
                '                    vars["blockA"] = blockA\n'
                '                    vars["blockB"] = blockB\n'
                '                    vars["iui"] = iui\n'
                '\n'
                '                    cIdxExpr0 = "{blockA} + {blockB}*{ThreadTile0} + 0".format_map(vars)\n'
                '                    cIdx0 = eval(cIdxExpr0)\n'
                '                    cStr0 = vgpr("ValuC+%d" % cIdx0)\n'
                '\n'
                "                    # /2 b/c of 2 f16's per 32-bit vgpr\n"
                '                    cIdxExpr1 = "{blockA} + {blockB}*{ThreadTile0} + {Half_ThreadTile0}".format_map(vars)\n'
                '                    cIdx1 = eval(cIdxExpr1)\n'
                '                    cStr1 = vgpr("ValuC+%d" % cIdx1)\n'
                '\n'
                '                    aStr = vgpr("ValuA_X{m}_I{iui}+{blockA}".format_map(vars))\n'
                '                    bStr = vgpr("ValuB_X{m}_I{iui}+{blockB}".format_map(vars))\n'
                '\n'
                '                    module.add(VFmaF16(dst=cStr0, src0=aStr, src1=bStr, src2=cStr0,\n'
                '                        vop3=VOP3PModifiers(op_sel=[0,0,0,0]), comment=cIdxExpr0))\n'
                '                    module.add(SSetPrior(prior=1, comment="Raise priority while processing macs"))\n'
                '                    module.add(VFmaF16(dst=cStr1, src0=aStr, src1=bStr, src2=cStr1,\n'
                '                        vop3=VOP3PModifiers(op_sel=[0,1,0,0]), comment=cIdxExpr1))\n'
                '                    module.add(VFmaF16(dst=cStr0, src0=aStr, src1=bStr, src2=cStr0,\n'
                '                        vop3=VOP3PModifiers(op_sel=[1,0,1,1]), comment=cIdxExpr0))\n'
                '                    module.add(VFmaF16(dst=cStr1, src0=aStr, src1=bStr, src2=cStr1,\n'
                '                        vop3=VOP3PModifiers(op_sel=[1,1,1,1]), comment=cIdxExpr1))\n'
                '\n'
                '        module.add(SSetPrior(prior=0, comment="Reset priority after macs"))\n'
                '        return module\n'
                '\n'
            ),
            note="gfx1031 VALU codegen fix (MAC_F16-py: class-FMA-F16-NonPacked)",
        ),
        Edit(
            id="P6-MAC_F16-py-class-FMA-F16-Packed",
            path="tensilelite/tensilelite/Components/MAC_F16.py",
            op=Op.REPLACE,
            old=(
                'class FMA_F16_Packed(MAC):\n'
                '    asmCaps = {"v_pk_fma_f16": True}\n'
                '    #archCaps = {}\n'
                '    kernel = {"ProblemType": {"MacDataTypeA": DataType(DataTypeEnum.Half),\n'
                '                              "MacDataTypeB": DataType(DataTypeEnum.Half),\n'
                '                              "HighPrecisionAccumulate": False}}\n'
                '\n'
                '    def __call__(self, writer, m, innerUnroll):\n'
                '        kernel = writer.states.kernel\n'
                '\n'
                '        module = Module("FMA_F16_Packed")\n'
                '        module.addComment(self.commentHeader())\n'
                '\n'
                '        priority = Component.Priority.find(writer)\n'
                '\n'
                '        vars = {}\n'
                '\n'
                '        vars["m"] = m\n'
                '        vars["kernel"] = kernel\n'
                '\n'
                '        vars["ThreadTile0"] = kernel["ThreadTile0"]\n'
                '        vars["ThreadTile1"] = kernel["ThreadTile1"]\n'
                '\n'
                '        vars["Half_ThreadTile0"] = kernel["ThreadTile0"] // 2\n'
                '        vars["Half_ThreadTile1"] = kernel["ThreadTile1"] // 2\n'
                '\n'
                '        for blockB in range(0, kernel["ThreadTile1"]//2):\n'
                '            for blockA in range(0, kernel["ThreadTile0"]//2):\n'
                '                for iui in range(0, innerUnroll):\n'
                '                    vars["blockA"] = blockA\n'
                '                    vars["blockB"] = blockB\n'
                '                    vars["iui"] = iui\n'
                '\n'
                '                    cIdxExpr = "{blockA} + {blockB}*{ThreadTile0} + 0".format_map(vars)\n'
                '\n'
                "                    # /2 b/c of 2 f16's per 32-bit vgpr\n"
                '                    cStr = "v[vgprValuC + {}]".format(eval(cIdxExpr))\n'
                '\n'
                '                    aStr = "v[vgprValuA_X{m}_I{iui} + {blockA}]".format_map(vars)\n'
                '                    bStr = "v[vgprValuB_X{m}_I{iui} + {blockB}]".format_map(vars)\n'
                '\n'
                '                    module.addInst("v_pk_fma_f16", cStr, aStr, bStr, cStr, "op_sel:[0,0,0]", "op_sel_hi:[1,0,1]", cIdxExpr)\n'
                '                    module.add(priority(writer, 1, "Raise priority while processing macs"))\n'
                '\n'
                '                    cIdxExpr = "{blockA} + {blockB}*{ThreadTile0} + {Half_ThreadTile0}".format_map(vars)\n'
                '                    cIdxVal  = eval(vars["cIdxExpr"])\n'
                '\n'
                '                    cStr = "v[vgprValuC + {cIdxExpr}]".format_map(vars)\n'
                '\n'
                '                    module.addInst("v_pk_fma_f16", cStr, aStr, bStr, cStr, "op_sel:[0,1,0]", "op_sel_hi:[1,1,1]", cIdxExpr)\n'
                '\n'
                '        module.add(priority(writer, 0, "Reset priority after macs"))\n'
                '        return module\n'
            ),
            new=(
                'class FMA_F16_Packed(MAC):\n'
                '    asmCaps = {"v_pk_fma_f16": True}\n'
                '    #archCaps = {}\n'
                '    kernel = {"ProblemType": {"MacDataTypeA": DataType(DataTypeEnum.Half),\n'
                '                              "MacDataTypeB": DataType(DataTypeEnum.Half),\n'
                '                              "HighPrecisionAccumulate": False}}\n'
                '\n'
                '    def __call__(self, writer, tPA, tPB, m, innerUnroll):\n'
                '        kernel = writer.states.kernel\n'
                '\n'
                '        module = Module("FMA_F16_Packed")\n'
                '        module.addComment(self.commentHeader())\n'
                '\n'
                '        priority = Component.Priority.find(writer)\n'
                '\n'
                '        vars = {}\n'
                '\n'
                '        vars["m"] = m\n'
                '        vars["kernel"] = kernel\n'
                '\n'
                '        vars["ThreadTile0"] = kernel["ThreadTile0"]\n'
                '        vars["ThreadTile1"] = kernel["ThreadTile1"]\n'
                '\n'
                '        vars["Half_ThreadTile0"] = kernel["ThreadTile0"] // 2\n'
                '        vars["Half_ThreadTile1"] = kernel["ThreadTile1"] // 2\n'
                '\n'
                '        for blockB in range(0, kernel["ThreadTile1"]//2):\n'
                '            for blockA in range(0, kernel["ThreadTile0"]//2):\n'
                '                for iui in range(0, innerUnroll):\n'
                '                    vars["blockA"] = blockA\n'
                '                    vars["blockB"] = blockB\n'
                '                    vars["iui"] = iui\n'
                '\n'
                '                    cIdxExpr = "{blockA} + {blockB}*{ThreadTile0} + 0".format_map(vars)\n'
                '\n'
                "                    # /2 b/c of 2 f16's per 32-bit vgpr\n"
                '                    cStr = vgpr("ValuC+%d" % eval(cIdxExpr))\n'
                '\n'
                '                    aStr = vgpr("ValuA_X{m}_I{iui}+{blockA}".format_map(vars))\n'
                '                    bStr = vgpr("ValuB_X{m}_I{iui}+{blockB}".format_map(vars))\n'
                '\n'
                '                    module.add(VFmaPKF16(dst=cStr, src0=aStr, src1=bStr, src2=cStr,\n'
                '                        vop3=VOP3PModifiers(op_sel=[0,0,0], op_sel_hi=[1,0,1]), comment=cIdxExpr))\n'
                '                    module.add(SSetPrior(prior=1, comment="Raise priority while processing macs"))\n'
                '\n'
                '                    cIdxExpr = "{blockA} + {blockB}*{ThreadTile0} + {Half_ThreadTile0}".format_map(vars)\n'
                '                    cIdxVal  = eval(cIdxExpr)\n'
                '\n'
                '                    cStr = vgpr("ValuC+%d" % cIdxVal)\n'
                '\n'
                '                    module.add(VFmaPKF16(dst=cStr, src0=aStr, src1=bStr, src2=cStr,\n'
                '                        vop3=VOP3PModifiers(op_sel=[0,1,0], op_sel_hi=[1,1,1]), comment=cIdxExpr))\n'
                '\n'
                '        module.add(SSetPrior(prior=0, comment="Reset priority after macs"))\n'
                '        return module\n'
            ),
            note="gfx1031 VALU codegen fix (MAC_F16-py: class-FMA-F16-Packed)",
        ),
        Edit(
            id="P6-MAC_I8_HPA-py-imports",
            path="tensilelite/tensilelite/Components/MAC_I8_HPA.py",
            op=Op.REPLACE,
            old=(
                'from rocisa.code import Module\n'
                'from rocisa.enum import DataTypeEnum\n'
            ),
            new=(
                'from rocisa.code import Module\n'
                'from rocisa.container import vgpr\n'
                'from rocisa.enum import DataTypeEnum\n'
                'from rocisa.instruction import SSetPrior, VAShiftRightI32, VLShiftLeftB32, VMadI32I24\n'
            ),
            note="gfx1031 VALU codegen fix (MAC_I8_HPA-py: imports)",
        ),
        Edit(
            id="P6-MAC_I8_HPA-py-class-FMA-I8-HPA",
            path="tensilelite/tensilelite/Components/MAC_I8_HPA.py",
            op=Op.REPLACE,
            old=(
                'class FMA_I8_HPA(MAC):\n'
                '    @staticmethod\n'
                '    def asmCaps(caps):\n'
                '        return True\n'
                '\n'
                '    kernel = {\n'
                '        "ProblemType": {"MacDataTypeA": DataType(DataTypeEnum.Int8),\n'
                '                        "MacDataTypeB": DataType(DataTypeEnum.Int8),\n'
                '                        "HighPrecisionAccumulate": True},\n'
                '    }\n'
                '\n'
                '    def __call__(self, writer, m, innerUnroll):\n'
                '        kernel      = writer.states.kernel\n'
                '        priority    = Component.Priority.find(writer)\n'
                '        spacePerReg = writer.states.bpr\n'
                "        elemPerReg  = min(kernel['VectorWidth'], spacePerReg)\n"
                '\n'
                '        module = Module("FMA_I8_HPA")\n'
                '        module.addComment(self.commentHeader())\n'
                '\n'
                '        for a in range(kernel["ThreadTile0"]-1, -1, -1):\n'
                '            for iui in range(0, innerUnroll):\n'
                '                src  = a // elemPerReg\n'
                '                idx  = a %  elemPerReg\n'
                "                sStr = f'v[vgprValuA_X{m}_I{iui}+{src}]'\n"
                "                tStr = f'v[vgprValuA_X{m}_I{iui}+{a}]'\n"
                '                module.addInst("v_lshlrev_b32", tStr, {(spacePerReg-idx-1)*8}, sStr, "")\n'
                '                module.add(priority(writer, 1, "Raise priority while processing macs"))\n'
                '                module.addInst("v_ashrrev_i32", tStr, {(spacePerReg    -1)*8}, tStr, "")\n'
                '\n'
                '        for b in range(kernel["ThreadTile1"]-1, -1, -1):\n'
                '            for iui in range(0, innerUnroll):\n'
                '                src  = b // elemPerReg\n'
                '                idx  = b %  elemPerReg\n'
                "                sStr = f'v[vgprValuB_X{m}_I{iui}+{src}]'\n"
                "                tStr = f'v[vgprValuB_X{m}_I{iui}+{b}]'\n"
                '                module.addInst("v_lshlrev_b32", tStr, {(spacePerReg-idx-1)*8}, sStr, "")\n'
                '                module.add(priority(writer, 1, "Raise priority while processing macs"))\n'
                '                module.addInst("v_ashrrev_i32", tStr, {(spacePerReg    -1)*8}, tStr, "")\n'
                '\n'
                '        ThreadTile0 = kernel["ThreadTile0"]\n'
                '        for b in range(0, kernel["ThreadTile1"]):\n'
                '            for a in range(0, kernel["ThreadTile0"]):\n'
                '                for iui in range(0, innerUnroll):\n'
                "                    cStr = f'v[vgprValuC + {a} + {b}*{ThreadTile0}]'\n"
                "                    aStr = f'v[vgprValuA_X{m}_I{iui} + {a}]'\n"
                "                    bStr = f'v[vgprValuB_X{m}_I{iui} + {b}]'\n"
                '                    module.addInst("v_mad_i32_i24", cStr, aStr, bStr, cStr, "")\n'
                '                    module.add(priority(writer, 1, "Raise priority while processing macs"))\n'
                '\n'
                '        module.add(priority(writer, 0, "Reset priority after macs"))\n'
                '\n'
                '        return module\n'
            ),
            new=(
                'class FMA_I8_HPA(MAC):\n'
                '    @staticmethod\n'
                '    def asmCaps(caps):\n'
                '        return True\n'
                '\n'
                '    kernel = {\n'
                '        "ProblemType": {"MacDataTypeA": DataType(DataTypeEnum.Int8),\n'
                '                        "MacDataTypeB": DataType(DataTypeEnum.Int8),\n'
                '                        "HighPrecisionAccumulate": True},\n'
                '    }\n'
                '\n'
                '    def __call__(self, writer, tPA, tPB, m, innerUnroll):\n'
                '        kernel      = writer.states.kernel\n'
                '        priority    = Component.Priority.find(writer)\n'
                '        spacePerReg = writer.states.bpr\n'
                "        elemPerReg  = min(kernel['VectorWidth'], spacePerReg)\n"
                '\n'
                '        module = Module("FMA_I8_HPA")\n'
                '        module.addComment(self.commentHeader())\n'
                '\n'
                '        V = lambda s: vgpr(s[6:-1].replace(" + ", "+"))\n'
                '        for a in range(kernel["ThreadTile0"]-1, -1, -1):\n'
                '            for iui in range(0, innerUnroll):\n'
                '                src  = a // elemPerReg\n'
                '                idx  = a %  elemPerReg\n'
                "                sStr = f'v[vgprValuA_X{m}_I{iui}+{src}]'\n"
                "                tStr = f'v[vgprValuA_X{m}_I{iui}+{a}]'\n"
                '                module.add(VLShiftLeftB32(dst=V(tStr), shiftHex=(spacePerReg-idx-1)*8, src=V(sStr)))\n'
                '                module.add(SSetPrior(prior=1, comment="Raise priority while processing macs"))\n'
                '                module.add(VAShiftRightI32(dst=V(tStr), shiftHex=(spacePerReg-1)*8, src=V(tStr)))\n'
                '\n'
                '        for b in range(kernel["ThreadTile1"]-1, -1, -1):\n'
                '            for iui in range(0, innerUnroll):\n'
                '                src  = b // elemPerReg\n'
                '                idx  = b %  elemPerReg\n'
                "                sStr = f'v[vgprValuB_X{m}_I{iui}+{src}]'\n"
                "                tStr = f'v[vgprValuB_X{m}_I{iui}+{b}]'\n"
                '                module.add(VLShiftLeftB32(dst=V(tStr), shiftHex=(spacePerReg-idx-1)*8, src=V(sStr)))\n'
                '                module.add(SSetPrior(prior=1, comment="Raise priority while processing macs"))\n'
                '                module.add(VAShiftRightI32(dst=V(tStr), shiftHex=(spacePerReg-1)*8, src=V(tStr)))\n'
                '\n'
                '        ThreadTile0 = kernel["ThreadTile0"]\n'
                '        for b in range(0, kernel["ThreadTile1"]):\n'
                '            for a in range(0, kernel["ThreadTile0"]):\n'
                '                for iui in range(0, innerUnroll):\n'
                '                    # rocisa\'s vgpr() string parser truncates "a*2" to "a";\n'
                '                    # evaluate the accumulated offset before constructing it.\n'
                '                    cIdx = a + b*ThreadTile0\n'
                "                    cStr = f'v[vgprValuC+{cIdx}]'\n"
                "                    aStr = f'v[vgprValuA_X{m}_I{iui}+{a}]'\n"
                "                    bStr = f'v[vgprValuB_X{m}_I{iui}+{b}]'\n"
                '                    cV = V(cStr)\n'
                '                    module.add(VMadI32I24(dst=cV, src0=V(aStr), src1=V(bStr), src2=cV))\n'
                '                    module.add(SSetPrior(prior=1, comment="Raise priority while processing macs"))\n'
                '\n'
                '        module.add(SSetPrior(prior=0, comment="Reset priority after macs"))\n'
                '\n'
                '        return module\n'
            ),
            note="gfx1031 VALU codegen fix (MAC_I8_HPA-py: class-FMA-I8-HPA)",
        ),
        Edit(
            id="P6-KernelWriter-py-h1",
            path="tensilelite/tensilelite/KernelWriter.py",
            op=Op.REPLACE,
            old=(
                '\n'
                '    self.states.bpeA = self.states.bpr * kernel["ProblemType"]["MacDataTypeA"].numRegisters()\n'
                '    self.states.bpeB = self.states.bpr * kernel["ProblemType"]["MacDataTypeB"].numRegisters()\n'
                '    self.states.bpeE = int(self.states.bpr * kernel["ProblemType"]["DataTypeE"].numRegisters())\n'
            ),
            new=(
                '\n'
                '    # RocmLite-Legacy: numRegisters() returns a float (0.5 for fp16); keep bpe integer\n'
                '    # so VGPR accounting stays int (rocisa RegisterPool rejects float sizes).\n'
                '    self.states.bpeA = int(self.states.bpr * kernel["ProblemType"]["MacDataTypeA"].numRegisters())\n'
                '    self.states.bpeB = int(self.states.bpr * kernel["ProblemType"]["MacDataTypeB"].numRegisters())\n'
                '    self.states.bpeE = int(self.states.bpr * kernel["ProblemType"]["DataTypeE"].numRegisters())\n'
            ),
            note="gfx1031 VALU codegen fix (KernelWriter-py: h1)",
        ),
        Edit(
            id="P6-KernelWriter-py-h3",
            path="tensilelite/tensilelite/KernelWriter.py",
            op=Op.REPLACE,
            old=(
                '        else:\n'
                '          self.states.a.numVgprValuPerBlock = int(kernel["ThreadTileA"] * tensorParametersA["bpe"] // self.states.bpr)\n'
                '          self.states.b.numVgprValuPerBlock = int(kernel["ThreadTileB"] * tensorParametersB["bpe"] // self.states.bpr)\n'
                '\n'
            ),
            new=(
                '        else:\n'
                '          # RocmLite-Legacy: BF16 non-MI FMA (FMA_BF16_HPA) has no packed BF16\n'
                '          # ALU on RDNA2. LocalReadVALU emits one DS_READ_U16 per element (the\n'
                '          # waitcnt count is ThreadTile/VW) and the MAC widens each element in\n'
                '          # place to fp32, so one VGPR per element per buffer is required. The\n'
                '          # packed-bytes formula only reserved ceil(elements*bpe/4) regs, which\n'
                '          # made the widened value at +1 overlap the next PLR buffer.\n'
                '          if kernel["ProblemType"]["MacDataTypeA"].isBFloat16():\n'
                '            self.states.a.numVgprValuPerBlock = int(kernel["ThreadTileA"])\n'
                '          else:\n'
                '            self.states.a.numVgprValuPerBlock = int(kernel["ThreadTileA"] * tensorParametersA["bpe"] // self.states.bpr)\n'
                '          if kernel["ProblemType"]["MacDataTypeB"].isBFloat16():\n'
                '            self.states.b.numVgprValuPerBlock = int(kernel["ThreadTileB"])\n'
                '          else:\n'
                '            self.states.b.numVgprValuPerBlock = int(kernel["ThreadTileB"] * tensorParametersB["bpe"] // self.states.bpr)\n'
                '\n'
            ),
            note="gfx1031 VALU codegen fix (KernelWriter-py: h3)",
        ),
        Edit(
            id="P6-KernelWriter-py-h5",
            path="tensilelite/tensilelite/KernelWriter.py",
            op=Op.REPLACE,
            old=(
                '\n'
                '        self.states.c.numVgprValu = kernel["ThreadTile0"] * kernel["ThreadTile1"] * kernel["ProblemType"]["ComputeDataType"].numRegisters()\n'
                '        self.states.a.numVgprValu = self.states.a.numVgprValuPerBlock * valuBlocksA\n'
            ),
            new=(
                '\n'
                '        # RocmLite-Legacy: cast to int -- pure fp16 (ComputeDataType=half) yields a float\n'
                '        # (numRegisters()==0.5) which propagates into totalVgprs and breaks RegisterPool.\n'
                '        self.states.c.numVgprValu = int(kernel["ThreadTile0"] * kernel["ThreadTile1"] * kernel["ProblemType"]["ComputeDataType"].numRegisters())\n'
                '        self.states.a.numVgprValu = self.states.a.numVgprValuPerBlock * valuBlocksA\n'
            ),
            note="gfx1031 VALU codegen fix (KernelWriter-py: h5)",
        ),
        Edit(
            id="P6-LocalRead-py-h1",
            path="tensilelite/tensilelite/Components/LocalRead.py",
            op=Op.REPLACE,
            old=(
                '        valuIdx           = 0\n'
                '        # dot2: currently only support unroll major LDS\n'
            ),
            new=(
                '        valuIdx           = 0\n'
                '        # Per-side vector width: the B operand must use VectorWidthB, not A.\n'
                '        if tc == "A":\n'
                '            vw = kernel["VectorWidthA"]\n'
                '        elif tc == "B":\n'
                '            vw = kernel["VectorWidthB"]\n'
                '        else:\n'
                '            vw = kernel["VectorWidthA"]\n'
                '        # dot2: currently only support unroll major LDS\n'
            ),
            note="gfx1031 VALU codegen fix (LocalRead-py: h1)",
        ),
        Edit(
            id="P6-LocalRead-py-h3",
            path="tensilelite/tensilelite/Components/LocalRead.py",
            op=Op.REPLACE,
            old=(
                '        else:\n'
                '            numVectorsPerTile = (kernel["ThreadTile%u"%tile01]//kernel["VectorWidthA"])\n'
                '            numReadsPerVector = ceil((kernel["VectorWidthA"] * tP["bpe"]) / (blockWidth*4)) # bytes/register\n'
                '\n'
            ),
            new=(
                '        else:\n'
                '            numVectorsPerTile = (kernel["ThreadTile%u"%tile01]//vw)\n'
                '            numReadsPerVector = ceil((vw * tP["bpe"]) / (blockWidth*4)) # bytes/register\n'
                '\n'
            ),
            note="gfx1031 VALU codegen fix (LocalRead-py: h3)",
        ),
        Edit(
            id="P6-LocalRead-py-h5",
            path="tensilelite/tensilelite/Components/LocalRead.py",
            op=Op.REPLACE,
            old=(
                '            for rIdx in range(0, int(numReadsPerVector)):\n'
                '                localReadCode = imod.add(Module("LocalRead%s Valu%u"%(tc,valuIdx)))\n'
                '                paramList     = []\n'
            ),
            new=(
                '            for rIdx in range(0, int(numReadsPerVector)):\n'
                '                # valuIdx must stay integral: a sub-dword load (blockWidth<1,\n'
                '                # e.g. DS_READ_U16) still targets a whole 32-bit VGPR, and\n'
                '                # formatting a fractional index with %u collided every element\n'
                '                # onto the same register.\n'
                '                localReadCode = imod.add(Module("LocalRead%s Valu%u"%(tc,int(valuIdx))))\n'
                '                paramList     = []\n'
            ),
            note="gfx1031 VALU codegen fix (LocalRead-py: h5)",
        ),
        Edit(
            id="P6-LocalRead-py-h7",
            path="tensilelite/tensilelite/Components/LocalRead.py",
            op=Op.REPLACE,
            old=(
                '                paramList     = []\n'
                '                destVgpr      = vgpr("Valu%s_X%u_I%u+%u"%(tc, bufferIdx, iui, valuIdx), blockWidth)\n'
                '\n'
            ),
            new=(
                '                paramList     = []\n'
                '                destVgpr      = vgpr("Valu%s_X%u_I%u+%u"%(tc, bufferIdx, iui, int(valuIdx)), blockWidth)\n'
                '\n'
            ),
            note="gfx1031 VALU codegen fix (LocalRead-py: h7)",
        ),
        Edit(
            id="P6-LocalRead-py-h9",
            path="tensilelite/tensilelite/Components/LocalRead.py",
            op=Op.REPLACE,
            old=(
                '                    else:\n'
                '                        paramList.append(int(((rIdx*blockWidth + kernel["SubGroup%u"%tile01] * (vIdx*numOffsets+oIdx)*kernel["VectorWidthA"] \\\n'
                '                            + tP["localReadOffset"]) * tP["bpe"] + tP["localReadSwapByteOffset"]) // offsetMultiplier))\n'
            ),
            new=(
                '                    else:\n'
                '                        paramList.append(int(((rIdx*blockWidth + kernel["SubGroup%u"%tile01] * (vIdx*numOffsets+oIdx)*vw \\\n'
                '                            + tP["localReadOffset"]) * tP["bpe"] + tP["localReadSwapByteOffset"]) // offsetMultiplier))\n'
            ),
            note="gfx1031 VALU codegen fix (LocalRead-py: h9)",
        ),
        Edit(
            id="P6-LocalRead-py-h11",
            path="tensilelite/tensilelite/Components/LocalRead.py",
            op=Op.REPLACE,
            old=(
                '                self._emitLdsRead(writer, kernel, tP, LocalReadX, dst=destVgpr, src=srcAddr, ds=ds, module=localReadCode)\n'
                '                valuIdx += blockWidth\n'
                '\n'
            ),
            new=(
                '                self._emitLdsRead(writer, kernel, tP, LocalReadX, dst=destVgpr, src=srcAddr, ds=ds, module=localReadCode)\n'
                '                # A sub-dword load consumes one whole VGPR; wider loads consume\n'
                '                # blockWidth contiguous VGPRs.\n'
                '                valuIdx += int(blockWidth) if blockWidth >= 1 else 1\n'
                '\n'
            ),
            note="gfx1031 VALU codegen fix (LocalRead-py: h11)",
        ),
        Edit(
            id="P6-MAC_I8X4-py-h1",
            path="tensilelite/tensilelite/Components/MAC_I8X4.py",
            op=Op.REPLACE,
            old=(
                '\n'
                '    def __call__(self, writer, m, innerUnroll):\n'
                '        kernel = writer.states.kernel\n'
            ),
            new=(
                '\n'
                '    def __call__(self, writer, tPA, tPB, m, innerUnroll):\n'
                '        kernel = writer.states.kernel\n'
            ),
            note="gfx1031 VALU codegen fix (MAC_I8X4-py: h1)",
        ),
    ),
)


ALL_PATCHES = (P1_ARCH_REGISTRATION, P3_LAZY_LOADING, P4_FALLBACK, P6_VALU_CODEGEN, P2_DOT2, P5_THEROCK)
