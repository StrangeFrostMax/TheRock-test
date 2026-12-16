# Spec audit: `AGENT_MASTER_PLAN.md` against the tree TheRock builds

**Reference tree.** `ROCm/rocm-libraries` @ `702906f4c0383fb294c4963f63a81b7865a71f35`
(the `rocm-libraries` submodule pin in this repo's `HEAD`), project root
`projects/hipblaslt/`. Every path below is relative to that root and every line number is
from that commit. TheRock's own version is `10.4.0` (`version.json`).

The plan's core premise — **gfx1031 and gfx803 have no matrix cores, so every kernel must
take the VALU path** — is correct and is the reason this work is viable at all. Most of the
*mechanism* it prescribes is not.

---

## Phase 1 — layout and reconnaissance

| Plan says | Reality |
| --- | --- |
| "Clone `ROCm/hipBLASLt`" | The standalone repo's default branch is `6.4.3` (its HEAD is `3a609b0`), i.e. a 2023-era tree. TheRock builds the **monorepo** `rocm-libraries`, project `projects/hipblaslt`. Paths differ in every phase. |
| Tensile Python lives in `tensilelite/Tensile/` | It lives in `tensilelite/tensilelite/` (a real package with `__init__.py`), plus a separate compiled extension package `tensilelite/rocisa/rocisa`. |
| Logic YAMLs live flat in `Logic/asm_full/` | Nested by schedule, CU count and library type: `Logic/asm_full/<schedule>/<N>CU/<LibraryType>/<schedule>_Cijk_...yaml`, e.g. `asm_full/aldebaran/104CU/Equality/`. `LibraryType` is one of `Equality`, `GridBased`, `StreamK`, `FreeSize`, `MeshBased`, `MLPClassification`. |
| `find hipBLASLt -name handle.cpp -o -name rocblaslt_mat_mul.cpp` | `handle.cpp` and `tensile_host.cpp` exist; **`rocblaslt_mat_mul.cpp` does not**. The matmul implementation is `rocblaslt_mat.cpp`. `utility.hpp` exists but holds nothing architecture-related. |
| `TensileCreateLibrary` at `tensilelite/Tensile/bin/TensileCreateLibrary` | `tensilelite/tensilelite/bin/TensileCreateLibrary` (and `tensilelite/Tensile` does not exist in the monorepo layout). |

## Phase 2 — ROCR / clr / device-libs

**Not implemented here, deliberately.** Three independent reasons:

1. `warpSize` is not a `constexpr int warpSize = 32;` that can be re-`#define`d. HIP derives
   it from the target: `__AMDGCN_WAVEFRONT_SIZE` / `__builtin_amdgcn_wavefrontsize()`, and
   `gfx803` vs `gfx1031` differ by compile target, which the build already selects per
   architecture. The plan's snippet would shadow a macro that is already correct.
2. "Force `is_atomic_supported` to `true` when major version == 8" is a KFD/ROCR capability
   report, not a local gate. Forcing it makes ROCR *claim* PCIe atomics that the platform
   may not provide, converting a clean fallback path into undefined behaviour. The honest
   emulation is a `HSA_ENABLE_SDMA=0`/`HSA_NO_SCRATCH_RECLAIM` style workaround or
   software-emulated atomics in the kernel, not a truthiness edit in the runtime.
3. None of ROCR, clr, or device-libs is a `rocm-libraries` project; they come from
   `rocm-systems` and `compiler` submodules at different pins. Patching them by regex, in a
   tree the author has not read, for a runtime every other GPU target also uses, is how you
   break `gfx942` in CI.

`verify/gate0_environment.sh` instead *reports* the wavefront size and the PCIe-atomics state at
runtime -- the kernel log's `skipped device ... PCI rejects atomics`, the KFD topology's
`io_links/*/properties` flags, and `lspci`'s `DevCap2`/`DevCtl2` -- so an operator can see what the
platform supports before any patch is attempted. (Until this was checked against the script, the
sentence named a Python script that has never existed, and described an atomics report that was
not there: the same doc-follows-code failure this page is about, one page over.)

## Phase 3 — hipBLASLt C++ host

| Plan says | Reality |
| --- | --- |
| Add `gfx1031`/`gfx803` to `AMDGPU_TARGETS` and `Tensile_ARCHITECTURE` in root `CMakeLists.txt` | No such allowlist exists anywhere in `projects/hipblaslt` (`rg -n 'gfx1030' --glob '*.cmake' --glob CMakeLists.txt` returns nothing). Targets come from `GPU_TARGETS` passed by TheRock. Nothing to patch. |
| `include/utility.hpp` holds a `rocblaslt_arch` enum / processor mapping to extend | No such enum. |
| `handle.cpp` has `isSupportedArch` / a device-property gate to extend | `handle.cpp` contains **no** architecture rejection. Its only arch-sensitive code is a StaggerU default (`handle.cpp:67-80`, matching `gfx11*`, `gfx120*`, `gfx942`, `gfx1250`). |
| `tensile_host.cpp` needs gfx1031/gfx803 mappings | Half true, and the real shape is different. `LazyLoadingInit` — `tensilelite/include/Tensile/PlaceholderLibrary.hpp:48-81` — **already contains `gfx803`, `gfx1031`, `gfx1032`, `gfx1034`, `gfx1035`**, and `RegexPattern()` already returns `"TensileLibrary_*_gfx1031"` (line 118-119). What is actually missing is one branch in `getLazyLoadingArch()` (`tensile_host.cpp:3212-3323`), which jumps `gfx1030` → `gfx1100` and therefore falls through to `LazyLoadingInit::None` on a 6700 XT. |
| `rocblaslt_mat_mul.cpp`: reject FP8 on gfx1031/gfx803 | Wrong file. Data-type/prologue validation for matmul is in `rocblaslt_mat.cpp` and `rocblaslt_mat_utils.hpp`. FP8 rejection is also unnecessary for correctness here: with no logic library entry, Tensile returns `rocblaslt_status_not_implemented`, which is exactly the clean failure the plan wants — the interesting work is what happens *after* that (see Phase 6). |

## Phase 4 — TensileLite Python

| Plan says | Reality |
| --- | --- |
| Patch `Common.py`: `validArchitectures`, `defaultWavefrontSize`, `architectureMap`, `isaMap` | **There is no `Common.py`.** Architecture data is split across `tensilelite/tensilelite/Common/Architectures.py` (`architectureMap`, `SUPPORTED_ISA`, `GFX_CHIP_IDS`, `SUPPORTED_BUILD_*`), `GpuArch.py` (steppings), `Common/ValidParameters.py` (valid MI shapes). There is no `defaultWavefrontSize` dict and no `isaMap` capability dict — wavefront size and ISA caps come from `rocisa`, which parses the target's ISA tables. |
| Add gfx803 to those tables | **Already there**: `Architectures.py:43` `"gfx803": "r9nano"`, and `Architectures.py:218` `IsaVersion(8, 0, 3)` in `SUPPORTED_ISA`. gfx803 needs *logic files*, not arch registration. |
| Add gfx1031 to them | Genuinely missing, and it is a two-line change: `IsaVersion(10, 3, 1)` into `SUPPORTED_ISA` (list at `Architectures.py:217-243`) and `"gfx1031": "navi22"` into `architectureMap` (line 63 area). |
| `SolutionStructs.py` asserts `enableMatrixInstruction == True`; relax it for non-WMMA arches | **False for this release.** `Common/ValidParameters.py:245-262` `makeValidMatrixInstructions()` returns `[[], [-1]] + mfma[...] + wmma` — the empty MI *is* a valid shape. `SolutionStructs/Solution.py` has a fully supported `EnableMatrixInstruction == False` branch (from line 1538) that sets `ThreadTile`/`SubGroup`/`MacroTile` and drives the classic VALU kernels. `Solution.py:2636` even defaults `EnableMatrixInstruction` to `isinstance(mi, list) and len(mi) >= 4`. No assertion to remove. |
| Force `WavefrontSize` defaults per arch | Always derived (`NumThreads % WavefrontSize` check at `Solution.py:1554-1557`), never a dict lookup. |
| The VALU/packed-math gap is in `KernelWriterAssembly`'s HPA loop | The real, single-point gap is the **`v_dot2_f32_f16` allowlist** in `Solution.py:1570-1574`: `UseDotInstruction` is enabled only for `IsaVersion(9,4,2)` (fp16) or `IsaVersion(9,5,0)`/`ISA[0]==11` (fp16+bf16). gfx10.3 has `v_dot2_f32_f16` and no bf16 dot2, so it belongs in the first group. This is one guarded edit, not a codegen rewrite. |

## Phase 5 — library logic YAML

This is the most consequential error in the plan, so it gets the most detail.

| Plan says | Reality |
| --- | --- |
| Logic file = positional YAML **list** of 9-12 elements, `data[0]`…`data[8]` | Shipped logic files are **mappings** with 14 root keys. A list form still exists for backwards compatibility (`LibraryIO.parseLibraryLogicData` routes `isinstance(data, list)` → `parseLibraryLogicList`), but nothing is shipped in it and `layoutLogicDict()` (`LibraryIO.py:851-895`, `LOGIC_ROOT_KEY_ORDER`) defines the dict order writers emit. |
| `MinimumRequiredVersion: "4.33.0"` | Shipped files are `5.0.0`; the value is `tensilelite.__version__`, not a constant to invent. |
| `data[3]` = `DeviceNames: ["Device 73df", "Device 73ff"]` | Device naming is `Device <pci id>` and the field is real — but it sits between `CUCount` and `ProblemType`, and every root key must be present. |
| `data[4]` ProblemType with `DataType: "h"`, `"B"`, `"I8"` | ProblemType datatypes are **numeric enum values**, not chars: `Float=0, Double=1, ComplexFloat=2, ComplexDouble=3, Half=4, Int8x4=5, Int32=6, BFloat16=7, Int8=8, Int64=9, XFloat32=10` (order of `TYPE_PROPERTIES` in `Utilities/DataTypes.py`, matching `rocisa.DataTypeEnum`). The reference `BBS` file carries `DataType: 7`. The shipped ProblemType has **74 keys**, including `IndexAssignmentsA/B`, `ActivationType`, `BiasDataTypeList`, `DataTypeE`, `F32XdlMathOp`. |
| `data[5]` Solutions = "complete Solution dictionaries with WorkGroup, ThreadTile, DepthU, …" | Real solution entries carry ~145 keys each, and the file also has a **`DefaultSolution`** block (167 keys) from which per-solution fields are filled (`LibraryIO.fillSolutionDefaults`). A sparse solution dict is legal *only* because of `DefaultSolution` — the plan emits neither. |
| `data[6]` `IndexOrder: [2, 3, 0, 1]` | Correct, and this one the plan gets right. |
| `data[7]` `ExactLogic`, `data[8]` `RangeLogic` | Both exist as keys, but they are not positional slots, `RangeLogic` is frequently `null` (as in the reference file), and `ExactLogic` entries must reference real solution indices with sizes ordered per `IndexOrder`. |
| The generated combinatorial matrix (`6 dtypes × 4 transposes × 3 solutions × 2 arches` = 144 files) | Not a viable artifact. Each file must be *tuned* against `CUCount` and `LibraryType`, and hipBLASLt's lazy loader keys off `ScheduleName`/`ArchitectureName`/`CUCount` in the filename path. `tools/gen_logic_suite.py` therefore emits a small, explicitly-labelled **bootstrap** library (correct schema, plausible tiles, `EnableMatrixInstruction: false`) meant to be replaced by real autotuner output — not 144 files of invented "efficiency" numbers. |
| The `yaml.dump` body in the plan | Would produce a file `parseLibraryLogicData` cannot consume: wrong root key set, string datatypes, missing `DefaultSolution`, `ExactLogic` referencing 3 solutions with `efficiency` floats that the schema does not use in that position. |

## Phase 6 — C++ fallback kernel

The plan's kernel is a reasonable sketch and a broken implementation. Defects found on
review, all fixed in `runtime/non_wmma_fallback.hpp`:

| # | Defect in the supplied kernel | Consequence |
| --- | --- | --- |
| 1 | Cooperative load assumes `BLOCK_M*BLOCK_K == BLOCK_K*BLOCK_N == 8*256`; for A it computes `rA = flat/32, cA = flat%32`, for B `rB = flat/64, cB = flat%64` — both correct only for the hardcoded 64×64×32 tile, and only because 2048 == 8×256. Any other tile silently mis-loads. | Wrong results at any other tile size. |
| 2 | Bias is indexed by **row** (`bias_vec[g_row]`) and applied over M. GEMM bias in every hipBLASLt/ATen `linear` path is per-**N**, broadcast along M. | Systematically wrong numerics with bias — exactly the epilogue the plan's gate 2 tests. |
| 3 | C and D are written **transposed** (`Cb[g_col * ldc + g_row]`), i.e. column-major, while the loads use row-major (`Ab[g_rA * lda + g_cA]`). C/D layout is inconsistent with A/B. | Garbage unless N==M. |
| 4 | No `__syncthreads()` between the compute loop and the next tile's LDS writes (only at the end of the iteration), so a fast warp can overwrite `sA`/`sB` while a slow warp is still reading. | Race; intermittent wrong results. |
| 5 | `long long stride*` batch strides are accepted but `C` may be null while `strideC` is applied — guarded, but the `beta != 0 && C != nullptr` test then silently drops beta with a null C instead of erroring. | Silent numerical change. |
| 6 | GELU uses the tanh approximation unconditionally. `HIPBLASLT_EPILOGUE_GELU` is the *exact* erf form; `GELU_TANH` is the approximation. | Fails gate 2's `1e-2` tolerance against an erf reference at large |x|. |
| 7 | `apply_epilogue`'s enum-ordering trick (`epilogue >= BIAS_RELU`) makes `BIAS_RELU|BIAS_GELU|BIAS_SILU` contiguous by luck; adding any variant silently breaks it, and `RELU`/`GELU`/`SILU` fall through the bias test only because of ordering. | Maintenance trap. |

The rewritten kernel: explicit tile/edge handling, row-major throughout with `transA`/`transB`
handled on load, `__syncthreads()` on both sides of the compute phase, per-N bias broadcast,
exact-erf vs tanh GELU selected by enum, `fp16`/`bf16` `__half2`-style packed math path for
gfx1031 and an fp32 FMA path for gfx803, and a `-1`-sentinel-free epilogue switch.

## Phase 7 — build and wheel patching

| Plan says | Reality |
| --- | --- |
| Build `ROCm-Device-Libs`, `ROCm-CompilerSupport`, `ROCR-Runtime`, `clr` from standalone repos, then hipBLASLt | TheRock is the build system; it pins all of these and builds them as subprojects. Building them standalone in a custom prefix, in that order, bypasses TheRock's dependency/target machinery and will produce a HIP runtime that disagrees with the compiler TheRock ships. The supported entry points are TheRock's CMake presets plus per-project builds (see `docs/design.md#build`). |
| `pip download --pre --index-url https://nightly.repo.amd.com/rocm/whl-next/ torch`, then swap `.so` files inside the wheel and repack | Repacking a signed/complex wheel to inject an unreleased `libhipblaslt.so` is a debugging technique, not a deliverable: it defeats wheel integrity checks, cannot be reproduced by anyone else, and the resulting wheel's `libamdhip64` will not match the `libhipblaslt` ABI unless both come from the same build. Use TheRock's own PyTorch build path against the patched tree. Kept as `verify/gate3_torch_hipblaslt.py` for *runtime* verification only. |
| `clang-offload-bundler` re-bundle `libtorch_hip.so` for `gfx1031` | Directionally right and still needed if you consume a prebuilt wheel, but it does not fix the *Tensile* library, only ATen kernels. With `HSA_OVERRIDE_GFX_VERSION=10.3.0` already covering ATen, the value is marginal — and it belongs in a build, not a wheel surgery script. |

## Phase 8 — gates

The three gates are the right shape and are implemented as `verify/gate1..3` (plus a
`gate0` environment report). One correction: gate 1's `llvm-objdump --offloading` needs
`llvm-objdump` from the *same* LLVM as the compiler that produced the objects, and the
Tensile library lives in `${prefix}/lib/hipblaslt/library/`, keyed by
`TensileLibrary_*_gfx1031.dat|.co`, not `library/` at the install root.

---

## Net assessment

- **True and load-bearing:** no matrix cores on either target → `MatrixInstruction: []` →
  VALU kernels; `IndexOrder` `[2,3,0,1]`; the need for a non-WMMA fallback for exotic
  epilogues; the general shape of the gates.
- **False for this tree:** the positional library-logic schema, the char datatypes, the
  `Common.py` tables, the `enableMatrixInstruction` assertion, the `handle.cpp` arch gate,
  the CMake arch allowlists, the `LazyLoadingInit` work (mostly already done).
- **Unsafe:** forcing PCIe-atomics capability in ROCR; redefining `warpSize`; patching
  runtime components the author has not read; wheel surgery as a delivery mechanism.
- **Missing from the plan entirely:** `DefaultSolution`, `CUCount`/`LibraryType` in the
  logic path, `SUPPORTED_ISA`, the `v_dot2_f32_f16` allowlist — i.e. every place where the
  work is actually one line.
