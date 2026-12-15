# RocmLite-Legacy

VALU-only `hipBLASLt` / `TensileLite` enablement for **gfx1031** (RX 6700 XT, RDNA2, wave32)
and **gfx803** (RX 580, GCN4, wave64) on top of **TheRock**.

This is the implementation of the `AGENT_MASTER_PLAN.md` request, written against the
sources that TheRock actually builds rather than against remembered paths. The plan as
supplied contained a number of premises that are false for this tree; those are catalogued
with file/line evidence in [`docs/spec-audit.md`](docs/spec-audit.md) and the change set
here is the corrected version of it.

## Why not a `RocmLite-Legacy` branch

Arena locks this session to one branch (`arena/f174450b-therock-test`) and does not permit
creating or switching branches, so the work lives in this directory on that branch. `git
checkout -b RocmLite-Legacy` is the one command needed to turn it into a branch:

```bash
git checkout -b RocmLite-Legacy
```

## What this actually is

A patch set plus generator plus verification kit that is applied to a checkout of
`ROCm/rocm-libraries` at the commit TheRock pins (`rocm-libraries` submodule,
`702906f4c0383fb294c4963f63a81b7865a71f35`, project root `projects/hipblaslt`).

| Component | What it does | Status |
| --- | --- | --- |
| `tools/rll_patches.py` | 4 anchored, idempotent edits to TensileLite / hipBLASLt host code | `[repo-verified]` anchors taken verbatim from the pinned commit |
| `tools/apply_patches.py` | `--check` / `--diff` / `--apply` driver, refuses to guess | `[repo-verified]` unit-tested locally |
| `tools/gen_logic_suite.py` | Emits dict-schema (v5.0.0) library-logic YAML for gfx1031, gfx906, gfx900, gfx803, with the inner-product rung (`DOT2`/`DOT4`/`PK`/`FMA`) in the solution name and a wave64 profile for the reference part | `[repo-verified]` 72 documents generated from a real shipped seed file, 0 schema failures; the K-step/rung guard is mutation-tested |
| `runtime/non_wmma_fallback.hpp` | Non-WMMA tiled GEMM, packed fp16 (`v_dot2_f32_f16`) and int8 (`v_dot4_*`) kernels | `[needs-runtime]` audited and corrected; staging/pairing verified by a CPU model, device build still needs `hipcc` |
| `runtime/gguf_gemm.hpp` | Fused dequantise-and-multiply for GGUF blocks (Q4_0, Q8_0, opt-in Q4_K) with three rungs: fp32 `fmaf`, fp16 pairs + `v_dot2_f32_f16`, int8 weights × int8 activation + `v_dot4_i32_i8` | `[host-verified]` 40 checks: the fp16 codec over every encoding, the decode against an independently written reference, each rung inside its own derived bound, two header mutations caught; never timed, never built with hipcc |
| `runtime/dot_scalar.hpp` | The scalar integer dot primitives: exact semantics, shared by kernel and CPU model | `[host-verified]` compiled into `kernel_model_check` (28 checks), so fallback and model cannot drift |
| `runtime/non_wmma_dispatch.cpp` | Descriptor → kernel launch bridge called from the patched `rocblaslt_matmul_impl` | `[needs-runtime]` needs compile against the real `matmul_descr` layout |
| `runtime/conv_launch.{hpp,cpp}` | HIP entry point for the convolution: plan (grid, block, LDS, refusals) from `compat/rocmlite/conv.hpp`, then launch; no allocation, no sync, no copy | `[needs-runtime]` plan arithmetic host-tested (111 checks), launch path type-checked against a stub HIP API; gate 2 (`verify/gate2_conv.sh`) is the run that would prove it |
| `verify/gate*.sh` | The four gates, including the two that need hardware | `[needs-runtime]` |
| `tools/check_target_support.py` | Reports what TheRock actually builds for a gfx target, from the target table + `SUPPORTED_GPUS.md` | `[repo-verified]` 13 tests against the real table |
| `verify/build_lean_stack.sh` | The lean build as *flags on this repo*, not six standalone clones | `[repo-verified]` dry run prints the full plan |
| `compat/rocmlite/{numeric,sparse24}.hpp` | fp8 e4m3/e5m2 codecs, bf16, `df64`, 2:4 compress/expand | `[compiled+tested]` 788 checks with g++ against independent references |
| `compat/rocmlite/packed_int.hpp` | The 580's integer engine: binary (XNOR + popcount), 2-bit, 4-bit, int8 and SAD primitives, with the wrap-not-saturate semantics the VALU has | `[host-verified]` 29 checks: every primitive against an independent reference, field order and sign extension asserted, wraparound at `INT_MAX`, agreement with `dot_scalar.hpp`, three wrong variants caught; the device guards are tested by faking the builtin macro |
| `compat/rocmlite/polaris_gemv.hpp` | The 580's quantised matvec: one wave per output row, 4-bit weights (both the on-disk q4_0 layout and a load-time-repacked one the primitive wants), int8 activations, a fused activation, and a `v_sad_u8` distance kernel | `[host-verified]` 211 checks: fp16 scales over all 65536 patterns, both layouts agreeing with a 64-bit reference, the quantisation error inside its half-step bound, the top-k order including a tie, and four wrong variants caught |
| `compat/rocmlite/polaris_tile.hpp` | The 580's eight-row tile: one activation read reused across eight weight rows, both weight layouts, one LDS slice per row | `[host-verified]` 1280 checks: every tile row against a double GEMM *and* against the same row through the matvec, both layouts agreeing, every row inside its quantisation bound; the activation reuse is a source-level check with its own mutation |
| `compat/rocmlite/polaris_lds.hpp` | The 580's local data share: an activation row staged once per workgroup and read by every wave, plus a bank model that computes the conflict degree of a layout instead of asserting it | `[host-verified]` 271 checks: the reduction tree executed lane by lane against an independently written tree and three wrong ones, the bank table (8 dwords → 16-way, 9 → 2-way, and the same property for 16/32/64 banks), staging round-tripping, and the staged row and tile matching the global path at either stride |
| `compat/rocmlite/conv.hpp` | 2-D convolution **without MIOpen**: implicit GEMM, **forward + dgrad + wgrad**, **NCHW and NHWC**, **fp16 factors**, **double-buffered LDS**, groups/depthwise, stride, dilation, asymmetric padding, bias + ReLU, per-arch tile chooser | `[host-verified]` 133 checks: three direct double references, the **adjoint identity**, the double-buffered schedule, fp16 exact-vs-decoded and bounded-vs-originals, tile and int8-packing properties, mutations, ASan-clean; the **kernel bodies execute on the host** through the stub HIP runtime (144 checks: one thread per lane, real barrier, LDS overrun check, ThreadSanitizer-clean), which is not a GPU run |
| `compat/rocmlite/attention.hpp` | Fused attention: MHA/MQA/GQA, causal/sliding/custom masks, ALiBi, decode, paged KV, int8/int4 KV cache, device kernel | `[host-verified]` 47 checks against a double reference; device kernel needs `hipcc` + GPU |
| `compat/rocmlite/wmma.hpp` | rocWMMA-shaped fragment/load/mma/store over VALU (the card has no WMMA) | `[compiled+tested]` algorithm verified on CPU (8 checks); device build unproven |
| `tools/wave_audit.py` | Wave-width audit: no `warpSize`, no wave intrinsics, no hardcoded lanes; capability model checked against MOAT's arch table | `[host-verified]` 7 tests, including a planted-fault self-test |
| `tools/sdk_plan.py` | The drop-in prefix: real `THEROCK_ENABLE_*` flags, target list, env, version stamp | `[repo-verified]` flags cross-checked against the tree; inert flags are flagged |
| `docs/audit-6way.md` | Six-lens integrity audit of everything above, with findings, debate and fixes | `[repo-verified]` 15 findings, 6 fixed in code, 2 demoted claims, unrun work listed |
| ROCR / clr "Phase 2" edits | **Not implemented** — deliberately; see `docs/spec-audit.md#phase-2` | `[not-implemented]` |

`[repo-verified]` means the claim is checked by code in this repo that runs without ROCm
(116 offline tests plus an end-to-end run against a real slice of the pinned commit).
`[compiled+tested]` means the code was built with a host compiler and its outputs checked
against a reference — the only kind of claim here that involved an execution.
`[needs-runtime]` means the code is written and reviewed but has never been through a
compiler or a GPU in this environment, and no build log is claimed for it.

## Quick start

```bash
# 1. Get a source tree (only the files the patcher touches are fetched).
./setup_reference_tree.sh /data/rocm-libraries     # respects your "don't pull all of it"

# 2. Dry-run: show what would change, change nothing.
python3 tools/apply_patches.py --tree /data/rocm-libraries --check --diff

# 3. Apply. Idempotent: re-running is a no-op, not a double patch.
python3 tools/apply_patches.py --tree /data/rocm-libraries --apply

# 4. Generate the logic library for both targets.
python3 tools/gen_logic_suite.py \
    --tree /data/rocm-libraries \
    --reference-yaml <any shipped Logic/asm_full/*.yaml from the same tree> \
    --arch gfx1031 --arch gfx906 --arch gfx900 --arch gfx803 \
    --out /data/rocm-libraries/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full

# 5. Offline tests (no ROCm, no GPU, no compiler needed).
./tests/run_tests.sh

# 6. Compose the drop-in prefix (flags, targets, env, version stamp).
python3 tools/sdk_plan.py --prefix /opt/rocmlite --write /tmp/plan

# 7. Build the shippable bundle from a pristine copy at the pin.
python3 tools/make_dist.py --slice /tmp/pristine
./dist/build_rocmlite.sh /opt/rocmlite          # copy -> patch -> verify -> new code base
```

Then the real build and `verify/run_all.sh` on a machine with `hipcc` and a 6700 XT or
RX 580 installed. `setup_reference_tree.sh` downloads 1.3 MB (8 files) rather than cloning
a 6.3 GB monorepo; that slice is enough for `--check`/`--diff` and for the generator, and
`docs/gates.md` records exactly what was and was not checked.

## The change set, in one screen

1. **`Common/Architectures.py`** — `IsaVersion(10, 3, 1)` into `SUPPORTED_ISA`;
   `"gfx1031": "navi22"` into `architectureMap`. gfx803 is already supported here.
2. **`SolutionStructs/Solution.py`** *(optional, opt-in)* — admit gfx1031 to the
   `UseDotInstruction` (VALU `v_dot2_f32_f16`) allowlist for fp16 only. gfx10.3 has
   `v_dot2_f32_f16` but no bf16 dot2, so bf16 stays excluded by construction.
3. **`tensile_host.cpp`** — a `gfx1031` branch in `getLazyLoadingArch()`. The
   `LazyLoadingInit` enum and its `TensileLibrary_*_gfx1031` regex **already exist**.
4. **`rocblaslt_mat.cpp` + new `runtime/` sources** — a `#ifdef`-guarded non-WMMA
   dispatch when Tensile reports `not_implemented` / `not_supported`.

Everything else in the master plan (ROCR atomics forcing, clr wavefront redefinition,
`LibraryIO` positional schema, `enableMatrixInstruction` assertion removal, CMake arch
allowlists) is either already true upstream, inapplicable, or unsafe — each with evidence
in the audit.

## "Isn't this missing the rest of ROCm?"

No — the rest of ROCm is this repository. `docs/coverage.md` maps every component from the
master plan to its real home, but the three facts that decide the shape of this project:

1. **gfx1031 is Release-Ready for the core stack.** `SUPPORTED_GPUS.md:75` marks it
   build-passing, sanity-tested and release-ready, so compiler, device libs, comgr, ROCR,
   clr and HIP already build and run on Navi 22. Phase 2's runtime patches are unnecessary
   for the primary target and unsafe for every other one.
2. **Only six projects are excluded for gfx1031** (`cmake/therock_amdgpu_targets.cmake:138`):
   hipBLASLt, hipSPARSELt, rocWMMA, hipTensor, composable_kernel, rocprofiler-compute. Five
   are compute libraries; hipBLASLt is the one PyTorch routes matmuls through, and it is
   the one this project reintroduces.
3. **gfx803 is not a target here at all.** `grep -c gfx803` is 0 across the target table,
   `SUPPORTED_GPUS.md` and `RELEASES.md`, and `therock_validate_amdgpu_targets()` rejects
   unknown names with a `FATAL_ERROR`. Bringing gfx803 up is a bring-up project, not a
   patch; the generator can emit its logic files, and that is all that can honestly be
   claimed for it.

"Lean" in this repo is `-DTHEROCK_ENABLE_ALL=OFF -DTHEROCK_RESET_FEATURES=ON` plus four
component enables, scripted in `verify/build_lean_stack.sh` — not a hand-ordered build of
six standalone clones, which is how you end up with a HIP runtime that disagrees with the
compiler that produced the code objects.

## Standing in for ROCm

`docs/sdk.md` is the long version. The short one:

* `tools/sdk_plan.py` composes the prefix — every `THEROCK_ENABLE_*` it emits exists in this
  tree, and the two flags that are inert without a patch say which patch they need
  (`THEROCK_ENABLE_ROCM_LITE_LEGACY` needs P5; `ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA` needs P4).
  A target TheRock does not know (gfx803) is refused here instead of failing 200 lines into
  cmake.
* The prefix is stamped `10.4.0-rocmlite` in `.info/version`, ships
  `rocmlite-env.sh` (the fallback gate, library paths, and the `HSA_OVERRIDE_GFX_VERSION`
  decision left commented with its reason) and `include/rocmlite/*.hpp`.
* What the card cannot do natively is routed, not dropped: MFMA/WMMA -> VALU tiling, fp8 ->
  scaled fp16 (`numeric.hpp`), 2:4 sparsity -> expand + dense VALU GEMM (`sparse24.hpp`),
  fast fp64 -> `df64` two-float, bf16 dot -> fp32 MAC. CK and `hipSPARSELt` themselves are
  honestly marked unavailable.
* The codecs and the WMMA tile algorithm are **compiled and executed** here (g++ 12, 788 + 8
  checks against independent references). The device side is still gate 1.

## Ship it as a patch

`dist/` is the deliverable, and it is self-contained:

| path | what |
| --- | --- |
| `dist/payload/` | the 8 pristine upstream files at the 10.4.x pin, byte-for-byte |
| `dist/rocmlite.patch` | one unified diff: 80 files — every edit, plus the runtime and the 72 logic documents |
| `dist/rocmlite/` | the patcher, generator, schema snapshot, capability model, coverage matrix, payload inventory |
| `dist/MANIFEST.payload.sha256` / `MANIFEST.final.sha256` | hashes before and after, so both directions are checkable |
| `dist/build_rocmlite.sh` | the entire user interface: `./build_rocmlite.sh <new-dir>` |

`build_rocmlite.sh` copies the payload into a fresh directory, applies the patch (`git
apply`, falling back to `patch -p1`), verifies **every** resulting file against
`MANIFEST.final.sha256`, then installs the tools under `<new-dir>/rocmlite/`. Nothing is
compiled — the step is a source transformation, and the script says so on exit.
`tools/make_dist.py` proves it before shipping: it applies the bundle to a fresh copy of
the payload and requires the result to be byte-identical to the tree it staged (84 files).

Two real defects were found by actually running it, both fixed in this round:

1. the generator was writing `Logic/<schedule>/…` while Tensile reads
   `Logic/asm_full/<schedule>/…` (that is where the shipped seed lives), so the logic would
   never have been found — `make_dist.py` now writes into `asm_full` and `tests/test_dist.py`
   asserts the four-component path `asm_full/<schedule>/<N>CU/Equality/`;
2. new-file hunks lacked `new file mode 100644`, so `git apply` rejected the bundle and it
   silently fell back to `patch -p1` — the headers are now proper git headers and both
   tools are exercised.

## The 10.4.x edition: coverage, bytecode, and what we write

`docs/rocmLite-10.4.md` is the full argument; these are the load-bearing facts.

- **The base is 10.4.x and it is checkable.** `version.json` says `10.4.0`, `rocm-libraries`
  is pinned at `702906f4`. There is no `10.4` branch upstream — that pin *is* the 10.4.x
  state, 44 commits behind `develop`. Three of the six files this repo patches have changed
  since, and **every anchor still applies to the `develop` tip**, verified with
  `apply_patches.py --check`.
- **The bytecode question, in one line:** re-targeting device code is legal only within a
  stepping change (`gfx1030` -> `gfx1031`, `HSA_OVERRIDE_GFX_VERSION` or re-bundling);
  everything else is recompiled from source, and hipBLASLt is the one library with no
  generic path, which is why logic gets generated here instead of a flag flipped.
- **Coverage is a table, not an opinion.** `tools/edition_matrix.py` joins
  `BUILD_TOPOLOGY.toml` (89 artifacts), the per-target `EXCLUDE_TARGET_PROJECTS` and the
  capability model. For gfx1031/gfx906/gfx900 the *only* excluded compute libraries are
  hipBLASLt, hipSPARSELt, rocWMMA, hipTensor and Composable Kernel — MIOpen, rocFFT,
  rocRAND, rocPRIM, rocSOLVER, RCCL and RPP all build. gfx803 is `NO-TARGET` on every row.
- **GCN4 vs GCN5 decides the kernels.** `gfx906` has `v_dot2_f32_f16` and `v_dot4_i32_i8`;
  `gfx900` has packed fp16 only; `gfx803` has neither, plus offset-based flat scratch and no
  system-scope atomics. `tools/arch_caps.py` encodes that, marks what it does not assert
  (`gfx1031` dot2) as unverified, and refuses to call cross-family bytecode portable.
- **Both of our cards have a plan, and they are different plans.** `gfx1031` (6700 XT) gets the
  stack; `gfx803` (RX 580) is in no TheRock target table, so it gets `librocmlite.so` built from
  `runtime/` by `build-fallback-gfx803.sh`, with the ISA consequences — wave64, no dot2, no dot4,
  512 B LDS allocation, offset-based flat scratch, no PCIe atomics — recorded per card. See
  `docs/sdk.md` §4a.
- **What is still unwritten is named**: a *tuned* `gfx906` dot2 tile and a `v_mad_u32_u24` int8
  kernel. The int8 GEMM and the convolution themselves exist and are host-verified; what does not
  exist is a version of either that has been measured. The convolution's HIP entry point
  (`runtime/conv_launch.cpp`) is host-tested at the plan level and its kernel bodies execute on the
  host through the stub HIP runtime, but neither has been through hipcc, and nothing has run on a
  GPU.

```bash
python3 tools/edition_matrix.py                                   # coverage x target
python3 tools/arch_caps.py --tiers                                # why the targets are tiered
python3 tools/inspect_sdk.py <sdk-dir-or.whl> --require gfx1031   # what device code actually ships
python3 tools/sdk_plan.py --targets gfx1031,gfx803                # the plan for our two cards
python3 tools/sdk_plan.py --targets gfx1031,gfx803 --write /opt/rocmlite   # + build scripts
```

## Honest limitations

- No ROCm toolchain, no `hipcc`, no GPU in the authoring environment: nothing here has been
  compiled or executed on hardware. Do not read the gates as passing.
- `runtime/non_wmma_dispatch.cpp` reads `matmul_descr`/`rocblaslt_matrix_layout` fields whose
  exact spelling is version-sensitive. It is written to a documented contract and carries a
  `// ADAPT:` block; gate 0 (compile) is what closes it out.
- TensileLite's `rocisa` extension is a compiled pybind module, so the logic generator's
  strict mode (`--tensilelite`) can only run inside a real hipBLASLt build environment. Its
  offline mode validates structure against the shipped-schema snapshot in `data/`.
- A VALU-only library will be *slow* on RDNA2 relative to matrix-core parts: this is a
  correctness/availability project, not a performance project.
- `nightly.repo.amd.com` is unreachable from the authoring sandbox, so no `rocm-sdk-devel`
  wheel was downloaded and `tools/inspect_sdk.py` has only been exercised against synthetic
  payloads. Run it against the real wheel before trusting any statement about what ships;
  the "expected shape" paragraph in `docs/rocmLite-10.4.md` is explicitly labelled as such.
- MIOpen, RCCL and the vision libraries are assumed to build for gfx1031 because the target
  is not excluded for them; that is a build-graph fact, not a measurement of kernel
  quality on Navi 22, and no conv or collective has been run here.

## Layout

```
docs/spec-audit.md   premise-by-premise audit of the supplied plan, with evidence
docs/design.md       the change set, in dependency order, with the reasoning
docs/gates.md        what each verification gate proves, what it does not, and the MOAT faults
                     that became gates here
docs/coverage.md     every master-plan component -> where it actually lives here
docs/rocmLite-10.4.md the 10.4.x edition: lineage, bytecode strategy, component x target coverage
docs/sdk.md          how RocmLite stands in for ROCm: prefix contents, feature routes, limits
docs/audit-6way.md   six-way audit: what was wrong, the debate, what was fixed, what was not
docs/isa-dot-matrix.md  which V_DOT instructions each target really has, checked against clang
                     and LLVM, plus the claim-by-claim review of AMD's RDNA2 instruction notes
docs/wave-size.md    wave32 vs wave64 per target, why wave64 is not faster on gfx1031, and what
                     this project took from AMD-Ecosystem/moat (the gate idea, the fault list)
docs/gcn4.md         gfx803/Polaris: the verified instruction set, what runs there, and which
                     upstream components still support the arch at 10.4
docs/polaris-int.md  the 580's integer engine: what gfx803 really has, the four primitives and
                     what they cost per instruction, the six avenues and where each stands
docs/arch-ladder.md  the four-rung architecture ladder (FMA -> PK -> DOT2/DOT4), why Vega 20 is the
                     reference target, the three rungs of the quantised operator, and the 580's
                     two routes (community stack, or this library) stated as different things
docs/rocr.md         would a replacement ROCr runtime be faster? where launch time goes, what a
                     runtime can and cannot win, and the capture fix that was ours to make
docs/conv.md         convolution without MIOpen: why implicit GEMM, the three passes, why NHWC is
                     what makes int8 pack, the tile rules, the double-buffered schedule, the 133 host checks, and what gfx803
                     versus gfx1031 can actually do with it
docs/attention.md    fused attention on VALU-only targets: MHA/MQA/GQA, causal/sliding/custom
                     masks, ALiBi, decode, paged KV - all verified against a double reference
docs/graphs.md       the HIP-graph contract per path: what is captured, what is refused, what
                     is statically enforced, and the four runs that would prove the rest
docs/port-openvino-sycl.md
                     porting this convolution to OpenVINO and SYCL: what is backend-independent,
                     the sequencing contract, phase exits, gates - a plan, executed nowhere
compat/rocmlite/     the fallback layer: capability policy, fp8/bf16/df64, 2:4 sparsity, WMMA shim
dist/                the shippable bundle: pristine payload + one patch + verifier + tools
data/                library-logic schema snapshot taken from a shipped 5.0.0 file
tools/               patcher, patch definitions, logic generator, target reporter,
                     edition_matrix (coverage), arch_caps (per-arch model), inspect_sdk (payload)
runtime/             non-WMMA kernel + host dispatch bridge
verify/              gates 0-3, plus the lean-build driver
tests/               offline unit tests (run without ROCm)
```
