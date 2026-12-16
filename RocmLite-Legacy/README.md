# RocmLite-Legacy

VALU-only `hipBLASLt` / `TensileLite` enablement for **gfx1031** (RX 6700 XT, RDNA2, wave32)
and **gfx803** (RX 580, GCN4, wave64) on top of **TheRock**.

This is the implementation of the `AGENT_MASTER_PLAN.md` request, written against the
sources that TheRock actually builds rather than against remembered paths. The plan as
supplied contained a number of premises that are false for this tree; those are catalogued
with file/line evidence in [`docs/spec-audit.md`](docs/spec-audit.md) and the change set
here is the corrected version of it.

## Latest develop + RX 6700 XT hardware validation (2026-12-17)

The kit now also targets `ROCm/rocm-libraries` develop @
`3009980e6b305312df636087d097811e12852510` and has been built and validated on a real
RX 6700 XT (`gfx1031`, 20 CUs reported by HIP, wave32, 64 KiB LDS/block) on Windows
against ROCm 10.4.0 (`C:\Rocm10`). Details, root causes and upstream recommendations are
in [`docs/6700xt-upstream-develop-defects.md`](docs/6700xt-upstream-develop-defects.md).

- **Patch set:** P1 gained C++ `Processor` registration (`AMDGPU.hpp` enum/`toProcessor`/
  `toString`, `Serialization/Predicates.hpp`) and `cmake/tensilelite_supported_architectures.cmake`
  (`P1g`); P2 admits gfx1031 to the fp16-only `v_dot2_f32_f16` allowlist (optional);
  P4 installs `non_wmma_policy.hpp` and ships the `handle.h`/`hasBias` host fixes; new
  default **P6** codifies all non-MI VALU codegen fixes (KernelWriter int casts and BF16
  element-per-register allocation, LocalReadVALU sub-dword destination/per-side vector
  width, modernized MAC components, rewritten `FMA_BF16_HPA`).
- **Codegen:** `gen_logic_suite.py` emits 16 gfx1031 logic documents (4 transposes x
  HHS_HPA/HSS_HPA/BBS_HPA/SSS) with `CUCount: 20`, `Device 73df`, `BufferLoad/Store: True`,
  `ScheduleIterAlg: 1`, `VectorWidth/GRVW = 1`, `LdsPad = 0`, `WorkGroupMapping: 1`,
  `GlobalSplitUAlgorithm: MultipleBuffer`, and correct per-orientation
  `IndexAssignmentsA/B`/`TLUA/TLUB` keys so all four `operationIdentifier`s load.
- **Device library:** `tensilelite create-library --architecture=gfx1031 --logic-filter
  "*_RocmLite"` builds the 16-document library (36 files, `.dat.zlib` + `.co` +
  `Kernels.so-000-gfx1031.hsaco`). With `HIPBLASLT_TENSILE_LIBPATH` pointing at it, the
  patched hipBLASLt heuristic returns 1 solution for NN, NT, TN and TT.
- **Numerics on hardware:** `verify/gate2_matmul_orientations.cpp` passes **80/80** GEMM
  tests (5 shapes including 33x47x80 edge/K-tail, all 4 orientations, all 4 types):
  f16->f16 maxAbs <= 9.8e-4 (half-ulp), f16->f32 <= 1.2e-6, f32->f32 <= 1.7e-6,
  bf16->bf16 <= 7.8e-3 (half bf16 ULP). Identity GEMM is exact (4096/4096).
- **ISA facts verified** against the RDNA2 ISA docs: `gfx1031` has `v_dot2_f32_f16` but
  no BF16 ALU/dot2 (assembler rejects `v_dot2_f32_bf16`); `V_FMA_MIX_F32` selects FP16
  halves, not bf16; `DS_READ_U16` zero-extends bits [15:0]; `DS_READ_U16_D16_HI` exists.
- **Not yet validated on hardware:** P4 epilogue/int8/f16-compute fallback paths,
  gfx803, convolution, attention kernels, and the full TheRock lean stack on Windows.

## Where this lives

The work is a directory in the `TheRock-test` checkout, on the session's branch. Nothing here
depends on the branch name, and the one command that moves it to a branch of its own is:

```bash
git checkout -b RocmLite-Legacy
```

## What this actually is

A patch set plus generator plus verification kit that is applied to a checkout of
`ROCm/rocm-libraries` at the commit TheRock pins (`rocm-libraries` submodule,
`702906f4c0383fb294c4963f63a81b7865a71f35`, project root `projects/hipblaslt`).

| Component | What it does | Status |
| --- | --- | --- |
| `tools/rll_patches.py` | Anchored, idempotent edits to TensileLite / hipBLASLt host code: P1 (arch + C++ Processor + CMake), P2 (dot2 fp16, optional), P3 (lazy loading), P4 (non-WMMA fallback), P5 (TheRock include, optional), P6 (VALU codegen fixes) | `[hardware-validated]` anchors verified against develop `3009980e` and the current patched tree; P1/P2/P3/P4/P6 apply and build on RX 6700 XT |
| `tools/apply_patches.py` | `--check` / `--diff` / `--apply` driver, refuses to guess | `[repo-verified]` unit-tested locally; see `docs/6700xt-upstream-develop-defects.md` for CRLF normalization needed on Windows |
| `tools/gen_logic_suite.py` | Emits dict-schema (v5.0.0) library-logic YAML for gfx1031, gfx906, gfx900, gfx803, with the inner-product rung (`DOT2`/`DOT4`/`PK`/`FMA`) in the solution name and a wave32 tile profile for the 6700 XT | `[hardware-validated]` 16 gfx1031 documents generated from a shipped seed, 0 schema/`Solution` rejections, device library built and 80/80 numeric GEMM tests pass on RX 6700 XT; other targets remain offline-validated |
| `runtime/non_wmma_fallback.hpp` | Non-WMMA tiled GEMM, packed fp16 (`v_dot2_f32_f16`) and int8 (`v_dot4_*`) kernels | `[compiled+tested]` compiled into patched hipBLASLt with P4 (`ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA=ON`) using the `__host__ __device__ hasBias` fix; hardware epilogue/int8 paths still pending |
| `runtime/gguf_gemm.hpp` | Fused dequantise-and-multiply for GGUF blocks (Q4_0, Q8_0, opt-in Q4_K) with three rungs: fp32 `fmaf`, fp16 pairs + `v_dot2_f32_f16`, int8 weights × int8 activation + `v_dot4_i32_i8` | `[host-verified]` 40 checks: the fp16 codec over every encoding, the decode against an independently written reference, each rung inside its own derived bound, two header mutations caught; never timed, never built with hipcc |
| `runtime/dot_scalar.hpp` | The scalar integer dot primitives: exact semantics, shared by kernel and CPU model | `[host-verified]` compiled into `kernel_model_check` (28 checks), so fallback and model cannot drift |
| `runtime/non_wmma_dispatch.cpp` | Descriptor → kernel launch bridge called from the patched `rocblaslt_matmul_impl` | `[host-verified by construction]` **compiled and run** on every test run against the recorded ABI (`tests/rocblaslt_stub`) and the stub HIP runtime: 56 checks covering the reject paths, the counters, and a 1×1×K problem end to end; gate 0's compile step builds it with `hipcc` where one exists, which has not happened yet |
| `runtime/conv_launch.{hpp,cpp}` | HIP entry point for the convolution: plan (grid, block, LDS, refusals) from `compat/rocmlite/conv.hpp`, then launch; no allocation, no sync, no copy | `[needs-runtime]` plan arithmetic host-tested (111 checks), launch path type-checked against a stub HIP API; gate 2 (`verify/gate2_conv.sh`) is the run that would prove it |
| `verify/gate*.sh` | The four gates, including the two that need hardware | `[needs-runtime]` |
| `tools/check_target_support.py` | Reports what TheRock actually builds for a gfx target, from the target table + `SUPPORTED_GPUS.md` | `[repo-verified]` 13 tests against the real table |
| `verify/build_lean_stack.sh` | The lean build as *flags on this repo*, not six standalone clones | `[repo-verified]` dry run prints the full plan |
| `compat/rocmlite/{numeric,sparse24}.hpp` | fp8 e4m3/e5m2 codecs, bf16, `df64`, 2:4 compress/expand | `[compiled+tested]` 788 checks with g++ against independent references |
| `compat/rocmlite/packed_int.hpp` | The integer engine both cards share, with a `_best` entry point where they differ: binary (XNOR + popcount), 2-bit, 4-bit, mixed 4×8, int8, int16 and SAD primitives, wrap-not-saturate semantics | `[host-verified]` 45 checks × 3 builds: every primitive against an independent reference, field order and sign extension asserted, wraparound at `INT_MAX`, agreement with `dot_scalar.hpp`, and **both** the dot-instruction branch (builtin faked) and the multiply branch executed and compared |
| `compat/rocmlite/polaris_gemv.hpp` | The 580's quantised matvec: one wave per output row, 4-bit weights (both the on-disk q4_0 layout and a load-time-repacked one the primitive wants), int8 activations, a fused activation, and a `v_sad_u8` distance kernel | `[host-verified]` 211 checks: fp16 scales over all 65536 patterns, both layouts agreeing with a 64-bit reference, the quantisation error inside its half-step bound, the top-k order including a tie, and four wrong variants caught |
| `compat/rocmlite/polaris_tile.hpp` | The 580's eight-row tile: one activation read reused across eight weight rows, both weight layouts, one LDS slice per row | `[host-verified]` 1280 checks: every tile row against a double GEMM *and* against the same row through the matvec, both layouts agreeing, every row inside its quantisation bound; the activation reuse is a source-level check with its own mutation |
| `compat/rocmlite/polaris_lds.hpp` | The 580's local data share: an activation row staged once per workgroup and read by every wave, plus a bank model that computes the conflict degree of a layout instead of asserting it | `[host-verified]` 271 checks: the reduction tree executed lane by lane against an independently written tree and three wrong ones, the bank table (8 dwords → 16-way, 9 → 2-way, and the same property for 16/32/64 banks), staging round-tripping, and the staged row and tile matching the global path at either stride |
| `compat/rocmlite/polaris_wgtile.hpp` | The 580's tile that **spans waves**: 32 rows per workgroup, `wg_lane -> (slice, row)`, one accumulator per lane instead of eight, one staged activation row shared by all four waves, and the cross-wave reduction `docs/polaris-int.md` listed as missing | `[host-verified]` 500 checks: the (slice, row) mapping as a permutation, the eight-slice split covering every row exactly once with chunks one apart, all 32 rows against a double GEMM and against the staged path, and a row-swap mutation that must change exactly the two rows |
| `compat/rocmlite/conv.hpp` | 2-D convolution **without MIOpen**: implicit GEMM, **forward + dgrad + wgrad**, **NCHW and NHWC**, **fp16 factors**, **double-buffered LDS**, groups/depthwise, stride, dilation, asymmetric padding, bias + ReLU, per-arch tile chooser | `[host-verified]` 133 checks: three direct double references, the **adjoint identity**, the double-buffered schedule, fp16 exact-vs-decoded and bounded-vs-originals, tile and int8-packing properties, mutations, ASan-clean; the **kernel bodies execute on the host** through the stub HIP runtime (144 checks: one thread per lane, real barrier, LDS overrun check, ThreadSanitizer-clean), which is not a GPU run |
| `compat/rocmlite/kv_lru.hpp` | A paged-KV directory with an eviction policy: LRU over a fixed number of slots, `(slot, hit, evicted)` back to the caller, queries that do not touch recency, and a prefetch plan — the policy half of a KV hierarchy, with no transport | `[host-verified]` 77 checks: the LRU against a reference written in a different representation (an ordered list, least to most recent), a working set that fits never evicting, a scan that always misses, determinism, and the two wrong variants (never-evict, evict-most-recent) caught |
| `compat/rocmlite/attention.hpp` | Fused attention: MHA/MQA/GQA, causal/sliding/custom masks, ALiBi, decode, paged KV, int8/int4 KV cache, device kernel | `[host-verified]` 47 checks against a double reference; device kernel needs `hipcc` + GPU |
| `compat/rocmlite/attention_tile.hpp` | Tiled attention: K/V tiles staged in LDS for a workgroup of 64 query rows, so global K/V reads fall by the tile width | `[host-verified]` 33 checks against `rllAttentionRow` itself -- lengths that divide the tile, do not divide it, and are shorter than one; every mask, ALiBi, GQA and a scrambled paged cache; a fully masked row is zero and not NaN; a stage that is one tile stale must differ; the read counts and 8 kB LDS footprint as arithmetic |
| `compat/rocmlite/wmma.hpp` | rocWMMA-shaped fragment/load/mma/store over VALU (the card has no WMMA) | `[compiled+tested]` algorithm verified on CPU (8 checks); device build unproven |
| `tools/wave_audit.py` | Wave-width audit: no `warpSize`, no wave intrinsics, no hardcoded lanes; capability model checked against MOAT's arch table | `[host-verified]` 7 tests, including a planted-fault self-test |
| `tools/pending.py` + `docs/pending.md` | Every check that skips in this environment and every "if the measurement comes back X, do Y" the pages state, extracted rather than retyped | `[repo-verified]` 8 tests: the register matches the tree (`--check`), every `skipTest` site and every gate is present by extraction, every external tree names a fetch script that exists, every conditional item resolves to text that is really there, and an injected skip shows up without editing the register |
| `tools/sdk_plan.py` | The drop-in prefix: real `THEROCK_ENABLE_*` flags, target list, env, version stamp | `[repo-verified]` flags cross-checked against the tree; inert flags are flagged |
| `runtime/non_wmma_policy.hpp` | The descriptor decisions the fallback makes — orientation from layout order *and* `op_A`/`op_B`, output order, batch admissibility, epilogue mapping — with no HIP call in sight | `[host-verified]` 107 checks against the recorded ABI, including every enum value that must be refused and the four-case orientation truth table |
| `compat/rocmlite/navi_gemv.hpp` | The RX 6700 XT's wave32 quantised matvec: one wave per row, two block mappings, a five-step LDS tree, an opt-in int4-activation rung built on `v_dot8_i32_i4`, and **two rows per wave** in both shapes it can take | `[host-verified]` 610 checks: both mappings cover the row exactly once, the tree runs lane by lane, every row against a 64-bit reference, the int4 rung inside its derived error bound, block-for-block agreement with the 580's wave64 matvec, and the two-row kernels against the single-row wave -- which is how the page's claim that they halve the serial span was found to be false |
| `data/rocblaslt-abi.json` + `tools/abi_contract.py` | The rocBLASLt descriptor ABI transcribed from the pin — field names, types, enum values, the call site's locals — with the sha256 of every file it was read from | `[repo-verified]` the test-side stub header is *generated* from it, a test fails if the two drift, and `--tree` re-extracts from a real checkout (11 tests) |
| `compat/rocmlite/portable.hpp` | The three compiler builtins the headers use (`memcpy`, `popcount`, `expf`), mapped for MSVC | `[host-verified by construction]` a test fails if a header starts using a fourth one; the whole shim path is compiled and run with `-DROCMLITE_FORCE_PORTABLE_BUILTINS=1`, which is as close to MSVC as a Linux box gets — MSVC itself has not been run |
| `docs/polaris-int.md` | The RX 580's page: what gfx803 really has, what each primitive costs per instruction, the int8/4-bit/ternary limits, and the five measurements that would change it | `[repo-verified]` the ledger it describes is generated from `tools/arch_caps.py`, and a test fails if the two disagree |
| `tools/isa_inventory.py` + `docs/isa-inventory.md` | What the two cards' ISAs actually offer, instruction by instruction, and which of it this repository uses: 33 capabilities, each with its LLVM feature or encoding evidence, its clang builtin, and a grep that decides `used` / `unused` / `absent` | `[repo-verified]` 14 tests, including mutations that must fail: claiming `v_dot2_i32_i16` on the 580, claiming a use the code does not back, and a truncated hash. `--tree <llvm checkout>` re-derives the whole transcript — 93 features for gfx1031, 54 for gfx803, 189 builtins, 33 instructions — and answers `ISA inventory: OK` |
| `docs/navi22.md` | The RX 6700 XT's page: the dot instructions it does have, the same primitives' cost there, what is implemented, and what is deliberately not (bf16, matrix cores, a two-row wave, Infinity Cache) | `[repo-verified]` a test fails if the page omits an instruction the ledger says gfx1031 has |
| `docs/audit-6way.md` | Six-lens integrity audit of everything above, with findings, debate and fixes | `[repo-verified]` 15 findings, 6 fixed in code, 2 demoted claims, unrun work listed |
| ROCR / clr "Phase 2" edits | **Not implemented** — deliberately; see `docs/spec-audit.md#phase-2` | `[not-implemented]` |

`[repo-verified]` means the claim is checked by code in this repo that runs without ROCm
(293 offline tests plus an end-to-end run against a real slice of the pinned commit).
`[host-verified]` means the code was compiled as plain C++ and *executed* on the host against an
independently written reference — the strongest claim available without a GPU, and nothing more
than that: it says the arithmetic is right, not that a device compiles it to the instruction you
expect or that the hardware is as fast as the instruction count suggests.
`[compiled+tested]` means the code was built with a host compiler and its outputs checked
against a reference — the only kind of claim here that involved an execution.
`[needs-runtime]` means the code is written and reviewed but has never been through a
compiler or a GPU in this environment, and no build log is claimed for it.

## What this is, and what it is measured against

Two consumer GPUs that no current ROCm stack targets well, and the smallest honest thing that makes
them usable: a VALU-only fallback for `hipBLASLt`, a patch set that routes to it on gfx1031, and a
freestanding library for gfx803 — which is in no TheRock target table at all.

The premise is that **a claim is only worth what it is pinned to**. Every statement in this
repository is anchored to a source that can be fetched and re-hashed, and each one has a `--tree`
mode that re-reads the real checkout instead of trusting the transcript. Seven references, none of
them remembered:

| reference | pinned at | what it decides | recorded in | re-check |
| --- | --- | --- | --- | --- |
| **rocm-libraries** (TheRock submodule) | `702906f4c0383fb294c4963f63a81b7865a71f35`, `projects/hipblaslt` | the four files the patcher edits, and the rocBLASLt ABI the dispatcher reads | `data/rocblaslt-abi.json` (per-file sha256), `tools/rll_patches.py` | `tools/abi_contract.py --tree <dir>`, `tools/apply_patches.py --tree <dir> --check` |
| **LLVM** `AMDGPU/*.td` + `IntrinsicsAMDGPU.td` | `5141d68050960d83addb945e08b3408fe1f1a1ca` | which instruction and feature each of the two cards actually has — 33 capabilities, 189 builtins | `data/isa-transcript.json` (per-file sha256) | `tools/isa_inventory.py --tree <dir>` |
| **ROCm/HIP** `include/hip/library_types.h` | the commit that last touched it, recorded per file | `hipDataType`, which rocm-libraries does not carry | `data/rocblaslt-abi.json` provenance | the same `--tree` |
| **ggml / llama.cpp** block formats | the on-disk layout, not a pin: `block_q4_0` is 18 bytes, `block_q8_0` 34 | the kernels consume *those* blocks; no new quantisation format is invented | `compat/rocmlite/polaris_gemv.hpp`, `runtime/gguf_gemm.hpp` | the codec round-trip checks |
| **Tensile logic schema** | 5.0.0, `library_type = Equality`, `perf_metric = DeviceEfficiency` | the shape of the 72 generated solution documents | `data/logic_schema_ref.json` | `tools/gen_logic_suite.py --dry-run` |
| **AMD-Ecosystem/moat** | the wave-class table (`gfx8`/`gfx9` → wave64, `gfx10+` → wave32) and its fault catalogue | the wave width of every kernel, and which static faults are gates here | `tools/arch_caps.py`, `tools/wave_audit.py`, `docs/wave-size.md` | `tools/wave_audit.py --arches` |
| **TheRock** `BUILD_TOPOLOGY.toml` + `SUPPORTED_GPUS.md` | the tree's own target table | gfx1031 is built by TheRock, gfx803 is not — which is why one card gets the stack and the other a fallback `.so` | `tools/check_target_support.py`, `tools/sdk_plan.py` | its 13 tests |

Three consequences of pinning rather than remembering, and they are the reason this README is long:

- **A pin can be re-read, so a claim can be re-tested.** `setup_reference_tree.sh` and
  `setup_llvm_subset.sh` fetch the slices; `docs/pending.md` names both, and the checks they unlock
  are the strongest evidence here.
- **A pin can be wrong, and the wrongness is recorded.** Two claims were found false while building
  the ISA inventory — `v_dot2_i32_i16` "has no builtin", and gfx803 "has no `v_perm_b32`" — and both
  are written down as corrections rather than quietly fixed.
- **What a pin cannot settle is said out loud.** No pin says how fast anything runs. There is no
  GPU, no `hipcc` and no timing in this tree; `docs/pending.md` lists every check that needs one,
  and `docs/hardware-todo.md` is the plan for the session that has them.

## Which card, on which platform

Both cards are supported by everything in `compat/`, `runtime/` and `tools/`. What differs is
whether a *GPU* can run the result, and that is a toolkit question rather than a code question:

| | RX 6700 XT (`gfx1031`, RDNA2) | RX 580 (`gfx803`, Polaris) |
| --- | --- | --- |
| **Linux + ROCm** | supported target; `hipcc --offload-arch=gfx1031` builds the kernels | not in any current ROCm — the community stack (Route A, pinned) or Route B |
| **Linux, no ROCm** | the standalone library and all 293 offline tests work; there is no device to launch on | the same |
| **Windows + HIP SDK** | depends on the installed SDK's target list — check `hipInfo` before assuming (`docs/sdk.md` records the route, not a guarantee) | not supported by any Windows HIP SDK; Route A and Route B are Linux/host paths |
| **Windows, no HIP SDK** | the standalone library compiles and every offline test runs | the same |

"Offline test" means exactly what it says: the kernels are plain C++ on the host, so the
arithmetic in them is executed and checked without a GPU, a driver or ROCm. What that cannot
prove is that the device code compiles to the instruction you think it does, or that the
hardware has the throughput claimed — `docs/gates.md` is the list of runs that would.

## Install and build

Nothing here needs CMake, and nothing needs the network. The only third-party Python
requirement is `pyyaml` (used by the logic-schema tests; without it those tests skip rather than
fail).

### Linux

```bash
# 0. Requirements: Python 3.8+, a C++17 compiler (g++ 9+ or clang 10+), optionally ROCm/hipcc
#    for the GPU paths and a HIP SDK prefix for the bundle. Nothing else is fetched.
python3 -m pip install --user pyyaml

# 1. Everything that runs without a GPU: 342 tests, including the C++ checks below.
python3 -m unittest discover -s tests -t tests

# 2. The C++ suites, one by one, exactly as the test runner builds them.
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I compat -I runtime \
    tests/packed_int_check.cpp   -o /tmp/packed   && /tmp/packed      # 45 checks
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I compat/rocmlite \
    tests/polaris_gemv_check.cpp -o /tmp/gemv     && /tmp/gemv        # 211 checks
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I compat/rocmlite \
    tests/polaris_tile_check.cpp -o /tmp/tile     && /tmp/tile        # 1280 checks
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I compat/rocmlite \
    tests/polaris_lds_check.cpp  -o /tmp/lds      && /tmp/lds         # 271 checks
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I compat/rocmlite \
    tests/polaris_wgtile_check.cpp -o /tmp/wgtile && /tmp/wgtile      # 500 checks
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I compat -DROCMLITE_ATTENTION_HOST \
    tests/attention_tile_check.cpp -o /tmp/attile && /tmp/attile      # 33 checks

# What is still pending, and what would settle it (generated from the tests and the pages):
python3 tools/pending.py --check
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I runtime \
    tests/gguf_gemm_check.cpp    -o /tmp/gguf     && /tmp/gguf        # 40 checks

# 3. The 6700 XT's branch of the integer engine, and the portable build, are separate runs:
g++ -std=c++17 -O2 -DROCMLITE_CHECK_WITH_DOT4=1 -I compat -I runtime \
    tests/packed_int_check.cpp -o /tmp/packed_dot && /tmp/packed_dot   # the dot path, faked
g++ -std=c++17 -O2 -DROCMLITE_FORCE_PORTABLE_BUILTINS=1 -I compat -I runtime \
    tests/packed_int_check.cpp -o /tmp/packed_port && /tmp/packed_port # the MSVC path, no MSVC

# 4. The shippable bundle (a pristine payload + one patch + the headers), then a code base:
cp -r dist/payload /tmp/pristine
python3 tools/make_dist.py --slice /tmp/pristine
./dist/build_rocmlite.sh /opt/rocmlite        # copy -> patch -> verify -> new code base

# 5. The GPU paths, when there is a card and a runtime:
rocminfo | grep -m1 -E 'Name|gfx'            # what the runtime will accept
hipcc -O3 --offload-arch=gfx1031 ...          # the 6700 XT
# the 580: no current ROCm target. See "Standing in for ROCm" and docs/sdk.md.
```

`dist/build_rocmlite.sh` needs `bash`, `sha256sum`, `patch` and `python3` — the usual Linux
set, nothing exotic.

### Windows

The headers are plain C++17 and now compile with **both** Windows toolchains. The only
GCC/Clang-specific things they used were three builtins, and `compat/rocmlite/portable.hpp`
maps those to `memcpy`, `__popcnt`/a loop, and `expf` for MSVC. That path is exercised on Linux
in CI-equivalent form by `-DROCMLITE_FORCE_PORTABLE_BUILTINS=1`, which is the closest thing to
MSVC this repository can run; MSVC itself has not been run here and the README does not claim
otherwise.

```powershell
# 0. Requirements: Python 3.8+, and either LLVM (clang++) or Visual Studio 2019+ (cl) with the
#    C++ workload. pyyaml is optional; the schema tests skip without it.
py -3 -m pip install pyyaml

# 1. Every offline test. Same command as Linux; the paths are the only difference.
py -3 -m unittest discover -s tests -t tests

# 2a. The C++ suites with LLVM/clang (all builtins present, no shim needed):
clang++ -std=c++17 -O2 -Wall -Wextra -Werror -I compat -I runtime `
    tests\packed_int_check.cpp -o packed.exe ; .\packed.exe
clang++ -std=c++17 -O2 -Wall -Wextra -Werror -I compat
ocmlite `
    tests\polaris_lds_check.cpp -o lds.exe ; .\lds.exe

# 2b. ...or with MSVC (the portable path, which is what portable.hpp exists for):
cl /nologo /std:c++17 /O2 /EHsc /W4 /I compat /I runtime `
    tests\packed_int_check.cpp /Fe:packed.exe ; .\packed.exe

# 3. The bundle tools are Python and work as-is. The build script is bash:
#    use Git Bash or WSL for dist/build_rocmlite.sh, or run the steps it prints.
py -3 tools\make_dist.py --slice C:	emp\pristine

# 4. GPU on Windows: AMD's HIP SDK. Whether it accepts gfx1031 depends on the installed
#    version -- ask it rather than assuming:
hipInfo | Select-String -Pattern 'gfx|Name'
```

An RX 580 has no Windows HIP SDK at all, so on Windows it is Route B (this library as a host
build, no device) or nothing. That is a toolkit fact, not a decision made here.

## Quick start (the patch workflow)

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

1. **`Common/Architectures.py`, `AMDGPU.hpp`, `Predicates.hpp`,
   `tensilelite_supported_architectures.cmake` (P1)** — register `gfx1031` /
   `IsaVersion(10, 3, 1)` in the Python tables, the C++ `Processor` enum/serialization,
   and the accepted `GPU_TARGETS` list; map it to the `navi22` schedule.
2. **`SolutionStructs/Solution.py`** *(P2, optional)* — admit gfx1031 to the
   `UseDotInstruction` (VALU `v_dot2_f32_f16`) allowlist for fp16 only. gfx10.3 has
   `v_dot2_f32_f16` but no bf16 dot2, so bf16 stays excluded by construction.
3. **`tensile_host.cpp` (P3)** — a `gfx1031` branch in `getLazyLoadingArch()`. The
   `LazyLoadingInit` enum and its `TensileLibrary_*_gfx1031` regex **already exist**.
4. **`rocblaslt_mat.cpp` + `runtime/` sources (P4)** — a `#ifdef`-guarded non-WMMA
   dispatch when Tensile reports `not_implemented` / `not_supported`; P4 now also installs
   `non_wmma_policy.hpp` and carries the `handle.h` include and host/device `hasBias` fix.
5. **TensileLite VALU codegen fix (P6)** — integer casts for fp16 bpe/VGPR counts and
   BF16 element-per-register allocation in `KernelWriter.py`; per-side vector width and
   integral sub-dword destinations in `LocalReadVALU`; modernized `MAC_F16`,
   `MAC_F16_HPA`, `MAC_BF16_HPA`, `MAC_I8_HPA`, `MAC_I8X4`; `FMA_BF16_HPA` rewritten to
   widen each bf16 element in place with `v_lshlrev_b32` and accumulate with `v_fma_f32`.
   Root causes and the `vgpr()` `*`-parser truncation trap are in
   `docs/6700xt-upstream-develop-defects.md`.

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

- The original authoring environment had no ROCm toolchain, no `hipcc` and no GPU. As of
  2026-12-17 the gfx1031 path has been built and numerically validated on a real RX 6700 XT
  on Windows with ROCm 10.4.0 (see the top section and
  `docs/6700xt-upstream-develop-defects.md`); gfx803, the P4 epilogue/int8 fallback,
  convolution, attention kernels and the TheRock lean stack still have no hardware run.
- **No Windows machine either.** The headers take the MSVC path when `_MSC_VER` is set, and that
  path is compiled and run here through `ROCMLITE_FORCE_PORTABLE_BUILTINS` — but `cl.exe` has
  never seen this tree. Treat the Windows instructions above as *written and unrun*, in the same
  sense as the gates.
- `runtime/non_wmma_dispatch.cpp` reads `matmul_descr`/`rocblaslt_matrix_layout` fields whose
  exact spelling is version-sensitive. Those names are now transcribed from the pinned sources
  (`data/rocblaslt-abi.json`, with the sha256 of every file), the translation unit is compiled and
  run against a generated stub on every test run, `tools/abi_contract.py --tree <slice>` re-hashes
  those six files against the pin (run against the slice that `setup_reference_tree.sh` fetches it
  reports `ABI contract: OK`), and gate 0's compile step builds it with `hipcc`
  **when one exists** — no `hipcc` build has been run here, so "it compiles under hipcc" is still a
  claim about the sources, not a result.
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
docs/navi22.md       the 6700 XT's page: dot2/dot4/dot8, what each primitive costs there, what is
                     implemented, the wave32 matvec and its int4-activation rung, the two-row
                     wave that is now written and why it is not the default, and what is
                     deliberately absent (bf16, matrix cores)
docs/pending.md      every check that skips here and every conditional next step the pages
                     state, with the reason and the way to run it -- generated, so it cannot drift
docs/hardware-todo.md  the session plan for the two cards: assess, fix, build, tune, with the
                     decision rule written before each measurement and a blank record table
docs/isa-inventory.md  what the two cards' ISAs offer, capability by capability, and which of it
                     this repository uses: evidence, builtin reachability, and the five things
                     worth using next — with the two false claims this page found recorded in it
docs/arch-ladder.md  the four-rung architecture ladder (FMA -> PK -> DOT2/DOT4) for our two cards,
                     why Vega 20 is only a reference design point, the three rungs of the
                     quantised operator, and the 580's two routes stated as different things
docs/rocr.md         would a replacement ROCr runtime be faster? where launch time goes, what a
                     runtime can and cannot win, and the capture fix that was ours to make
docs/conv.md         convolution without MIOpen: why implicit GEMM, the three passes, why NHWC is
                     what makes int8 pack, the tile rules, the double-buffered schedule, the 133 host checks, and what gfx803
                     versus gfx1031 can actually do with it
docs/attention.md    fused attention on VALU-only targets: MHA/MQA/GQA, causal/sliding/custom
                     masks, ALiBi, decode, paged KV - all verified against a double reference
docs/graphs.md       the HIP-graph contract per path: what is captured, what is refused, what
                     is statically enforced, and the four runs that would prove the rest
docs/borrowed-ideas.md
                     what three unrelated projects gave us: a generated dispatch surface (FEX), a
                     paged-KV directory with a policy (MFlashKV's PureLRU), and the three ideas that
                     fit but are deliberately unbuilt - with what was rejected and why
docs/port-openvino-sycl.md
                     porting this convolution to OpenVINO and SYCL: what is backend-independent,
                     the sequencing contract, phase exits, gates - a plan, executed nowhere
docs/task-sheet-openvino-lite-arc130t.md
                     a work order for one laptop: Core Ultra 5 225H, Arc 130T, its NPU - build a
                     lite OpenVINO from a pinned tag, classify every shipped file as source,
                     third-party, blob or driver, prune with the test ids held fixed, and decide
                     CPU vs GPU vs NPU by measurement - a prompt, run nowhere
compat/rocmlite/     the fallback layer: capability policy, fp8/bf16/df64, 2:4 sparsity, WMMA shim,
                     the integer engine and the quantised matvec/tile/LDS for both cards (including
                     the workgroup tile that spans waves), the 6700 XT's wave32 matvec, tiled
                     attention, and portable.hpp for the compilers that do not have GCC's builtins
dist/                the shippable bundle: pristine payload + one patch + verifier + tools
data/                library-logic schema snapshot taken from a shipped 5.0.0 file
tools/               patcher, patch definitions, logic generator, target reporter,
                     edition_matrix (coverage), arch_caps (per-arch model), inspect_sdk (payload)
runtime/             non-WMMA kernel + host dispatch bridge
verify/              gates 0-3, plus the lean-build driver
tests/               offline unit tests (run without ROCm), including the stub HIP runtime and the
                     generated rocBLASLt ABI the dispatcher is compiled against
```
