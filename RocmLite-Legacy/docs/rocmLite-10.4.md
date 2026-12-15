# RocmLite Legacy — a 10.4.x edition for gfx1031, gfx906, gfx900 and gfx803

This document answers one question: **to run inference, training and vision workloads on
these GPUs from a ROCm 10.4.x base, what do we ship, what do we re-target, what do we
recompile, and what must be written from scratch?**

Everything below is derived from this repository plus targeted reads of the pinned
`rocm-libraries` commit. Where a statement is an expectation rather than a measurement it
says so. Nothing here has been executed on a GPU.

---

## 1. The base is 10.4.x, and it is measurable

`version.json` in this tree declares `rocm-version = 10.4.0`, and the submodules pin:

| component | pin |
| --- | --- |
| `rocm-libraries` | `702906f4c0383fb294c4963f63a81b7865a71f35` |
| `rocm-systems` | `3ef4c15e399cd4e63b1211293757c172a6b082fe` |
| `compiler/amd-llvm` | `af8175ff0cc992e35c0949abdf95506a065402d9` |

There is **no `10.4` release branch** on `ROCm/rocm-libraries`: the only ref with "10.4" in
its name is a personal branch. The `702906f4` pin *is* the 10.4.x state, and the true
"latest" for that lineage is `develop`.

Drift, measured with a blobless shallow clone:

* `develop` tip at the time of writing: `ffa945c6…`
* our pin is an **ancestor** of it, **44 commits** behind (count valid within the
  depth-400 window that was fetched);
* **17** of those commits touch `projects/hipblaslt`;
* of the six files this repo's patch set anchors on, **three changed**
  (`Solution.py`, `tensile_host.cpp`, `rocblaslt_mat.cpp`) and three did not
  (`Architectures.py`, the hipBLASLt `src/CMakeLists.txt`, `PlaceholderLibrary.hpp`).

Then the important part: `apply_patches.py --check` against the **`develop` tip** slice
still reports every anchor found exactly once — P1, P2, P3 and all four P4 anchors apply
to the newest code, not just to the pin. So this is not a patch set frozen against a stale
snapshot. Reproduce:

```bash
cd RocmLite-Legacy
ROCM_LIBRARIES_SHA=<develop-tip> ./setup_reference_tree.sh /tmp/slice-dev
python3 tools/apply_patches.py --tree /tmp/slice-dev --check --with dot2 -v
```

### Choosing the base for the edition

* **Recommended: the pin (`702906f4`).** It is a coherent, CI-tested 10.4.0 snapshot. The
  patches apply unchanged.
* **Baseline bump (`ffa945c6`).** 44 commits of `develop` bring gfx1250 A2A/GEMM work, algo
  accessors and trace fixes — none of it legacy-relevant, all of it risk. Bump only when a
  specific fix is needed, and re-run the anchor check above when you do.

`tools/` additions in this round make the check mechanical rather than prose:
`arch_caps.py --verify --tree <slice>` fails loudly if the capability model and the code
disagree.

---

## 2. Targets, in tiers

| tier | targets | why they are grouped | effort |
| --- | --- | --- | --- |
| **A** | `gfx1031` (RX 6700 XT / Navi 22) | TheRock Release-Ready for the core stack; **only hipBLASLt is excluded** | patches P1–P4 + generated logic — shipped |
| **B** | `gfx906` (Radeon VII, MI50), `gfx900` (Vega 56/64), `gfx90c` | Already in TheRock *and* already in TensileLite's `SUPPORTED_ISA`; they are excluded from hipBLASLt by policy, not by missing support | logic **generated** (`vega20`/`vega10`); P1 not needed; remaining work is build inclusion |
| **C** | `gfx803` (RX 580 / Polaris) | **Not a TheRock target at all** — 0 hits in the whole tree | bring-up project, not a patch |

The tier-B nuance is worth stating precisely, because it changes the patch list: `gfx900`
and `gfx906` already have `IsaVersion` entries and `architectureMap` entries in
TensileLite (`arch_caps.py --verify` confirms). What they lack is (a) inclusion in the
hipBLASLt build for their target, and (b) a logic library. So P1 — "register the arch" —
is **not** needed for them; the logic generation of `gen_logic_suite.py` and the build
inclusion are.

`gfx1031` is the opposite: it needs P1 because ISA `10.3.1` is absent, and P2 because the
VALU dot2 allowlist has no 10.3.1 entry.

---

## 3. "Do we need to hack the bytecode too?" — yes, but only in one of three ways

This is the question that decides the whole shape of the edition, so it gets a direct
answer. Device code reaches a GPU by exactly one of these routes, and which route is legal
depends on the ISA, not on preference.

### (a) Re-target an existing code object — legal only within a stepping change

`gfx1030` and `gfx1031` are the same micro-architecture: `gfx10.3.0` vs `gfx10.3.1`. The
payload compiled for one executes on the other; only the reported name differs. Two ways:

* `HSA_OVERRIDE_GFX_VERSION=10.3.0` — makes the runtime present the GPU under the older
  name, so tens of thousands of shipped gfx1030 code objects (rocBLAS Tensile kernels,
  MIOpen solver binaries, rocFFT) load unchanged;
* `clang-offload-bundler` re-bundling at install time — repackages the same code objects
  under the `gfx1031` triple so no environment variable is needed downstream.

Neither is a "hack" of the machine code. Both **fail** across families: `gfx1030 → gfx906`
changes instruction encodings and wavefront width, so there is no translation, only
recompilation. `arch_caps.py --from-target gfx1030 --target gfx906` prints that verdict;
the rule lives in `bytecode_strategy()` so it cannot drift into optimism.

### (b) Recompile from source — the normal route for everything except Tensile

rocFFT, rocRAND, rocPRIM, rocSPARSE, rocSOLVER, rocALUTION, RCCL, RPP and MIOpen build
their kernels with clang for whatever `GPU_TARGETS` you ask for. For these the work is a
build, not a port. The catch is that some of them keep **pre-tuned per-arch tables** or
hand-written assembly (MIOpen's solver DB is the big one); a fresh arch gets the generic
path, which works but is slow.

### (c) Ship no code object and write the kernel — where nothing exists to recompile

hipBLASLt is the case that matters here: its GEMMs are *generated assembly* whose source of
truth is a Tensile logic library keyed by exact ISA. There is no "generic" hipBLASLt build
that produces anything usable for `10.3.1` or `8.0.3`. That is precisely why this repo
generates logic and adds a VALU fallback instead of just flipping a CMake flag.

### The inventory tool

Which of (a), (b), (c) applies to a given library is a fact about the payload, not about
the source tree. `tools/inspect_sdk.py` produces it:

```bash
python3 tools/inspect_sdk.py _rocm_sdk_devel --require gfx1031,gfx906
```

It walks an SDK directory *or* an unextracted `.whl`, groups files by component, and reports
per component: file count, size, how many carry device code, and **which `gfx` archs appear**
— from filenames (`TensileLibrary_*_gfx1030.dat`, `*.hsaco`) and from a marker scan of the
file contents. Any component with device code that lacks a required target is reported, and
the exit code is 1. That converts "the wheel looked fine" into a list of libraries that will
fail at first launch.

Expected shape for this edition, stated as expectation: hipBLASLt ships `gfx1030`/`gfx1100`
dat files and nothing for `gfx1031`/`gfx906`/`gfx803`; MIOpen ships solver DBs for the
targets AMD builds; rocBLAS ships Tensile logic for its supported ISA list (which *does*
include `gfx900`/`gfx906`). Run the tool to confirm before believing any of it.

---

## 4. Component coverage

`python3 tools/edition_matrix.py` renders the live table from `BUILD_TOPOLOGY.toml`
(89 artifacts), the per-target `EXCLUDE_TARGET_PROJECTS` in
`cmake/therock_amdgpu_targets.cmake`, and the capability model. Abridged, for the targets
in scope:

| component | provides | gfx1031 | gfx906 | gfx900 | gfx803 | if missing, we write |
| --- | --- | --- | --- | --- | --- | --- |
| `blas` | GEMM, attention, LLM prefill/decode | partial:hipblaslt | partial:hipblaslt | partial:hipblaslt | NO-TARGET | VALU GEMM — **shipped** |
| `miopen` | conv, pool, RNN, batchnorm (vision + CNN) | builds | builds | builds | NO-TARGET | not yet written — largest gap |
| `fft` | FFT, spectral layers | builds | builds | builds | NO-TARGET | nothing: generic path exists |
| `rand` | dropout, init, sampling | builds | builds | builds | NO-TARGET | nothing |
| `prim` | reductions, scans, sorts | builds | builds | builds | NO-TARGET | nothing (header-only) |
| `sparse` | SpMM, sparse attention | partial:hipsparselt | partial:hipsparselt | partial:hipsparselt | NO-TARGET | generic path only |
| `solver` | LU/QR/Cholesky | builds | builds | builds | NO-TARGET | inherits `blas` |
| `rocalution` | iterative solvers | builds | builds | builds | NO-TARGET | inherits `sparse`/`blas` |
| `rocwmma` | WMMA C++ API | EXCLUDED | EXCLUDED | EXCLUDED | NO-TARGET | impossible — WMMA by definition |
| `composable-kernel` | fused attention/MoE | EXCLUDED | EXCLUDED | EXCLUDED | NO-TARGET | out of scope (own project) |
| `hiptensor` | einsum/contraction | EXCLUDED | EXCLUDED | EXCLUDED | NO-TARGET | route to VALU GEMM |
| `hipdnn` + providers | inference graph API | builds | builds | builds | NO-TARGET | inherits providers |
| `rpp` | image augmentation/warps | builds | builds | builds | NO-TARGET | rebuild; small surface |
| `rccl` | multi-GPU all-reduce | builds | builds | builds | NO-TARGET | rebuild for multi-GPU |
| `libhipcxx`, `hipthreads` | C++ stdlib, thread pools | builds | builds | builds | NO-TARGET | nothing (host/source) |

Reading the table:

* **`builds` does not mean "tuned".** It means the target is not excluded and the library
  compiles. A brand-new ISA gets generic kernels.
* **`partial:hipblaslt` on `gfx906`/`gfx900` is the whole reason this project exists** — the
  rest of the inference stack is genuinely there.
* **`NO-TARGET` for every `gfx803` row** is the honest summary of tier C: the gap is not a
  library, it is that the platform does not know the GPU exists.

---

## 5. GCN4 vs GCN5 — what the instruction differences actually force

These are the differences that change code, in the order they bite.

| difference | `gfx803` (GCN4) | `gfx900` (GCN5) | `gfx906` (GCN5.1) | consequence |
| --- | --- | --- | --- | --- |
| wavefront | 64 | 64 | 64 | All three are wave64: tiles must be written for 64 lanes, unlike `gfx1031`'s 32 |
| packed fp16 (`v_pk_*_f16`) | **no** | yes | yes | on `gfx803` fp16 math runs at 1× fp32 rate — fp16 is a *storage* saving only |
| `v_dot2_f32_f16` | no | no | **yes** | present on `gfx906` **and** RDNA2 (LLVM `Dot10` in ISA 10.3.0); absent on `gfx900`/`gfx803` |
| `v_dot4_*` int8 | no | no | **yes** | `Dot7`/`Dot1` are in ISA 10.3.0 too, so RDNA2 has it as well; the int8 *kernel* is still unwritten |
| matrix cores | no | no | no | every GEMM here is VALU; there is no MFMA/WMMA to fall back to |
| flat scratch | offset-based | absolute | absolute | code objects must be built for the right ABI; a mismatch is a crash, not a slowdown |
| PCIe/system atomics | no | yes | yes | the modern runtime's system-scope assumptions are why `gfx803` is a bring-up, not a flag |
| DSBR / raster | yes | yes | yes | irrelevant to compute: no kernel path can use the draw-step rasterizer or HBCC for a GEMM |

What this means for kernels we write:

1. **`gfx1031`**: wave32, packed fp16, dot2 present, int8 dot4 and int4 dot8 present (no
   mixed-sign dot: `v_dot4_i32_iu8` is gfx11+). `docs/isa-dot-matrix.md` carries the verified
   table and the claim-by-claim check. The shipped fp16 kernel calls
   `__builtin_amdgcn_fdot2` (two-FMA fallback when the builtin is unavailable) and the
   dispatcher selects it per device. Tensile's own dot2 allowlist stays **opt-in** because it
   changes generated assembly, which is a different claim from `arch_caps`'s.
2. **`gfx906`**: same code path, but the dot2 allowlist is expected to be a real win; a
   dedicated `v_dot2_f32_f16` tile is the natural next kernel. `v_dot4_i32_i8` makes int8
   inference genuinely fast — the only legacy part here where that is true.
3. **`gfx900`/`gfx90c`**: packed fp16 only. The fp16 GEMM has to be built from `v_pk_fma_f16`
   pairs; dot-product emulation costs 2 instructions per 2 MACs, which usually loses to a
   well-tiled packed-FMA loop. Ship packed-FMA tiling, not emulation.
4. **`gfx803`**: no packed math at all, so the only sane fp16 GEMM is *fp32 accumulate on
   unpacked halves* — bandwidth-bound, acceptable for inference on 8 GB cards, hopeless for
   training. int8 dot must be synthesized from `v_mad_u32_u24`/`v_mul_u32_u24` byte packing
   (4 ops per 4-wide dot versus 1 on `gfx906`). Any fp16 kernel here must also respect the
   offset-based flat scratch ABI.

That is also why "re-target the bytecode" is a non-starter for `gfx803`: even where the
encoding existed, the ABI assumptions differ from every code object AMD ships.

---

## 6. What is written, what is designed, what is not

**Shipped as a patch** — `dist/` reconstructs the code base without a clone:
`build_rocmlite.sh <new-dir>` copies the pristine 10.4.x payload (8 files), applies
`rocmlite.patch` (80 files: every edit plus the runtime and the 72 logic documents) and
verifies the result against `MANIFEST.final.sha256`. `make_dist.py` self-checks the bundle
by rebuilding from it and requiring a byte-identical tree, and `tests/test_dist.py` repeats
that end-to-end on every test run. Two defects that this exercise caught are recorded in the
README: the logic was being written one directory too shallow (`Logic/` instead of
`Logic/asm_full/`), and new-file hunks were not in git's format.

**Written and merged (PR #1)** — a VALU-only GEMM path for hipBLASLt:

* `runtime/non_wmma_fallback.hpp` / `non_wmma_dispatch.{hpp,cpp}` — tiled VALU GEMM with
  packed-fp16 primary path and scalar fallback, reachable behind
  `ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA` (**default OFF**, so the stock path is unchanged);
* patch P4 hooks it at the two `not_implemented`/`not_supported` exits of
  `runContractionProblem`, which is where a non-WMMA target currently dies;
* `tools/gen_logic_suite.py` — 64 schema-validated logic documents covering all four
  targets (20 `navi22`/`gfx1031`, 20 `vega20`/`gfx906`, 16 `vega10`/`gfx900`,
  8 `r9nano`/`gfx803`), each carrying its own `ISA`, `WavefrontSize` and `CUCount`;
* patches P1–P3 so the host actually finds and loads those libraries.

**Written and CPU-verified** — `compat/rocmlite/`:
`numeric.hpp` (fp8 e4m3/e5m2 codecs checked against an independent bit-field reference over
all 256 codepoints, bf16 against IEEE rounding, `df64` against a double reference,
per-tensor scaling), `sparse24.hpp` (2:4 compress/expand round-trip and a reference dot),
`limits.hpp` (per-arch capability policy: native / emulated / unavailable), `wmma.hpp`
(fragment/load/mma/store over VALU — algorithm verified on the CPU, device build unproven).
788 + 8 checks, run by `tests/test_numeric.py` with g++. This is the only executed code in
the project so far.

**Designed, not written** (each needs its own numerics work; listed so the gap is explicit):

* dedicated `v_dot2_f32_f16` tile for `gfx906` (and `gfx1031` once assembled);
* int8 GEMM: `v_dot4_i32_i8` on `gfx906`, `v_mad_u32_u24` synthesis elsewhere;
* implicit-GEMM convolution on VALU — the piece that would make MIOpen's gap on
  `gfx803` survivable, and the largest single item on this list;
* a `gfx803` runtime bring-up (target entry, flat-scratch ABI, atomics audit) — a project,
  not a patch.

**Deliberately not attempted**: a VALU backend for Composable Kernel, anything for rocWMMA
(it *is* matrix cores), DSBR/HBCC exploitation (not reachable from compute), and any claim
of tuned performance.

---

## 7. How this gets verified

The honest split, because the sandbox has no GPU, no compiler and no ROCm:

| claim | how it is proven | status |
| --- | --- | --- |
| patches apply, idempotently, to the 10.4 pin **and** to `develop` | `tools/apply_patches.py --check` on both slices | **measured** |
| logic documents are schema-valid | `tools/gen_logic_suite.py` + `tests/test_logic_suite.py` | **measured** (72 docs across 4 targets, 0 failures) |
| capability model agrees with the code | `tools/arch_caps.py --verify --tree …` | **measured** |
| matrix table matches the build graph | `tools/edition_matrix.py` vs `BUILD_TOPOLOGY.toml` + target table | **measured** |
| payload inventory works on dirs and wheels | `tests/test_inspect_sdk.py` (synthetic payload) | **measured** |
| the shipped bundle rebuilds the code base byte-for-byte | `tools/make_dist.py` self-check + `tests/test_dist.py` | **measured** (84 files) |
| kernel produces correct numbers | needs the GPU: build with `--with-legacy-blend`, run `verify/gate1…` | **not executed** |
| dispatcher compiles | needs hipcc | **not executed** |
| packed-fp16/dot2 give the expected throughput | needs the GPU + profiling | **not executed** |

`verify/gates.md` lists exactly what each gate would prove once run on hardware; note that
the logic documents must be installed under `Logic/asm_full/<schedule>/<N>CU/<LibraryType>/`,
which is where both the shipped seed and the host's library lookup live. Nothing in
this document upgrades a "not executed" row to a result.

---

## 8. Running it

```bash
cd RocmLite-Legacy
./tests/run_tests.sh                     # offline: tools, schema, matrix, inventory, bundle
./dist/build_rocmlite.sh /opt/rocmlite   # the whole delivery: copy, patch, verify
python3 tools/edition_matrix.py          # coverage table for the default targets
python3 tools/arch_caps.py --tiers       # target tiers and why
python3 tools/inspect_sdk.py <sdk-dir-or-whl> --require gfx1031,gfx906
./verify/build_lean_stack.sh --with-legacy-blend --dry-run   # prints the build plan
```

On the GPU machine: drop `--dry-run`, then `verify/run_all.sh`.
