# Design

## Goal and non-goals

**Goal.** A `hipBLASLt` that (a) is selectable on `gfx1031` and `gfx803`, (b) can emit and
load VALU-only Tensile kernels for them, and (c) never returns `NOT_SUPPORTED` for a
matmul it could compute, so `TORCH_BLAS_PREFER_HIPBLASLT=1` does not fall off a cliff.

**Non-goals.** Peak performance on RDNA2/Polaris; supporting every epilogue in assembly;
touching runtime components (`rocm-systems`, `compiler`) that other targets share.

## The five edits

### 1. `tensilelite/tensilelite/Common/Architectures.py`

```
+    IsaVersion(10, 3, 1),        # appended to SUPPORTED_ISA (after 10,3,0)
+    "gfx1031": "navi22",         # appended to architectureMap (after gfx1030)
```

`SUPPORTED_ISA` is the gate the generator consults before it will build kernels for an ISA;
`architectureMap` names the schedule (and therefore the `Logic/<schedule>/` directory and
the `ScheduleName` root key). gfx803 is already present in both (`r9nano`, `(8,0,3)`), which
is why gfx803 only needs logic files.

### 2. `tensilelite/tensilelite/SolutionStructs/Solution.py` *(opt-in)*

`UseDotInstruction` (line 1570) currently admits fp16 dot2 on `(9,4,2)` and fp16/bf16 dot2 on
`(9,5,0)`/`gfx11*`. RDNA2 implements `v_dot2_f32_f16` but not `v_dot2_f32_bf16`, so gfx1031
belongs in the first group. The patch widens the condition by `IsaVersion(10, 3, 1)` **and**
narrows the bf16 clause to `ISA != (10,3,1)`, so the bf16 path cannot leak onto a target
with no bf16 dot2.

Why opt-in: it changes generated assembly for a target with no CI coverage in this tree. If
the `rocisa` assembler rejects a dot2 spelling for gfx10.3, the failure is an assertion
during library creation, not a wrong number — but it is still a build stoppage, so the
default patch set leaves it out and `--with-dot2` enables it after gate 0 confirms the
assembler accepts the instruction.

### 3. `library/src/amd_detail/rocblaslt/src/tensile_host.cpp`

`getLazyLoadingArch()` maps `gcnArchName` → `LazyLoadingInit`. It has a `gfx1030` branch and
then jumps to `gfx1100`; a 6700 XT therefore returns `LazyLoadingInit::None`, and the lazy
loader preloads nothing. The enum member and its regex already exist in
`tensilelite/include/Tensile/PlaceholderLibrary.hpp` (`gfx1031` → `TensileLibrary_*_gfx1031`),
so this is a three-line insertion with no ABI consequence.

### 4. `library/src/amd_detail/rocblaslt/src/rocblaslt_mat.cpp` + `runtime/`

Where Tensile reports `not_implemented`/`not_supported`, and the build was configured with
`-DROCBLASLT_ENABLE_ROCM_LITE_NONWMMA=ON`, call the VALU fallback. The hook is placed
immediately after

```cpp
rocblaslt_status st = runContractionProblem(handle, algo, problem, gemmData);
adaptive.reset();
problem.adaptive_launch = nullptr;
```

because at that point `m, n, k, lda..ldd, batch_stride_a..d, type_a..d, bias_type,
epilogue, alpha, beta, stream` are all already in scope as function locals — the fallback
needs no new descriptor parsing and no new dependency. The launch itself lives in
`runtime/non_wmma_dispatch.cpp`, so the patched file grows by ~10 guarded lines.

Ordering matters: the fallback only runs **after** Tensile's own search, so on any target
that does have a library it is dead code and cannot regress it.

### 5. Logic library generation (`tools/gen_logic_suite.py`)

A `gfx1031` library needs files the schema accepts:

```
root keys (14, ordered per LOGIC_ROOT_KEY_ORDER):
  MinimumRequiredVersion = tensilelite.__version__   (5.0.0 in this tree)
  ScheduleName           = navi22        | r9nano
  ArchitectureName       = gfx1031       | gfx803
  CUCount                = 40            | 36
  DeviceNames            = ["Device 73df", "Device 73ff"] | ["Device 67df", "Device 67ef"]
  ProblemType            = seeded from a shipped file, then overridden
  DefaultSolution        = seeded from the same file
  Solutions / IndexOrder [2,3,0,1] / ExactLogic / RangeLogic (null) /
  TileSelectionIndices (null) / PerfMetric / LibraryType = "Equality"
```

Seeding `ProblemType`/`DefaultSolution` from a **shipped file of the same release** is
deliberate: those two blocks carry 74 and 167 keys respectively, most of which are
release-specific plumbing (`ActivationComputeDataType`, `AssertFree0ElementMultiple`,
`InternalSupportParams`, …). Hand-authoring them is how you get a file that parses on one
ROCm version and not the next. The generator mutates only what defines our problem:

`DataType/DataTypeA/DataTypeB/DestDataType/ComputeDataType` (numeric enums),
`HighPrecisionAccumulate`, `TransposeA/TransposeB`, `UseBeta`, `Batched`, `Activation`,
`ActivationType`, `BiasDataTypeList`, `IndexAssignmentsA/B`, `UseInitialStridesAB=false`.

Each emitted solution is the explicit VALU shape the plan asked for — `EnableMatrixInstruction:
false`, `MatrixInstruction: []`, `WorkGroup`, `ThreadTile`, `DepthU`, `GlobalSplitU`,
`PrefetchGlobalRead`, vector widths, `EdgeType: ShiftPtr` — and nothing else, so the rest
comes from `DefaultSolution`.

The generator refuses to write a file that fails its own validation, and validation is
structural against the schema snapshot plus, when `--tensilelite` is given, a real
`ProblemType(...)`/`Solution(...)` construction in the target tree. It does not fabricate
efficiency numbers: emitted `ExactLogic` entries use `1.0` and the header says `bootstrap`.

## Build

TheRock is the build system, so the build is TheRock's, not the sequence of standalone
`cmake` invocations in the master plan. Verified flag and mechanism names in this tree:

| Flag | Where | Note |
| --- | --- | --- |
| `-DTHEROCK_AMDGPU_TARGETS=gfx1031;gfx803` | `CMakeLists.txt:380` | `THEROCK_AMDGPU_TARGETS` cache string |
| `-DTHEROCK_ENABLE_BLAS=ON` | `math-libs/CMakeLists.txt` | gates hipBLAS/rocBLAS/hipBLASLt |
| `-DTHEROCK_ENABLE_ROCM_LITE_LEGACY=ON` | created by patch `P5` | re-includes hipBLASLt for gfx1031 |
| `-DhipBLASLt_CMAKE_ARGS="-DROCBLASLT_ENABLE_ROCM_LITE_NONWMMA=ON"` | `cmake/therock_subproject.cmake:1012` (`<target>_CMAKE_ARGS`) | forwarded to the hipBLASLt configure |

```bash
# 1. patch the hipBLASLt tree that TheRock will build
python3 tools/apply_patches.py --tree <rocm-libraries> --apply

# 2. opt this repository into the re-include (patch P5), then configure
python3 tools/apply_patches.py --therock . --apply --with therock
cmake -B build -S . -GNinja \
  -DTHEROCK_AMDGPU_TARGETS="gfx1031;gfx803" \
  -DTHEROCK_ENABLE_BLAS=ON \
  -DTHEROCK_ENABLE_ROCM_LITE_LEGACY=ON \
  -DhipBLASLt_CMAKE_ARGS="-DROCBLASLT_ENABLE_ROCM_LITE_NONWMMA=ON"
ninja -C build
```

`cmake/therock_amdgpu_targets.cmake` lists hipBLASLt under `EXCLUDE_TARGET_PROJECTS` for
every `gfx103X` target (`gfx1030` at line 129-137, `gfx1031` at 138-147). That exclusion is
upstream policy for stock hipBLASLt and stays correct: this build overrides it per-project
instead of editing the shared target table, because editing it would make CI publish a
hipBLASLt for RDNA2 that cannot serve RDNA2, and would change nothing for anyone else.

gfx803 is **not** in that table at all: no TheRock target lists `gfx803`, and this release
ships no wave64 hipBLASLt kernel path. The generator can emit gfx803 logic documents (the
schema and ISA are supported by TensileLite), but wiring gfx803 into TheRock is a separate,
larger change — it needs a target entry, a wave64 code path and its own validation. It is
out of scope here on purpose rather than half-done.

## Failure behaviour (and why it matters more than speed)

On `gfx1031` without this work, a PyTorch `linear` hits: Tensile search → no solution →
`rocblaslt_status_not_implemented` → ATen falls back (slowly) or, with
`TORCH_BLAS_PREFER_HIPBLASLT=1` pinned, surfaces an error. With edits 3+4 the same call
either finds a VALU kernel in the bootstrap library or lands in the fallback dispatcher and
returns `success`. With edit 4 disabled and edit 3 enabled, it returns
`not_implemented` quickly instead of scanning an empty catalog — which is still a strict
improvement for diagnosis.

## Risk register

| Risk | Mitigation |
| --- | --- |
| `rocisa` rejects a gfx10.3 instruction in generated assembly | dot2 patch is opt-in; gate 0 compiles the library before anything else runs |
| `DefaultSolution` seed from another arch carries arch-specific values | generator asserts the seed's `ISA` is not inherited into solutions (solutions carry explicit `ISA`), and `--strict-diff` prints every key the seed contributed |
| `non_wmma_dispatch.cpp` field names drift with ROCm version | the names are transcribed from the pin into `data/rocblaslt-abi.json`; `tools/abi_contract.py --check` compares the generated stub against it, `--tree` re-reads a real checkout and re-hashes it against the recorded sha256 (`ABI contract: OK` on the fetched slice), the bundle's own `payload/` answers the same offline, the translation unit compiles against the stub on every test run, and gate 0 compiles it with `hipcc` where one exists |
| Fallback kernel numerics | gate 2 compares against a CPU fp64 reference at `1e-2` max abs error for fp16, and gate 2b does an fp32 case at `1e-5` |
| Silent use of the fallback instead of a real kernel (perf cliff) | dispatcher sets `HIPBLASLT_LOG_LEVEL`-visible text "rocmlite-nonwmma-fallback" and bumps a counter exposed via `rocblaslt_nonwmma::stats()` |
