# RocmLite as a ROCm replacement

The goal: a user on a 6700 XT builds once and points their software at the result instead of
at stock ROCm — and the features that ROCm has grown for newer hardware either work natively
or run through an equivalent implementation instead of refusing to build.

This document says what that prefix contains, what each missing hardware feature turns into,
and where the line between "implemented" and "still theoretical" sits.

---

## 1. What "drop-in" actually means

A ROCm prefix is five things, not one library:

| what software looks for | RocmLite provides it how |
| --- | --- |
| `libamdhip64.so`, `libhsa-runtime64.so` | built as-is — gfx1031 is Release-Ready for the runtime |
| `libhipblaslt.so` + `lib/hipblaslt/*.dat` | **this project**: patched host, generated logic, VALU fallback |
| `libmiopen.so` + `share/miopen/db` | built as-is for the target (convolution path exists without matrix cores) |
| headers + `pkg-config`/cmake package files | built as-is; `include/rocmlite/*.hpp` added for the fallback layer |
| `.info/version`, `hipconfig` | stamped `10.4.0-rocmlite`, so version checks see a coherent ROCm 10.4 prefix |

`tools/sdk_plan.py` composes the build. It is deliberately a plan and not a script that runs
cmake: every flag it emits is a real `THEROCK_ENABLE_*` in this tree, and every flag that is
inert without a patch says so.

```bash
python3 tools/sdk_plan.py --prefix /opt/rocmlite            # print the command
python3 tools/sdk_plan.py --prefix /opt/rocmlite --write /tmp/plan   # env.sh, version, manifest
```

```
cmake -S <TheRock> -B build \
  -DTHEROCK_ENABLE_ALL=OFF -DTHEROCK_RESET_FEATURES=ON \
  -DTHEROCK_ENABLE_COMPILER=ON -DTHEROCK_ENABLE_CORE_RUNTIME=ON \
  -DTHEROCK_ENABLE_HIP_RUNTIME=ON -DTHEROCK_ENABLE_HIP=ON \
  -DTHEROCK_ENABLE_BLAS=ON -DTHEROCK_ENABLE_FFT=ON -DTHEROCK_ENABLE_RAND=ON \
  -DTHEROCK_ENABLE_PRIM=ON -DTHEROCK_ENABLE_SPARSE=ON -DTHEROCK_ENABLE_SOLVER=ON \
  -DTHEROCK_ENABLE_ROCALUTION=ON -DTHEROCK_ENABLE_MIOPEN=ON -DTHEROCK_ENABLE_HIPDNN=ON \
  -DTHEROCK_ENABLE_RPP=ON -DTHEROCK_ENABLE_RCCL=ON -DTHEROCK_ENABLE_LIBHIPCXX=ON \
  -DTHEROCK_ENABLE_ROCJPEG=ON -DTHEROCK_ENABLE_ROCDECODE=ON \
  -DTHEROCK_ENABLE_ROCM_LITE_LEGACY=ON \
  -DTHEROCK_AMDGPU_TARGETS=gfx1031 \
  -DCMAKE_INSTALL_PREFIX=/opt/rocmlite \
  -DhipBLASLt_CMAKE_ARGS=-DROCBLASLT_ENABLE_ROCM_LITE_NONWMMA=ON
```

Two of those flags are load-bearing in a way that is easy to miss:

* `THEROCK_ENABLE_ROCM_LITE_LEGACY` **does nothing until patch P5 is applied to TheRock**
  (`apply_patches.py --with therock`). Unpatched, hipBLASLt silently stays excluded for
  gfx1031 and the "lean stack" is just a lean stack.
* `hipBLASLt_CMAKE_ARGS=…NONWMMA=ON` needs patch P4 in `rocm-libraries`; without it the option
  does not exist and the fallback is never compiled.

Then `source /opt/rocmlite/rocmlite-env.sh`. It exports `ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA=1`
(the runtime gate; upstream default is OFF so stock behaviour is preserved),
`ROCBLASLT_TENSILE_LIBPATH`, `LD_LIBRARY_PATH` and `PATH`. It deliberately does **not** set
`HSA_OVERRIDE_GFX_VERSION`; that belongs to a specific decision (consuming a prebuilt gfx1030
payload such as a stock MIOpen DB), and the script leaves it commented with the reason.

---

## 2. What the card cannot do, and what it does instead

Every row is either a real instruction, an implemented substitute in `compat/rocmlite/`, or an
honest "not available". Nothing in the last column says "fast": this is a correctness and
availability layer, and optimisation is the next phase.

| latest-ROCm feature | gfx1031 | route |
| --- | --- | --- |
| MFMA GEMM (CDNA) | absent | **emulated** — VALU tiling in the hipBLASLt fallback (patch P4 + generated logic) |
| WMMA / `rocWMMA` (RDNA3+) | absent | **emulated** — `compat/rocmlite/wmma.hpp`: same fragment/load/mma/store model over packed-fp16 VALU |
| `v_dot2_f32_f16` fp16 dot | **present** (LLVM `Dot10` in ISA 10.3.0) | **native** — the packed fp16 kernel uses `__builtin_amdgcn_fdot2`; Tensile's own dot2 allowlist stays opt-in until its assembler path is exercised |
| `v_dot4_u32_u8` / `v_dot4_i32_i8` int8 | **present** (`Dot7`, `Dot1` in ISA 10.3.0) | **native** — `gemmEpilogueKernelI8` accumulates four int8 per instruction; `K % 4 == 0`, `alpha == 1`, `beta == 0` and none/bias/relu epilogues only, everything else declined |
| fp8 e4m3/e5m2 arithmetic | absent | **codecs + scaling implemented, GEMM NOT wired** — `numeric.hpp` converts and scales correctly, but nothing is hooked into hipBLASLt's datatype dispatch yet |
| 2:4 structured sparsity (`hipSPARSELt`) | absent | **emulated** — `compat/rocmlite/sparse24.hpp`: keep compressed, expand into registers, dense VALU GEMM |
| fast fp64 (CDNA-class rate) | ~1:16 of fp32 | **emulated** — `df64` two-float arithmetic (~48 significant bits), not IEEE double |
| bf16 dot product | absent | **emulated** — bf16 stored, widened to fp32 for the MAC |
| `hipTensor` einsum / contraction | excluded | **routed** — contraction lowered to the VALU GEMM path |
| Composable Kernel fused attention | excluded | **not available** — CK is written against matrix cores; a VALU backend is its own project |
| `hipSPARSELt` library itself | excluded | **not available** — the *math* is emulated above; the library's API is not |
| MIOpen convolution, RNN, batchnorm | present | **native** — generic solvers, no WMMA solvers |
| rocFFT, rocRAND, rocPRIM, rocSPARSE, rocSOLVER, RCCL, RPP, rocJPEG/rocDECODE | present | **native** — built for the target |

The naming sells it short: "emulated" here means a real kernel with correct semantics, not a
stub. What differs is instruction selection and speed.

---

## 3. The fallback layer, and what is actually verified

`compat/rocmlite/` is header-only and split so the parts that can be checked on a CPU are
plain C++:

| header | contents | status |
| --- | --- | --- |
| `limits.hpp` | per-arch capability macros + `has()` / `route_of()` | compiled and exercised |
| `numeric.hpp` | fp8 e4m3/e5m2 codecs, bf16, `df64`, per-tensor scaling | **compiled and executed: 788 checks** |
| `sparse24.hpp` | 2:4 compress/decompress, reference dot | **compiled and executed** (part of the same suite) |
| `wmma.hpp` (rocWMMA itself ships no gfx103x config — corroborated by MOAT's coverage list) | rocWMMA-shaped `fragment<matrix_a,16,16,16,T,layout>` over VALU | **algorithm verified on the CPU: 8 checks**; other tile shapes are a `static_assert`; device build unproven |

`tests/test_numeric.py` compiles these with g++ (`-Wall -Wextra -Werror`) and runs them; the
fp8 decoders are checked against an independent bit-field reference for all 256 codepoints,
encoders must round-trip every representable value, bf16 against IEEE rounding, `df64` against
a double reference, and the 2:4 codec against the dense tensor it came from. That is the only
executed code in this project so far.

What is **not** verified: the device-side `mma_sync` instruction selection, the hipBLASLt
fallback kernel, and anything requiring a GPU. Gate 1 (`verify/gates.md`) is where those close.

---

## 4. What a user ends up with

```
/opt/rocmlite/
  lib/            libhipblaslt.so.1.5*, libmiopen.so*, librocblas.so*, librocfft.so*, ...
  lib/hipblaslt/  TensileLibrary_*.dat  <- 64 generated logic documents behind them
  include/        hipblaslt/, miopen/, ... and rocmlite/{limits,numeric,sparse24,wmma}.hpp
  bin/            hipconfig, hipblaslt-bench, hipblaslt-sequence, ...
  .info/version   10.4.0-rocmlite
  rocmlite-env.sh
  rocmlite-sdk.json   <- exactly which flags, targets and routes produced this prefix
```

Swap it in with `source /opt/rocmlite/rocmlite-env.sh` for a shell, or prepend `lib/` to the
loader path for a container. Software that asks ROCm for its version gets `10.4.0-rocmlite`,
which is the truth: ROCm 10.4.0 sources, with a marked delta.

---

## 4a. The two cards we own, and what each one actually gets

`python3 tools/sdk_plan.py --targets gfx1031,gfx803 --write /opt/rocmlite` does not produce one
plan with two names in it. It produces two, because the cards are not in the same position:

| | RX 6700 XT — `gfx1031` | RX 580 — `gfx803` |
| --- | --- | --- |
| architecture | RDNA2 (Navi 22) | GCN4 (Polaris) |
| in TheRock's target table | yes | **no** — `NO-TARGET` for every project in ROCm 10.4 |
| what the install contains | the stack: MIOpen, rocBLAS, rocFFT, rocRAND, rocSPARSE, rocSOLVER, hipBLASLt with generated logic, plus the fallback layer | `librocmlite.so` and the `rocmlite/` headers. No MIOpen, no hipBLASLt, no Tensile logic |
| how it is built | cmake flags (`THEROCK_AMDGPU_TARGETS=gfx1031`) | `build-fallback-gfx803.sh`: one `hipcc -shared` over two translation units |
| wavefront | 32 lanes | 64 lanes |
| fp16 factors | `v_dot2_f32_f16` | unpacked `v_fma_f32` — 1× fp32 math, not 2× |
| int8 products | `v_dot4_i32_i8` | scalar/SDWA `sdot` — same function, four multiplies per instruction instead of one |
| quantised GEMM rung | `I8` — int8 weights × int8 activation on `v_dot4_i32_i8` | `FMA` — dequantise to fp32 and `fmaf`; there is no dot to reach for |
| LDS allocation unit | 1024 B | 512 B |
| flat scratch | absolute | offset-based |
| PCIe atomics | yes | no |
| gate 0 (environment) | runnable | runnable |
| gate 1 (generated logic) | runnable — 72 logic documents | **not applicable**: no TheRock build, so no generated logic exists to audit |
| gate 2 — convolution | runnable | runnable: it compiles the launcher itself and needs no stack |
| gate 2 — matmul epilogue | runnable | **not applicable**: it links hipBLASLt, which this prefix does not contain |
| gate 3 (PyTorch vs hipBLASLt) | runnable | **not applicable**: needs a PyTorch build for this target |

The reference target for kernel work is neither of these two: it is `gfx906` (Vega 20), the
newest GCN part with `v_dot2_f32_f16`, `v_dot4_i32_i8` and the 4-bit dot8. The plan records it as
`reference.target` with the reason, so a tile shaped for "the newest method" is shaped against
something that has an instruction for it, and the same kernels degrade down to Polaris by swapping
one inner product (`docs/arch-ladder.md`).

The 580 also has a **framework route** that this repository does not build: `framework_routes.gfx803`
records the community stack (`ghcr.io/schaka/rocm-migraphx-ort-torch-builder:rocm10.1-gfx803`) with
that project's own constraints quoted as theirs — bf16 unusable, VRAM at or below the rated clock,
`LD_PRELOAD`/`HSA_OVERRIDE_GFX_VERSION` pre-set, `TENSOR_TOPK_OPT_LEVEL=-O0`. It carries **no
digest**: a floating tag is not a pin, and a fabricated `sha256` would look reproducible while
being nothing of the kind. Resolving one is an install-time step, and `tests/test_sdk.py` asserts
the plan does not pretend otherwise.

The plan carries that table as data — `stack.therock` / `stack.standalone`, a per-target
`fallback_builds` recipe with the arch flag and the routes the kernels will take, and a gate list
whose entries are either `runnable` or a refusal *with its reason*. `tests/test_sdk.py` asserts each
of those, including that no flag in the recipe is one nothing reads (`-DRLL_WAVE=64` was: the wave
size is queried per device, so a define would be a second source of truth).

Two of these differences change what the *code* does, and both are already handled:

* **wave64** makes the M tile two rows per lane instead of one, which is why `rllConvPickTile` takes
  the wave size and the plan hands the same tile to the kernel.
* **no `v_dot2` and no `v_dot4`** mean the fp16 pair-sum and the int8 dot fall back to scalar
  instructions. The kernels compute the same function either way — `archHasDot2`/`archHasDot4` decide
  *which* kernel, and the answer is read from `gcnArchName` at run time rather than baked in at
  compile time, so one library serves both cards.

**The 580's arithmetic is the arithmetic the host tests run.** `runtime/dot_scalar.hpp` holds the
scalar `sdot4`/`udot4`/dot2 fallbacks, and `runtime/non_wmma_fallback.hpp` includes it behind
`__has_builtin(...)` guards, so on gfx803 the guarded branch is false and the scalar one is what
executes. The same header is included by `tests/kernel_model_check.cpp`, which calls the shipped
`rllScalarSdot4`/`rllScalarSdot8` directly against an independent reference with mutation checks —
because on the host the builtin branch is false too. So the path Polaris takes is the path that is
tested, not the one that is assumed; a static test pins the include and the guards in place.

Both gate 2 runners take `RLL_ARCH` (`RLL_ARCH=gfx803 ./verify/gate2_conv.sh`): unset means "whatever
card is in this machine", set means "the card I am building for", and a host whose device is the
*other* card reports SKIP rather than a pass. An arch that is not modelled fails before the toolchain
is even looked for, so a typo cannot masquerade as a SKIP.

Nothing in this table was produced by building anything. There is no hipcc here: the flags, the
routes and the gate matrix are composed from the capability model and the build graph, and gate 0 on
each machine is what proves the first, gate 2 what proves the numbers.

---

## 5. Where the honesty sits

* No prefix has been produced in this repository's environment: there is no hipcc, no cmake
  and no GPU here. Everything above is composed from the build graph plus compiled-and-run
  checks of the CPU-testable parts.
* "Emulated" implies slower, sometimes much slower — a VALU GEMM on RDNA2 is a fraction of an
  MFMA part's throughput. That is the accepted trade for having the feature at all.
* `wmma.hpp` is source-shaped, not ABI-compatible with rocWMMA; code includes it instead of
  the real header.
* The tiles are shaped, not tuned. `gen_logic_suite.py` now emits a wave64 profile for the
  reference part (`TILES_VEGA20`: 64x64x16, 128x64x32, 128x128x32) with the rung in the solution
  name, and a K step the rung cannot consume is refused — but no `TensileBenchmarkLibraryClient`
  has run, so these are a register/wave-width argument and not a result. `docs/arch-ladder.md`
  separates the two explicitly.
* `runtime/non_wmma_fallback.hpp` still gates `v_dot2_f32_f16` on `__has_builtin` alone, which is a
  compiler-level test rather than a target-level one. `runtime/gguf_gemm.hpp` gates on the builtin
  *and* the ISA macro. The fallback's kernel is unchanged here, and the limitation is recorded in
  `docs/arch-ladder.md` rather than fixed silently.
