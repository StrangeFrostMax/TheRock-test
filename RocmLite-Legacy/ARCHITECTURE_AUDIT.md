# ARCHITECTURE_AUDIT

## Scope
Audited: `RocmLite-Legacy/runtime/` (dispatch + kernels + GGUF GEMV) and the
llama.cpp integration path actually measured (`ggml/src/ggml-rocmlite/`).
Evidence is code-read + host-check test + measured llama.cpp runs on RX 6700 XT.

## Runtime entry points (RocmLite-Legacy)
- `runtime/non_wmma_dispatch.cpp` (`tryDispatch`): hipBLASLt VALU fallback entry.
  Validates descriptor via `policy::analyse()`, classifies arch, classifies
  alpha/beta pointers, launches GEMM kernel.
- `runtime/non_wmma_fallback.hpp`: GEMM kernels (`gemmEpilogueKernel`,
  `gemmEpilogueKernelH` fp16-dot2, `gemmEpilogueKernelI8` int8). Generic 64x64
  block, K-step 32, 256 threads, 4x4 microtile.
- `runtime/gguf_gemm.hpp` / `compat/rocmlite/polaris_gemv.hpp` /
  `compat/rocmlite/navi_gemv.hpp`: quantized GEMV (Q4_0/Q8_0 and Q4_K reference
  path) and row-dequant helpers. Host-emulated checks exist.
- `tests/dispatch_check.cpp`: host-emulated dispatcher+kernel check (56 checks).

## Execution flow (dispatch, before/after Phase 1.1)
Before:
1. validate descriptors -> 2. classify arch (cached per device) ->
3. classify alpha/beta pointers (16-slot direct-mapped cache, racy, stale-reuse risk) ->
4. capture-state check, reject device scalars during capture ->
5. `hipMemcpyDeviceToHost` for device alpha/beta (SYNC, breaks capture/latency) ->
6. launch generic kernel -> 7. `hipPeekAtLastError`.

After (this change):
1. validate descriptors -> 2. classify arch (cached) ->
3. classify alpha/beta pointers (mutex-guarded 256-slot cache, explicit invalidation API) ->
4. no D2H: device scalars passed as device pointers; kernel loads on GPU
   (`alpha_dev ? *alpha_dev : alpha`) -> capture-safe, no implicit sync.
5. null-C + device-beta is rejected explicitly (cannot prove beta==0 without sync).
6. int8 device alpha/beta rejected explicitly (would require sync to verify 1/0).
7. launch -> `hipPeekAtLastError`.

## Memory / sync / transfer points
- `non_wmma_dispatch.cpp`: device-scalar D2H removed (Phase 1.1). No other H2D/D2H
  in dispatch path. `hipGetDeviceProperties` only on first arch cache miss.
- ggml-rocmlite backend (measured): H2D 380 ops/984 MB at model load only;
  D2H 2 ops/1.2 MB logits readback; zero copies during graph compute.
  `graph_compute` flushes pending H2D once; sync only in trace mode.
  Weight buffers skip memset; queued async H2D for weight buffers.

## Kernel dispatch (RocmLite-Legacy)
- One generic 64x64x32 tile for fp32/fp16/bf16 (plus fp16 packed dot2 variant)
  and int8 tiled kernel. No GEMV-specialised dispatch, no shape/arch autotuning.
- Arch selection is coarse (`archHasDot2`); launch geometry is fixed.

## Measured baseline (RX 6700 XT, 1.5B Q4_K_M, llama-bench/trace)
| Path | pp512 / prompt | tg32 |
|---|---:|---:|
| CPU | 237 t/s (pp512), 221.2 t/s (3.5K prompt) | 33.7 t/s |
| ROCMLite (ggml) | 1733 t/s pp512 (wpc=8), 873.6 t/s 3.5K prompt | 86.5 t/s |
| HIP | 3806.9 t/s (3.5K prompt) | 217.8 t/s (README baseline) |

4K prompt component share (ROCMLite trace): flash_attn 51% (1845.6 ms), mul_mat_q4k 33%
(1194.4 ms), mul_mat_q6k 6.3%, quant_q8 3.2%, add_mul 2.6%, rms_norm/rope/set_rows/glu 3.0%.

## Hotspot register (evidence-backed)
1. Dispatch/runtime overhead (RocmLite-Legacy): fixed D2H scalar sync; pointer cache racy.
2. Attention prefill (ggml-rocmlite): dominant at long context (51%). 2-token kernel landed.
3. Q4_K GEMM prefill: 33%; MMQ layout + wpc=8 landed (+1.8% pp512).
4. Decode: weight-bandwidth bound (123–141 GB/s vs 385 GB/s measured), not issue bound.
5. Launch overhead / graph capture: no persistent plan/graph capture in either path.
