# BOTTLENECK_REGISTER

| id | layer | evidence | impact | fix | status |
|---|---|---|---|---|---|
| B1 | runtime dispatch (non_wmma_dispatch.cpp) | `readScalarF32/32` did `hipMemcpy` D2H for device alpha/beta; capture declined for device scalars | sync per launch; breaks graph capture; decode latency | load scalar on GPU via device pointer arg; no D2H | FIXED in source (host-check 56/56 pass). GPU perf not yet measured. |
| B2 | runtime dispatch | 16-slot direct-mapped pointer cache, no mutex, stale reuse possible | race + wrong classification risk | mutex-guarded 256-slot cache + invalidate API | FIXED in source (needs allocator integration for full registry). |
| B3 | runtime dispatch | no allocation registry/lifetime/generation | stale pointer reuse, repeated attr queries | real registry + register/unregister hooks (Phase 1.2/1.3) | OPEN |
| B4 | runtime dispatch | generic 64x64x32 GEMM, fixed launch, no GEMV path | poor decode/prefill utilisation | arch/shape-specialised GEMV+GEMM (Phase 2-4) | OPEN |
| B5 | ggml-rocmlite attention | 4K trace: flash_attn 2195.7 ms (55.7%) | dominates long-context prefill | 2-token-per-wave kernel (shared K/V loads), exp2f | FIXED+measured: 1845.6 ms, prompt 795.9->873.6 t/s; coherent. |
| B6 | ggml-rocmlite Q4_K GEMM | 1194.5 ms (33%) at 4K; launch bound 32 blocked wpc>1 | occupancy/wave-slot underuse | MMQ layout + `__launch_bounds__(256)` + wpc=8 default | FIXED+measured: pp512 1702->1733 t/s; coherent. |
| B7 | ggml-rocmlite H2D load | 984 MB model load, 380 tensor copies | load latency | queued async H2D for weight buffers, no weight memset, one fence | FIXED+measured: load wall 1210->1091 ms. |
| B8 | ggml-rocmlite dispatch overhead | per-op kernel launch, no graph capture/persistent plan | CPU/launch overhead on small ops | graph capture / persistent execution plan | OPEN |
| B9 | ggml-rocmlite decode | tg32 86.5 t/s; 123-141 GB/s effective vs 385 GB/s measured | weight-bandwidth bound | GEMV-specialised decode path, better read coalescing, prefetch | OPEN |
| B10 | ROCMLite vs HIP gap | 3.5K prompt 873.6 vs 3806.9 t/s (HIP) | large prefill gap remains | attention tiling/LDS, causal bound, quant-GEMM fusion, graph | OPEN (largest) |

## Measurement notes
- One GPU process at a time (mandatory; parallel runs corrupted earlier numbers).
- Trace mode adds overhead; use llama-bench for throughput, trace for decomposition.
- Host-check (`dispatch_check`, 56/56) validates logic only; not GPU perf.
