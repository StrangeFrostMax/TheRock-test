# RocmLite data-flow truth table (measured)

Purpose: one-shot map of what data moves, when it can be reused, and when it must
be reloaded/reprocessed. Goal: no unnecessary D2H/H2D, no unnecessary VRAM clear,
no unnecessary re-quantize/recompute.

Measured on RX 6700 XT (gfx1031), Rocm10 HIP, Windows, 1.5B Q4_K_M, `-ngl 99`.
One GPU process at a time. Trace numbers are from the same 4K prompt
(`-c 4096 -b 1024`, 8 graph computes, 7578 nodes).

## Flow chart (true/false)

```mermaid
flowchart TD
    A[Tensor/data needed on GPU] --> B{Resident in VRAM?}
    B -- true --> C{Value still valid?\nweights immutable / KV slot valid / scratch in-range}
    B -- false --> D{Source is host-resident?}
    C -- true --> E[REUSE\nno H2D, no recompute]
    C -- false --> F{Can recompute cheaper than copy?}
    F -- true --> G[RECOMPUTE on GPU\nno H2D/D2H]
    F -- false --> H[RELOAD H2D\nqueued async, fenced once]
    D -- true --> H
    D -- false --> I[ERROR / allocate]

    H --> J{Buffer kind}
    J -- weight buffer --> K[NO memset\nmemset only wastes BW;\nloader writes full tensor]
    J -- KV/compute buffer --> L[memset/initialise as required]
    J -- scratch --> M[no clear; overwritten by kernel]

    E --> N{Op input already quantized/laid out?}
    G --> N
    K --> N
    L --> N
    M --> N
    N -- true --> O[RUN kernel\nno reprocess]
    N -- false --> P[Quantize/transform ON GPU\nQ8 activations etc.]
    P --> O

    O --> Q{Result needed by CPU now?}
    Q -- false --> R[KEEP on GPU\nnext op consumes it]
    Q -- true --> S[D2H sync copy\n(logits/readback only)]

    R --> T{Graph end / sync needed?}
    S --> T
    T -- trace on --> U[hipDeviceSynchronize per graph\n(measurement only)]
    T -- trace off --> V[no per-graph sync;\nH2D fence only when pending]
```

## Truth table (reusability / discard / reload / reprocess)

Legend: **Y** = yes, **N** = no, **-** = n/a. "Reload" means H2D. "Reprocess"
means re-quantize/re-layout/recompute unnecessarily.

| Data | VRAM resident after load | Immutable during run | Reuse across ops | Reuse across tokens/graphs | Reload H2D | Reprocess | D2H | Discard / when |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Model weights (Q4_K/Q6_K/Q8_0/Q5_0/F16) | Y | Y | Y | Y (whole session) | N (load once) | N | N | Only on model unload |
| Norm/bias small tensors | Y | Y | Y | Y | N | N | N | Only on model unload |
| KV cache (K/V) | Y (allocated) | N (grows/appends) | Y for past positions | Y until evicted | N | N (append only) | N | On context reset/eviction/model unload |
| Activations / intermediates | Y (scratch/buffer) | N | sometimes within graph | N across graphs unless same slot reused | N | N (computed once per op) | N | Reused/overwritten; not cleared |
| Q8 activation quant (`quant_q8`) | Y | N | Y as mul_mat input | N | N | Only when input changes (required) | N | Overwritten next quant pass |
| Scalars / strides / nb / sizes | host+kernel args | Y per launch | Y | Y | N (passed as args) | N | N | N/A |
| Prompt tokens (host) | N (host) | Y for prompt | - | - | copied via normal ggml path when needed | N | N | host-owned |
| Logits | Y then read | N | N | N | N | N | **Y (required)** | after readback |
| Graph command/schedule | host | N per graph | structures reused by ggml | depends | N | graph build is ggml-side | N | ggml-managed |
| hipBLASLt workspace (if used) | Y | N | Y | Y | N | N | N | backend lifetime |

## Measured copy reality (4K prompt trace)

| Direction | Ops | Bytes | Host ms | Notes |
|---|---:|---:|---:|---|
| H2D | 380 | 984 MB | 136.0 ms | One-time weight upload (set_tensor). Not per-token. |
| D2H | 2 | 1.2 MB | 1.12 ms | Logits readback (ggml asks). Not backend overhead. |
| Per-compute copies | 0 | 0 | 0 | No scalar D2H, no activation round-trip. |

Interpretation: the backend is not doing per-token H2D/D2H. The "350 small copies"
cost is model-load only (338 tensors: 183 <256KB totalling 9.9 MB, 85 tensors carry
91% of bytes). Fix is parallel/queued upload + no weight memset (landed), not
eliminating copies that cannot be eliminated.

## What is already correct (code-checked)

- `set_tensor` for weight buffers (`usage==WEIGHTS`, size>=2MB): queued async H2D
  on staging stream when `mode==2` or measured-wide-aperture (`mode==0` and
  blocking faster than ring) => no per-tensor sync, DMA pipelined. Fenced by
  `rl_h2d_flush()` before graph compute and before D2H/get_tensor/clear.
- `rl_buffer_clear`: skips `hipMemset` for weight buffers; KV/compute still
  cleared. Saves full-model VRAM write on load.
- `graph_compute`: flushes pending H2D once at start; synchronizes per graph only
  when trace is on (`GGML_ROCMLITE_TRACE=1`). No per-op sync.
- `get_tensor` (D2H): flushes pending H2D first, then sync `hipMemcpy` D2H. Only
  used when ggml requests readback (logits/result).
- Scalars/strides: passed as kernel args / host params, not read back from device.
- No `cpy_tensor`/async tensor callbacks advertised; no hidden D2H.

## Risks / setup checks to keep right

| Check | Status | Evidence / action |
|---|---|---|
| Weight H2D source lifetime for queued async | OK | Only weight-buffer path uses async queue; GGUF mmap outlives load. Non-weight uses sync copy. |
| Fence before compute/read/clear | OK | `rl_h2d_flush()` in `graph_compute`, `get_tensor`, `clear`, `memset_tensor`. |
| No per-graph sync in normal mode | OK | `hipDeviceSynchronize` only under trace/timing/error paths. |
| No weight memset on load | OK | `clear()` returns early for `GGML_BACKEND_BUFFER_USAGE_WEIGHTS`. |
| H2D mode selection | OK but measure | mode 0 picks async on this box (wide aperture). Ring kept for narrow aperture. `GGML_ROCMLITE_H2D_MODE=1/2/3` forces. |
| WPC>1 for MMQ | FIXED (needs default decision) | old `__launch_bounds__(32)` made wpc>1 invalid. Now `__launch_bounds__(256)`. Measured pp512: wpc1=1702, wpc2=1711, wpc4=1706, **wpc8=1733 t/s** (+1.8%), coherent. Default still wpc=1 in code. |
| Attention 2-token kernel | FIXED | max-update path must keep `vs=1.0` (current token weight). Coherent after fix. |
| graph copies in trace | OK | trace shows 0 copy ops during graph_compute; only load-time H2D and logits D2H. |
| Partial offload / oversized model | guardrail | do not use `-ngl 99` for models larger than VRAM (WDDM oversubscribe -> garbage). |
| Kernel dispatch overhead | known gap | still per-op launch; no graph capture / persistent plan. Matches review item #1/#3. |

## Next data-movement wins (ranked)

1. Keep weights/KV resident (already). Never re-upload weights.
2. Make wpc=8 the default for MMQ Q4_K after a small-M/decode regression check (measured win on pp512).
3. Remove trace-only per-graph sync cost from normal path (already off by default) - keep.
4. Reduce launch overhead (graph capture / fused ops) - biggest remaining structural gap per review.
5. Attention: causal kv bound (skip masked positions by range, not per-element) + shared K/V tile (landed 2-token) + LDS staging.
6. MoE grouped MUL_MAT_ID to avoid scattered expert reads.
