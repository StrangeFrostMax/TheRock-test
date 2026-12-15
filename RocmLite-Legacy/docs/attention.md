# Attention on VALU-only targets: what is implemented, and what that means

`compat/rocmlite/attention.hpp` is fused scaled-dot-product attention for the targets this project
serves — gfx1031 (RDNA2, wave32) and gfx803 (GCN4, wave64) — written as an **algorithm** that runs
on the host and on the device, so every variant is verified against a double-precision reference
on every commit rather than being "obviously right" in a kernel nobody can run in CI.

That split is the whole design. Attention is where mistakes hide: a wrong mask, a missing scale or
a bad head mapping still produces plausible numbers, and nobody notices until a model talks
nonsense. So the math is ordinary C++ with no HIP in it, `tests/attention_check.cpp` compiles that
same file and compares it with a naive reference, and `rllAttentionKernel` is a thin wrapper over
it.

## Supported

| dimension | what is covered |
| --- | --- |
| head patterns | **MHA** (`kv_heads == q_heads`), **MQA** (`kv_heads == 1`), **GQA** (`kv_heads` divides `q_heads`, heads grouped) |
| masks | **none** (cross attention: `q_len != kv_len`), **causal**, **sliding window**, **custom** byte mask |
| position bias | **ALiBi**-style linear bias, per-head slope, `slope * (kv_pos - q_pos)` |
| shapes | **prefill** (`q_len > 1`) and **decode** (`q_len == 1`); `head_dim` up to `RLL_ATTENTION_MAX_HEAD_DIM` (128); any lengths |
| KV storage | **contiguous**, and **paged** through a block table (vLLM-style), including a partial last block |
| sequencing | **chunked prefill / KV cache** via `q_offset` and `kv_offset`: the mask uses absolute positions, not array indices |
| numerics | fp32 scores and accumulation, **streaming log-sum-exp** (the flash-attention recurrence), so large scores cannot overflow |
| fully masked row | defined as **zero**, not NaN, and tested |
| graph capture | no allocation, no barrier, no stream API in the kernel — recordable with no special handling (`docs/graphs.md`) |

Every row above has a case in `tests/attention_check.cpp`, and the suite also carries **mutation
checks**: dropping the causal mask, or dropping the scale, must make the reference disagree with
the implementation. Without those, a test that compares two copies of the same mistake would pass.

## Deliberately not implemented

- **Dropout.** A fused kernel that samples would need a counter-based RNG with a documented
  stream/seed contract; a half-defined one is worse than making the caller do it.
- **fp16/bf16 compute on the device.** Scores are fp32 on every target. On gfx1031 a packed-fp16
  score path (`v_pk_*` / `v_dot2_f32_f16`) is the obvious next step and is *tuning*; on gfx803
  there is no VOP3P at all, so fp32 is not a compromise there, it is the only option.
- **fp8.** The card has no fp8 anything; `numeric.hpp` carries codecs, not math.
- **Tiled KV over LDS, warp-level reductions, DPP.** These are how a *fast* attention kernel is
  built, and they are exactly the sort of change that cannot be validated without a GPU. One
  thread per query row is the reference path: correct, capture-safe, and honest about being slow.

Register cost, stated plainly because it decides where this is usable: one thread holds
`head_dim` accumulators — 128 floats at `head_dim = 128` — so occupancy is poor at the wide end.
`head_dim = 64` (32 accumulators) is where this path is comfortable. A tiled version fixes that,
and it is tuning.

## Layouts

Row-major, with `head_dim` contiguous:

```
q   : [q_heads][q_len][head_dim]
k,v : [kv_heads][kv_len][head_dim]                     contiguous
      [kv_heads][num_blocks*block_size][head_dim]      paged, gathered through block_table
out : [q_heads][q_len][head_dim]
```

Paged KV: logical index `j` lives at physical slot
`block_table[j / block_size] * block_size + (j % block_size)`, and the buffer holds
`kv_heads * num_blocks * block_size` rows. The test uses a **scrambled** block table, so an
identity mapping cannot hide a gather bug.

## Using it

```cpp
#include <rocmlite/attention.hpp>

rocmlite::AttentionParams p;
p.q_len = tokens; p.kv_len = cached + tokens; p.head_dim = 64;
p.q_heads = 32; p.kv_heads = 8;              // GQA
p.q_offset = cached; p.kv_offset = 0;        // chunked prefill into a cache
p.scale = 1.0f / std::sqrt(float(p.head_dim));
p.mask  = rocmlite::AttentionMask::causal;

// stream-ordered, capture-safe: nothing here allocates or synchronises
rocmlite::rllAttentionKernel<<<dim3(p.q_len, p.q_heads), 64, 0, stream>>>(q, k, v, out, p);
```

## Why it is not wired into hipBLASLt

hipBLASLt has no attention entry point — its API is matmul, grouped matmul and fused epilogues.
Adding an attention kernel to the library that hipBLASLt does not expose would be dead code in the
patch. It stays a header in the RocmLite prefix (`include/rocmlite/attention.hpp`) so a caller can
use it, and the GEMM pieces it needs (Q·Kᵀ, P·V) are the same tiling the fallback already has.

Wiring it behind a real API is where it would become useful to a framework — PyTorch's
`scaled_dot_product_attention` dispatches to a backend, not to hipBLASLt — and that integration is
a separate piece of work with its own acceptance criteria.
