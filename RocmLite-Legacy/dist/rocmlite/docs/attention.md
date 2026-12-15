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
| Head layouts | **MHA**, **MQA**, **GQA** — each with an end-to-end numeric case, not only a mapping check |
| KV dtype | **fp32**, **int8** and **int4** (asymmetric, per-row or uniform scale, zero point) — 4x and 8x less memory |
| sequencing | **chunked prefill / KV cache** via `q_offset` and `kv_offset`: the mask uses absolute positions, not array indices |
| numerics | fp32 scores and accumulation, **streaming log-sum-exp** (the flash-attention recurrence), so large scores cannot overflow |
| fully masked row | defined as **zero**, not NaN, and tested |
| graph capture | no allocation, no barrier, no stream API in the kernel — recordable with no special handling (`docs/graphs.md`) |

Every row above has a case in `tests/attention_check.cpp`, and the suite also carries **mutation
checks**: dropping the causal mask, or dropping the scale, must make the reference disagree with
the implementation. Without those, a test that compares two copies of the same mistake would pass.

## Quantised KV: int8 and int4 (the memory answer)

fp32 KV is 4 bytes per element. At 8 kv heads and head_dim 128 that is 8 KiB per token for K+V
together, so a 32k-token cache is **256 MiB** — and that, not arithmetic, is what stops long
contexts from fitting. The same cache is **64 MiB** in int8 and **32 MiB** in int4.

| tokens | fp32 | int8 | int4 |
| --- | --- | --- | --- |
| 4 096 | 32 MiB | 8 MiB | 4 MiB |
| 32 768 | 256 MiB | 64 MiB | 32 MiB |

The kernel reads the packed cache directly; it never materialises a dequantised row. The zero point
is folded out algebraically:

```
score_j = scale * k_scale_j * ( sum_d q[d] * stored_k[d] - k_zero * sum_d q[d] )
out[d]  = ( sum_j w_j * v_scale_j * stored_v[d] - sum_j w_j * v_scale_j * v_zero ) / l
```

which keeps one thread's register use identical to the fp32 path instead of doubling it with scratch
rows. `sum_d q[d]` is computed once per row.

Scales are either one value (`kv_scale_per_row = 0`) or `kv_heads * kv_len` values. The flag governs
**both** caches — K and V are the same shape and come from the same quantiser — so when it is set
both scale pointers must be full-length. Passing a uniform buffer with the flag set is an
out-of-bounds read, which is how this was found: the first version of the test did exactly that and
ASan pointed at `rllKvScale`. The uniform path is what makes the k zero point cancel, so the two
cases are checked separately below.

Two details the tests pin, because both are easy to get wrong and silent when wrong:

- **Packing order**: two nibbles per byte, **low nibble first**, and an odd `head_dim` still uses
  one byte per pair. A known-pattern case checks element-for-element recovery.
- **The k zero point cancels when the k scale is uniform.** It subtracts the same constant from
  every score, and a constant vanishes in the softmax. The test *asserts that identity* (uniform →
  invariant), then asserts the opposite for per-row scales. If either flips, the algebra is wrong.

Values agree with a double-precision reference computed on the **dequantised** K/V to within 1e-5,
for int8 and int4, with and without causal masking and ALiBi.

One contract worth stating because it fails silently: `k` and `v` point at **element 0 of the whole
cache, for every head**. The row helpers add `kvh * kv_len` themselves. Handing a per-head pointer
to `rllAttentionRow` counts the head twice and reads past the buffer — the GQA test did exactly that
on its first run and returned numbers around 1e27 instead of a wrong answer, which is how it was
found.

What this does **not** do is arithmetic in int8. Scores and accumulation stay fp32, so the win is
memory and bandwidth, not FLOPs. A true int8 score path (`v_dot4_i32_i8`, which gfx1031 has) needs
Q quantised as well and is the natural next step — on gfx803 there is no dot instruction at all, so
dequantise-and-FMA is the ceiling there and this is already it.

## Deliberately not implemented

- **Dropout.** A fused kernel that samples would need a counter-based RNG with a documented
  stream/seed contract; a half-defined one is worse than making the caller do it.
- **fp16/bf16 compute on the device.** Scores are fp32 on every target. On gfx1031 a packed-fp16
  score path (`v_pk_*` / `v_dot2_f32_f16`) is the obvious next step and is *tuning*; on gfx803
  there is no VOP3P at all, so fp32 is not a compromise there, it is the only option.
- **fp8.** The card has no fp8 anything; `numeric.hpp` carries codecs, not math.
- **int8 *arithmetic* for attention.** Quantised *storage* is implemented above; integer score
  computation is a different change and is listed with the tuning work.
- **Tiled KV over LDS.** Written, and no longer listed as unverifiable: `compat/rocmlite/
  attention_tile.hpp` stages K/V tiles in LDS for a workgroup of 64 query rows, and
  `tests/attention_tile_check.cpp` compares it against `rllAttentionRow` -- the shipped kernel -- on
  lengths that divide the tile, that do not, and that are shorter than one tile, under every mask,
  with ALiBi, with GQA and through a scrambled paged cache. The numbers are equal to 1e-5, which is
  what a validation of the *algorithm* can say. What a GPU is still needed for is the price: 512
  barriers for 4096 tokens at a tile of eight, against none in the plain path.
- **Warp-level reductions and DPP.** Still absent, and still the thing that would make the tiled
  kernel *cheap* rather than merely correct. Their absence is why the tiling here only removes K/V
  traffic and cannot reduce the accumulator count.

Register cost, stated plainly because it decides where this is usable: one thread holds
`head_dim` accumulators — 128 floats at `head_dim = 128` — so occupancy is poor at the wide end.
`head_dim = 64` is where this path is comfortable.

A tiled version does **not** fix that: `attention_tile.hpp` tiles KV, not `head_dim`, so its cost
struct reports `accumulatorsPerThread == head_dim` and says so. The only way to cut the accumulators
is to split `head_dim` across lanes, and that costs a cross-lane reduction and a broadcast *per KV
element* — at 32 lanes and 4096 tokens, 4096 trees for one query row. That is a worse trade than the
registers, which is the opposite of what this paragraph used to imply. `docs/isa-inventory.md`'s
`v_add3_u32`/`v_lshl_add_u32` rows are the cheap version of the same instinct (cut instructions in
the address arithmetic) and need no cross-lane anything.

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
