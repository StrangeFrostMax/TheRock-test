# The 6700 XT's side of the ladder

`gfx1031` is Navi 22: RDNA2, `FeatureISAVersion10_3_0`, wave32, 40 compute units, and — the part
that matters here — **the dot instructions exist**. This page is the counterpart to
`docs/polaris-int.md`: the same bookkeeping, for the card that has a matrix-free but
instruction-supported dot rather than a popcount and good intentions.

Everything below is from `tools/arch_caps.py --target gfx1031` (which reads LLVM's
`GCNFeatures.td` and `VOP3PInstructions.td`) and `docs/gcn4.md`. Nothing has been timed.

## What the part has

| capability | gfx1031 | what it changes |
| --- | --- | --- |
| `v_dot2_f32_f16` | **present** (Dot10) | two fp16 products into an fp32 accumulator per instruction |
| `v_dot4_i32_i8`, `v_dot4_u32_u8` | **present** (Dot1, Dot7) | four int8 products per instruction |
| `v_dot8_i32_i4` | **present** (Dot5) | eight int4 products per instruction, packed 2:1 in memory |
| packed fp16 (`v_pk_*_f16`) | present | fp16 is 2× fp32 rate, no conversion round trip |
| bf16 dot | **absent** (that is Dot9, on later parts) | no bf16 path is written here, and none is invented |
| matrix cores | **absent** | the same "no WMMA" constraint as the 580, for measurement reasons rather than ISA ones |
| LDS | 64 KB per CU, 32 banks, **64 lanes** | wave32 means 32 lanes over 32 banks: a conflict-free gather is possible |
| wavefront | **32 only**, 16 waves per EU | the wave64 code in `polaris_*` cannot be reused as-is, and is not |
| PCIe atomics, absolute flat scratch | present | the modern runtime and libraries work without the offset-based workarounds the 580 needs |

The last two rows are why the two cards do not share a kernel *body*: `wave_audit.py` forbids
wave-width assumptions anywhere in `runtime/` or `compat/`, so the shapes are chosen per target by
`tools/gen_logic_suite.py` (`TILES_NAVI22`: 256 threads = eight 32-lane waves, `DepthU` 32 so a
dot2 pair or dot4 quad never splits) and the arithmetic is chosen per target by the `_best` entry
points in `compat/rocmlite/packed_int.hpp`.

## The products, and what each costs

| primitive | on gfx1031 | on gfx803 |
| --- | --- | --- |
| `pi_dot_i8x4` / `_best` | `v_dot4_i32_i8` — **4 products, one instruction** | 4 × `v_mul_i32_i24` + 3 adds |
| `pi_dot_i4x8` | `v_dot8_i32_i4` — **8 products, one instruction** | 8 × `v_mad_i32_i24` |
| `pi_dot_i4x8_i8x8` / `_best` | 2 × `v_dot4_i32_i8` after widening the nibbles | 8 × `v_mad_i32_i24` |
| `pi_binary_dot32` | `v_bcnt_u32_b32` — 32 products | the same instruction |
| `pi_sad_u8x4` | `v_sad_u8` | the same instruction |

The middle row is the interesting one, and it is *not* a win that has been claimed: no instruction
computes mixed int4-by-int8, so the 6700 XT widens eight nibbles into eight bytes and issues two dot
instructions, while the 580 issues eight multiplies and widens nothing. Both are eight products per
16 bits of weight; which is faster depends on whether the widening costs more than six multiplies,
and that is a measurement (`packed_int_check.cpp` asserts the two paths agree; nothing asserts the
dot path is faster, because nothing has been timed).

The 6700 XT's real advantage over the 580 is where a dot instruction maps *exactly* onto the work:
int8 GEMM (`v_dot4_i32_i8`) and fp16 GEMM (`v_dot2_f32_f16`). Those two rungs are what
`runtime/gguf_gemm.hpp` and `runtime/non_wmma_fallback.hpp` use on this card.

## What is implemented for this card

| piece | where | state |
| --- | --- | --- |
| fused dequant + GEMM, three rungs | `runtime/gguf_gemm.hpp` | `[host-verified]` 40 checks; rung `I8` is `v_dot4_i32_i8`, rung `F16` is `v_dot2_f32_f16`, both host-executed against a double reference |
| tiled GEMM, non-WMMA | `runtime/non_wmma_fallback.hpp` | `[needs-runtime]` parses on the host, has never been through `hipcc` |
| convolution without MIOpen | `compat/rocmlite/conv.hpp` | `[host-verified]` 133 checks + the kernel bodies run through the stub HIP runtime |
| attention, MHA/MQA/GQA/paged | `compat/rocmlite/attention.hpp` | `[host-verified]` 47 checks |
| library logic for Tensile | `tools/gen_logic_suite.py` | `[repo-verified]` wave32 profile, schema-valid, rung in the solution name |
| integer engine entry points | `compat/rocmlite/packed_int.hpp` | `[host-verified]` 35 checks, **both** the instruction path and the multiply path executed on the host by faking the builtin |
| the quantised matvec and tile | `compat/rocmlite/polaris_{gemv,tile,lds}.hpp` | `[host-verified]` the same sources run here — but wave64 shapes inside them are the 580's, and are not used for this card |

That last row is a real limitation, stated rather than blurred: `polaris_gemv.hpp` is written for a
64-lane wave (one wave per output row, lane-strided blocks). On a 32-lane part the same source
compiles and produces the same numbers, but it wastes half the wave. A wave32 matvec — two rows per
wave, or one wave per row with lanes taking pairs of blocks — is not written.

## What is not

- **bf16.** Not a dot on this part (Dot9 is later). No bf16 path exists here, and none is
  synthesised out of an instruction that computes something else.
- **Matrix cores.** Absent on RDNA2, so everything here is VALU — the same constraint as the 580,
  which is why one repository serves both.
- **Q5_K / Q6_K.** The GGUF blocks that exist are Q4_0, Q8_0 and (opt-in) Q4_K.
- **A wave32 matvec.** See above.
- **Any use of the 96 MB Infinity Cache.** No tiling decision here is aware of it, and claiming
  otherwise without a measurement would be the kind of thing this page exists to avoid.

## What would make this page change

In the order that would settle the most:

1. **Mixed int4-by-int8: two `v_dot4` after widening versus eight multiplies.** This is the one
   place the two cards' arithmetic genuinely differs on the same format, and it decides whether
   `pi_dot_i4x8_i8x8_best` is worth its `_best`.
2. **Int8 GEMM at rung `I8` against the fp16 rung** on the same shapes: the claim that four int8
   products per instruction beats two fp16 products despite the quantisation overhead.
3. **The wave32 tile** (`TILES_NAVI22`, 128x128x32) against the baseline: is `DepthU` 32 worth
   anything, or is the K step irrelevant next to occupancy?
4. **LDS conflict cost on 32 banks with 32 lanes**: the model in `compat/rocmlite/polaris_lds.hpp`
   computes degrees for any bank count (16, 32, 64 all checked), so the arithmetic is already known;
   what is missing is the price.
5. **Infinity Cache**: whether a tiled GEMV that re-reads a 4-bit matrix benefits from it at all,
   which needs a working ROCm on this card and a `rocminfo` that agrees.

`docs/gates.md` says what each gate proves. A gate on this card that reports `runnable` without one
of these numbers is a build check, not a result.
