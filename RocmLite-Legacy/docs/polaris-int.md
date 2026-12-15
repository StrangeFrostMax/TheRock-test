# The 580's integer engine

The RX 580 is not a cut-down 6700 XT. Polaris (`gfx803`, `FeatureISAVersion8_0_3`) has no matrix
engine, no `v_dot*` instruction, no packed fp16 and no usable bf16 — and it has 36 CUs, 2304
stream processors, a 64-lane wavefront and up to 256 GB/s of memory bandwidth. The design question
is therefore not "which modern kernel do we port", it is "what do we build out of the instructions
this part really has".

This page answers that for the integer side, where the answer is interesting.
`compat/rocmlite/packed_int.hpp` is the code, `tools/arch_caps.py --target gfx803` prints the
ledger, and `tests/packed_int_check.cpp` is what has actually been executed (on the host — no GPU
here, and no claim otherwise).

## What the part has, and what it does not

From LLVM `GCNFeatures.td` (`FeatureISAVersion8_0_3` is `FeatureVolcanicIslands` plus
`FeatureLDSBankCount32` and `FeatureUnpackedD16VMem`), recorded in full in `docs/gcn4.md`:

| capability | gfx803 | consequence |
| --- | --- | --- |
| `v_dot2_f32_f16`, `v_dot4_i32_i8`, `v_dot8_i32_i4` | **absent** | no instruction multiplies four int8 pairs, and none multiplies two fp16 pairs |
| packed fp16 (`v_pk_*_f16`) | **absent** | fp16 is 1× fp32 rate, converted on the way in |
| `v_bcnt_u32_b32` (popcount) | present | **32 binary products per instruction** |
| `v_bfe_i32`, SDWA | present | a packed field is read in place; no shift-and-mask pair per element |
| `v_mad_i32_i24` / `v_mad_u32_u24` | present | one product and one add per instruction, at 24-bit precision |
| `v_sad_u8`, `v_qsad_pk_u16_u8`, `v_msad_u8` | present | four packed bytes of |a−b| per instruction: a distance, not a dot |
| LDS | 64 KB per CU, 32 banks, 512 B allocation granularity | the tiling is the throughput story |
| wavefront | 64 only, 10 waves per CU | cooperate across 64 lanes; RDNA2's wave32 tricks do not transfer |

The two that matter most: **no dot, and a popcount.** Everything below follows from that pair.

The header is fourteen functions in all, and every one of them is in the ledger
(`tools/arch_caps.py`'s `INT_PRIMITIVES`, printed by `arch_caps.py --target gfx803`):

| group | functions |
| --- | --- |
| accumulation | `pi_wrap_add_i32` (modulo 2^32; nothing here saturates) |
| binary | `pi_popcount32`, `pi_xnor32`, `pi_binary_dot32`, `pi_and_popcount32`, `pi_binary_dot_row` |
| 2-bit | `pi_unpack_i2x16`, `pi_dot_i2x16` |
| 4-bit | `pi_unpack_i4x8`, `pi_dot_i4x8` |
| 8-bit | `pi_dot_i8x4`, `pi_dot_i8x4_best` (the guarded entry point) |
| distance | `pi_sad_u8x4`, `pi_sad_row` |

## The four primitives, and what each is for

| primitive | function | on gfx803 | products per instruction |
| --- | --- | --- | --- |
| `pi_binary_dot32` | Σ over 32 positions of ±1·±1, from `xnor` + popcount | native (`v_bcnt_u32_b32`) | **32** |
| `pi_dot_i2x16` | 16 two-bit weights × 16 two-bit activations | 16 × `v_mad_i32_i24` | 16 |
| `pi_dot_i4x8` | 8 four-bit products, unpack-first to int8 | 8 × `v_mad_i32_i24` | 8 |
| `pi_dot_i8x4` | 4 int8 products — the function `v_dot4_i32_i8` computes | 4 × `v_mul_i32_i24` + 3 adds | 4 |
| `pi_sad_u8x4` | Σ|a−b| over four bytes | native (`v_sad_u8`) | — (a distance) |

Read that table as a bandwidth argument, because that is what it is on this part. A dot4 part gets
4 products per instruction *and* 4 values per dword. The 580 gets 4 products per instruction *from
four separate multiplies* — so packing int8 buys it nothing in arithmetic and everything in
**memory traffic**: 4 values per byte-load instead of 4 bytes per value, which is a 4× reduction in
the thing a bandwidth-bound decode kernel is actually limited by.

Binary is the opposite case, and it is the one worth writing code for: 32 products per popcount
instruction, with the values already 32 to a dword. That is 8× the products per instruction of an
int8 quad on this part, and 32× the packing density. It is the only place where Polaris beats a
`v_dot4` part at anything, and nothing mainstream exploits it.

What is deliberately *not* claimed: no throughput number, no tokens per second, no comparison with
`v_dot4`. The instruction counts above are counts. `docs/arch-ladder.md` keeps the
measured-versus-argued split, and nothing in this repository has been timed.

## What the definitions are careful about

* **Wrap, never saturate.** Accumulation wraps modulo 2^32, the way `v_mad_i32_i24` does. A
  saturated matmul is a different function; callers that want saturation must ask for it, and
  nothing here offers it silently.
* **Field order is contractual.** Element 0 of a packed word is the low field, matching
  `runtime/dot_scalar.hpp`'s convention for the dot instructions that later parts have. The host
  check asserts the field order directly rather than inferring it from a symmetric sum — the first
  mutation written for this file reversed *both* operands and could not fail, which is why the
  shipped check reverses one.
* **Sign extension, not truncation.** A 2-bit code of 2 is −2 and an int4 nibble of 8 is −8. The
  4-bit zero point is the format's, not ours: in a GGUF `Q4_0` block a nibble of 8 means zero,
  which is why the unpack leaves `-8` visible and lets the caller subtract the offset.
* **The reserved 2-bit code is not remapped.** A ternary tensor uses three of four codes. Turning
  the fourth into zero would convert a corrupt tensor into a plausible-looking result.
* **The instruction is guarded by the ISA, not by the compiler.** `__has_builtin` says this clang
  knows `__builtin_amdgcn_sdot4`; it does not say gfx803 can execute it. The header turns the
  instruction path off for gfx803/gfx900 explicitly, so a fat binary cannot take it there.

## Where each of the six avenues stands

The proposal listed six directions. This is what exists, what is refused, and what is next — in
this repository's terms, not in ambition:

| avenue | state |
| --- | --- |
| A. packed integer arithmetic | **implemented**: binary/2-bit/4-bit/int8 primitives and SAD, executed on the host against independent references. The int8 and int4 products are VALU arithmetic here, and the ledger says so per target. |
| B. multi-operation vector kernels | **partly**: the fused dequant-and-multiply (`runtime/gguf_gemm.hpp`) is one kernel that unpacks, multiplies, accumulates and scales, at rung `FMA` on this card. Bias/activation fusion exists in the convolution (`compat/rocmlite/conv.hpp`) and the epilogue kernel. Q5_K/Q6_K are not written. |
| C. wavefront-level cooperation | **partly**: the convolution and GEMM take the wave size and pick a 64-lane tile; a wave64 reduction primitive (LDS tree + `DPP`) is not written. |
| D. sparse and conditional computation (MoE) | **not written**. 2:4 compression exists (`compat/rocmlite/sparse24.hpp`) and would halve weight bandwidth; expert routing, gather and dispatch do not exist. |
| E. GPU-assisted CPU inference | **exists as a plan, not as code**: `docs/sdk.md` §4a and the framework route record what runs where. The split itself is an integration job against llama.cpp or an engine, and has not been done. |
| F. non-standard operations | **primitive level only**: `pi_sad_u8x4`/`pi_sad_row` and the binary dot are the vector-similarity and BNN substrates. ANN search, hashing, and speculative verification are not written. |

## What to measure first (and what would make this page change)

Nothing below has run. Each item is a gate on the 580's own hardware, and until it runs, every
number on this page is an instruction count:

1. **`pi_binary_dot_row` versus `pi_dot_i8x4` at equal bytes read.** The claim worth testing is
   that 32 products per popcount beats 4 per quad when both read a dword; if it does not, the
   binary path is only useful for genuinely binary tensors.
2. **LDS bandwidth** (read/write, 32 banks, 64 lanes): the ceiling every tiled kernel here is
   built on, and the reason the tile is chosen for two resident blocks.
3. **Gather/scatter throughput**: the number MoE routing and paged attention live or die on.
4. **Fused dequant+GEMM at rung `FMA`** versus a two-pass dequant-then-GEMM: this is the claim
   that fusion is worth anything on a part with no dot.
5. **`v_sad_u8` distance** versus a subtract-abs-sum loop: if the instruction is not faster, the
   retrieval avenue loses its substrate.

`docs/gates.md` says what each gate proves; a 580 gate that reports `runnable` without these
numbers is a build check, not a performance result.
