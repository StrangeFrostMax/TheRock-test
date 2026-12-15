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
The other card in this edition is the counterpart question — it has the dot instructions and the
wrong wave width — and its bookkeeping is in `docs/navi22.md`. The matvec in
`compat/rocmlite/polaris_gemv.hpp` is the 64-lane one; the 32-lane counterpart is
`compat/rocmlite/navi_gemv.hpp`, and the two are compared row for row by
`tests/navi_gemv_check.cpp` rather than assumed to agree.

The header is twenty-two functions in all, and every one of them is in the ledger
(`tools/arch_caps.py`'s `INT_PRIMITIVES`, printed by `arch_caps.py --target gfx803`):

| group | functions |
| --- | --- |
| accumulation | `pi_wrap_add_i32` (modulo 2^32; nothing here saturates) |
| binary | `pi_popcount32`, `pi_xnor32`, `pi_binary_dot32`, `pi_and_popcount32`, `pi_binary_dot_row` |
| 2-bit | `pi_unpack_i2x16`, `pi_dot_i2x16` |
| 4-bit | `pi_unpack_i4x8`, `pi_dot_i4x8`, `pi_unpack_i4x8_to_bytes` |
| mixed | `pi_dot_i4x8_i8x8`, `pi_dot_i4x8_i8x8_best` (the guarded entry point) |
| 8-bit | `pi_dot_i8x4`, `pi_dot_i8x4_best` (the guarded entry point) |
| 16-bit | `pi_dot_i16x2`, `pi_dot_i16x2_best`, `pi_dot_u16x2`, `pi_dot_u16x2_best`, `pi_dot_i16_row` |
| distance | `pi_sad_u8x4`, `pi_sad_row` |

## The products, and what each costs

| primitive | function | on gfx803 | products per instruction |
| --- | --- | --- | --- |
| `pi_binary_dot32` | Σ over 32 positions of ±1·±1, from `xnor` + popcount | native (`v_bcnt_u32_b32`) | **32** |
| `pi_dot_i2x16` | 16 two-bit weights × 16 two-bit activations | 16 × `v_mad_i32_i24` | 16 |
| `pi_dot_i4x8` | 8 four-bit products, unpack-first to int8 | 8 × `v_mad_i32_i24` | 8 |
| `pi_dot_i4x8_i8x8` | 8 four-bit weights × 8 int8 activations | 8 × `v_mad_i32_i24` | 8 |
| `pi_dot_i4x8_i8x8_best` | the same function, choosing per card | 2 × `v_dot4_i32_i8` after widening the nibbles (gfx1031); 8 × `v_mad_i32_i24` (gfx803) | 8 |
| `pi_dot_i8x4` | 4 int8 products — the function `v_dot4_i32_i8` computes | 4 × `v_mul_i32_i24` + 3 adds | 4 |
| `pi_dot_i16x2` | 2 int16 products, the rung `v_dot2_i32_i16` computes | 2 × `v_mul_i32_i16` + 1 add | 2 |
| `pi_dot_u16x2` | the unsigned twin | 2 multiplies + 1 add | 2 |
| `pi_sad_u8x4` | Σ|a−b| over four bytes | native (`v_sad_u8`) | — (a distance) |

`pi_dot_i4x8_i8x8` is the one primitive no dot instruction computes directly: mixed 4-bit by int8
is what a quantised matvec needs. On the 580 it is eight multiplies and there is nothing to switch
to. On the 6700 XT it is *reachable through* the dot instruction — widen the nibbles to bytes, then
two `v_dot4_i32_i8` — which is why the entry point is `_best` and why the widening costs roughly
what the instruction saves. Whether it is worth taking is a cycle count nobody here has, so
`docs/navi22.md` lists it as a measurement rather than claiming it as a win.

The 16-bit rows are the parity case, and they are here for a reason worth stating: `gfx1031` has
`v_dot2_i32_i16` (`dot2-insts`) and gfx803 has nothing of the kind, so the 16-bit rung would have
been a primitive that existed on one card and quietly did not on the other. It exists in both
implementations — the instruction where the card has it, two multiplies and an add where it does
not — and the check runs both, with the builtin faked so the instruction branch is executed rather
than only compiled. `docs/isa-inventory.md` records the ledger: 33 capabilities, and the 16-bit dot
is one of the few where the two cards differ by an instruction rather than by a width.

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

## The kernel that runs on it

`compat/rocmlite/polaris_gemv.hpp` is the matvec a wave would actually execute: one wave (`PG_WAVE`
= 64) per output row, lane `l` taking blocks `l, l+64, ...`, and an LDS tree reducing the 64
partials at the end. It is plain C++ on the host, so `tests/polaris_gemv_check.cpp` runs the
same source the device would — 211 checks, all of them comparisons against references written from
the format definitions rather than from the header.

| entry point | what it does |
| --- | --- |
| `piQuantiseRowQ8_0` | fp32 activations to int8 with one fp16 scale per 32; the scale it *stores* is the scale it divided by, so a reconstruction can never be off by two rounding decisions at once |
| `piDotBlockQ4_0Q8_0` | one 32-element block in the on-disk layout: four `pi_dot_i8x4`, 32 multiplies |
| `piRepackQ4_0ToI4_32` | the on-disk layout to the one the primitive wants, **at load**, not per token |
| `piDotBlockI4_32Q8_0` | the repacked block: four `pi_dot_i4x8_i8x8`, 32 multiplies and no unpacking |
| `piGemvRowQ4_0` / `piGemvRowI4_32` | the whole row, per lane, plus the LDS-tree reduction |
| `piWaveReduceLds` / `piWaveReduceLdsU` | the reduction itself: six halvings through a 64-float LDS scratch, one barrier per halving |
| `piWaveReduceStepF` / `piWaveReduceStepU` | one halving, as every lane performs it — split out so the host can drive the wave |
| `piWaveReduceWave` | the same tree on the host: all 64 lanes, every step, in the device's order |
| `piStageActivationsQ8_0` / `piStagedGemvRowQ4_0` | the activation row staged into LDS once per workgroup, and a row read back out of it |
| `piLdsConflictDegree` | the bank model: how many lanes collide for a given stride |
| `piGemvRowSiluQ4_0` | the same with the activation applied before the store, so the accumulator never reaches memory |
| `piSadRowQ8` / `piSadScoreAll` | the `v_sad_u8` distance kernel and the scan over a database |

Three things about it are worth stating plainly, because each is a place where a plausible
implementation is wrong:

* **q4_0's nibble is biased, not two's complement.** The pattern `n` means `n - 8`; the primitive
  reads a four-bit field as two's complement. The rebase is a XOR with 8 — and the *sign test* has
  to come from the biased field (negative means bit 3 clear), which is the exact opposite of the
  test two's complement needs. Both directions are wrong by a constant if either is got wrong, and
  both are checked against the dequantised reference.
* **Byte-parallel arithmetic cannot carry.** Rebasing four nibbles at once with `+ 0xF8` per byte
  looks right and borrows across the byte boundary for every field holding 8 or more. The version
  that ships is an XOR plus an OR with a mask built from bit 3, so no field can affect its
  neighbour.
* **The activation scale is a real error term.** The integer dot is exact; the fp32 scale multiply
  and the int8 quantisation are not. The check asserts the row's error against the bound that
  quantisation implies (`sum |w_i| x 0.5 x d_block`) instead of an arbitrary percentage, because
  a row of cancelling terms can have a large *relative* error while every element is inside half a
  step.

## The batched half

A matvec re-reads the activation vector once per output row. That is free at batch 1 and is the
whole cost as soon as the batch is not one, so `compat/rocmlite/polaris_tile.hpp` computes
**eight output rows per wave**: `piGemmTileLaneQ4_0` reads an activation block once and multiplies
it against eight weight rows, cutting activation traffic by eight while weight traffic — the part
that cannot be shared — stays the same. `piGemmTileQ4_0` and `piGemmTileI4_32` add the reduction,
one LDS slice per row (`PG_TILE_SCRATCH_FLOATS` = 512 floats per wave).

Eight rows and not sixteen: eight accumulators plus the block under decode fits the 256-VGPR
budget that keeps two waves resident, and doubling the rows would halve the resident waves. That
trade is unmeasured, and the fixture that would settle it is in the list below.

The reuse is the reason the tile exists, and it is invisible to every numerical check — a tile
that re-reads the activation inside the row loop computes exactly the same floats. So
`tests/test_polaris.py` reads the source and requires one `act[b]` per lane function, bound to a
local before the row loop, and mutates the file to prove that reading can fail.
`tests/polaris_tile_check.cpp` covers the arithmetic: 1280 checks, each tile row against a double
GEMM, against the same row through the matvec (which catches a row-index swap a GEMM reference
written from the same idea would not), both layouts, and every row inside its quantisation bound.
`piGemmTileStagedQ4_0` is the same tile with its activations read out of LDS, and the staged form
is checked against the global one rather than against a second reference.

## Where the 32 banks actually bite

`compat/rocmlite/polaris_lds.hpp` stages an activation row into LDS once per workgroup — several
waves then read the same row out of shared memory instead of global — and it carries a *model* of
the bank structure, because the layout decision is arithmetic and arithmetic can be checked on the
host:

| stride (dwords per block) | banks touched by 64 lanes | conflict degree |
| --- | --- | --- |
| 8 (the block size, unpadded) | 4 of 32 | **16-way** |
| 9 (one dword of padding) | all 32 | **2-way** — the floor for 64 lanes over 32 banks |
| 1 (flat dwords, no blocks) | all 32 | 2-way |

One dword of padding is the whole optimisation, and `piLdsConflictDegree` computes the table
rather than asserting it: `tests/polaris_lds_check.cpp` checks both rows, checks the same property
for 16 and 64 banks (floor = lanes / banks, and the unwrapped stride misses it in each case), and
checks that the staged dot and the staged tile produce the same numbers as the global ones at
either stride. What it cannot check is the cycle cost of a conflict on real silicon, which stays
unmeasured.

The tree's own gather is a 2-way conflict at every step — 64 lanes reading 64 consecutive floats
cannot do better — which is one of the reasons a `DPP`-based tree is on the list below.

## The reduction

The reduction is an LDS tree rather than a wave shuffle, and not for taste: `wave_audit.py`
refuses `__shfl_*` in device sources because those constructs change meaning between a 64-lane and
a 32-lane part, and this repository emits code for both. The tree costs six `s_barrier`s per row —
workgroup-wide, and on a row of a few hundred instructions that is affordable, while on a short row
it would not be. A shuffle-based reduction is faster and is what a gfx803-only build should use;
it is recorded here as an open item rather than smuggled in behind a width only one card in the
tree has.

**The tree is verified, not deferred.** `__syncthreads()` has no host meaning, but the halving
does not need it: `piWaveReduceWave` fans the same step function over the same offset table for all
64 lanes, in the order the device runs them, and that is a faithful model of a barrier-synchronous
algorithm — each step writes only the lanes below `off` and reads only those at or above it, so no
two lanes in a step touch the same slot and the sequential order is one of the legal
interleavings. `tests/polaris_lds_check.cpp` runs it against an independently written tree (bit
identical), against the wave total, over one-hot inputs, and against three wrong trees (missing
halving, folded into the upper lane, wrong predicate) that must disagree.

The residue is exactly two things, and both are named rather than glossed: sequencing is *itself* a
barrier, so the model cannot catch a kernel that omitted one — that is asserted from the source
(`tests/test_polaris.py` requires a barrier before each halving and one before the final read, and
mutates it to prove the reading can fail) — and no host model can test the hardware for honouring
the barrier at all.

## Where each of the six avenues stands

The proposal listed six directions. This is what exists, what is refused, and what is next — in
this repository's terms, not in ambition:

| avenue | state |
| --- | --- |
| A. packed integer arithmetic | **implemented**: binary/2-bit/4-bit/int8 primitives and SAD, executed on the host against independent references. The int8 and int4 products are VALU arithmetic here, and the ledger says so per target. |
| B. multi-operation vector kernels | **implemented at GEMV scale**: `polaris_gemv.hpp` decodes a 4-bit block, multiplies, accumulates and can apply the activation before the store, in one pass; `runtime/gguf_gemm.hpp` does the same for the batched case at rung `FMA`. Bias/activation fusion also exists in the convolution (`compat/rocmlite/conv.hpp`). Q5_K/Q6_K are not written, and down-projection-plus-residual — the fusion that would actually matter — is not either. |
| C. wavefront-level cooperation | **partly, and further than it was**: the matvec is row-per-wave with a 64-lane reduction through an LDS tree — modelled and executed on the host, including the bank arithmetic — the activation row is staged in LDS, and `compat/rocmlite/polaris_wgtile.hpp` adds the two things this table said were missing: a tile that **spans four waves** (32 rows per workgroup, `wg_lane -> (slice, row)`) and the **cross-wave reduction** it needs. It trades eight accumulators per lane for one and stages the activation row once per workgroup instead of once per wave; the work per lane is unchanged, so it is the same tile with its registers spent on a wider scheduling unit. 500 checks (`polaris_wgtile_check.cpp`, against a double GEMM and a row-swap mutation). Still absent: a `DPP`-based tree, which is the one that would remove most of the barriers. |
| D. sparse and conditional computation (MoE) | **not written**. 2:4 compression exists (`compat/rocmlite/sparse24.hpp`) and would halve weight bandwidth; expert routing, gather and dispatch do not exist. |
| E. GPU-assisted CPU inference | **exists as a plan, not as code**: `docs/sdk.md` §4a and the framework route record what runs where. The split itself is an integration job against llama.cpp or an engine, and has not been done. |
| F. non-standard operations | **kernel level for distance, primitive level for the rest**: `piSadRowQ8` and `piSadScoreAll` score a database against a query with `v_sad_u8` and `piTopKSmallest` selects, all host-checked; the binary dot is the BNN substrate. An ANN index, hashing and speculative verification are not written. |

## What to measure first (and what would make this page change)

Nothing below has run. Each item is a gate on the 580's own hardware, and until it runs, every
number on this page is an instruction count:

1. **`pi_binary_dot_row` versus `pi_dot_i8x4` at equal bytes read.** The claim worth testing is
   that 32 products per popcount beats 4 per quad when both read a dword; if it does not, the
   binary path is only useful for genuinely binary tensors.
2. **LDS bandwidth and the cost of a conflict** (read/write, 32 banks, 64 lanes). The *conflict
   degree* of every layout here is computed on the host (`piLdsConflictDegree`), so what remains is
   the price: whether a 16-way conflict costs sixteen cycles or something else on this part, and
   whether the padded stride's extra dword of LDS is ever the binding limit.
3. **Gather/scatter throughput**: the number MoE routing and paged attention live or die on.
4. **Fused dequant+GEMM at rung `FMA`** versus a two-pass dequant-then-GEMM: this is the claim
   that fusion is worth anything on a part with no dot.
5. **`v_sad_u8` distance** versus a subtract-abs-sum loop: if the instruction is not faster, the
   retrieval avenue loses its substrate.
6. **Eight rows per wave against four and sixteen**: the register budget argument for
   `PG_ROWS` is an occupancy argument, and occupancy is the one thing a host check cannot see. The
   fixture is a prefill-shaped pass over a 0.5B model's 4-bit matrices.
7. **The matvec's two weight layouts against each other**: the repacked layout is half the
   instructions per block, and whether that shows up at all depends on whether the kernel is
   bandwidth-bound — which is the whole argument for the packing. A 0.5B-parameter model's GEMV
   is the fixture; if the repack does not help, the unpack-first route is the one to ship, because
   it costs an 18-byte block and no load-time pass.

`docs/gates.md` says what each gate proves; a 580 gate that reports `runnable` without these
numbers is a build check, not a performance result.
