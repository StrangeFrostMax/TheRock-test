# Convolution without MIOpen

MIOpen does not support either of this project's targets at 10.4: its GPU databases start at
gfx900, so **gfx803 has no convolution** there, and there is no gfx1031 database either. The
upstream answers are a matrix-core path (which these parts do not have) or hand-tuned assembly per
arch (which does not exist for them). So the convolution here is a kernel:
`compat/rocmlite/conv.hpp`, an **implicit GEMM** over output tiles, with all three passes.

## Why implicit, and what it costs

The obvious way to make a convolution look like a GEMM is to materialise `im2col` first. For one
224x224x64 feature map with a 3x3 filter that expansion is **110 MiB per image** — nine times the
12 MiB input — written and then read back nine times, to feed a GEMM whose inner loop was going to
read the same values from cache anyway.

Implicit GEMM never builds it. The K-loop indexes `(m, kk)` to `(n, c, r, s)` and then to a source
pixel:

```
m  -> (b, p, q)            m = b*P*Q + p*Q + q
kk -> (c, r, s)            NCHW: kk = c*R*S + r*S + s      (filter KCRS)
                           NHWC: kk = (r*S + s)*C + c      (filter KRSC)
ih = p*stride_h - pad_h + r*dil_h
iw = q*stride_w - pad_w + s*dil_w
A[m][kk] = ih,iw inside the input ? input[b][c][ih][iw] : 0
B[kk][ko] = filter[ko][c][r][s]
```

so the only memory the convolution adds is the LDS tile the GEMM path already stages. The price is
index arithmetic per gathered element, which is why the gather is written once and called from both
the host tests and the kernels.

## Three passes

| pass | what it computes | M | N | reduction |
| --- | --- | --- | --- | --- |
| forward | `y = conv(x, w)` | `batch*P*Q` pixels | `K` channels | `(C/groups)*R*S` |
| dgrad | `dx = conv_transpose(dy, w)` | `batch*H*W` pixels | `C` channels | `(K/groups)*R*S` |
| wgrad | `dw[k][c][r][s] = Σ dy·x` | `K` channels | `(C/groups)*R*S` | `batch*P*Q` |

A convolution that cannot train is a demo, so all three ship. They are the same tiling with a
different gather, which is why they share the staging code and the tile chooser. dgrad's gather
carries the divisibility rule that makes a stride-2 gradient sparse: a `dx` element receives a `dy`
element only when `(ih + pad - r*dil)` divides by the stride.

## Two layouts, and why the second one is not cosmetic

NCHW (filter KCRS) is what frameworks hand MIOpen on these targets. NHWC (filter KRSC) is here
because it changes what the **int8** path can do, and that was the one open weakness of this
convolution:

> `v_dot4_i32_i8` wants four factors in one dword. In NCHW the four consecutive reduction steps of
> a 3x3 filter are three taps of one channel plus one of the next, and consecutive *channels* are
> `H*W` apart in memory — so the int8 convolution was four loads and three shifts, buying memory
> and bandwidth but not instructions.

In NHWC the channel is the innermost dimension, so the reduction is made channel-innermost
(`kk = (r*S+s)*C + c`) and four consecutive reduction steps are four **contiguous bytes**: one
32-bit load feeds the dot, for both the A gather and the filter read. `rllConvInt8PacksNatively()`
is that claim as a predicate, and the tests measure it on the index arithmetic rather than assert
it: in NHWC advancing `kk` by one advances the channel by one and leaves the tap fixed; in NCHW it
moves `H*W` elements.

The filter follows the data, so `rllConvFilterNchwToNhwc()` is the KCRS→KRSC transpose, in the
header rather than in the caller: a wrong filter permutation still produces a convolution, just a
different one, and that is the kind of bug that costs a day. `test_filter_conversion` permutes one
filter, runs both layouts, and compares element for element.

## The tile is a convolution tile, not the GEMM fallback's

64x64x16 is the GEMM fallback's tile and it is wrong for a convolution, whose M (pixels) is
10x-1000x its N (channels):

| rule | why |
| --- | --- |
| N tile **trimmed** to the channel count (`bn` halves while `bn/2 >= K`) | a 64-wide N tile on a 32-channel layer is half wasted work in every block; on 16 channels, three quarters |
| M tile 128 on wave64 (gfx803), 64 on wave32 (gfx1031) | 64 lanes already span two output rows per lane at bm=64; wave32 keeps 4x4 = 16 accumulator VGPRs |
| K step 32 when the reduction is at least that deep | every K step costs index arithmetic per element, so the barrier/address overhead is worth amortising; the B tile is a contiguous slice |
| the K step is the first thing sacrificed to double buffering, not the M tile | every block re-gathers its own A tile, so halving `bm` doubles both the gathered bytes and the filter traffic, while halving `bk` costs one more loop iteration — whose barrier is already overlapped |

`rllConvLdsBytes()` keeps the staged tiles under 32 kB — half of the 64 kB per CU that both targets
have — and the tests check that for every arch/tile combination, that a 16-channel layer really
trims to 16, and that *any* tile computes the same convolution element for element (a tile is a
partition, not an approximation).

## The K loop overlaps the gather with the multiply

A single-buffered loop can only be `stage; barrier; MAC; barrier`: the gather of the next K tile
waits for the multiply of the current one, and on this arithmetic — where the gather is index
maths per element — that idle is most of the kernel. The kernel instead keeps **two** staged tiles:

```
stage(buf 0, K = 0); barrier;
for each K tile:
    stage(buf 1-cur, K + bk)     # the next tile, gathered while...
    MAC(buf cur)                 # ...the current one is multiplied
    barrier;  cur ^= 1
```

One barrier per iteration instead of two, and the gather issues overlap the FMA chain. The cost is
exactly twice the staged bytes: `rllConvLdsBytes(t, 2) == 2 * rllConvLdsBytes(t, 1)`, which is a
tested identity, and the tile chooser is given the buffer count so it can pay for it —

| shape (NCHW, C = K, 3x3, 56x56) | single-buffered | double-buffered | staged bytes |
| --- | --- | --- | --- |
| C = K = 64, wave64 (gfx803) | 128x64x32 | **128x64x16** | 25 216 → 25 728 |
| C = K = 64, wave32 (gfx1031) | 64x64x32 | **64x64x16** | 16 768 → 17 024 |
| C = K = 32, wave64 | 128x32x32 | **128x32x16** | 21 120 → 21 632 |
| C = 3, K = 16 (first layer) | 128x16x16 | **128x16x16** | 9 792 → 19 584 |

The first version of the chooser shrank `bm` (128 → 32 at C = K = 64) instead of `bk`, which fits the
budget just as well and halves the work per block. That is the kind of mistake the tests can catch
without a GPU, and `test_tiles` now asserts the direction.

What the schedule does **not** have: a measured speedup. Overlapping the gather with the multiply is
an argument about where time goes (the gather is the only instruction-heavy part of this kernel, and
it now issues while the MAC chain runs), not a measurement. Gate 1.

## fp16 factors, and what the instruction buys

`rllConvForwardF16` (host model) and `rllConvKernelF16` (device) take fp16 operands and stage the
halves unconverted, so the LDS footprint halves and the gather reads half the bytes. Two reduction
steps are folded per instruction:

```c
rllConvDot2F16(a0, a1, b0, b1) == a0*b0 + a1*b1        // == v_dot2_f32_f16
```

An fp16 product is **exact** in fp32 — an 11-bit significand times an 11-bit significand is at most
22 bits, inside fp32's 24 — so this is the instruction's arithmetic, not an approximation of it.
That makes two checks possible rather than one:

- against a double reference of the **decoded** operands: agreement at fp32 rounding, because the
  only error left is the accumulation order the kernel uses;
- against the convolution of the **originals**: bounded by `2^-10 * Σ|x_i w_i|`, which the test
  computes per output element rather than asserting with an epsilon. Each fp16 rounding is at most
  `2^-11` relative, so a product is off by at most about `2^-10 |x w|`.

An odd reduction leaves one unpaired step; both the host model and the device tile MAC handle it
explicitly (`if(bk & 1)`), and the tests run a 3-tap convolution to prove it.

The instruction itself is emitted by `rllFdot2` in `runtime/non_wmma_fallback.hpp`, which is where
`__half2` is available — `conv.hpp` must stay HIP-free or the host tests could not run it, and a
builtin call would drag in `hip/hip_fp16.h`. On gfx1031 that one function is `v_dot2_f32_f16`; on
gfx803 there is no packed fp16 arithmetic at all, so the same halves are decoded and the pair becomes
two `v_mac_f32`. Same numbers, three times the instructions. `tools/arch_caps.py --conv --target`
prints which of those three cases applies (`fp16 path`).

## Verified on the host — 133 checks

`tests/conv_check.cpp` compares against a **direct convolution in double**, written independently
of the header's index helpers, and runs under ASan+UBSan: the gather reads caller memory at
computed offsets and a wrong offset still returns a number, so the sanitizer is the only thing that
sees it.

| group | cases |
| --- | --- |
| forward, NCHW | 1x1, 3x3 pad 1, stride 2, dilation 2, pad 2, 3x5, 1x7, 7x1, C=5, batch 2, groups=2, depthwise, bias, bias+ReLU, ReLU |
| forward, NHWC | 3x3 pad 1, stride 2, dilation 2, 1x1, C=6, groups=2, depthwise, and a NCHW/NHWC equivalence on permuted data |
| backward | dgrad and wgrad vs their own double references (incl. stride 2 and NHWC), **plus the adjoint identity** |
| int8 | the packing predicate on both layouts, grouped and non-multiple-of-4 cases, and the measured index distances |
| tiles | selection rules, the LDS budget for one **and** two buffers, and cross-tile agreement |
| schedule | the double-buffered K loop transcribed on the host, at a reduction that is a multiple of `bk`, one that is not, and one shorter than a single K tile |
| fp16 | exact against a double reference of the decoded operands, bounded against the originals, an odd reduction, and the filter conversion NCHW→NHWC |
| inner loop | the register-blocked tile MAC and the fp16 pair MAC — the functions the kernel calls — each against a direct sum, with an odd K tile so the unpaired tail step runs |
| mutations | transposed filter (with padding exchanged so the shape holds), clamped border, ignored dilation, rotated bias |

The commands, for anyone re-running them:

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I compat -DROCMLITE_CONV_HOST \
    tests/conv_check.cpp -o /tmp/conv_check && /tmp/conv_check
g++ -std=c++17 -fsyntax-only -I compat tests/device_syntax_check.cpp   # the device half parses
./tests/run_tests.sh                                                  # 186 tests, 11 skipped
```

`device_syntax_check.cpp` exists because everything in the device block is preprocessed away on the
host: it defines just enough HIP to *parse* the kernels, so a typo there fails here instead of on
the first real build. It found one immediately (a `float*` initialised from the fp16 staging
buffer).

The **adjoint identity** is the strongest check here: `<dy, conv(x,w)>` must equal
`<dgrad(dy,w), x>` and `<wgrad(x,dy), w>` for arbitrary `x` and `dy`. It is exact to rounding, needs
no step size, and cannot be satisfied by accident — it is the statement that the three passes
differentiate the same function. It runs at stride 1 and 2, NCHW and NHWC.

Writing the grouped cases was also the way a real bug surfaced: the filter index was computed from
the *local* channel within the group instead of the global one, so `groups = 2` read the wrong
filter slice and returned plausible-looking numbers. The reference caught it; nothing else would
have.

## What each target can do with it

`tools/arch_caps.py --target gfx803 --conv` states this per arch, from the verified capability
table:

| | gfx803 (Polaris, GCN4) | gfx1031 (Navi 22, RDNA2) |
| --- | --- | --- |
| inner product | **scalar `v_mac_f32` only** — no `v_dot4`, no packed fp16, no `v_dot2` | `v_dot4_i32_i8` for int8; `v_dot2_f32_f16` for fp16 |
| int8 packing | no dot instruction, so packing is moot | NHWC + `C/groups % 4 == 0` → one 32-bit load per dot |
| byte packing | SDWA reads the gather's bytes in place | SDWA, same |
| cross-lane sums | DPP | DPP |
| wavefront | 64 lanes → two output rows per lane on a 64-row tile | 32 lanes → one row per lane, two waves |
| matrix cores | none, and GEMM-only where they exist | none |

The GCN3 ISA reference (revision 1.1, August 2016) is the primary source for three of those rows:
`V_MAC_F32` is `D.f = S0.f * S1.f + D.f` (its instruction listing), SDWA is defined as "Sub Dword
Addressing allows access to bytes and words" of a register (section 1), and the LDS is "64 kB" per
CU (section 2.3.1 — the budget `rllConvLdsBytes` is written against).

That document is **gfx8.0 (GCN3)**, and gfx803 is gfx8.1, so it corroborates the *absence* of every
`V_DOT*` instruction on the architecture family (the document has none) but does not by itself
define gfx8.1. The claim that gfx803 has no dot instructions rests on LLVM's feature gating, which
`docs/isa-dot-matrix.md` records separately. Stating which source proves which half is the point.

## Remaining limits, and why

- **Nothing here has run on a GPU.** The host checks prove the index arithmetic, the tiling
  partition and the adjointness; they prove nothing about the kernels compiling, their LDS
  footprint in a real occupancy calculation, or their speed. Gate 1.
- **The tile rules are arithmetic, not measurements.** M is much larger than N in real CNNs; that
  is why the N tile is trimmed and the M tile grows. Whether 128x64x16 on gfx803 beats 64x64x32 is
  a question for a stopwatch, and per the standing rule nothing is tuned before it is measured.
  The double-buffer table above is the picker's output, not a benchmark.
- **The fp16 *device* path emits no dot instruction from `conv.hpp`.** The header cannot include
  `hip_fp16`, so it computes the instruction's arithmetic and the runtime's `rllFdot2` is what emits
  `v_dot2_f32_f16`. Until gate 1, "one instruction per pair on gfx1031" is a statement about the
  source and the ISA, not about an executed kernel.
- **The gather is scalar.** `rllConvStage*` writes one element per thread: a 128-bit LDS store
  (four reduction steps at once) would cut the store count by four, and on gfx803 SDWA is the only
  way to read the gather's bytes without a shift. Neither is done, both are contained changes to
  the stage functions, and both need the GPU to say whether they help — a wider store also makes the
  bank-conflict pad ((`bk+1`)) insufficient, so it is not free.
