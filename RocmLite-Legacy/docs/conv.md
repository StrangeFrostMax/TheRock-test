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

## The launch path, and the bug it would have had

Until now the kernels were written, host-modelled, syntax-checked — and launched by nothing. A kernel
no path submits is not a feature. `runtime/conv_launch.{hpp,cpp}` is the missing path, and it is thin
on purpose: every decision it could get wrong is a pure function in the header, tested on the host.

| layer | where | what it decides | tested by |
| --- | --- | --- | --- |
| shape | `rllConvShape` | does the problem exist at all | every conv test |
| tile | `rllConvPickTile(wave, g, 2)` | which tile fits the LDS budget | `test_tiles` |
| plan | `rllConvPlanPass` | grid, block, shared bytes, refusals | `conv_plan_check.cpp` |
| wave | `rllConvWaveFromArch` | wave64 or wave32, from the device's own name | `conv_plan_check.cpp` |
| launch | `convForward` / `convF16` / `convDgrad` / `convWgrad` | queries the device, launches, counts | `gate2_conv` (needs a GPU) |

The kernels now **take** the shape and the tile as arguments. That is not tidiness: the first version
called `rllConvPickTile(32, g, 2)` inside every kernel, hard-coding wave32. A launcher that read
`gfx803` and picked the wave64 tile would have sized the grid for 128-row blocks while each kernel
walked 64-row tiles — wrong numbers, no error, unavailable to every host test. One plan, computed
once, handed to both, and a static test that refuses a kernel which recomputes its own tile.

The refusals are part of the contract. A null operand, a problem that does not make sense, a tile
whose two buffers exceed the device's LDS, an unknown `gcnArchName`, or a launch that reports an
error: all of them return `false` with nothing launched and nothing written, because a clean refusal
beats a wrong number. The plan records *why* it refused (`plan->reject`), and every refusal is
counted, so a silent decline cannot hide.

Nothing in the path allocates, synchronises or copies — the same capture contract as the GEMM
fallback, enforced by the same static test — so a launch is recordable into a HIP graph.

### The two bugs the plan was written to stop, and the tests that now stop them

Both were found by writing the plan, and neither could be seen by a test that only checked the
code against itself — so both now have a test that has been *shown to fail* on the version that
shipped.

**The wave table.** `rllConvWaveFromArch` read `gfx803` as major `80` (`(buf[3]-'0')*10 + buf[4]-'0'`),
so Polaris — this project's main target — classified as *unknown* and every convolution launch on it
returned a clean `false`. `tests/test_wave_table.py` compiles the parser and compares it with
`tools/arch_caps.py` for every modelled target, then splices the old body back into a copy of the
header and requires the comparison to fail. A hand-written table inside the C++ test would not have
caught the original, because it would have encoded the same reading of the names.

**The tile divergence.** Each kernel picked its own tile (`rllConvPickTile(32, g, 2)`), so the
launcher's grid could be sized for a wave64 tile while the kernel walked a wave32 one.
`conv_tile_divergence_problems()` in `tests/test_kernel_static.py` is the mechanical rule — the
kernel must take the tile, must not recompute it, and must derive its base from `t.bm`/`t.bn` — and
`test_the_rule_catches_the_bug_that_shipped` mutates the header three ways to prove the rule fires.

While writing that rule a third defect surfaced: `extract_function(conv, f"void {kernel}(")` searched
for `void rllConvKernel((` and returned the empty string, so an `assertNotIn` over it could never
fail. That is why there is now a test that the extractor returns a real body — a vacuous guard is
worse than no guard, because it reports green.

**The grid arithmetic.** `tests/test_plan_mutation.py` breaks the plan four ways (each a truncating
division instead of rounding up) and requires `conv_plan_check` to fail on every one. That is also
why `conv_plan_check`'s shapes are deliberately awkward — 6160 pixels, 100 channels — instead of
the round numbers that would let a truncating grid pass by luck.

**Not done:** it has never been compiled by hipcc or run on a device. Gate 0 compiles it, gate 2
runs it. What exists today is the plan arithmetic proven on the host, the argument lists
type-checked through a stub HIP API, the *kernel bodies* executed on the host through the same stub
(the section below), and a gate runner that will call it.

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
| plan | 111 checks: grid coverage per axis **and per element** (every output written exactly once), the shared-byte request, every refusal path, and the wave table per target |
| mutations | the wave parser and the plan arithmetic, each broken on purpose and required to fail |
| inner loop | the register-blocked tile MAC and the fp16 pair MAC — the functions the kernel calls — each against a direct sum, with an odd K tile so the unpaired tail step runs |
| mutations | transposed filter (with padding exchanged so the shape holds), clamped border, ignored dilation, rotated bias |

The commands, for anyone re-running them:

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I compat -DROCMLITE_CONV_HOST \
    tests/conv_check.cpp -o /tmp/conv_check && /tmp/conv_check
g++ -std=c++17 -fsyntax-only -I tests/hip_stub -I compat tests/device_syntax_check.cpp
g++ -std=c++17 -fsyntax-only -D__HIPCC__ -DRLL_CONV_LAUNCH_HOST_CHECK \
    -I tests/hip_stub -I compat -I runtime runtime/conv_launch.cpp     # launch path parses
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I compat tests/conv_plan_check.cpp -o /tmp/plan
g++ -std=c++17 -O2 -Wall -Wextra -Werror -DRLL_HIP_EMULATE -D__HIPCC__ \
    -I tests/hip_stub -I compat tests/kernel_emul_check.cpp -o /tmp/emul -pthread && /tmp/emul
./tests/run_tests.sh                                                  # 214 tests
./verify/gate2_conv.sh                                                # needs hipcc + a device
```

`device_syntax_check.cpp` exists because everything in the device block is preprocessed away on the
host: with `tests/hip_stub` on the include path it parses the kernels, so a typo there fails here
instead of on the first real build. It found one immediately (a `float*` initialised from the fp16
staging buffer). The same stub type-checks the launch path, with the launch macro expanding to a
plain call: an argument list that no longer matches a kernel's signature is a compile error, which
is the one defect in that file a GPU would otherwise have to find.

The **adjoint identity** is the strongest check here: `<dy, conv(x,w)>` must equal
`<dgrad(dy,w), x>` and `<wgrad(x,dy), w>` for arbitrary `x` and `dy`. It is exact to rounding, needs
no step size, and cannot be satisfied by accident — it is the statement that the three passes
differentiate the same function. It runs at stride 1 and 2, NCHW and NHWC.

Writing the grouped cases was also the way a real bug surfaced: the filter index was computed from
the *local* channel within the group instead of the global one, so `groups = 2` read the wrong
filter slice and returned plausible-looking numbers. The reference caught it; nothing else would
have.

## The kernels execute on the host — 144 checks, and not on a GPU

Everything above checks the kernels' *decisions*. `tests/kernel_emul_check.cpp` runs the kernels.
`tests/hip_stub` gains an emulation mode (`-DRLL_HIP_EMULATE`): `blockIdx` and `threadIdx` become
`thread_local` variables, `__syncthreads()` arrives on a counting barrier (mutex + condition
variable, since the repository builds at `-std=c++17` and `std::barrier` is C++20), and `lds` is two
flat 64 kB buffers. One `std::thread` per lane, a barrier per block, and the **literal** kernel
bodies -- not a transcription of them, which would test the transcription.

| pass | cases |
| --- | --- |
| forward | 3x3 pad 1, stride 2, 1x1, groups=2, depthwise, 3x5 filter, two images at 17x17, NHWC 3x3, NHWC depthwise, 100 output channels (two column blocks, so a non-zero column base and a partial tail), 5 channels / 3 filters -- each at wave32 **and** wave64 |
| forward, epilogue | bias + ReLU on a grouped layer and on an ungrouped one: the bias index is the global output channel, which only a grouped case can tell apart from the within-group one |
| fp16 | the same kernel at 3x3 and at groups=2, against the decoded operands in double |
| dgrad | stride 1, stride 2, groups=2 at wave64, NHWC, NHWC with groups=2 |
| wgrad | stride 1, stride 2, groups=2, NHWC, dilation 2, asymmetric pad+stride, depthwise stride 2, NHWC with two images |
| parameter coverage | `dilation 2`, `dilation 2, stride 2`, `pad 2x1`, `stride 2x1`, `stride 2x1, dilation 1x3, 3x5 filter`, `one channel in, one out`, `NHWC depthwise stride 2` -- forwards; dilation, asymmetric pad+stride, stride 3, depthwise stride 2, NHWC batch for dgrad and wgrad |
| the case list itself | fifteen checks that each knob of `Conv2dParams` is exercised by a case that *executed*: both layouts, batch > 1, grouped, depthwise, strided, asymmetric stride, dilated, asymmetric dilation, asymmetric padding, padded, unpadded, non-square filter, k > 64, C != K |

The references are written from the definition of a convolution in `double`, and a test asserts that
they call none of `rllConvInputIndex`, `rllConvOutIndex`, `rllConvFilterIndex`,
`rllConvFilterNchwToNhwc`, `rllConvShape` or `rllConvForward`. That is not decoration: the first
version of this harness reported five kernel failures -- all NHWC -- that were its own, because the
comparison walked element *i* of a reference ordered `(b, k, p, q)` against a kernel output ordered
`(b, p, q, k)`. Comparing two arrays by position is only meaningful if they are ordered the same
way, and the harness now writes its reference where the kernel writes, computed from the layout
rule rather than from the header's opinion of it.

**A case that does not run is not a pass.** Both ways a case could vanish silently are now failures:
a shape the header rejects, and a plan the picker refuses. That guard found three broken fixtures of
mine on its first run -- a "depthwise" fp16 case with `C = 4, K = 8` (not depthwise, so rejected), a
3x5 filter dilated 3x in width on a 9-wide input (needs 13 columns), and a dilation case that had
been written with dilation 1 -- which had each been listed as coverage while never reaching a kernel.
The fifteen coverage checks below the case list are the general form of the same lesson.

Each run also fills the whole stub LDS buffer with `1e30` first, which does two jobs. It fails the
run if anything past the requested size changed -- at `plan.shared` for the fp32 kernels and at
`plan.shared16` for the fp16 one; on hardware a kernel that indexed past its dynamic LDS would
scribble on the next resident block's memory, silently. And it makes an operand that was never
staged a number far outside the tolerance, instead of a rounding-sized one.

What that second job cannot see is worth stating, because it was measured rather than assumed: a slot
the stage forgot to *zero* is multiplied by whatever sits in the other tile, and for the K-tail that
partner is a zero the B staging did write -- `1e30 * 0` is still zero. Skipping the A store for
out-of-range elements changes no result in this harness. Skipping the last staged element, whose B
partner is nonzero, fails every affected case with a difference near `1e30`. No poison value closes
the first hole.

The comparison is NaN-safe for the same reason: `std::max(worst, NaN)` returns `worst`, so a kernel
that produced a NaN would have reported a perfect score. Anything non-finite is now an infinite
difference.

**A defect this found.** The fp16 launch was passing `plan.shared` to the driver -- the fp32 byte
count -- while the fp16 kernel stages *halves* into the same index arithmetic, so every fp16 block
reserved twice the LDS it touched. Nothing computes differently, which is why no numeric test could
ever have seen it: it is resident blocks given away for nothing, and on a device with a 32 kB budget
it would also have shrunk the tile the picker chose. The plan now carries `shared16 =
rllConvLdsBytes(t, 2, 2)`, the launcher sends it, `conv_plan_check.cpp` checks it is exactly half,
and a static test pins the fp16 launch to it.

**What the assertions are worth.** Five mutations are applied to a copy of `compat/rocmlite/` and
the run must then fail: `bias[ko]` instead of `bias[grp * k_per_group + ko]` (exactly one check
fails, the grouped epilogue case), the barrier between the two buffers removed (18 numeric
failures), one float staged past the requested LDS (every `LDS overrun` check fails), a
deliberately halved fp16 request in the checker itself (the fp16 overrun checks fail), and the A
staging loop stopped one element short (the cases that reach that element fail at ~`1e30`). The schedule
also runs clean under ThreadSanitizer, and with the barrier removed ThreadSanitizer reports four data
races -- so the "no thread touches a buffer another is using" claim is a measurement, not a reading.

**What this is not.** No wavefront, so no lane-order dependency is exercised; no LDS banks, so a
conflict is invisible; no instruction scheduler; the barrier is stronger than hardware's, so a race
only a wavefront could lose will not appear. It proves the kernels compute the right numbers for
these shapes, stay inside the LDS they asked for, and hand their buffers over without a race. It
says nothing about whether they compile under hipcc, fit a real occupancy calculation, or are fast.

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
- **The launch path has never been compiled by hipcc.** `runtime/conv_launch.cpp` is
  type-checked against a stub HIP API and its plan arithmetic is tested, but gate 0 is what proves
  it builds against the real headers and gate 2 is what proves a launch produces the right numbers.
  Until then the honest description is "the path exists and its decisions are tested", not "the
  convolution runs".
- **The fp16 *device* path emits no dot instruction from `conv.hpp`.** The header cannot include
  `hip_fp16`, so it computes the instruction's arithmetic and the runtime's `rllFdot2` is what emits
  `v_dot2_f32_f16`. Until gate 1, "one instruction per pair on gfx1031" is a statement about the
  source and the ISA, not about an executed kernel.
- **The emulated run is not a device run.** `tests/kernel_emul_check.cpp` executes the kernel
  bodies with one host thread per lane, which is why the numbers above are evidence -- but a
  wavefront is not 64 independent threads, LDS banks do not exist, and the barrier is stronger than
  the hardware's. A dependency that only a wavefront could lose would pass here. Gate 1.
- **The fp16 path plans with the fp32 element size.** `rllConvPickTile` prices a tile at four bytes
  per element, so an fp16 plan lands one tile smaller than its halved LDS footprint would allow.
  That is a performance question with no measurement behind it, so it stays conservative: correct,
  and knowingly leaving a bigger tile on the table until gate 1.
- **The gather is scalar.** `rllConvStage*` writes one element per thread: a 128-bit LDS store
  (four reduction steps at once) would cut the store count by four, and on gfx803 SDWA is the only
  way to read the gather's bytes without a shift. Neither is done, both are contained changes to
  the stage functions, and both need the GPU to say whether they help — a wider store also makes the
  bank-conflict pad ((`bk+1`)) insufficient, so it is not free.
