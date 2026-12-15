# Convolution without MIOpen

MIOpen does not support either of this project's targets at 10.4: its GPU databases start at
gfx900, so **gfx803 has no convolution** there, and there is no gfx1031 database either. The
upstream answers are a matrix-core path (which these parts do not have) or a hand-tuned assembly
kernel per arch (which does not exist for them). So the convolution here is a kernel:
`compat/rocmlite/conv.hpp`, an **implicit GEMM** over the tiling the GEMM fallback already uses.

## Why implicit, and what it costs

The obvious way to make a convolution look like a GEMM is to materialise `im2col` first. For one
224x224x64 feature map with a 3x3 filter that expansion is **110 MiB per image** — nine times the
12 MiB input — written and then read back nine times, to feed a GEMM whose inner loop was going to
read the same values from cache anyway.

Implicit GEMM never builds it. The K-loop indexes `(m, kk)` to `(n, c, r, s)` and then to a source
pixel:

```
m  -> (b, p, q)            m = b*P*Q + p*Q + q
kk -> (c, r, s)            kk = c*R*S + r*S + s        (KCRS filter order)
ih = p*stride_h - pad_h + r*dil_h
iw = q*stride_w - pad_w + s*dil_w
A[m][kk] = ih,iw inside the input ? input[b][c][ih][iw] : 0
B[kk][ko] = filter[ko][c][r][s]
```

so the only memory the convolution adds is the LDS tile the GEMM path already stages. The price is
index arithmetic per gathered element, which is why the gather is written once and called from both
the host test and the kernel.

## Shapes

| | M | N | K (per group) |
| --- | --- | --- | --- |
| implicit GEMM | `batch * P * Q` | `K` output channels | `(C/groups) * R * S` |

`P = (H + 2*pad_h - ((R-1)*dil_h + 1)) / stride_h + 1`, likewise for `Q`. `rllConvShape()` computes
both and **refuses** parameters that cannot describe a convolution (groups that do not divide both C
and K, a zero dimension, a filter larger than the padded input) rather than computing something
plausible — a silent `P = 0` convolution returns an empty tensor and looks like success.

## Verified on the host — 58 checks

`tests/conv_check.cpp` compares every variant against a **direct convolution in double**, six loops,
written independently of the header's index helpers, so agreement is evidence about the gather and
not two copies of one bug agreeing.

| case | what it pins |
| --- | --- |
| 1x1, 3x3 pad 1, 3x3 stride 2 | the ordinary forward cases |
| 3x3 dilation 2, pad 2 | taps that skip pixels |
| 3x5, 1x7, 7x1 filters | `r` and `s` are not interchangeable, and are not square |
| C = 5, C*R*S = 6 | channel counts that are not multiples of four |
| batch 2 | the pixel decode spans images |
| groups = 2, depthwise (groups = C = K) | the filter slice is per group |
| bias, bias+ReLU, ReLU | epilogue, with the bias on the **channel** axis |
| 1x1x1x1 | the smallest legal shape |

and five mutations, each of which must *change the answer* or the test proves nothing:

- a transposed filter (`KCSR` read as `KCRS`) — differs whenever `R != S`;
- a **clamped** border instead of zero padding — the classic silent convolution bug;
- ignored dilation;
- the bias rotated (the wrong-axis failure the GEMM fallback had: indexed by row, not channel);
- shape predicates: an int8 reduction of 4 and 12 is a legal dot4, 6 is refused.

The suite also runs under ASan+UBSan. That is not decoration: the gather reads caller memory at
computed offsets, and a wrong offset still returns a number, so the sanitizer is the only thing that
sees it.

## What each target can do with it

`tools/arch_caps.py --conv` answers this per arch, from the verified capability table:

| | gfx803 (Polaris, GCN4) | gfx1031 (Navi 22, RDNA2) |
| --- | --- | --- |
| inner product | **scalar `v_mac_f32` only** — no `v_dot4`, no packed fp16, no `v_dot2` | `v_dot4_i32_i8` for int8; `v_dot2_f32_f16` for fp16 |
| byte packing | SDWA reads the gather's bytes in place | SDWA, same |
| cross-lane sums | DPP | DPP |
| wavefront | 64 lanes → two output rows per lane on a 64-row tile | 32 lanes → one row per lane, two waves |
| matrix cores | none, and GEMM-only where they exist | none |

That table is the "hack the silicon" part, and it is also where a claim can go wrong. The plan had a
real bug while this was being written: `dot2_f16` is a tri-state string (`yes`/`no`/`unverified`)
and a non-empty string is truthy, so **gfx803 advertised `v_dot2_f32_f16`** — an instruction the
part does not have. `tests/test_conv_plan.py` now checks the generic form of that mistake: no
plan may mention an instruction the capability table denies.

## Honest limits

- **Nothing here has run on a GPU.** The host checks prove the index arithmetic and the epilogue;
  they prove nothing about the kernel compiling, its LDS footprint, or its speed. Gate 1.
- **The int8 convolution buys less than the int8 GEMM.** `v_dot4_i32_i8` wants four factors packed
  in one dword. In a GEMM those are four consecutive bytes of a row. Here they are four *gathered*
  values: with a 3x3 filter and S = 3, three taps of one channel plus one of the next — four loads
  and three shifts. So the win is memory and bandwidth, not instruction count, unless the filter is
  1xN with N ≥ 4. That is a measurement, not a claim.
- **No NHWC.** NCHW is what the frameworks hand MIOpen and cuDNN on these targets, and adding a
  second layout doubles the index cases to verify for a path nothing here calls. Layout conversion
  belongs to the caller.
- **No backward pass.** `dgrad`/`wgrad` are the same machinery with the gather transposed; they are
  not written, and the tile code above is not obviously the right starting point for `wgrad`
  (which is a large-K reduction, not a large-M one).
- **No tiling tune.** 64x64x16 with 4x4 per-thread accumulators is the GEMM fallback's tile; a
  convolution wants a different M:N:K balance (M is huge, K = C*R*S is moderate). Tuning waits for
  a GPU, per the standing rule that nothing is optimised before it is measured.

## Graph capture

The kernel allocates nothing and touches no stream state, so it is recordable. Unlike the attention
kernel it *does* use LDS and two `__syncthreads()` — that is staging inside a kernel, not a
synchronisation between stream operations, and capture does not see it. `docs/graphs.md` records the
convolution path as capturable for the same reason the GEMM fallback is.
