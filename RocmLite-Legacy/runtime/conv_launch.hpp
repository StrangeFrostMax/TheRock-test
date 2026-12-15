// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// RocmLite-Legacy: the HIP entry point for the convolution in `compat/rocmlite/conv.hpp`.
//
// Why this file exists at all: the kernels were written, host-modelled and syntax-checked, and
// nothing submitted them. A kernel that no path launches is not a feature -- it is a claim waiting
// for a bug report. This is the missing launch path, and it is deliberately thin, because every
// decision it could get wrong is a pure function in the header and is tested on the host:
//
//   rllConvShape          does this problem make sense at all
//   rllConvPickTile       which tile, given the wave size and the LDS budget
//   rllConvPlanPass       grid, block, shared bytes, and the refusal cases
//   rllConvWaveFromArch   wave64 or wave32, from the device's own gcnArchName
//
// What is left here: query the device's LDS limit, build the plan, launch, and count. The kernels
// take `ConvGemmShape` and `ConvTile` as arguments, so the block you launch and the tile the kernel
// walks cannot disagree -- the first draft recomputed the tile inside each kernel, and a wave64
// launcher with a wave32 kernel would have produced wrong numbers with no error to notice.
//
// Contract, the same as `tryDispatch`:
//
//   true  -> a kernel was launched on `stream` (its completion is the stream's business).
//   false -> nothing was launched and no memory was written. A clean refusal beats a wrong number.
//
// Nothing here allocates, synchronises, or copies. That is not decoration: it is what makes the
// launch recordable into a HIP graph (docs/graphs.md), and it is enforced statically.
//
// Not compiled in the authoring environment (no hipcc, no ROCm). Gate 0 compiles it; gate 1 runs
// it. `tests/test_kernel_static.py` and the `-fsyntax-only` check over a stub HIP API are what keep
// it honest until then.

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>

#include <rocmlite/conv.hpp>

namespace rocmlite_runtime {

// The convolution's own vocabulary lives in `rocmlite::`; pulling the four names in keeps the
// signatures below readable without hiding which header they come from.
using rocmlite::Conv2dParams;
using rocmlite::ConvLaunchPlan;
using rocmlite::ConvPass;

struct ConvStats
{
    unsigned long long launched = 0;  ///< kernels launched
    unsigned long long rejected = 0;  ///< plans refused (invalid shape, LDS, unknown arch, launch error)
    unsigned long long captured = 0;  ///< launches submitted inside a stream capture
};

ConvStats convStats();
void      convResetStats();

/// `y = conv(x, w) + bias`, then ReLU if `relu`. `bias` may be null; `filter` is in the layout the
/// params select (KCRS for NCHW, KRSC for NHWC -- `rllConvFilterNchwToNhwc` converts).
bool convForward(const Conv2dParams&     p,
                 const float*            in,
                 const float*            filter,
                 const float*            bias,
                 float*                  out,
                 int                     relu,
                 hipStream_t             stream);

/// The same convolution with fp16 operands and an fp32 accumulator. The arithmetic is
/// `rllConvDot2F16` -- one `v_dot2_f32_f16` per pair on gfx1031, two `v_mac_f32` on gfx803.
bool convForwardF16(const Conv2dParams&    p,
                    const unsigned short*  in16,
                    const unsigned short*  filter16,
                    const float*           bias,
                    float*                 out,
                    int                    relu,
                    hipStream_t            stream);

/// `dx = conv_transpose(dy, w)`. No bias and no activation: this is the gradient of the input.
bool convDgrad(const Conv2dParams& p,
               const float*        dy,
               const float*        filter,
               float*              dx,
               hipStream_t         stream);

/// `dw[k][c][r][s] = sum_{n,p,q} dy * x`.
bool convWgrad(const Conv2dParams& p,
               const float*        x,
               const float*        dy,
               float*              dw,
               hipStream_t         stream);

/// The weak points, exposed so a caller (and a test) can see what the launcher decided without
/// launching anything. Both are queries, not guesses: `convWaveForDevice` reads the device's
/// `gcnArchName`, `convMaxSharedForDevice` reads hipDeviceAttributeMaxSharedMemoryPerBlock and
/// clears the sticky error if the query fails.
int         convWaveForDevice(int device);
std::size_t convMaxSharedForDevice(int device);

}  // namespace rocmlite_runtime
