// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// RocmLite-Legacy: convolution without MIOpen, for targets with no matrix cores
// (gfx1031 / Navi 22, RDNA2, wave32; gfx803 / Polaris, GCN4, wave64).
//
// Why this exists
// ---------------
// MIOpen does not support gfx803 at 10.4 (its database starts at gfx900) and has no gfx1031
// database either, so on both targets a convolution has no library to fall back to. Upstream's
// answer on the remaining arches is a matrix-core path (absent here) or assembly generated per
// arch (which does not exist for these parts), so the convolution is a kernel: implicit GEMM over
// output tiles.
//
// Implicit GEMM means the input is never expanded. A 3x3 convolution of a 224x224x64 map as an
// explicit im2col matrix is 110 MiB per image, written and then re-read nine times, to feed a GEMM
// that was going to read the same values from cache anyway. Here (m, kk) is decoded to (n, c, r, s)
// inside the K-loop, so the only memory added is the LDS tile.
//
// Three passes, not one
// ---------------------
//   * forward  y = conv(x, w)                 -- M = N*P*Q pixels, N = K channels, K = C*R*S
//   * dgrad    dx = conv_transpose(dy, w)     -- M = N*H*W pixels, N = C, K = K*R*S
//   * wgrad    dw = correlation(x, dy)        -- M = K, N = C*R*S, K = N*P*Q
// All three are the same tiling with a different gather, which is why they share the staging code
// and the tile chooser. A convolution that cannot train is a demo, not a convolution.
//
// Two layouts, and why the second one matters
// -------------------------------------------
// NCHW (filter KCRS) is what frameworks hand MIOpen on these targets. NHWC (filter KRSC) is here
// because it changes what the int8 path can do: with the channel innermost in memory, four
// consecutive reduction steps -- and four consecutive filter taps -- are four *contiguous bytes*,
// so `v_dot4_i32_i8` packs them from one 32-bit load. In NCHW four consecutive channels are H*W
// apart, so an int8 convolution has to shift and mask four separate loads and the dot instruction
// buys memory traffic rather than instructions. That is the whole argument for NHWC here, and
// `rllConvInt8PacksNatively()` is the predicate that states it.
//
// Numerics: fp32 accumulate, scalar MACs, fp32 or int8 operands. No fp16 factor path yet (it is the
// same loop with `v_dot2_f32_f16` where the ISA has it; see docs/conv.md for why it waits).
//
// Graph capture: the kernels allocate nothing and touch no stream state. They stage LDS and call
// `__syncthreads()`, which is inside a kernel and invisible to capture.
//
// Verified on the host: `tests/conv_check.cpp`, including dgrad/wgrad against *finite differences
// of the forward pass* -- an oracle that shares no algebra with the transposed gather.

#pragma once

#include "numeric.hpp"  // fp16_to_float: the factor path decodes halves on ISA that cannot multiply them

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define RLL_CONV_DEVICE __device__ __forceinline__
#else
#define RLL_CONV_DEVICE inline
#endif

//: The tiled algorithms below hold a whole output tile in one thread's locals: right for a
//: reference, wrong for a kernel, which has its own per-thread register tile.
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
#define RLL_CONV_HOST_ALGORITHM 1
#endif
#if defined(ROCMLITE_CONV_HOST)
#define RLL_CONV_HOST_ALGORITHM 1
#endif

namespace rocmlite {

/// Memory order of the feature maps. The filter follows the data: KCRS for NCHW, KRSC for NHWC.
enum class ConvLayout : int
{
    nchw = 0,
    nhwc = 1,
};

struct Conv2dParams
{
    int n = 0;  ///< batch
    int c = 0;  ///< input channels
    int h = 0;  ///< input height
    int w = 0;  ///< input width
    int k = 0;  ///< output channels
    int r = 0;  ///< filter height
    int s = 0;  ///< filter width
    int pad_h = 0;
    int pad_w = 0;
    int stride_h = 1;
    int stride_w = 1;
    int dil_h = 1;
    int dil_w = 1;
    int groups = 1;
    ConvLayout layout = ConvLayout::nchw;
};

/// A tile: rows x columns of the output, a reduction step, and the fixed 16x16 thread grid.
struct ConvTile
{
    int bm = 64;
    int bn = 64;
    int bk = 16;
    int tm = 4;  ///< per-thread rows   (bm / 16)
    int tn = 4;  ///< per-thread columns (bn / 16)
};

struct ConvGemmShape
{
    int m = 0;
    int n = 0;
    int k = 0;
    int p = 0;
    int q = 0;
    int c_per_group = 0;
    int k_per_group = 0;
};

RLL_CONV_DEVICE bool rllConvShape(const Conv2dParams& p, ConvGemmShape* out)
{
    if(out == nullptr)
        return false;
    if(p.n <= 0 || p.c <= 0 || p.h <= 0 || p.w <= 0 || p.k <= 0 || p.r <= 0 || p.s <= 0)
        return false;
    if(p.groups <= 0 || p.c % p.groups != 0 || p.k % p.groups != 0)
        return false;
    if(p.stride_h <= 0 || p.stride_w <= 0 || p.dil_h <= 0 || p.dil_w <= 0)
        return false;
    const int eff_h = (p.r - 1) * p.dil_h + 1;
    const int eff_w = (p.s - 1) * p.dil_w + 1;
    const int num_h = p.h + 2 * p.pad_h - eff_h;
    const int num_w = p.w + 2 * p.pad_w - eff_w;
    if(num_h < 0 || num_w < 0)
        return false;
    ConvGemmShape g;
    g.p = num_h / p.stride_h + 1;
    g.q = num_w / p.stride_w + 1;
    g.m = p.n * g.p * g.q;
    g.n = p.k;
    g.c_per_group = p.c / p.groups;
    g.k_per_group = p.k / p.groups;
    g.k = g.c_per_group * p.r * p.s;
    *out = g;
    return true;
}

// ------------------------------------------------------------------------------------------------
// Index arithmetic. Every function here is layout-aware, and every one of them is used by both the
// host reference path and the kernel, so a layout cannot be right in one and wrong in the other.
// ------------------------------------------------------------------------------------------------

/// Decode an output pixel index into (batch, p, q) for a map of `rows x cols` pixels.
RLL_CONV_DEVICE void rllConvPixelOf(int m, int rows, int cols, int* b, int* pi, int* qi)
{
    const int per_image = rows * cols;
    *b = m / per_image;
    const int rem = m - *b * per_image;
    *pi = rem / cols;
    *qi = rem - *pi * cols;
}

/// Decode a reduction index.
///
/// NCHW: kk = ci*R*S + ri*S + si  -- the filter is KCRS, contiguous along s.
/// NHWC: kk = (ri*S + si)*Cg + ci -- the filter is KRSC, contiguous along c, so the *innermost*
///       dimension of memory is the innermost dimension of the reduction. This is what makes an
///       int8 dot4 read four operands with one load instead of four.
RLL_CONV_DEVICE void rllConvReduction(const Conv2dParams& p, int kk, int* ci, int* ri, int* si)
{
    if(p.layout == ConvLayout::nchw)
    {
        const int rs  = p.r * p.s;
        *ci           = kk / rs;
        const int rem = kk - *ci * rs;
        *ri           = rem / p.s;
        *si           = rem - *ri * p.s;
    }
    else
    {
        const int cg  = p.c / p.groups;
        *ci           = kk % cg;
        const int rem = kk / cg;
        *ri           = rem / p.s;
        *si           = rem - *ri * p.s;
    }
}

/// Source index of an input element, or -1 when it lies in the zero padding.
RLL_CONV_DEVICE std::int64_t rllConvInputIndex(const Conv2dParams& p, int b, int ch, int ih, int iw)
{
    if(ih < 0 || ih >= p.h || iw < 0 || iw >= p.w)
        return -1;
    if(p.layout == ConvLayout::nchw)
        return ((static_cast<std::int64_t>(b) * p.c + ch) * p.h + ih) * p.w + iw;
    return ((static_cast<std::int64_t>(b) * p.h + ih) * p.w + iw) * p.c + ch;
}

/// The tap position for filter element (ri, si) at output pixel (pi, qi).
RLL_CONV_DEVICE void rllConvTap(const Conv2dParams& p, int pi, int qi, int ri, int si, int* ih,
                                int* iw)
{
    *ih = pi * p.stride_h - p.pad_h + ri * p.dil_h;
    *iw = qi * p.stride_w - p.pad_w + si * p.dil_w;
}

/// Filter index: NCHW is KCRS, NHWC is KRSC.
RLL_CONV_DEVICE std::int64_t rllConvFilterIndex(const Conv2dParams& p, int cg, int ko, int ci,
                                                int ri, int si)
{
    if(p.layout == ConvLayout::nchw)
        return ((static_cast<std::int64_t>(ko) * cg + ci) * p.r + ri) * p.s + si;
    return ((static_cast<std::int64_t>(ko) * p.r + ri) * p.s + si) * cg + ci;
}

/// Output index: NCHW is NKPQ, NHWC is NPQK.
RLL_CONV_DEVICE std::int64_t rllConvOutIndex(const Conv2dParams& p, const ConvGemmShape& g, int b,
                                             int ko, int pi, int qi)
{
    if(p.layout == ConvLayout::nchw)
        return ((static_cast<std::int64_t>(b) * p.k + ko) * g.p + pi) * g.q + qi;
    return ((static_cast<std::int64_t>(b) * g.p + pi) * g.q + qi) * p.k + ko;
}

/// Can four int8 operands be fetched with one 32-bit load?
///
/// Only when the channel is the innermost dimension *and* there are at least four of them: NHWC
/// with C/groups a multiple of 4. In NCHW the four are H*W apart, so they are four loads and three
/// shifts; the dot still computes the right answer, it just stops being an instruction-count win.
/// Stating it as a predicate keeps the claim honest -- and testable without a GPU.
RLL_CONV_DEVICE bool rllConvInt8PacksNatively(const Conv2dParams& p)
{
    return p.layout == ConvLayout::nhwc && (p.c / p.groups) % 4 == 0;
}

/// Can the int8 path run at all? Four products per instruction need the reduction to be a multiple
/// of four; the caller owns the operands being int8.
RLL_CONV_DEVICE bool rllConvInt8Allowed(const ConvGemmShape& g)
{
    return g.k % 4 == 0;
}

// ------------------------------------------------------------------------------------------------
// Tile selection
//
// The GEMM fallback's 64x64x16 is not a convolution tile. A convolution's M (output pixels) is
// 10x-1000x its N (output channels), and its reduction C*R*S is neither tiny nor huge, so:
//
//   * the N tile is *trimmed* to the channel count -- a 64-wide N tile on a 32-channel layer is
//     half wasted work in every block, and on a 16-channel layer it is three quarters;
//   * the M tile grows on wave64 (gfx803), where a 64-lane wave already spans two output rows per
//     lane at bm = 64, and stays at 64 on wave32 (gfx1031) to keep the per-lane accumulator count
//     at 4x4 = 16 VGPRs;
//   * the K step doubles to 32 when the reduction is at least that deep, because the A tile is a
//     *gather*: every K step costs index arithmetic per element, so the loop overhead (barriers,
//     address setup) is worth amortising, while the B tile is a contiguous filter slice.
//
// All of it is a heuristic with arithmetic behind it and no measurement. Gate 1 tunes it; the host
// tests prove only that every choice computes the same convolution and that the LDS fits.
// ------------------------------------------------------------------------------------------------

RLL_CONV_DEVICE int rllConvLdsBytes(const ConvTile& t, int buffers = 1, int elemBytes = 4)
{
    // +1 per row is the bank-conflict pad the staging loops already use; `buffers` is 2 when the
    // kernel double-buffers (stage the next K tile while multiplying the current one).
    //
    // `elemBytes` exists because the fp16 kernel stages *halves* into the same index arithmetic
    // (`rllConvBufA16` offsets in unsigned shorts), so it needs half the bytes for the same tile.
    // Requesting the fp32 size there asked the driver for twice what the kernel touches, which on
    // hardware is a doubled LDS footprint for no data -- it costs resident blocks, not correctness.
    return (t.bm * (t.bk + 1) + t.bk * (t.bn + 1)) * elemBytes * buffers;
}

/// LDS per CU. Both targets have 64 kB (GCN3 ISA 1.1 rev 1.1 section 2.3.1, "LDS 64 kB"; RDNA2 is
/// the same). Constants, not macros: the launcher and the tests refer to them by name.
constexpr int RLL_CONV_LDS_PER_CU = 65536;

/// Budget per block: half of the CU's LDS, so two blocks stay resident. Asking for more would leave
/// one block per CU and halve the occupancy a convolution needs to hide its gather.
constexpr int RLL_CONV_LDS_BUDGET = RLL_CONV_LDS_PER_CU / 2;

RLL_CONV_DEVICE ConvTile rllConvPickTile(int wave, const ConvGemmShape& g, int buffers = 2)
{
    ConvTile t;
    t.bn = 64;
    while(t.bn > 16 && t.bn / 2 >= g.k_per_group)
        t.bn /= 2;
    if(t.bn < 16)
        t.bn = 16;

    t.bm = (wave >= 64) ? 128 : 64;
    t.bk = (g.k >= 32) ? 32 : 16;

    // Shrink until the (possibly doubled) staged tiles fit the budget. The K step goes first, not
    // the M tile: every block re-gathers its own A tile, so halving bm doubles both the gathered
    // bytes and the filter traffic, while halving bk only costs another loop iteration -- and with
    // the next tile already staged that iteration's barrier is the only addition. (Shrinking bm
    // first was measurably the wrong reference point: at C=K=64, 3x3 it turned a double-buffered
    // 128x64x32 into 32x64x32 instead of 128x64x16.)
    while(rllConvLdsBytes(t, buffers) > RLL_CONV_LDS_BUDGET)
    {
        if(t.bk > 16)
            t.bk = 16;
        else if(t.bm > 32)
            t.bm /= 2;
        else
            break;
    }
    t.tm = t.bm / 16;
    t.tn = t.bn / 16;
    return t;
}

/// Wave size implied by a `gcnArchName`. Pure string logic, so the tests can check every modelled
/// target against the capability table instead of trusting two copies of the same table.
///
/// gfx8xx and gfx9xx are wave64 (Polaris, Vega, CDNA); gfx10xx and later are wave32. A suffix
/// (`:sramecc+`, `:xnack-`) is stripped first -- hipGetDeviceProperties returns the decorated name,
/// and comparing it un-stripped is why some codegen paths silently miss their arch. Returns 0 for
/// anything not modelled, which the launcher treats as "refuse", not "guess".
RLL_CONV_DEVICE int rllConvWaveFromArch(const char* arch)
{
    if(arch == nullptr)
        return 0;
    char buf[32];
    int  n = 0;
    for(; arch[n] != 0 && arch[n] != ':' && n < 31; ++n)
        buf[n] = arch[n];
    buf[n] = 0;
    if(n < 6 || buf[0] != 'g' || buf[1] != 'f' || buf[2] != 'x')
        return 0;
    // The length is part of the name: `gfx803` and `gfx90a` are six characters, `gfx1031` and
    // `gfx1201` seven. Without that check `gfx9999` -- a part that does not exist -- reads as a
    // wave64 Vega.
    if(n == 6 && (buf[3] == '8' || buf[3] == '9'))
        return 64;
    if(n == 7 && buf[3] == '1')
    {
        const int major = 10 + (buf[4] - '0');
        if(major >= 10 && major <= 12)
            return 32;
    }
    return 0;
}

// ------------------------------------------------------------------------------------------------
// The launch plan: what the host has to agree with the kernel about
//
// The kernels take the shape and the tile as *parameters* rather than recomputing them. That is not
// tidiness: a kernel that called `rllConvPickTile(32, g, 2)` internally would disagree with any
// launcher that picked a different wave size -- the grid sized for one tile, the kernel walking
// another: wrong answers, no error, and nothing in the host tests able to see it. One plan, computed
// once on the host, passed to both.
//
// The plan is a pure function of (params, wave, device LDS limit), which is why it can be tested on
// the host: `tests/conv_plan_check.cpp` checks that the grid covers every output element exactly
// once, that the shared-memory request is the one the tile needs, and that anything the device
// cannot hold is *refused* instead of launched.
// ------------------------------------------------------------------------------------------------

enum class ConvPass
{
    fwd,
    dgrad,
    wgrad
};

struct ConvLaunchPlan
{
    ConvGemmShape g{};
    ConvTile      t{};
    int           block  = 0;  ///< threads per block; the kernels are written for 256
    unsigned      gridX  = 0;  ///< fwd/dgrad: columns / bn;  wgrad: reduction width / bn
    unsigned      gridY  = 0;  ///< fwd/dgrad: rows / bm;     wgrad: output channels / bm
    unsigned      gridZ  = 0;  ///< groups
    std::size_t   shared = 0;  ///< dynamic LDS bytes, two buffers, fp32 stages
    std::size_t   shared16 = 0;  ///< the same tile with fp16 stages: half of `shared`
    int           wave   = 0;
    const char*   reject = nullptr;  ///< why the plan cannot be launched, or nullptr
};

/// Build the plan for one of the three passes. `maxShared` is the device's limit for a block
/// (hipDeviceAttributeMaxSharedMemoryPerBlock); pass RLL_CONV_LDS_PER_CU when it is unknown.
RLL_CONV_DEVICE bool rllConvPlanPass(const Conv2dParams& p, int wave, std::size_t maxShared,
                                     ConvPass pass, ConvLaunchPlan* plan)
{
    if(plan == nullptr)
        return false;
    *plan      = ConvLaunchPlan{};
    plan->wave = wave;

    if(!rllConvShape(p, &plan->g))
    {
        plan->reject = "conv: invalid problem (a dimension is not positive)";
        return false;
    }
    if(wave != 32 && wave != 64)
    {
        plan->reject = "conv: wave size must be 32 or 64";
        return false;
    }
    plan->t      = rllConvPickTile(wave, plan->g, 2);
    plan->block  = 256;
    plan->shared   = static_cast<std::size_t>(rllConvLdsBytes(plan->t, 2));
    plan->shared16 = static_cast<std::size_t>(rllConvLdsBytes(plan->t, 2, 2));
    if(plan->shared > maxShared)
    {
        // The fields above stay filled in on purpose: a rejection that reports *what* did not fit is
        // debuggable, and a caller that logged it would otherwise have nothing to log.
        plan->reject = "conv: the smallest tile with two buffers exceeds the device's LDS per block";
        return false;
    }

    const int mTotal   = p.n * plan->g.p * plan->g.q;      // fwd: output pixels
    const int inPixels = p.n * p.h * p.w;                   // dgrad: input pixels
    const int nWidth   = plan->g.c_per_group * p.r * p.s;   // wgrad: reduction over the filter
    switch(pass)
    {
    case ConvPass::fwd:
        plan->gridX = static_cast<unsigned>((plan->g.k_per_group + plan->t.bn - 1) / plan->t.bn);
        plan->gridY = static_cast<unsigned>((mTotal + plan->t.bm - 1) / plan->t.bm);
        break;
    case ConvPass::dgrad:
        plan->gridX = static_cast<unsigned>((plan->g.c_per_group + plan->t.bn - 1) / plan->t.bn);
        plan->gridY = static_cast<unsigned>((inPixels + plan->t.bm - 1) / plan->t.bm);
        break;
    case ConvPass::wgrad:
        plan->gridX = static_cast<unsigned>((nWidth + plan->t.bn - 1) / plan->t.bn);
        plan->gridY = static_cast<unsigned>((plan->g.k_per_group + plan->t.bm - 1) / plan->t.bm);
        break;
    }
    plan->gridZ = static_cast<unsigned>(p.groups);
    if(plan->gridX == 0 || plan->gridY == 0 || plan->gridZ == 0)
    {
        plan->reject = "conv: empty grid";
        return false;
    }
    if(plan->gridZ > 65535u || plan->gridX > 0x7FFFFFFFu || plan->gridY > 0x7FFFFFFFu)
    {
        plan->reject = "conv: grid dimension out of range";
        return false;
    }
    return true;
}

/// The arithmetic of `v_dot2_f32_f16`, as a function: two exact fp16 products summed into an fp32
/// accumulator. An fp16 product is exact in fp32 (11-bit significands), so this is what the
/// instruction computes, not an approximation of it -- which is why the host tests can demand close
/// agreement with a double reference *of the quantised operands* and a bounded agreement with the
/// convolution of the originals.
RLL_CONV_DEVICE float rllConvDot2F16(float a0, float a1, float b0, float b1)
{
    return a0 * b0 + a1 * b1;
}

/// LDS layout of one K tile: A[bm][bk+1] then B[bk][bn+1], doubled for the two buffers.
RLL_CONV_DEVICE float* rllConvBufA(float* base, const ConvTile& t, int buf)
{
    return base + static_cast<std::size_t>(buf) * t.bm * (t.bk + 1);
}
RLL_CONV_DEVICE float* rllConvBufB(float* base, const ConvTile& t, int buf)
{
    return base + 2 * static_cast<std::size_t>(t.bm) * (t.bk + 1)
           + static_cast<std::size_t>(buf) * t.bk * (t.bn + 1);
}

/// Same layout for fp16 staging: the halves are stored as they arrive, so a pair of reduction steps
/// is two adjacent unsigned shorts -- the packing a packed dot instruction consumes.
RLL_CONV_DEVICE unsigned short* rllConvBufA16(unsigned short* base, const ConvTile& t, int buf)
{
    return base + static_cast<std::size_t>(buf) * t.bm * (t.bk + 1);
}
RLL_CONV_DEVICE unsigned short* rllConvBufB16(unsigned short* base, const ConvTile& t, int buf)
{
    return base + 2 * static_cast<std::size_t>(t.bm) * (t.bk + 1)
           + static_cast<std::size_t>(buf) * t.bk * (t.bn + 1);
}

/// acc has stride 4 (max bn/16); runtime tm/tn keep one kernel body serving every picked tile.
RLL_CONV_DEVICE void rllConvMac(float* acc, int tm, int tn, const float* sA, int ldA,
                                const float* sB, int ldB, int bk, int lr, int lc)
{
    for(int kk = 0; kk < bk; ++kk)
    {
        float a[8];
        for(int i = 0; i < tm; ++i)
            a[i] = sA[(lr * tm + i) * ldA + kk];
        for(int j = 0; j < tn; ++j)
        {
            const float b = sB[kk * ldB + lc * tn + j];
            for(int i = 0; i < tm; ++i)
                acc[i * 4 + j] += a[i] * b;
        }
    }
}

/// fp16 variant: pairs of reduction steps, one exact pair-sum each (the shape of v_dot2_f32_f16).
RLL_CONV_DEVICE void rllConvMacF16(float* acc, int tm, int tn, const unsigned short* sA, int ldA,
                                   const unsigned short* sB, int ldB, int bk, int lr, int lc)
{
    for(int kk = 0; kk + 1 < bk; kk += 2)
    {
        for(int j = 0; j < tn; ++j)
        {
            const int   c  = lc * tn + j;
            const float b0 = fp16_to_float(sB[kk * ldB + c]);
            const float b1 = fp16_to_float(sB[(kk + 1) * ldB + c]);
            for(int i = 0; i < tm; ++i)
            {
                const unsigned short* row = sA + (lr * tm + i) * ldA;
                acc[i * 4 + j] +=
                    rllConvDot2F16(fp16_to_float(row[kk]), fp16_to_float(row[kk + 1]), b0, b1);
            }
        }
    }
    if(bk & 1)  // an odd K tile: the last reduction step stands alone
    {
        const int kk = bk - 1;
        for(int j = 0; j < tn; ++j)
        {
            const float b0 = fp16_to_float(sB[kk * ldB + lc * tn + j]);
            for(int i = 0; i < tm; ++i)
                acc[i * 4 + j] += fp16_to_float(sA[(lr * tm + i) * ldA + kk]) * b0;
        }
    }
}

/// Convert a filter from NCHW's KCRS to NHWC's KRSC. Two lines of index arithmetic, kept here
/// rather than left to the caller, because getting it wrong is silent: it still produces a
/// convolution, just a different one. Returns a vector of the same size, ready to pass to the
/// channel-last path.
inline std::vector<float> rllConvFilterNchwToNhwc(const Conv2dParams& p, const float* kcrs)
{
    const int cg  = p.c / p.groups;
    const std::size_t n = static_cast<std::size_t>(p.k) * cg * p.r * p.s;
    std::vector<float> krsc(n, 0.0f);
    for(int ko = 0; ko < p.k; ++ko)
        for(int ci = 0; ci < cg; ++ci)
            for(int ri = 0; ri < p.r; ++ri)
                for(int si = 0; si < p.s; ++si)
                    krsc[((static_cast<std::size_t>(ko) * p.r + ri) * p.s + si) * cg + ci] =
                        kcrs[((static_cast<std::size_t>(ko) * cg + ci) * p.r + ri) * p.s + si];
    return krsc;
}

struct ConvEpilogue
{
    const float* bias = nullptr;  ///< per output channel, length K; null = none
    int          relu = 0;
};

// ------------------------------------------------------------------------------------------------
// Host algorithms: the same tile loops the kernels run, one thread of a text file at a time.
// ------------------------------------------------------------------------------------------------
#if defined(RLL_CONV_HOST_ALGORITHM)

/// One output tile of the forward pass.
inline void rllConvForwardTile(const Conv2dParams& p, const ConvGemmShape& g, const ConvTile& t,
                               int grp, const float* in, const float* filt,
                               const ConvEpilogue& epi, float* out, int mBase, int nBase)
{
    const int mEnd = (mBase + t.bm < g.m) ? mBase + t.bm : g.m;
    const int nEnd = (nBase + t.bn < g.k_per_group) ? nBase + t.bn : g.k_per_group;

    for(int mi = mBase; mi < mEnd; ++mi)
    {
        int b, pi, qi;
        rllConvPixelOf(mi, g.p, g.q, &b, &pi, &qi);
        for(int ko = nBase; ko < nEnd; ++ko)
        {
            float acc = 0.0f;
            for(int kk = 0; kk < g.k; ++kk)
            {
                int ci, ri, si;
                rllConvReduction(p, kk, &ci, &ri, &si);
                int ih, iw;
                rllConvTap(p, pi, qi, ri, si, &ih, &iw);
                const std::int64_t src =
                    rllConvInputIndex(p, b, grp * g.c_per_group + ci, ih, iw);
                if(src < 0)
                    continue;
                // The filter index is global: group `grp` owns channels [grp*Kg, (grp+1)*Kg).
                acc += in[src]
                       * filt[rllConvFilterIndex(p, g.c_per_group, grp * g.k_per_group + ko, ci,
                                                 ri, si)];
            }
            if(epi.bias != nullptr)
                acc += epi.bias[grp * g.k_per_group + ko];
            if(epi.relu && acc < 0.0f)
                acc = 0.0f;
            out[rllConvOutIndex(p, g, b, grp * g.k_per_group + ko, pi, qi)] = acc;
        }
    }
}

inline bool rllConvForward(const Conv2dParams& p, const float* in, const float* filt,
                           const ConvEpilogue& epi, float* out, int wave = 32,
                           ConvGemmShape* shapeOut = nullptr)
{
    ConvGemmShape g;
    if(!rllConvShape(p, &g))
        return false;
    if(shapeOut != nullptr)
        *shapeOut = g;
    const ConvTile t = rllConvPickTile(wave, g);
    for(int grp = 0; grp < p.groups; ++grp)
        for(int mBase = 0; mBase < g.m; mBase += t.bm)
            for(int nBase = 0; nBase < g.k_per_group; nBase += t.bn)
                rllConvForwardTile(p, g, t, grp, in, filt, epi, out, mBase, nBase);
    return true;
}

/// Data gradient: dx = conv_transpose(dy, w). Same tiling, gather transposed: a dx element receives
/// a dy element only when (ih + pad - r*dil) divides by the stride, which is the divisibility rule
/// that makes a stride-2 convolution's gradient sparse.
inline bool rllConvDgrad(const Conv2dParams& p, const float* dy, const float* filt, float* dx,
                         int wave = 32, ConvGemmShape* shapeOut = nullptr)
{
    ConvGemmShape g;
    if(!rllConvShape(p, &g))
        return false;
    if(shapeOut != nullptr)
        *shapeOut = g;
    const ConvTile t = rllConvPickTile(wave, g);

    for(int grp = 0; grp < p.groups; ++grp)
        for(int mBase = 0; mBase < p.n * p.h * p.w; mBase += t.bm)
            for(int cBase = 0; cBase < g.c_per_group; cBase += t.bn)
            {
                const int mEnd = (mBase + t.bm < p.n * p.h * p.w) ? mBase + t.bm : p.n * p.h * p.w;
                const int cEnd =
                    (cBase + t.bn < g.c_per_group) ? cBase + t.bn : g.c_per_group;
                for(int mi = mBase; mi < mEnd; ++mi)
                {
                    int b, ih, iw;
                    rllConvPixelOf(mi, p.h, p.w, &b, &ih, &iw);
                    for(int c = cBase; c < cEnd; ++c)
                    {
                        float acc = 0.0f;
                        for(int ko = 0; ko < g.k_per_group; ++ko)
                            for(int ri = 0; ri < p.r; ++ri)
                                for(int si = 0; si < p.s; ++si)
                                {
                                    const int hnum = ih + p.pad_h - ri * p.dil_h;
                                    const int wnum = iw + p.pad_w - si * p.dil_w;
                                    if(hnum % p.stride_h != 0 || wnum % p.stride_w != 0)
                                        continue;
                                    const int hp = hnum / p.stride_h;
                                    const int wq = wnum / p.stride_w;
                                    if(hp < 0 || hp >= g.p || wq < 0 || wq >= g.q)
                                        continue;
                                    acc += dy[rllConvOutIndex(p, g, b, grp * g.k_per_group + ko,
                                                              hp, wq)]
                                           * filt[rllConvFilterIndex(
                                                 p, g.c_per_group, grp * g.k_per_group + ko, c,
                                                 ri, si)];
                                }
                        dx[rllConvInputIndex(p, b, grp * g.c_per_group + c, ih, iw)] = acc;
                    }
                }
            }
    return true;
}

/// Weight gradient: dw[k][c][r][s] = sum over batch and output pixels of dy * x.
///
/// As a GEMM this is the mirror image of the forward pass -- M is the *channel* count and the
/// reduction is the batch*pixel count -- which is why it gets its own tile: M is now small (the
/// channel count) and N (= C*R*S) is the filter size.
inline bool rllConvWgrad(const Conv2dParams& p, const float* x, const float* dy, float* dw,
                         int wave = 32, ConvGemmShape* shapeOut = nullptr)
{
    ConvGemmShape g;
    if(!rllConvShape(p, &g))
        return false;
    if(shapeOut != nullptr)
        *shapeOut = g;
    const ConvTile t = rllConvPickTile(wave, g);
    const int nWidth = g.c_per_group * p.r * p.s;  // filter elements per output channel
    const int redLen = p.n * g.p * g.q;            // batch * output pixels

    for(int grp = 0; grp < p.groups; ++grp)
        for(int kBase = 0; kBase < g.k_per_group; kBase += t.bm)
            for(int nBase = 0; nBase < nWidth; nBase += t.bn)
            {
                const int kEnd =
                    (kBase + t.bm < g.k_per_group) ? kBase + t.bm : g.k_per_group;
                const int nEnd = (nBase + t.bn < nWidth) ? nBase + t.bn : nWidth;
                for(int ko = kBase; ko < kEnd; ++ko)
                    for(int nidx = nBase; nidx < nEnd; ++nidx)
                    {
                        int ci, ri, si;
                        rllConvReduction(p, nidx, &ci, &ri, &si);
                        float acc = 0.0f;
                        for(int red = 0; red < redLen; ++red)
                        {
                            int b, pi, qi;
                            rllConvPixelOf(red, g.p, g.q, &b, &pi, &qi);
                            int ih, iw;
                            rllConvTap(p, pi, qi, ri, si, &ih, &iw);
                            const std::int64_t src =
                                rllConvInputIndex(p, b, grp * g.c_per_group + ci, ih, iw);
                            if(src < 0)
                                continue;
                            acc += dy[rllConvOutIndex(p, g, b, grp * g.k_per_group + ko, pi, qi)]
                                   * x[src];
                        }
                        dw[rllConvFilterIndex(p, g.c_per_group, grp * g.k_per_group + ko, ci, ri,
                                              si)] = acc;
                    }
            }
    return true;
}

/// Forward pass with fp16 factors: the operands are fp16 bit patterns and every product is formed
/// in fp32, in pairs along the reduction -- the same shape the packed `v_dot2_f32_f16` path uses on
/// gfx1031, and the same loop with unpacked halves on gfx803, which has no packed fp16 arithmetic
/// at all. The accumulation order is the instructions' order, which is why the reference can be
/// exact against the *decoded* operands.
inline bool rllConvForwardF16(const Conv2dParams& p, const std::uint16_t* in16,
                              const std::uint16_t* filt16, const ConvEpilogue& epi, float* out,
                              int wave = 32, ConvGemmShape* shapeOut = nullptr)
{
    ConvGemmShape g;
    if(!rllConvShape(p, &g))
        return false;
    if(shapeOut != nullptr)
        *shapeOut = g;
    const ConvTile t = rllConvPickTile(wave, g);

    for(int grp = 0; grp < p.groups; ++grp)
        for(int mBase = 0; mBase < g.m; mBase += t.bm)
        {
            const int mEnd = (mBase + t.bm < g.m) ? mBase + t.bm : g.m;
            for(int nBase = 0; nBase < g.k_per_group; nBase += t.bn)
            {
                const int nEnd = (nBase + t.bn < g.k_per_group) ? nBase + t.bn : g.k_per_group;
                for(int mi = mBase; mi < mEnd; ++mi)
                {
                    int b, pi, qi;
                    rllConvPixelOf(mi, g.p, g.q, &b, &pi, &qi);
                    for(int ko = nBase; ko < nEnd; ++ko)
                    {
                        float acc = 0.0f;
                        int   kk  = 0;
                        for(; kk + 1 < g.k; kk += 2)
                        {
                            // The two reduction steps of a pair keep their own indices: reusing one
                            // step's (ci, ri, si) for the other's filter element loads the wrong
                            // weights, and the result is still a plausible-looking convolution.
                            int ci0, ri0, si0, ih0, iw0;
                            rllConvReduction(p, kk, &ci0, &ri0, &si0);
                            rllConvTap(p, pi, qi, ri0, si0, &ih0, &iw0);
                            const std::int64_t s0 =
                                rllConvInputIndex(p, b, grp * g.c_per_group + ci0, ih0, iw0);

                            int ci1, ri1, si1, ih1, iw1;
                            rllConvReduction(p, kk + 1, &ci1, &ri1, &si1);
                            rllConvTap(p, pi, qi, ri1, si1, &ih1, &iw1);
                            const std::int64_t s1 =
                                rllConvInputIndex(p, b, grp * g.c_per_group + ci1, ih1, iw1);

                            const float a0 = (s0 >= 0) ? fp16_to_float(in16[s0]) : 0.0f;
                            const float a1 = (s1 >= 0) ? fp16_to_float(in16[s1]) : 0.0f;
                            const float b0 = fp16_to_float(filt16[rllConvFilterIndex(
                                p, g.c_per_group, grp * g.k_per_group + ko, ci0, ri0, si0)]);
                            const float b1 = fp16_to_float(filt16[rllConvFilterIndex(
                                p, g.c_per_group, grp * g.k_per_group + ko, ci1, ri1, si1)]);
                            acc += rllConvDot2F16(a0, a1, b0, b1);
                        }
                        if(kk < g.k)  // odd reduction length: the last product stands alone
                        {
                            int ci, ri, si, ih, iw;
                            rllConvReduction(p, kk, &ci, &ri, &si);
                            rllConvTap(p, pi, qi, ri, si, &ih, &iw);
                            const std::int64_t s0 =
                                rllConvInputIndex(p, b, grp * g.c_per_group + ci, ih, iw);
                            const float a0 = (s0 >= 0) ? fp16_to_float(in16[s0]) : 0.0f;
                            const float b0 = fp16_to_float(filt16[rllConvFilterIndex(
                                p, g.c_per_group, grp * g.k_per_group + ko, ci, ri, si)]);
                            acc += a0 * b0;
                        }
                        if(epi.bias != nullptr)
                            acc += epi.bias[grp * g.k_per_group + ko];
                        if(epi.relu && acc < 0.0f)
                            acc = 0.0f;
                        out[rllConvOutIndex(p, g, b, grp * g.k_per_group + ko, pi, qi)] = acc;
                    }
                }
            }
        }
    return true;
}


#endif  // RLL_CONV_HOST_ALGORITHM

}  // namespace rocmlite

// ------------------------------------------------------------------------------------------------
// Device kernels
//
// Three gathers, one multiply-accumulate, and a double-buffered schedule:
//
//     stage(buf 0, K=0); barrier;
//     for each K tile:  stage(buf 1-cur, K+bk)  |  MAC(buf cur);  barrier;  cur ^= 1
//
// so the gather of the next K tile overlaps the multiply of the current one instead of waiting for
// it. The cost is LDS: two copies of the staged tiles, which is why `rllConvPickTile(wave, shape, 2)`
// picks a *smaller* tile than the single-buffered chooser and `rllConvLdsBytes(t, 2)` is what the
// launcher must request. Where the barrier count is concerned: one per iteration, plus one before
// the loop.
//
// The staging is dynamic shared memory (`extern __shared__`), sized by the launcher from
// rllConvLdsBytes(tile, 2), so the tile chooser is free to pick any shape that fits the budget
// rather than being capped by a compile-time array.
// ------------------------------------------------------------------------------------------------
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#if !defined(ROCMLITE_CONV_HOST)
namespace rocmlite {

// ---- gather + stage, one per pass ------------------------------------------------------------

__device__ __forceinline__ void rllConvStageFwd(const Conv2dParams& p, const ConvGemmShape& g,
                                                const ConvTile& t, int grp, int mBase, int nBase,
                                                int kkBase, const float* in, const float* filt,
                                                float* sA, float* sB, int tid)
{
    const int ldA = t.bk + 1, ldB = t.bn + 1;
    for(int idx = tid; idx < t.bm * t.bk; idx += 256)
    {
        const int mi = idx / t.bk;
        const int kk = kkBase + (idx % t.bk);
        float     v  = 0.0f;
        if(mi < g.m - mBase && kk < g.k)
        {
            int ci, ri, si, b, pi, qi, ih, iw;
            rllConvReduction(p, kk, &ci, &ri, &si);
            rllConvPixelOf(mBase + mi, g.p, g.q, &b, &pi, &qi);
            rllConvTap(p, pi, qi, ri, si, &ih, &iw);
            const std::int64_t src =
                rllConvInputIndex(p, b, grp * g.c_per_group + ci, ih, iw);
            if(src >= 0)
                v = in[src];
        }
        sA[mi * ldA + (idx % t.bk)] = v;
    }
    for(int idx = tid; idx < t.bk * t.bn; idx += 256)
    {
        const int kk = kkBase + (idx / t.bn);
        const int ko = idx % t.bn;
        float     v  = 0.0f;
        if(kk < g.k && ko < g.k_per_group - nBase)
        {
            int ci, ri, si;
            rllConvReduction(p, kk, &ci, &ri, &si);
            v = filt[rllConvFilterIndex(p, g.c_per_group, grp * g.k_per_group + nBase + ko, ci, ri,
                                        si)];
        }
        sB[(idx / t.bn) * ldB + ko] = v;
    }
}

/// The same gather, staging halves as they arrive (no conversion: the operands stay fp16).
__device__ __forceinline__ void rllConvStageFwd16(const Conv2dParams& p, const ConvGemmShape& g,
                                                 const ConvTile& t, int grp, int mBase, int nBase,
                                                 int kkBase, const unsigned short* in,
                                                 const unsigned short* filt, unsigned short* sA,
                                                 unsigned short* sB, int tid)
{
    const int ldA = t.bk + 1, ldB = t.bn + 1;
    for(int idx = tid; idx < t.bm * t.bk; idx += 256)
    {
        const int mi = idx / t.bk;
        const int kk = kkBase + (idx % t.bk);
        unsigned short v = 0;
        if(mi < g.m - mBase && kk < g.k)
        {
            int ci, ri, si, b, pi, qi, ih, iw;
            rllConvReduction(p, kk, &ci, &ri, &si);
            rllConvPixelOf(mBase + mi, g.p, g.q, &b, &pi, &qi);
            rllConvTap(p, pi, qi, ri, si, &ih, &iw);
            const std::int64_t src = rllConvInputIndex(p, b, grp * g.c_per_group + ci, ih, iw);
            if(src >= 0)
                v = in[src];
        }
        sA[mi * ldA + (idx % t.bk)] = v;
    }
    for(int idx = tid; idx < t.bk * t.bn; idx += 256)
    {
        const int kk = kkBase + (idx / t.bn);
        const int ko = idx % t.bn;
        unsigned short v = 0;
        if(kk < g.k && ko < g.k_per_group - nBase)
        {
            int ci, ri, si;
            rllConvReduction(p, kk, &ci, &ri, &si);
            v = filt[rllConvFilterIndex(p, g.c_per_group, grp * g.k_per_group + nBase + ko, ci, ri,
                                        si)];
        }
        sB[(idx / t.bn) * ldB + ko] = v;
    }
}

/// dgrad: A is the transposed gather of dy, B is the filter at the input channel.
__device__ __forceinline__ void rllConvStageDgrad(const Conv2dParams& p, const ConvGemmShape& g,
                                                  const ConvTile& t, int grp, int mBase, int cBase,
                                                  int kkBase, const float* dy, const float* filt,
                                                  float* sA, float* sB, int tid)
{

    const int ldA = t.bk + 1, ldB = t.bn + 1;
    const int redMax = g.k_per_group * p.r * p.s;
    const int mTotal = p.n * p.h * p.w;
    for(int idx = tid; idx < t.bm * t.bk; idx += 256)
    {
        const int mi = idx / t.bk;
        const int kk = kkBase + (idx % t.bk);
        float     v  = 0.0f;
        if(mi < mTotal - mBase && kk < redMax)
        {
            const int ko  = kk / (p.r * p.s);
            const int rem = kk - ko * (p.r * p.s);
            const int ri  = rem / p.s;
            const int si  = rem - ri * p.s;
            int b, ih, iw;
            rllConvPixelOf(mBase + mi, p.h, p.w, &b, &ih, &iw);
            const int hnum = ih + p.pad_h - ri * p.dil_h;
            const int wnum = iw + p.pad_w - si * p.dil_w;
            if(hnum % p.stride_h == 0 && wnum % p.stride_w == 0)
            {
                const int hp = hnum / p.stride_h;
                const int wq = wnum / p.stride_w;
                if(hp >= 0 && hp < g.p && wq >= 0 && wq < g.q)
                    v = dy[rllConvOutIndex(p, g, b, grp * g.k_per_group + ko, hp, wq)];
            }
        }
        sA[mi * ldA + (idx % t.bk)] = v;
    }
    for(int idx = tid; idx < t.bk * t.bn; idx += 256)
    {
        const int kk = kkBase + (idx / t.bn);
        const int c  = idx % t.bn;
        float     v  = 0.0f;
        if(kk < redMax && c < g.c_per_group - cBase)
        {
            const int ko  = kk / (p.r * p.s);
            const int rem = kk - ko * (p.r * p.s);
            const int ri  = rem / p.s;
            const int si  = rem - ri * p.s;
            v = filt[rllConvFilterIndex(p, g.c_per_group, grp * g.k_per_group + ko, cBase + c, ri,
                                        si)];
        }
        sB[(idx / t.bn) * ldB + c] = v;
    }
}

/// wgrad: A is dy at (channel, pixel), B is x at (filter element, pixel).
__device__ __forceinline__ void rllConvStageWgrad(const Conv2dParams& p, const ConvGemmShape& g,
                                                  const ConvTile& t, int grp, int kBase, int nBase,
                                                  int redBase, const float* x, const float* dy,
                                                  float* sA, float* sB, int tid)
{
    const int ldA = t.bk + 1, ldB = t.bn + 1;
    const int nWidth = g.c_per_group * p.r * p.s;
    const int redLen = p.n * g.p * g.q;
    for(int idx = tid; idx < t.bm * t.bk; idx += 256)
    {
        const int ko  = idx / t.bk;
        const int red = redBase + (idx % t.bk);
        float     v   = 0.0f;
        if(ko < g.k_per_group - kBase && red < redLen)
        {
            int b, pi, qi;
            rllConvPixelOf(red, g.p, g.q, &b, &pi, &qi);
            v = dy[rllConvOutIndex(p, g, b, grp * g.k_per_group + kBase + ko, pi, qi)];
        }
        sA[ko * ldA + (idx % t.bk)] = v;
    }
    for(int idx = tid; idx < t.bk * t.bn; idx += 256)
    {
        const int red = redBase + (idx / t.bn);
        const int ni  = idx % t.bn;
        float     v   = 0.0f;
        if(red < redLen && ni < nWidth - nBase)
        {
            int ci, ri, si, b, pi, qi, ih, iw;
            rllConvReduction(p, nBase + ni, &ci, &ri, &si);
            rllConvPixelOf(red, g.p, g.q, &b, &pi, &qi);
            rllConvTap(p, pi, qi, ri, si, &ih, &iw);
            const std::int64_t src = rllConvInputIndex(p, b, grp * g.c_per_group + ci, ih, iw);
            if(src >= 0)
                v = x[src];
        }
        sB[(idx / t.bn) * ldB + ni] = v;
    }
}

// ---- the three kernels ----------------------------------------------------------------------

__global__ __launch_bounds__(256) void rllConvKernel(const float* __restrict__ in,
                                                     const float* __restrict__ filt,
                                                     Conv2dParams params, ConvGemmShape g,
                                                     ConvTile t, int has_bias,
                                                     const float* __restrict__ bias, int relu,
                                                     float* __restrict__ out)
{
    // `g` and `t` arrive from the launcher's plan; this kernel does not recompute them. See
    // rllConvPlanPass for why that matters.
    extern __shared__ float lds[];

    const int tid   = threadIdx.x;
    const int lr    = tid / 16;
    const int lc    = tid % 16;
    const int grp   = blockIdx.z;
    const int mBase = blockIdx.y * t.bm;
    const int nBase = blockIdx.x * t.bn;
    float     acc[8][4];
    for(int i = 0; i < 8; ++i)
        for(int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    rllConvStageFwd(params, g, t, grp, mBase, nBase, 0, in, filt, rllConvBufA(lds, t, 0),
                    rllConvBufB(lds, t, 0), tid);
    __syncthreads();
    int cur = 0;
    for(int kkBase = 0; kkBase < g.k; kkBase += t.bk)
    {
        const int next = kkBase + t.bk;
        if(next < g.k)
            rllConvStageFwd(params, g, t, grp, mBase, nBase, next, in, filt,
                            rllConvBufA(lds, t, cur ^ 1), rllConvBufB(lds, t, cur ^ 1), tid);
        rllConvMac(&acc[0][0], t.tm, t.tn, rllConvBufA(lds, t, cur), t.bk + 1,
                   rllConvBufB(lds, t, cur), t.bn + 1, t.bk, lr, lc);
        __syncthreads();
        cur ^= 1;
    }

    for(int j = 0; j < t.tn; ++j)
    {
        const int ko = nBase + lc * t.tn + j;
        if(ko >= g.k_per_group)
            continue;
        const float b = has_bias ? bias[grp * g.k_per_group + ko] : 0.0f;
        for(int i = 0; i < t.tm; ++i)
        {
            const int m = mBase + lr * t.tm + i;
            if(m >= g.m)
                continue;
            int bb, pi, qi;
            rllConvPixelOf(m, g.p, g.q, &bb, &pi, &qi);
            float v = acc[i][j] + b;
            if(relu && v < 0.0f)
                v = 0.0f;
            out[rllConvOutIndex(params, g, bb, grp * g.k_per_group + ko, pi, qi)] = v;
        }
    }
}

__global__ __launch_bounds__(256) void rllConvDgradKernel(const float* __restrict__ dy,
                                                          const float* __restrict__ filt,
                                                          Conv2dParams params, ConvGemmShape g,
                                                          ConvTile t, float* __restrict__ dx)
{
    extern __shared__ float lds[];

    const int tid   = threadIdx.x;
    const int lr    = tid / 16;
    const int lc    = tid % 16;
    const int grp   = blockIdx.z;
    const int mBase = blockIdx.y * t.bm;
    const int cBase = blockIdx.x * t.bn;
    const int mTotal = params.n * params.h * params.w;
    const int redLen = g.k_per_group * params.r * params.s;

    float acc[8][4];
    for(int i = 0; i < 8; ++i)
        for(int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    rllConvStageDgrad(params, g, t, grp, mBase, cBase, 0, dy, filt, rllConvBufA(lds, t, 0),
                      rllConvBufB(lds, t, 0), tid);
    __syncthreads();
    int cur = 0;
    for(int kkBase = 0; kkBase < redLen; kkBase += t.bk)
    {
        const int next = kkBase + t.bk;
        if(next < redLen)
            rllConvStageDgrad(params, g, t, grp, mBase, cBase, next, dy, filt,
                              rllConvBufA(lds, t, cur ^ 1), rllConvBufB(lds, t, cur ^ 1), tid);
        rllConvMac(&acc[0][0], t.tm, t.tn, rllConvBufA(lds, t, cur), t.bk + 1,
                   rllConvBufB(lds, t, cur), t.bn + 1, t.bk, lr, lc);
        __syncthreads();
        cur ^= 1;
    }

    for(int j = 0; j < t.tn; ++j)
    {
        const int c = cBase + lc * t.tn + j;
        if(c >= g.c_per_group)
            continue;
        for(int i = 0; i < t.tm; ++i)
        {
            const int m = mBase + lr * t.tm + i;
            if(m >= mTotal)
                continue;
            int b, ih, iw;
            rllConvPixelOf(m, params.h, params.w, &b, &ih, &iw);
            dx[rllConvInputIndex(params, b, grp * g.c_per_group + c, ih, iw)] = acc[i][j];
        }
    }
}

__global__ __launch_bounds__(256) void rllConvWgradKernel(const float* __restrict__ x,
                                                          const float* __restrict__ dy,
                                                          Conv2dParams params, ConvGemmShape g,
                                                          ConvTile t, float* __restrict__ dw)
{
    extern __shared__ float lds[];

    const int tid  = threadIdx.x;
    const int lr   = tid / 16;
    const int lc   = tid % 16;
    const int grp  = blockIdx.z;
    const int kBase = blockIdx.y * t.bm;
    const int nBase = blockIdx.x * t.bn;
    const int nWidth = g.c_per_group * params.r * params.s;
    const int redLen = params.n * g.p * g.q;

    float acc[8][4];
    for(int i = 0; i < 8; ++i)
        for(int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    rllConvStageWgrad(params, g, t, grp, kBase, nBase, 0, x, dy, rllConvBufA(lds, t, 0),
                      rllConvBufB(lds, t, 0), tid);
    __syncthreads();
    int cur = 0;
    for(int redBase = 0; redBase < redLen; redBase += t.bk)
    {
        const int next = redBase + t.bk;
        if(next < redLen)
            rllConvStageWgrad(params, g, t, grp, kBase, nBase, next, x, dy,
                              rllConvBufA(lds, t, cur ^ 1), rllConvBufB(lds, t, cur ^ 1), tid);
        rllConvMac(&acc[0][0], t.tm, t.tn, rllConvBufA(lds, t, cur), t.bk + 1,
                   rllConvBufB(lds, t, cur), t.bn + 1, t.bk, lr, lc);
        __syncthreads();
        cur ^= 1;
    }

    for(int j = 0; j < t.tn; ++j)
    {
        const int ni = nBase + lc * t.tn + j;
        if(ni >= nWidth)
            continue;
        int ci, ri, si;
        rllConvReduction(params, ni, &ci, &ri, &si);
        for(int i = 0; i < t.tm; ++i)
        {
            const int ko = kBase + lr * t.tm + i;
            if(ko >= g.k_per_group)
                continue;
            dw[rllConvFilterIndex(params, g.c_per_group, grp * g.k_per_group + ko, ci, ri, si)] =
                acc[i][j];
        }
    }
}

/// fp16 factors. Same schedule, halves staged as they arrive, pairs of reduction steps folded by
/// `rllConvDot2F16` -- which is the arithmetic of `v_dot2_f32_f16`. Emitting the instruction itself
/// needs the packed-register form and `__half2`, i.e. the HIP half header, which this header must
/// not include: the dispatcher's kernel already carries that helper (`rllFdot2`), and these are the
/// same numbers.
__global__ __launch_bounds__(256) void rllConvKernelF16(const unsigned short* __restrict__ in16,
                                                        const unsigned short* __restrict__ filt16,
                                                        Conv2dParams params, ConvGemmShape g,
                                                        ConvTile t, int has_bias,
                                                        const float* __restrict__ bias, int relu,
                                                        float* __restrict__ out)
{
    extern __shared__ float lds_f32[];
    unsigned short* lds = reinterpret_cast<unsigned short*>(lds_f32);

    const int tid   = threadIdx.x;
    const int lr    = tid / 16;
    const int lc    = tid % 16;
    const int grp   = blockIdx.z;
    const int mBase = blockIdx.y * t.bm;
    const int nBase = blockIdx.x * t.bn;
    const int ldA   = t.bk + 1;
    const int ldB   = t.bn + 1;

    float acc[8][4];
    for(int i = 0; i < 8; ++i)
        for(int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    // Same double-buffered schedule as the fp32 kernels: both halves of a pair live inside one K
    // tile, so staging the next tile while the pair MAC runs on the current one is safe.
    rllConvStageFwd16(params, g, t, grp, mBase, nBase, 0, in16, filt16, rllConvBufA16(lds, t, 0),
                      rllConvBufB16(lds, t, 0), tid);
    __syncthreads();
    int cur = 0;
    for(int kkBase = 0; kkBase < g.k; kkBase += t.bk)
    {
        const int next = kkBase + t.bk;
        if(next < g.k)
            rllConvStageFwd16(params, g, t, grp, mBase, nBase, next, in16, filt16,
                              rllConvBufA16(lds, t, cur ^ 1), rllConvBufB16(lds, t, cur ^ 1), tid);
        rllConvMacF16(&acc[0][0], t.tm, t.tn, rllConvBufA16(lds, t, cur), ldA,
                      rllConvBufB16(lds, t, cur), ldB, t.bk, lr, lc);
        __syncthreads();
        cur ^= 1;
    }

    for(int j = 0; j < t.tn; ++j)
    {
        const int ko = nBase + lc * t.tn + j;
        if(ko >= g.k_per_group)
            continue;
        const float b = has_bias ? bias[grp * g.k_per_group + ko] : 0.0f;
        for(int i = 0; i < t.tm; ++i)
        {
            const int m = mBase + lr * t.tm + i;
            if(m >= g.m)
                continue;
            int bb, pi, qi;
            rllConvPixelOf(m, g.p, g.q, &bb, &pi, &qi);
            float v = acc[i][j] + b;
            if(relu && v < 0.0f)
                v = 0.0f;
            out[rllConvOutIndex(params, g, bb, grp * g.k_per_group + ko, pi, qi)] = v;
        }
    }
}


}  // namespace rocmlite
#endif  // ROCMLITE_CONV_HOST
#endif  // HIP
