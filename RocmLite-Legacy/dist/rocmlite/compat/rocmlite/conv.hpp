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

#include <cmath>
#include <cstddef>
#include <cstdint>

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

RLL_CONV_DEVICE int rllConvLdsBytes(const ConvTile& t)
{
    // +1 per row is the bank-conflict pad the staging loops already use.
    return (t.bm * (t.bk + 1) + t.bk * (t.bn + 1)) * 4;
}

/// LDS budget per block. Both targets have 64 kB per CU (GCN3 ISA 1.1 rev 1.1 section 2.3.1, "LDS 64 kB"; RDNA2 is
/// the same), and asking for more than half of it would leave one block resident per CU.
#define RLL_CONV_LDS_BUDGET 32768

RLL_CONV_DEVICE ConvTile rllConvPickTile(int wave, const ConvGemmShape& g)
{
    ConvTile t;
    t.bn = 64;
    while(t.bn > 16 && t.bn / 2 >= g.k_per_group)
        t.bn /= 2;
    if(t.bn < 16)
        t.bn = 16;

    t.bm = (wave >= 64) ? 128 : 64;
    t.bk = (g.k >= 32) ? 32 : 16;

    // Shrink until the staged tiles fit the budget. bm first: it costs more per byte of A.
    while(rllConvLdsBytes(t) > RLL_CONV_LDS_BUDGET)
    {
        if(t.bm > 32)
            t.bm /= 2;
        else if(t.bk > 16)
            t.bk = 16;
        else
            break;
    }
    t.tm = t.bm / 16;
    t.tn = t.bn / 16;
    return t;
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

#endif  // RLL_CONV_HOST_ALGORITHM

}  // namespace rocmlite

// ------------------------------------------------------------------------------------------------
// Device kernels
//
// One shared multiply-accumulate over the staged tiles, three gathers. Each kernel is a 16x16
// thread grid over a bm x bn output tile with tm x tn accumulators per thread, and a grid of
// (nTiles, mTiles, groups) blocks.
// ------------------------------------------------------------------------------------------------
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#if !defined(ROCMLITE_CONV_HOST)
namespace rocmlite {

template <int TM, int TN, int BK>
__device__ __forceinline__ void rllConvMac(float* acc, const float* sA, int ldA, const float* sB,
                                           int ldB, int lr, int lc)
{
    for(int kk = 0; kk < BK; ++kk)
    {
        float a[TM];
        for(int i = 0; i < TM; ++i)
            a[i] = sA[(lr * TM + i) * ldA + kk];
        for(int j = 0; j < TN; ++j)
        {
            const float b = sB[kk * ldB + lc * TN + j];
            for(int i = 0; i < TM; ++i)
                acc[i * TN + j] += a[i] * b;
        }
    }
}

#define RLL_CONV_MAX_BM 128
#define RLL_CONV_MAX_BN 64
#define RLL_CONV_MAX_BK 32

__global__ __launch_bounds__(256) void rllConvKernel(const float* __restrict__ in,
                                                     const float* __restrict__ filt,
                                                     Conv2dParams params, int has_bias,
                                                     const float* __restrict__ bias, int relu,
                                                     float* __restrict__ out)
{
    __shared__ float sA[RLL_CONV_MAX_BM][RLL_CONV_MAX_BK + 1];
    __shared__ float sB[RLL_CONV_MAX_BK][RLL_CONV_MAX_BN + 1];

    ConvGemmShape g;
    if(!rllConvShape(params, &g))
        return;
    const ConvTile t = rllConvPickTile(32, g);

    const int tid  = threadIdx.x;
    const int lr   = tid / 16;
    const int lc   = tid % 16;
    const int grp  = blockIdx.z;
    const int mBase = blockIdx.y * t.bm;
    const int nBase = blockIdx.x * t.bn;

    float acc[8][4];
    for(int i = 0; i < 8; ++i)
        for(int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    for(int kkBase = 0; kkBase < g.k; kkBase += t.bk)
    {
        for(int idx = tid; idx < t.bm * t.bk; idx += 256)
        {
            const int mi = idx / t.bk;
            const int kk = kkBase + (idx % t.bk);
            float     v  = 0.0f;
            if(mi < g.m - mBase && kk < g.k)
            {
                int ci, ri, si, b, pi, qi;
                rllConvReduction(params, kk, &ci, &ri, &si);
                rllConvPixelOf(mBase + mi, g.p, g.q, &b, &pi, &qi);
                int ih, iw;
                rllConvTap(params, pi, qi, ri, si, &ih, &iw);
                const std::int64_t src =
                    rllConvInputIndex(params, b, grp * g.c_per_group + ci, ih, iw);
                if(src >= 0)
                    v = in[src];
            }
            sA[mi][idx % t.bk] = v;
        }
        for(int idx = tid; idx < t.bk * t.bn; idx += 256)
        {
            const int kk = kkBase + (idx / t.bn);
            const int ko = idx % t.bn;
            float     v  = 0.0f;
            if(kk < g.k && ko < g.k_per_group - nBase)
            {
                int ci, ri, si;
                rllConvReduction(params, kk, &ci, &ri, &si);
                v = filt[rllConvFilterIndex(params, g.c_per_group,
                                            grp * g.k_per_group + nBase + ko, ci, ri, si)];
            }
            sB[idx / t.bn][ko] = v;
        }
        __syncthreads();
        rllConvMac<8, 4, RLL_CONV_MAX_BK>(&acc[0][0], &sA[0][0], RLL_CONV_MAX_BK + 1, &sB[0][0],
                                          RLL_CONV_MAX_BN + 1, lr, lc);
        __syncthreads();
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
                                                          Conv2dParams params,
                                                          float* __restrict__ dx)
{
    __shared__ float sA[RLL_CONV_MAX_BM][RLL_CONV_MAX_BK + 1];
    __shared__ float sB[RLL_CONV_MAX_BK][RLL_CONV_MAX_BN + 1];

    ConvGemmShape g;
    if(!rllConvShape(params, &g))
        return;
    const ConvTile t = rllConvPickTile(32, g);

    const int tid = threadIdx.x;
    const int lr  = tid / 16;
    const int lc  = tid % 16;
    const int grp = blockIdx.z;
    const int mBase = blockIdx.y * t.bm;  // dx pixels
    const int cBase = blockIdx.x * t.bn;  // input channels
    const int mTotal = params.n * params.h * params.w;

    float acc[8][4];
    for(int i = 0; i < 8; ++i)
        for(int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    for(int kkBase = 0; kkBase < g.k_per_group * params.r * params.s; kkBase += t.bk)
    {
        for(int idx = tid; idx < t.bm * t.bk; idx += 256)
        {
            const int mi = idx / t.bk;
            const int kk = kkBase + (idx % t.bk);
            float     v  = 0.0f;
            const int redMax = g.k_per_group * params.r * params.s;
            if(mi < mTotal - mBase && kk < redMax)
            {
                const int ko = kk / (params.r * params.s);
                const int rem = kk - ko * (params.r * params.s);
                const int ri = rem / params.s;
                const int si = rem - ri * params.s;
                int b, ih, iw;
                rllConvPixelOf(mBase + mi, params.h, params.w, &b, &ih, &iw);
                const int hnum = ih + params.pad_h - ri * params.dil_h;
                const int wnum = iw + params.pad_w - si * params.dil_w;
                if(hnum % params.stride_h == 0 && wnum % params.stride_w == 0)
                {
                    const int hp = hnum / params.stride_h;
                    const int wq = wnum / params.stride_w;
                    if(hp >= 0 && hp < g.p && wq >= 0 && wq < g.q)
                        v = dy[rllConvOutIndex(params, g, b, grp * g.k_per_group + ko, hp, wq)];
                }
            }
            sA[mi][idx % t.bk] = v;
        }
        for(int idx = tid; idx < t.bk * t.bn; idx += 256)
        {
            const int kk = kkBase + (idx / t.bn);
            const int c  = idx % t.bn;
            float     v  = 0.0f;
            const int redMax = g.k_per_group * params.r * params.s;
            if(kk < redMax && c < g.c_per_group - cBase)
            {
                const int ko  = kk / (params.r * params.s);
                const int rem = kk - ko * (params.r * params.s);
                const int ri  = rem / params.s;
                const int si  = rem - ri * params.s;
                v = filt[rllConvFilterIndex(params, g.c_per_group,
                                            grp * g.k_per_group + ko, cBase + c, ri, si)];
            }
            sB[idx / t.bn][c] = v;
        }
        __syncthreads();
        rllConvMac<8, 4, RLL_CONV_MAX_BK>(&acc[0][0], &sA[0][0], RLL_CONV_MAX_BK + 1, &sB[0][0],
                                          RLL_CONV_MAX_BN + 1, lr, lc);
        __syncthreads();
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
                                                          Conv2dParams params,
                                                          float* __restrict__ dw)
{
    __shared__ float sA[RLL_CONV_MAX_BM][RLL_CONV_MAX_BK + 1];
    __shared__ float sB[RLL_CONV_MAX_BK][RLL_CONV_MAX_BN + 1];

    ConvGemmShape g;
    if(!rllConvShape(params, &g))
        return;
    const ConvTile t = rllConvPickTile(32, g);

    const int tid = threadIdx.x;
    const int lr  = tid / 16;
    const int lc  = tid % 16;
    const int grp = blockIdx.z;
    const int kBase = blockIdx.y * t.bm;  // output channels
    const int nBase = blockIdx.x * t.bn;  // filter elements
    const int nWidth = g.c_per_group * params.r * params.s;
    const int redLen = params.n * g.p * g.q;

    float acc[8][4];
    for(int i = 0; i < 8; ++i)
        for(int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    for(int redBase = 0; redBase < redLen; redBase += t.bk)
    {
        for(int idx = tid; idx < t.bm * t.bk; idx += 256)
        {
            const int ko  = idx / t.bk;
            const int red = redBase + (idx % t.bk);
            float     v   = 0.0f;
            if(ko < g.k_per_group - kBase && red < redLen)
            {
                int b, pi, qi;
                rllConvPixelOf(red, g.p, g.q, &b, &pi, &qi);
                v = dy[rllConvOutIndex(params, g, b, grp * g.k_per_group + kBase + ko, pi, qi)];
            }
            sA[idx / t.bk][idx % t.bk] = v;
        }
        for(int idx = tid; idx < t.bk * t.bn; idx += 256)
        {
            const int red = redBase + (idx / t.bn);
            const int ni  = idx % t.bn;
            float     v   = 0.0f;
            if(red < redLen && ni < nWidth - nBase)
            {
                int ci, ri, si;
                rllConvReduction(params, nBase + ni, &ci, &ri, &si);
                int b, pi, qi;
                rllConvPixelOf(red, g.p, g.q, &b, &pi, &qi);
                int ih, iw;
                rllConvTap(params, pi, qi, ri, si, &ih, &iw);
                const std::int64_t src =
                    rllConvInputIndex(params, b, grp * g.c_per_group + ci, ih, iw);
                if(src >= 0)
                    v = x[src];
            }
            sB[idx / t.bn][ni] = v;
        }
        __syncthreads();
        rllConvMac<8, 4, RLL_CONV_MAX_BK>(&acc[0][0], &sA[0][0], RLL_CONV_MAX_BK + 1, &sB[0][0],
                                          RLL_CONV_MAX_BN + 1, lr, lc);
        __syncthreads();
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

#undef RLL_CONV_MAX_BM
#undef RLL_CONV_MAX_BN
#undef RLL_CONV_MAX_BK

}  // namespace rocmlite
#endif  // ROCMLITE_CONV_HOST
#endif  // HIP
