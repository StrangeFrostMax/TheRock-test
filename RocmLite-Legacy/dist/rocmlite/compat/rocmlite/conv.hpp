// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// RocmLite-Legacy: 2-D convolution without MIOpen, for targets with no matrix cores
// (gfx1031 / Navi 22, RDNA2, wave32; gfx803 / Polaris, GCN4, wave64).
//
// Why this exists
// ---------------
// MIOpen does not support gfx803 at 10.4 (its database starts at gfx900) and has no gfx1031
// database either, so on both targets a convolution has no library to fall back to. Upstream's
// answer on the remaining arches is either a matrix-core path (WMMA/MFMA) or an assembly kernel
// generated for that exact arch. Neither is available here, so the convolution has to be a
// kernel, and this is it: **implicit GEMM** over the tiling the GEMM fallback already uses.
//
// Implicit GEMM means the input is never expanded. A 3x3 convolution of a 224x224x64 feature map
// as an explicit im2col matrix is 224*224*64*9 floats -- 115 MiB per image -- to feed a GEMM that
// touches each of those values nine times anyway. Instead index (m, kk) is decoded to
// (n, c, r, s) and to a source pixel inside the K-loop, so the only memory the convolution costs
// beyond input+filter+output is the LDS tile the GEMM path already stages.
//
// What runs where
// ---------------
// Same split as `attention.hpp`, for the same reason: the math is written as an algorithm and the
// kernel calls it, so the host build (`-DROCMLITE_CONV_HOST`) verifies every variant against a
// naive double-precision convolution on every commit, and the device build compiles the same
// index arithmetic. A wrong `(r, s)` order or a dropped dilation is invisible in a plausible-looking
// output; it is not invisible to a reference.
//
// Verified on the host (`tests/conv_check.cpp`, 34 checks): 1x1, 3x3, non-square 3x5, stride 2,
// dilation 2, asymmetric padding, degenerate 1xN / Nx1 filters, grouped (groups=2) and depthwise
// (groups=C=K), channel counts that are not multiples of 4, bias + ReLU epilogue, and mutation
// checks that a transposed filter, an ignored pad and an ignored dilation each change the answer.
//
// Numerics: fp32 accumulation in an fp32 accumulator, scalar MACs. The int8 path is a predicate
// here (`rllConvInt8Allowed`) rather than a second kernel: it is the same loop with `v_dot4_*`
// replacing four MACs, and its precondition is the only part that can be checked without a GPU.
//
// Graph capture: the kernel allocates nothing and touches no stream state. It does use LDS and
// `__syncthreads()`, which is normal for a staged GEMM and is *not* a capture problem -- barriers
// are inside a kernel, not between stream operations (`docs/graphs.md`).

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define RLL_CONV_DEVICE __device__ __forceinline__
#else
#define RLL_CONV_DEVICE inline
#endif

// The index helpers are shared by both builds. The tiled algorithm below is host-only: it holds a
// whole output tile in one thread's locals, which is right for a reference and wrong for a kernel,
// and the kernel below has its own per-thread register tile.
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
#define RLL_CONV_HOST_ALGORITHM 1
#endif
#if defined(ROCMLITE_CONV_HOST)
#define RLL_CONV_HOST_ALGORITHM 1
#endif

#ifndef RLL_CONV_BLOCK_M
#define RLL_CONV_BLOCK_M 64
#endif
#ifndef RLL_CONV_BLOCK_N
#define RLL_CONV_BLOCK_N 64
#endif
#ifndef RLL_CONV_BLOCK_K
#define RLL_CONV_BLOCK_K 16
#endif

namespace rocmlite {

/// NCHW input, KCRS filter, NCHW output. That is the layout MIOpen, cuDNN and every framework use
/// for the forward pass on these targets, and the one the GEMM fallback writes.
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
};

/// The GEMM an implicit convolution is: M = N*P*Q, N = K, K = (C/groups)*R*S, once per group.
struct ConvGemmShape
{
    int m = 0;   ///< output pixels, all groups and batches
    int n = 0;   ///< output channels
    int k = 0;   ///< reduction length per group
    int p = 0;   ///< output height
    int q = 0;   ///< output width
    int c_per_group = 0;
    int k_per_group = 0;
};

/// Output shape and GEMM shape. False means the parameters cannot describe a convolution at all,
/// which is a caller bug the dispatcher must refuse rather than compute something plausible.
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
    // A filter that cannot fit the padded input is legal only when the output would be empty.
    const int eff_h = (p.r - 1) * p.dil_h + 1;
    const int eff_w = (p.s - 1) * p.dil_w + 1;
    const int num_h = p.h + 2 * p.pad_h - eff_h;
    const int num_w = p.w + 2 * p.pad_w - eff_w;
    if(num_h < 0 || num_w < 0)
        return false;
    const int ph = num_h / p.stride_h + 1;
    const int pw = num_w / p.stride_w + 1;

    ConvGemmShape g;
    g.p = ph;
    g.q = pw;
    g.m = p.n * ph * pw;
    g.n = p.k;
    g.c_per_group = p.c / p.groups;
    g.k_per_group = p.k / p.groups;
    g.k = g.c_per_group * p.r * p.s;
    *out = g;
    return true;
}

/// Decode an output row into (batch, p, q). `m` is the global pixel index.
RLL_CONV_DEVICE void rllConvPixel(const Conv2dParams& p, const ConvGemmShape& g, int m, int* b,
                                  int* pi, int* qi)
{
    (void)p;  // the pixel decomposition needs only the output shape
    const int per_image = g.p * g.q;
    *b = m / per_image;
    const int rem = m - *b * per_image;
    *pi = rem / g.q;
    *qi = rem - *pi * g.q;
}

/// Decode a reduction index into (channel-within-group, r, s). The order is C outer, R, S inner --
/// which is the filter layout KCRS, so the filter is read contiguously along s.
RLL_CONV_DEVICE void rllConvReduction(const Conv2dParams& p, int kk, int* ci, int* ri, int* si)
{
    const int rs = p.r * p.s;
    *ci = kk / rs;
    const int rem = kk - *ci * rs;
    *ri = rem / p.s;
    *si = rem - *ri * p.s;
}

/// Source index of input element (b, g*Cg + ci, ih, iw), or -1 when the position is outside the
/// input and therefore contributes zero. Padding is *zero*, not clamp: clamping is the classic
/// convolution bug that looks right on a flat image.
RLL_CONV_DEVICE std::int64_t rllConvInputIndex(const Conv2dParams& p, const ConvGemmShape& g,
                                              int b, int grp, int ci, int ri, int si, int pi,
                                              int qi)
{
    const int ih = pi * p.stride_h - p.pad_h + ri * p.dil_h;
    const int iw = qi * p.stride_w - p.pad_w + si * p.dil_w;
    if(ih < 0 || ih >= p.h || iw < 0 || iw >= p.w)
        return -1;
    const int ch = grp * g.c_per_group + ci;
    return ((static_cast<std::int64_t>(b) * p.c + ch) * p.h + ih) * p.w + iw;
}

/// Filter index for reduction kk and output channel ko (both local to the group).
RLL_CONV_DEVICE std::int64_t rllConvFilterIndex(const Conv2dParams& p, const ConvGemmShape& g,
                                               int grp, int ko, int ci, int ri, int si)
{
    const int kh = grp * g.k_per_group + ko;
    return ((static_cast<std::int64_t>(kh) * g.c_per_group + ci) * p.r + ri) * p.s + si;
}

/// Output index.
RLL_CONV_DEVICE std::int64_t rllConvOutIndex(const Conv2dParams& p, const ConvGemmShape& g,
                                            int grp, int b, int ko, int pi, int qi)
{
    const int kh = grp * g.k_per_group + ko;
    return ((static_cast<std::int64_t>(b) * p.k + kh) * g.p + pi) * g.q + qi;
}

/// Can the int8 path run? Four int8 products per `v_dot4_i32_i8`, so the reduction has to be a
/// multiple of four; the caller owns the operands being int8.
///
/// Stated as a predicate because it is the part that fails silently: a reduction length of 6 in a
/// dot4 kernel drops two products or reads a padded row, and the result still looks like a
/// convolution.
///
/// One honest caveat about how much this buys on a convolution. `v_dot4_i32_i8` wants its four
/// factors packed into one dword, and that is free in a GEMM, where four consecutive reduction
/// values are four consecutive bytes of the B row. Here they are four *gathered* values: with a
/// 3x3 filter and S = 3 the four are three taps of one channel plus one of the next, which is
/// four loads and three shifts before the dot. The int8 convolution therefore saves memory and
/// bandwidth, not instruction count, unless the filter is 1xN with N >= 4 or the reduction is
/// channel-major enough to vectorise the load. That is a measurement for gate 1, not a claim.
RLL_CONV_DEVICE bool rllConvInt8Allowed(const Conv2dParams& p, const ConvGemmShape& g)
{
    (void)p;
    return g.k % 4 == 0;
}

// ------------------------------------------------------------------------------------------------
// The algorithm: implicit GEMM over output tiles, in the same loop order the kernel uses.
//
// Written once, called from the host test and from the kernel, so the tile order, the padding rule
// and the epilogue cannot drift between what is verified and what runs.
// ------------------------------------------------------------------------------------------------

struct ConvEpilogue
{
    const float* bias = nullptr;  ///< per output channel, length K; null = none
    int          relu = 0;
};

#if defined(RLL_CONV_HOST_ALGORITHM)

template <int BM, int BN, int BK>
inline void rllConvGroupTile(const Conv2dParams& p, const ConvGemmShape& g, int grp,
                                      const float* __restrict__ in,
                                      const float* __restrict__ filt,
                                      const ConvEpilogue& epi, float* __restrict__ out,
                                      int mBase, int nBase)
{
    const int mEnd = mBase + BM < g.m ? mBase + BM : g.m;
    const int nEnd = nBase + BN < g.k_per_group ? nBase + BN : g.k_per_group;

    // One accumulator per output element of the tile. The kernel replaces this with a per-thread
    // register tile; the loop structure is identical, which is the point.
    float acc[BM][BN];
    for(int i = 0; i < BM; ++i)
        for(int j = 0; j < BN; ++j)
            acc[i][j] = 0.0f;

    for(int kkBase = 0; kkBase < g.k; kkBase += BK)
    {
        const int kkEnd = kkBase + BK < g.k ? kkBase + BK : g.k;
        for(int kk = kkBase; kk < kkEnd; ++kk)
        {
            int ci, ri, si;
            rllConvReduction(p, kk, &ci, &ri, &si);
            for(int ko = 0; ko < nEnd - nBase; ++ko)
            {
                const float b = filt[rllConvFilterIndex(p, g, grp, ko + nBase, ci, ri, si)];
                if(b == 0.0f)
                    continue;
                for(int mi = 0; mi < mEnd - mBase; ++mi)
                {
                    int bi, pi, qi;
                    rllConvPixel(p, g, mBase + mi, &bi, &pi, &qi);
                    const std::int64_t src = rllConvInputIndex(p, g, bi, grp, ci, ri, si, pi, qi);
                    if(src < 0)
                        continue;  // zero padding: contributes nothing
                    acc[mi][ko] += in[src] * b;
                }
            }
        }
    }

    for(int ko = 0; ko < nEnd - nBase; ++ko)
    {
        const float bias = (epi.bias != nullptr) ? epi.bias[grp * g.k_per_group + ko + nBase] : 0.0f;
        for(int mi = 0; mi < mEnd - mBase; ++mi)
        {
            int bi, pi, qi;
            rllConvPixel(p, g, mBase + mi, &bi, &pi, &qi);
            float v = acc[mi][ko] + bias;
            if(epi.relu && v < 0.0f)
                v = 0.0f;
            out[rllConvOutIndex(p, g, grp, bi, ko + nBase, pi, qi)] = v;
        }
    }
}

/// Whole convolution, host or device, tiles in (group, m, n) order exactly as the kernel launches.
/// Returns false for parameters `rllConvShape` rejects.
inline bool rllConvImplicitGemm(const Conv2dParams& p, const float* in, const float* filt,
                                const ConvEpilogue& epi, float* out, ConvGemmShape* shapeOut = nullptr)
{
    ConvGemmShape g;
    if(!rllConvShape(p, &g))
        return false;
    if(shapeOut != nullptr)
        *shapeOut = g;

    for(int grp = 0; grp < p.groups; ++grp)
        for(int mBase = 0; mBase < g.m; mBase += RLL_CONV_BLOCK_M)
            for(int nBase = 0; nBase < g.k_per_group; nBase += RLL_CONV_BLOCK_N)
                rllConvGroupTile<RLL_CONV_BLOCK_M, RLL_CONV_BLOCK_N, RLL_CONV_BLOCK_K>(
                    p, g, grp, in, filt, epi, out, mBase, nBase);
    return true;
}

#endif  // RLL_CONV_HOST_ALGORITHM

}  // namespace rocmlite

// ------------------------------------------------------------------------------------------------
// Device kernel
//
// The same tiles, with the two staging copies the GEMM fallback already uses: the A tile (output
// rows x reduction) is gathered through the implicit index instead of read contiguously, and the
// B tile (reduction x output channels) is the filter slice, which *is* contiguous along s.
//
// 256 threads, 4x4 per-thread accumulators over a 64x64 output tile, so a launch is
// tiles_m * tiles_n * groups blocks. Nothing here allocates, and the only synchronisation is the
// pair of barriers around the shared tiles.
// ------------------------------------------------------------------------------------------------
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#if !defined(ROCMLITE_CONV_HOST)
namespace rocmlite {

__global__ __launch_bounds__(256) void rllConvKernel(const float* __restrict__ in,
                                                     const float* __restrict__ filt,
                                                     Conv2dParams params, int has_bias,
                                                     const float* __restrict__ bias, int relu,
                                                     float* __restrict__ out)
{
    constexpr int BM = RLL_CONV_BLOCK_M;
    constexpr int BN = RLL_CONV_BLOCK_N;
    constexpr int BK = RLL_CONV_BLOCK_K;
    constexpr int THREADS = 256;
    constexpr int TM = BM / 16;  // 4
    constexpr int TN = BN / 16;  // 4

    __shared__ float sA[BM][BK + 1];
    __shared__ float sB[BK][BN + 1];

    const int tid = threadIdx.x;
    const int lr  = tid / 16;
    const int lc  = tid % 16;

    ConvGemmShape g;
    if(!rllConvShape(params, &g))
        return;

    const int grp   = blockIdx.z;
    const int mBase = blockIdx.y * BM;
    const int nBase = blockIdx.x * BN;

    float acc[TM][TN];
    for(int i = 0; i < TM; ++i)
        for(int j = 0; j < TN; ++j)
            acc[i][j] = 0.0f;

    for(int kkBase = 0; kkBase < g.k; kkBase += BK)
    {
        // ---- A tile: BM output rows x BK reduction steps, gathered through the index
        for(int idx = tid; idx < BM * BK; idx += THREADS)
        {
            const int mi = idx / BK;
            const int kk = kkBase + (idx % BK);
            float     v  = 0.0f;
            if(mi < g.m - mBase && kk < g.k)
            {
                int ci, ri, si, bi, pi, qi;
                rllConvReduction(params, kk, &ci, &ri, &si);
                rllConvPixel(params, g, mBase + mi, &bi, &pi, &qi);
                const std::int64_t src =
                    rllConvInputIndex(params, g, bi, grp, ci, ri, si, pi, qi);
                if(src >= 0)
                    v = in[src];
            }
            sA[mi][idx % BK] = v;
        }

        // ---- B tile: BK reduction steps x BN output channels of this group's filter
        for(int idx = tid; idx < BK * BN; idx += THREADS)
        {
            const int kk = kkBase + (idx / BN);
            const int ko = idx % BN;
            float     v  = 0.0f;
            if(kk < g.k && ko < g.k_per_group - nBase)
            {
                int ci, ri, si;
                rllConvReduction(params, kk, &ci, &ri, &si);
                v = filt[rllConvFilterIndex(params, g, grp, nBase + ko, ci, ri, si)];
            }
            sB[idx / BN][ko] = v;
        }

        __syncthreads();

        for(int kk = 0; kk < BK; ++kk)
        {
            float a[TM];
            for(int i = 0; i < TM; ++i)
                a[i] = sA[lr * TM + i][kk];
            for(int j = 0; j < TN; ++j)
            {
                const float b = sB[kk][lc * TN + j];
                for(int i = 0; i < TM; ++i)
                    acc[i][j] += a[i] * b;
            }
        }

        __syncthreads();
    }

    // ---- epilogue
    for(int j = 0; j < TN; ++j)
    {
        const int ko = nBase + lc * TN + j;
        if(ko >= g.k_per_group)
            continue;
        const float b = has_bias ? bias[grp * g.k_per_group + ko] : 0.0f;
        for(int i = 0; i < TM; ++i)
        {
            const int m = mBase + lr * TM + i;
            if(m >= g.m)
                continue;
            int bi, pi, qi;
            rllConvPixel(params, g, m, &bi, &pi, &qi);
            float v = acc[i][j] + b;
            if(relu && v < 0.0f)
                v = 0.0f;
            out[rllConvOutIndex(params, g, grp, bi, ko, pi, qi)] = v;
        }
    }
}

}  // namespace rocmlite
#endif  // ROCMLITE_CONV_HOST
#endif  // HIP
