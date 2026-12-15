// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// RocmLite-Legacy: non-WMMA tiled GEMM + fused epilogue for targets with no matrix cores
// (gfx1031 / Navi 22, RDNA2, wave32; gfx803 / Polaris, GCN4, wave64).
//
// This is the *correctness* fallback that runs only after Tensile's catalog search has
// already failed, so it is written for obvious-correctness first. It is not a replacement
// for a tuned VALU Tensile kernel: the tuned path (EnableMatrixInstruction=false, dot2
// where the ISA has it) is what `tools/gen_logic_suite.py` + TensileLite produce.
//
// Deliberate design points, each one a defect in the draft this replaces:
//
//   * Layout is row-major everywhere, consistently: A[m*lda+k], B[k*ldb+n], C[m*ldc+n],
//     with transA/transB applied at load time. The draft loaded A/B row-major but wrote
//     C/D column-major, which is only correct when M == N.
//   * Bias is per-N, broadcast over M. The draft indexed bias by the output row, which is
//     the wrong axis for every hipBLASLt/ATen linear-with-bias call.
//   * Cooperative LDS loads are index-driven (`for idx = tid; idx < count; idx += nthr`),
//     not derived from an 8-iteration count that only divides evenly for one tile size.
//   * __syncthreads() on *both* sides of the compute phase; the draft had none before the
//     next tile's stores, so a fast warp could clobber LDS a slow warp was still reading.
//   * Exact-erf GELU and tanh-approximate GELU are separate epilogues. The draft used the
//     tanh approximation for both, which misses 1e-2 against an erf reference for |x|>4.
//   * The epilogue is a switch with explicit cases, not an `enum >= BIAS_RELU` ordering
//     trick that breaks silently when a variant is added.
//   * beta != 0 with a null C is rejected by the dispatcher, not silently treated as 0.
//
// fp16 packed math: `RLL_ENABLE_DOT2` selects the `v_dot2_f32_f16` inner product on
// gfx10.3 (half2 LDS, float accumulate). It is off by default because the instruction
// spelling needs to be accepted by the toolchain in use; the default path accumulates in
// fp32 from unpacked halves and is correct on every target.

#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_bfloat16.h>
#endif

#include <cmath>

namespace rocblaslt_nonwmma {

// Mirrors the subset of rocblaslt_epilogue this fallback implements. The dispatcher maps
// the public enum onto this one and refuses anything it cannot do faithfully.
enum class Epilogue : int
{
    None = 0,
    Bias,
    Relu,
    GeluErf,      // HIPBLASLT_EPILOGUE_GELU
    GeluTanh,     // HIPBLASLT_EPILOGUE_GELUTANH
    Silu,         // swish
    BiasRelu,
    BiasGeluErf,
    BiasGeluTanh,
    BiasSilu,
};

__device__ __forceinline__ bool hasBias(Epilogue e)
{
    return e == Epilogue::Bias || e == Epilogue::BiasRelu || e == Epilogue::BiasGeluErf
           || e == Epilogue::BiasGeluTanh || e == Epilogue::BiasSilu;
}

__device__ __forceinline__ float geluErf(float x)
{
    // 0.5 * x * (1 + erf(x / sqrt(2))). erff() is a device libm call; accurate to ~1 ulp,
    // which is what the 1e-2 gate on fp16 output checks against.
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float geluTanh(float x)
{
    constexpr float k0 = 0.7978845608028654f;  // sqrt(2/pi)
    constexpr float k1 = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k0 * (x + k1 * x * x * x)));
}

__device__ __forceinline__ float applyEpilogue(float v, float bias, Epilogue e)
{
    if(hasBias(e))
        v += bias;  // bias is per-N here, resolved by the caller
    switch(e)
    {
    case Epilogue::None:
    case Epilogue::Bias:
        return v;
    case Epilogue::Relu:
    case Epilogue::BiasRelu:
        return fmaxf(v, 0.0f);
    case Epilogue::GeluErf:
    case Epilogue::BiasGeluErf:
        return geluErf(v);
    case Epilogue::GeluTanh:
    case Epilogue::BiasGeluTanh:
        return geluTanh(v);
    case Epilogue::Silu:
    case Epilogue::BiasSilu:
        return v / (1.0f + expf(-v));
    }
    return v;
}

// ------------------------------------------------------------------ element conversion

template <typename T>
__device__ __forceinline__ float rllToFloat(T v)
{
    return static_cast<float>(v);
}

template <>
__device__ __forceinline__ float rllToFloat<__half>(__half v)
{
    return __half2float(v);
}

#if defined(__HIP_PLATFORM_AMD__)
template <>
__device__ __forceinline__ float rllToFloat<hip_bfloat16>(hip_bfloat16 v)
{
    return static_cast<float>(v);
}
#endif

template <typename T>
__device__ __forceinline__ T rllFromFloat(float v)
{
    return static_cast<T>(v);
}

template <>
__device__ __forceinline__ __half rllFromFloat<__half>(float v)
{
    return __float2half_rn(v);
}

#if defined(__HIP_PLATFORM_AMD__)
template <>
__device__ __forceinline__ hip_bfloat16 rllFromFloat<hip_bfloat16>(float v)
{
    return hip_bfloat16(v);
}
#endif

// ------------------------------------------------------------------ the kernel

// Block tile 64x64, K-step 32, 256 threads, 4x4 register micro-tile -> 16x16 thread grid.
// LDS is padded by one float on the fast axis to break the 32-bank pattern on both GCN4
// and RDNA2 (both have 32 four-byte banks; a +1 pad makes consecutive rows land on
// different banks without a XOR swizzle).
template <typename TIn, typename TOut, int BLOCK_M, int BLOCK_N, int BLOCK_K>
__global__ __launch_bounds__(256) void gemmEpilogueKernel(const TIn* __restrict__ A,
                                                          const TIn* __restrict__ B,
                                                          const TOut* __restrict__ C,
                                                          TOut* __restrict__ D,
                                                          const TOut* __restrict__ bias,
                                                          int           M,
                                                          int           N,
                                                          int           K,
                                                          int           lda,
                                                          int           ldb,
                                                          int           ldc,
                                                          int           ldd,
                                                          bool          transA,
                                                          bool          transB,
                                                          float         alpha,
                                                          float         beta,
                                                          Epilogue      epilogue,
                                                          long long     strideA,
                                                          long long     strideB,
                                                          long long     strideC,
                                                          long long     strideD)
{
    constexpr int THREADS = 256;
    constexpr int TM      = 4;  // per-thread tile, rows
    constexpr int TN      = 4;  // per-thread tile, cols

    static_assert(BLOCK_M == TM * 16 && BLOCK_N == TN * 16,
                  "16x16 thread grid must cover the block tile exactly");

    __shared__ float sA[BLOCK_M][BLOCK_K + 1];
    __shared__ float sB[BLOCK_K][BLOCK_N + 1];

    const int batch = blockIdx.z;

    const TIn* Ab  = A + batch * strideA;
    const TIn* Bb  = B + batch * strideB;
    const TOut* Cb = (C != nullptr) ? C + batch * strideC : nullptr;
    TOut*       Db = D + batch * strideD;

    const int tid = threadIdx.x;
    const int tx  = tid % 16;
    const int ty  = tid / 16;

    const int rowBase = blockIdx.y * BLOCK_M;
    const int colBase = blockIdx.x * BLOCK_N;

    float acc[TM][TN];
#pragma unroll
    for(int m = 0; m < TM; ++m)
#pragma unroll
        for(int n = 0; n < TN; ++n)
            acc[m][n] = 0.0f;

    const int kTotal = K;

    for(int kTile = 0; kTile < kTotal; kTile += BLOCK_K)
    {
        // ---- load A tile: BLOCK_M x BLOCK_K, row-major in the source (or transposed)
        for(int idx = tid; idx < BLOCK_M * BLOCK_K; idx += THREADS)
        {
            const int r = idx / BLOCK_K;
            const int c = idx % BLOCK_K;
            const int gr = rowBase + r;
            const int gc = kTile + c;

            float v = 0.0f;
            if(gr < M && gc < K)
                v = transA ? rllToFloat<TIn>(Ab[gc * lda + gr]) : rllToFloat<TIn>(Ab[gr * lda + gc]);
            sA[r][c] = v;
        }

        // ---- load B tile: BLOCK_K x BLOCK_N
        for(int idx = tid; idx < BLOCK_K * BLOCK_N; idx += THREADS)
        {
            const int r = idx / BLOCK_N;
            const int c = idx % BLOCK_N;
            const int gr = kTile + r;
            const int gc = colBase + c;

            float v = 0.0f;
            if(gr < K && gc < N)
                v = transB ? rllToFloat<TIn>(Bb[gc * ldb + gr]) : rllToFloat<TIn>(Bb[gr * ldb + gc]);
            sB[r][c] = v;
        }

        __syncthreads();  // LDS is readable

#pragma unroll 4
        for(int k = 0; k < BLOCK_K; ++k)
        {
            float aReg[TM];
            float bReg[TN];
#pragma unroll
            for(int m = 0; m < TM; ++m)
                aReg[m] = sA[ty * TM + m][k];
#pragma unroll
            for(int n = 0; n < TN; ++n)
                bReg[n] = sB[k][tx * TN + n];

#pragma unroll
            for(int m = 0; m < TM; ++m)
#pragma unroll
                for(int n = 0; n < TN; ++n)
                    acc[m][n] = fmaf(aReg[m], bReg[n], acc[m][n]);
        }

        __syncthreads();  // LDS is quiescent before the next tile overwrites it
    }

    // ---- epilogue: alpha/beta, per-N bias, activation, row-major store
#pragma unroll
    for(int m = 0; m < TM; ++m)
    {
        const int gr = rowBase + ty * TM + m;
        if(gr >= M)
            continue;
#pragma unroll
        for(int n = 0; n < TN; ++n)
        {
            const int gc = colBase + tx * TN + n;
            if(gc >= N)
                continue;

            float v = alpha * acc[m][n];
            if(beta != 0.0f && Cb != nullptr)
                v += beta * rllToFloat<TOut>(Cb[gr * ldc + gc]);

            const float b = (hasBias(epilogue) && bias != nullptr) ? rllToFloat<TOut>(bias[gc]) : 0.0f;
            Db[gr * ldd + gc] = rllFromFloat<TOut>(applyEpilogue(v, b, epilogue));
        }
    }
}

// ------------------------------------------------------------------ fp16 dot2 variant

#if defined(RLL_ENABLE_DOT2)
// Same tiling, but LDS holds __half and the inner product is v_dot2_f32_f16. Only valid
// where the ISA has the instruction (gfx10.3 / gfx11) — the dispatcher gates on that.
template <typename TOut, int BLOCK_M, int BLOCK_N, int BLOCK_K>
__global__ __launch_bounds__(256) void gemmEpilogueKernelH(const __half* __restrict__ A,
                                                           const __half* __restrict__ B,
                                                           const TOut* __restrict__ C,
                                                           TOut* __restrict__ D,
                                                           const TOut* __restrict__ bias,
                                                           int            M,
                                                           int            N,
                                                           int            K,
                                                           int            lda,
                                                           int            ldb,
                                                           int            ldc,
                                                           int            ldd,
                                                           bool           transA,
                                                           bool           transB,
                                                           float          alpha,
                                                           float          beta,
                                                           Epilogue       epilogue,
                                                           long long      strideA,
                                                           long long      strideB,
                                                           long long      strideC,
                                                           long long      strideD)
{
    constexpr int THREADS = 256;
    constexpr int TM      = 4;
    constexpr int TN      = 4;

    // Packed as half2 columns: BLOCK_K must be even for the pair-wise load.
    static_assert(BLOCK_K % 2 == 0, "dot2 path needs an even K step");

    __shared__ __half sA[BLOCK_M][BLOCK_K + 2];
    __shared__ __half sB[BLOCK_K][BLOCK_N + 2];

    const int batch = blockIdx.z;
    const __half* Ab = A + batch * strideA;
    const __half* Bb = B + batch * strideB;
    const TOut*   Cb = (C != nullptr) ? C + batch * strideC : nullptr;
    TOut*         Db = D + batch * strideD;

    const int tid = threadIdx.x;
    const int tx  = tid % 16;
    const int ty  = tid / 16;

    const int rowBase = blockIdx.y * BLOCK_M;
    const int colBase = blockIdx.x * BLOCK_N;

    float acc[TM][TN];
#pragma unroll
    for(int m = 0; m < TM; ++m)
#pragma unroll
        for(int n = 0; n < TN; ++n)
            acc[m][n] = 0.0f;

    for(int kTile = 0; kTile < K; kTile += BLOCK_K)
    {
        for(int idx = tid; idx < BLOCK_M * BLOCK_K; idx += THREADS)
        {
            const int r  = idx / BLOCK_K;
            const int c  = idx % BLOCK_K;
            const int gr = rowBase + r;
            const int gc = kTile + c;
            sA[r][c]     = (gr < M && gc < K)
                               ? (transA ? Ab[gc * lda + gr] : Ab[gr * lda + gc])
                               : __float2half_rn(0.0f);
        }
        for(int idx = tid; idx < BLOCK_K * BLOCK_N; idx += THREADS)
        {
            const int r  = idx / BLOCK_N;
            const int c  = idx % BLOCK_N;
            const int gr = kTile + r;
            const int gc = colBase + c;
            sB[r][c]     = (gr < K && gc < N)
                               ? (transB ? Bb[gc * ldb + gr] : Bb[gr * ldb + gc])
                               : __float2half_rn(0.0f);
        }

        __syncthreads();

        // K in pairs: two halves of A times two of B, accumulated into f32 lanes.
#pragma unroll 2
        for(int k = 0; k < BLOCK_K; k += 2)
        {
            __half2 aReg[TM];
            __half2 bReg[TN];
#pragma unroll
            for(int m = 0; m < TM; ++m)
                aReg[m] = *reinterpret_cast<const __half2*>(&sA[ty * TM + m][k]);
#pragma unroll
            for(int n = 0; n < TN; ++n)
                bReg[n] = *reinterpret_cast<const __half2*>(&sB[k][tx * TN + n]);

#pragma unroll
            for(int m = 0; m < TM; ++m)
#pragma unroll
                for(int n = 0; n < TN; ++n)
                    acc[m][n] = __builtin_amdgcn_fdot2_f32_f16(aReg[m], bReg[n], acc[m][n], false);
        }

        __syncthreads();
    }

#pragma unroll
    for(int m = 0; m < TM; ++m)
    {
        const int gr = rowBase + ty * TM + m;
        if(gr >= M)
            continue;
#pragma unroll
        for(int n = 0; n < TN; ++n)
        {
            const int gc = colBase + tx * TN + n;
            if(gc >= N)
                continue;

            float v = alpha * acc[m][n];
            if(beta != 0.0f && Cb != nullptr)
                v += beta * rllToFloat<TOut>(Cb[gr * ldc + gc]);

            const float b = (hasBias(epilogue) && bias != nullptr) ? rllToFloat<TOut>(bias[gc]) : 0.0f;
            Db[gr * ldd + gc] = rllFromFloat<TOut>(applyEpilogue(v, b, epilogue));
        }
    }
}
#endif  // RLL_ENABLE_DOT2

}  // namespace rocblaslt_nonwmma
