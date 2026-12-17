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
//   * ...and `transposeOut` is how a *column-major* C/D is served: hipBLASLt stores a matrix
//     column-major unless the layout says otherwise, so the native row-major store was right
//     for `HIPBLASLT_ORDER_ROW` and silently transposed for everything else. The flag mirrors
//     transA/transB on the output side; the dispatcher derives it from the descriptor
//     (`runtime/non_wmma_policy.hpp`) and `tests/gemm_emul_check.cpp` runs the kernel both ways
//     against a reference, so this is an executed claim and not a comment.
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
// fp16 inner product: two kernels. The generic one accumulates in fp32 from unpacked halves
// and is correct everywhere; the packed one feeds half2 pairs to `v_dot2_f32_f16` where the
// ISA has it (LLVM FeatureDot10Insts: gfx906, gfx10.x, gfx11.x) and the dispatcher picks it by
// asking the device, not by a compile-time switch - one fat binary serves several targets.

#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_bfloat16.h>
#endif

#include "dot_scalar.hpp"

#include <cmath>
#include <type_traits>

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

__host__ __device__ __forceinline__ bool hasBias(Epilogue e)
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

// ------------------------------------------------------------------ dot2 primitive

// `v_dot2_f32_f16` / `v_dot2acc_f32_f16` is gated on LLVM's `FeatureDot10Insts`, and
// FeatureISAVersion10_3_0 (which gfx1030 *and* gfx1031 share) enables Dot1/Dot2/Dot5/Dot6/
// Dot7/Dot10. So RDNA2 does have the instruction - and the clang builtin that emits it is
// `__builtin_amdgcn_fdot2(half2, half2, float, clamp)`. (An older revision of this file called
// `__builtin_amdgcn_fdot2_f32_f16`, which does not exist: that name appears nowhere in
// clang's builtin table. The path could not have compiled.)
//
// The helper keeps the instruction optional at compile time so the same source builds for
// gfx803 (no dot2) and gfx1031 (dot2), which matters because one fat binary serves many
// targets: each device image resolves this independently.
#if defined(__has_builtin)
#if __has_builtin(__builtin_amdgcn_fdot2)
#define RLL_HAVE_AMDGPU_FDOT2 1
#endif
#endif
#ifndef RLL_HAVE_AMDGPU_FDOT2
#define RLL_HAVE_AMDGPU_FDOT2 0
#endif

// ... but `__has_builtin` only says this clang knows the builtin. It does not say the device image
// can execute the instruction, and a fat binary built from this one source for several targets
// resolves each image separately. gfx803, gfx900/gfx90c and RDNA1 have no `v_dot2_f32_f16`
// (`FeatureVOP3PInsts` is `FeatureGFX9`, and RDNA1's dot support is unverified here), so the
// instruction path is turned off for them explicitly. On the 580 that is the difference between a
// kernel that runs the two-FMA body and one that cannot be assembled at all.
#if defined(__gfx803__) || defined(__gfx900__) || defined(__gfx902__) || defined(__gfx90c__) \
    || defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__)
#undef RLL_HAVE_AMDGPU_FDOT2
#define RLL_HAVE_AMDGPU_FDOT2 0
#endif

__device__ __forceinline__ float rllFdot2(const __half2 a, const __half2 b, float acc)
{
#if RLL_HAVE_AMDGPU_FDOT2
    return __builtin_amdgcn_fdot2(a, b, acc, false);
#else
    // Two FMAs, in the same order the instruction would sum them.
    const float2 af = __half22float2(a);
    const float2 bf = __half22float2(b);
    return fmaf(af.x, bf.x, fmaf(af.y, bf.y, acc));
#endif
}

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
                                                          bool          transposeOut,
                                                          float         alpha,
                                                          float         beta,
                                                          const float* __restrict__ alpha_dev,
                                                          const float* __restrict__ beta_dev,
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
    // Alpha/beta may live in device memory: load on-device (no host D2H sync, capture-safe).
    const float a = alpha_dev ? *alpha_dev : alpha;
    const float bscale = beta_dev ? *beta_dev : beta;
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

            float v = a * acc[m][n];
            if(bscale != 0.0f && Cb != nullptr)
                v += bscale * rllToFloat<TOut>(
                    Cb[transposeOut ? gc * ldc + gr : gr * ldc + gc]);

            const float bb = (hasBias(epilogue) && bias != nullptr) ? rllToFloat<TOut>(bias[gc]) : 0.0f;
            Db[transposeOut ? gc * ldd + gr : gr * ldd + gc]
                = rllFromFloat<TOut>(applyEpilogue(v, bb, epilogue));
        }
    }
}

// ------------------------------------------------------------------ fp16 dot2 variant

/// Two halves as one register, without a type-punned load: the same reason `pgLoad32` uses
/// `__builtin_memcpy` -- it is one dword load on the device and it is not an aliasing violation on
/// a host compiler, which is what lets this file be type-checked (and its sibling kernel executed)
/// outside hipcc. Alignment comes from the staging stride: `BLOCK_K + 2` halves is an even number
/// of halves, so `&sA[r][k]` is 4-byte aligned for every even `k`.
__device__ __forceinline__ __half2 rllLoadHalf2(const __half* p)
{
    __half2 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

// ------------------------------------------------------------------ fp16 dot2 variant


//
// Two defects in the first draft of this kernel, both fixed here:
//
//  1. it packed B along N (`&sB[k][tx * TN + n]` reinterpreted as __half2), so the pair fed to
//     the dot product was (B[k][c], B[k][c+1]) instead of (B[k][c], B[k+1][c]). The dot was
//     summing the wrong operands - a wrong answer, not a slow one. B is now staged transposed
//     (sBt[n][k] = B[k][n]) so the two halves of a register are two consecutive K values.
//  2. for odd `n` that address is 2-byte aligned and the __half2 load is unaligned: illegal in
//     LDS. With the transposed staging and an even K step, every packed load is 4-byte aligned
//     (row stride BLOCK_K + 2 halves = even number of halves).
//
// No #if guards the whole kernel any more: rllFdot2 degrades to two FMAs where the instruction
// does not exist, so this always compiles and the dispatcher picks it only on dot2-capable
// hardware.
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
                                                           bool           transposeOut,
                                                           float          alpha,
                                                           float          beta,
                                                           const float* __restrict__ alpha_dev,
                                                           const float* __restrict__ beta_dev,
                                                           Epilogue       epilogue,
                                                           long long      strideA,
                                                           long long      strideB,
                                                           long long      strideC,
                                                           long long      strideD)
{
    constexpr int THREADS = 256;
    constexpr int TM      = 4;
    constexpr int TN      = 4;

    // Packed as half2 along K: BLOCK_K must be even, and the padded stride must stay even so
    // every pair load is 4-byte aligned.
    static_assert(BLOCK_K % 2 == 0, "dot2 path needs an even K step");
    static_assert((BLOCK_K + 2) % 2 == 0, "padded K stride must stay 4-byte aligned");
    static_assert(BLOCK_M == TM * 16 && BLOCK_N == TN * 16, "16x16 thread grid must cover the tile");

    // __align__(16) is load-bearing, not decoration: __half is only guaranteed 2-byte aligned,
    // so without it a 4-byte half2 load out of sA/sBt is an unaligned LDS access. The even padded
    // stride keeps every row start aligned once the base is.
    __shared__ __align__(16) __half sA[BLOCK_M][BLOCK_K + 2];    // A[row][k]
    __shared__ __align__(16) __half sBt[BLOCK_N][BLOCK_K + 2];   // B transposed: sBt[col][k] == B[k][col]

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
        // A tile: BLOCK_M x BLOCK_K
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
        // B tile, transposed on the way in: index by (column, k).
        for(int idx = tid; idx < BLOCK_K * BLOCK_N; idx += THREADS)
        {
            const int r  = idx / BLOCK_N;   // k within the tile
            const int c  = idx % BLOCK_N;   // column within the tile
            const int gr = kTile + r;
            const int gc = colBase + c;
            sBt[c][r]    = (gr < K && gc < N)
                               ? (transB ? Bb[gc * ldb + gr] : Bb[gr * ldb + gc])
                               : __float2half_rn(0.0f);
        }

        __syncthreads();

        // K in pairs, both operands packed along K.
#pragma unroll 2
        for(int k = 0; k < BLOCK_K; k += 2)
        {
            __half2 aReg[TM];
            __half2 bReg[TN];
#pragma unroll
            for(int m = 0; m < TM; ++m)
                aReg[m] = rllLoadHalf2(&sA[ty * TM + m][k]);
#pragma unroll
            for(int n = 0; n < TN; ++n)
                bReg[n] = rllLoadHalf2(&sBt[tx * TN + n][k]);

#pragma unroll
            for(int m = 0; m < TM; ++m)
#pragma unroll
                for(int n = 0; n < TN; ++n)
                    acc[m][n] = rllFdot2(aReg[m], bReg[n], acc[m][n]);
        }

        __syncthreads();
    }

    // Alpha/beta may live in device memory: load on-device (no host D2H sync, capture-safe).
    const float a = alpha_dev ? *alpha_dev : alpha;
    const float bscale = beta_dev ? *beta_dev : beta;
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

            float v = a * acc[m][n];
            if(bscale != 0.0f && Cb != nullptr)
                v += bscale * rllToFloat<TOut>(
                    Cb[transposeOut ? gc * ldc + gr : gr * ldc + gc]);

            const float bb = (hasBias(epilogue) && bias != nullptr) ? rllToFloat<TOut>(bias[gc]) : 0.0f;
            Db[transposeOut ? gc * ldd + gr : gr * ldd + gc]
                = rllFromFloat<TOut>(applyEpilogue(v, bb, epilogue));
        }
    }
}

// ------------------------------------------------------------------ int8 / int4 dot primitives
//
// Verified against clang's builtin table (clang/include/clang/Basic/BuiltinsAMDGPU.td, which
// carries the subtarget feature each builtin requires):
//
//   __builtin_amdgcn_sdot4  int(int, int, int, clamp)              requires dot1-insts
//   __builtin_amdgcn_udot4  uint(uint, uint, uint, clamp)          requires dot7-insts
//   __builtin_amdgcn_sdot8  int(int, int, int, clamp)              requires dot1-insts
//   __builtin_amdgcn_udot8  uint(uint, uint, uint, clamp)          requires dot7-insts
//   __builtin_amdgcn_sudot4 int(bool, int, bool, int, int, clamp)  requires dot8-insts  (gfx11+)
//
// LLVM's FeatureISAVersion10_3_0 -- shared by gfx1030 and gfx1031 -- enables Dot1 and Dot7 and
// does not enable Dot8. So RDNA2 has v_dot4_i32_i8, v_dot4_u32_u8, v_dot8_i32_i4 and
// v_dot8_u32_u4, and has *no* mixed-signedness dot. That last point is the real constraint on
// 4-bit inference: there is no v_dot4_i32_iu8 on RDNA2, so weights in int4 must be sign-extended
// to int8 before a dot4 of (int4 weights x int8 activations) can use the instruction at all.
//
// Element order inside the packed dword is the instruction's, not ours: element i of the dot is
// the byte at bits [8i+7:8i] (and, for dot8, the nibble at bits [4i+3:4i]). Reading four
// consecutive int8 from a little-endian byte array therefore gives the order the instruction
// expects with no byte shuffling - which is why the kernels below stage bytes and load dwords.
#if defined(__has_builtin)
#if __has_builtin(__builtin_amdgcn_sdot4)
#define RLL_HAVE_AMDGPU_SDOT4 1
#endif
#if __has_builtin(__builtin_amdgcn_udot4)
#define RLL_HAVE_AMDGPU_UDOT4 1
#endif
#if __has_builtin(__builtin_amdgcn_sdot8)
#define RLL_HAVE_AMDGPU_SDOT8 1
#endif
#if __has_builtin(__builtin_amdgcn_udot8)
#define RLL_HAVE_AMDGPU_UDOT8 1
#endif
#endif
#ifndef RLL_HAVE_AMDGPU_SDOT4
#define RLL_HAVE_AMDGPU_SDOT4 0
#endif
#ifndef RLL_HAVE_AMDGPU_UDOT4
#define RLL_HAVE_AMDGPU_UDOT4 0
#endif
#ifndef RLL_HAVE_AMDGPU_SDOT8
#define RLL_HAVE_AMDGPU_SDOT8 0
#endif
#ifndef RLL_HAVE_AMDGPU_UDOT8
#define RLL_HAVE_AMDGPU_UDOT8 0
#endif

// The fallbacks live in dot_scalar.hpp, shared with the CPU model check so the two cannot
// drift apart; what is left here is only the choice of instruction.
__device__ __forceinline__ int rllSdot4(int a, int b, int acc)
{
#if RLL_HAVE_AMDGPU_SDOT4
    return __builtin_amdgcn_sdot4(a, b, acc, false);
#else
    return rllScalarSdot4(a, b, acc);
#endif
}

__device__ __forceinline__ unsigned rllUdot4(unsigned a, unsigned b, unsigned acc)
{
#if RLL_HAVE_AMDGPU_UDOT4
    return __builtin_amdgcn_udot4(a, b, acc, false);
#else
    return rllScalarUdot4(a, b, acc);
#endif
}

// INT4: eight nibbles per dword, sign- or zero-extended per instruction. For a four-element INT4
// dot, pack the four nibbles into the low 16 bits and zero the upper 16 before calling dot8 --
// the upper four products are then 0 * 0 and drop out, which is cheaper than widening to int8.
__device__ __forceinline__ int rllSdot8(int a, int b, int acc)
{
#if RLL_HAVE_AMDGPU_SDOT8
    return __builtin_amdgcn_sdot8(a, b, acc, false);
#else
    return rllScalarSdot8(a, b, acc);
#endif
}

__device__ __forceinline__ unsigned rllUdot8(unsigned a, unsigned b, unsigned acc)
{
#if RLL_HAVE_AMDGPU_UDOT8
    return __builtin_amdgcn_udot8(a, b, acc, false);
#else
    return rllScalarUdot8(a, b, acc);
#endif
}

// ------------------------------------------------------------------ the int8 kernel
//
// Same tiling as the fp32 kernel (64x64 block, K-step 32, 16x16 thread grid, 4x4 per thread),
// same transposed staging for B, and the same reason: a dot4 consumes four consecutive *K*
// values, so the pair must be four values down a column of B, not four columns of a row.
//
// Contract checked by the dispatcher before this is launched: K % 4 == 0 (otherwise the last
// partial group would need masking, which is not implemented), alpha == 1, beta == 0, and the
// epilogue in {none, bias, relu, bias+relu}. Everything else is declined so the caller keeps a
// clean not_implemented instead of receiving a number that is subtly wrong.
template <typename T8, int BLOCK_M, int BLOCK_N, int BLOCK_K>
__global__ __launch_bounds__(256) void gemmEpilogueKernelI8(const T8* __restrict__ A,
                                                            const T8* __restrict__ B,
                                                            int* __restrict__ D,
                                                            const int* __restrict__ bias,
                                                            int       M,
                                                            int       N,
                                                            int       K,
                                                            int       lda,
                                                            int       ldb,
                                                            int       ldd,
                                                            bool      transA,
                                                            bool      transB,
                                                            bool      transposeOut,
                                                            bool      relu,
                                                            long long strideA,
                                                            long long strideB,
                                                            long long strideD)
{
    constexpr int  THREADS = 256;
    constexpr int  TM      = 4;
    constexpr int  TN      = 4;
    constexpr bool SIGNED  = std::is_same<T8, signed char>::value;

    static_assert(BLOCK_K % 4 == 0, "dot4 path needs a K step that is a multiple of 4");
    // +4 keeps the row start 4-byte aligned for every k that is a multiple of 4, so the dword
    // load out of LDS is always legal.
    static_assert((BLOCK_K + 4) % 4 == 0, "padded K stride must keep dword alignment");
    static_assert(BLOCK_M == TM * 16 && BLOCK_N == TN * 16, "16x16 thread grid must cover the tile");

    // T8 is one byte, so the array default alignment is 1: __align__(16) is what makes the dword
    // loads below legal rather than lucky.
    __shared__ __align__(16) T8 sA[BLOCK_M][BLOCK_K + 4];    // A[row][k]
    __shared__ __align__(16) T8 sBt[BLOCK_N][BLOCK_K + 4];   // B transposed: sBt[col][k] == B[k][col]

    const int batch = blockIdx.z;
    const T8* Ab    = A + batch * strideA;
    const T8* Bb    = B + batch * strideB;
    int*      Db    = D + batch * strideD;

    const int tid = threadIdx.x;
    const int tx  = tid % 16;
    const int ty  = tid / 16;

    const int rowBase = blockIdx.y * BLOCK_M;
    const int colBase = blockIdx.x * BLOCK_N;

    int acc[TM][TN];
#pragma unroll
    for(int m = 0; m < TM; ++m)
#pragma unroll
        for(int n = 0; n < TN; ++n)
            acc[m][n] = 0;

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
                               : static_cast<T8>(0);
        }
        for(int idx = tid; idx < BLOCK_K * BLOCK_N; idx += THREADS)
        {
            const int r  = idx / BLOCK_N;   // k within the tile
            const int c  = idx % BLOCK_N;   // column within the tile
            const int gr = kTile + r;
            const int gc = colBase + c;
            sBt[c][r]    = (gr < K && gc < N)
                               ? (transB ? Bb[gc * ldb + gr] : Bb[gr * ldb + gc])
                               : static_cast<T8>(0);
        }

        __syncthreads();

        // k in groups of four, both operands packed along K; element k sits in bits 8*(k%4).
#pragma unroll 2
        for(int k = 0; k < BLOCK_K; k += 4)
        {
            int aW[TM];
            int bW[TN];
#pragma unroll
            for(int m = 0; m < TM; ++m)
                aW[m] = *reinterpret_cast<const int*>(&sA[ty * TM + m][k]);
#pragma unroll
            for(int n = 0; n < TN; ++n)
                bW[n] = *reinterpret_cast<const int*>(&sBt[tx * TN + n][k]);

#pragma unroll
            for(int m = 0; m < TM; ++m)
#pragma unroll
                for(int n = 0; n < TN; ++n)
                {
                    if(SIGNED)
                        acc[m][n] = rllSdot4(aW[m], bW[n], acc[m][n]);
                    else
                        acc[m][n] = static_cast<int>(rllUdot4(static_cast<unsigned>(aW[m]),
                                                             static_cast<unsigned>(bW[n]),
                                                             static_cast<unsigned>(acc[m][n])));
                }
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

            int v = acc[m][n];
            if(bias != nullptr)
                v += bias[gc];
            if(relu && v < 0)
                v = 0;
            Db[transposeOut ? gc * ldd + gr : gr * ldd + gc] = v;
        }
    }
}


}  // namespace rocblaslt_nonwmma
