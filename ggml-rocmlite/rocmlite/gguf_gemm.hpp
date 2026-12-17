// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// RocmLite-Legacy: fused dequantise-and-multiply for GGUF block formats.
//
// Why this operator exists
// ------------------------
// No GPU in this edition's scope has a 4-bit arithmetic instruction, and none has bf16
// arithmetic that is usable at rate: gfx803 has no packed fp16 at all, gfx900 has packed
// fp16 but no dot, gfx906 and gfx1031 have dot2/dot4/dot8. So a quantised weight matrix is
// not something the hardware consumes -- it is something software unpacks, and the only
// real decision is *what it unpacks into* before the multiply. That decision is the rung:
//
//   rung 0  RLL_GGUF_RUNG_FMA   dequantise to fp32, `fmaf`, four independent accumulators
//   rung 1  RLL_GGUF_RUNG_F16   dequantise to fp16 and pair the values; the pair goes to
//                               `v_dot2_f32_f16` where the ISA has it, two `fmaf` otherwise
//   rung 2  RLL_GGUF_RUNG_I8    leave the weights as integers (Q8_0's bytes are already
//                               int8; Q4_0's nibbles are sign-extended losslessly), quantise
//                               the *activation* block to int8 against a per-block scale, and
//                               feed four products to one `v_dot4_i32_i8`
//
// Rung 0 is the reference behaviour. Rung 1 loses the low mantissa bits of the weight. Rung 2
// loses the low bits of the *activation*, bounded below. None of the three is "faster" here:
// nothing in this repository has been timed, and this file makes no rate claim. What it does
// make is a correctness claim, checked on the host by `tests/gguf_gemm_check.cpp` against a
// `double` reference and against the quantisation bound derived in that file.
//
// Formats
// -------
// Q4_0 and Q8_0 follow ggml's `block_q4_0` / `block_q8_0` exactly: 32 values per block, one
// fp16 scale, and for Q4_0 sixteen bytes of nibbles where the *low* nibble of byte j is
// element j and the high nibble is element j+16. Q4_K (a 256-value super-block with 6-bit
// packed scales and minimums) is behind `RLL_GGUF_EXPERIMENTAL_Q4K`: the decode is checked
// against a packer written independently in the test from the same bit layout, which proves
// the decode is self-consistent and that the 6-bit split is handled -- it does *not* prove
// our reading matches a real `.gguf` file, because there is no file to read here. Off by
// default for that reason.
//
// Instruction gating
// ------------------
// The fast paths need two conditions, not one: the compiler must have the builtin *and* the
// device image must be an ISA that has the instruction. Gating on `__has_builtin` alone is a
// compiler-level test, and a fat binary built from one source for several targets would then
// take the instruction path on a device that cannot execute it. That is why the arch list
// below is part of the condition rather than a comment. When the list does not match -- a
// compiler that spells its target macro differently, or a part not listed -- the scalar body
// from `dot_scalar.hpp` runs instead: correct, and slower.
//
// Compiled as plain C++ by the host checks, as device code inside HIP.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

// `__builtin_memcpy` is a GCC/Clang builtin; MSVC has `memcpy` and not the builtin. This header is
// copied on its own by several tests (and by anyone vendoring it), so the two lines live here rather
// than in an include that only resolves inside this tree. `compat/rocmlite/portable.hpp` does the
// same job for the compat headers, where the wider set of builtins is used.
// Local fix: clang-cl (clang++ in MSVC mode) defines _MSC_VER but still provides
// __builtin_memcpy, and mapping it to std::memcpy breaks device compilation.
#if (defined(_MSC_VER) && !defined(__clang__)) || defined(ROCMLITE_FORCE_PORTABLE_BUILTINS)
#include <cstring>
#ifndef __builtin_memcpy
#define __builtin_memcpy std::memcpy
#endif
#endif

#include "dot_scalar.hpp"

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define RLL_GGUF_DEVICE __device__ __forceinline__
#else
#define RLL_GGUF_DEVICE inline
#endif

// --------------------------------------------------------------------------- instruction gates

// `v_dot2_f32_f16`: gfx906 (Vega 20) and gfx10.1 and later. Absent on gfx803 and gfx900,
// which is the whole reason rung 1 has a scalar body at all.
#if defined(__has_builtin)
#if __has_builtin(__builtin_amdgcn_fdot2)
#define RLL_GGUF_BUILTIN_FDOT2 1
#endif
#if __has_builtin(__builtin_amdgcn_sdot4)
#define RLL_GGUF_BUILTIN_SDOT4 1
#endif
#endif

// The rule is a deny list, and it is the same one `non_wmma_fallback.hpp` applies: the parts known
// to lack the instruction are excluded by name, everything else keeps it. An allow list would also
// be correct, but a compiler that spells its target macro differently would then silently cost the
// 6700 XT its dot -- a slow-but-correct surprise, which is the worse of the two failure modes.
#if defined(RLL_GGUF_BUILTIN_FDOT2) && !defined(__gfx803__) && !defined(__gfx900__) \
    && !defined(__gfx902__) && !defined(__gfx90c__) && !defined(__gfx1010__) \
    && !defined(__gfx1011__) && !defined(__gfx1012__)
#define RLL_GGUF_HAVE_FDOT2 1
#endif

// `v_dot4_i32_i8`: gfx906 and gfx10.1 and later. Not gfx803, not gfx900, not RDNA1.
#if defined(RLL_GGUF_BUILTIN_SDOT4) && !defined(__gfx803__) && !defined(__gfx900__) \
    && !defined(__gfx902__) && !defined(__gfx90c__) && !defined(__gfx1010__) \
    && !defined(__gfx1011__) && !defined(__gfx1012__)
#define RLL_GGUF_HAVE_SDOT4 1
#endif

#ifndef RLL_GGUF_HAVE_FDOT2
#define RLL_GGUF_HAVE_FDOT2 0
#endif
#ifndef RLL_GGUF_HAVE_SDOT4
#define RLL_GGUF_HAVE_SDOT4 0
#endif

#if RLL_GGUF_HAVE_FDOT2
#include <hip/hip_fp16.h>   // __half2, which the instruction path reinterprets
#endif

namespace rocblaslt_nonwmma {

// --------------------------------------------------------------------------- formats

constexpr int RLL_QK4_0 = 32;
constexpr int RLL_QK8_0 = 32;
constexpr int RLL_QK_K   = 256;
constexpr int RLL_K_SCALE_SIZE = 12;

/// ggml `block_q4_0`: 32 values, one fp16 scale, 16 bytes of nibbles (18 bytes total).
struct rllBlockQ4_0
{
    uint16_t d;
    uint8_t  qs[RLL_QK4_0 / 2];
};

/// ggml `block_q8_0`: 32 values, one fp16 scale, 32 signed bytes (34 bytes total).
struct rllBlockQ8_0
{
    uint16_t d;
    int8_t   qs[RLL_QK8_0];
};

/// ggml `block_q4_K`: 256 values, an fp16 super-scale, an fp16 super-min, twelve bytes of
/// packed 6-bit scales/minimums, 128 bytes of nibbles (144 bytes total).
struct rllBlockQ4_K
{
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[RLL_K_SCALE_SIZE];
    uint8_t  qs[RLL_QK_K / 2];
};

static_assert(sizeof(rllBlockQ4_0) == 18, "block_q4_0 is 2 + 16 bytes");
static_assert(sizeof(rllBlockQ8_0) == 34, "block_q8_0 is 2 + 32 bytes");
static_assert(sizeof(rllBlockQ4_K) == 144, "block_q4_K is 2 + 2 + 12 + 128 bytes");

/// The rung a caller wants. Deliberately an int-valued enum so a host caller can pass it
/// through a C API without a translation layer.
enum rllGgufRung : int
{
    RLL_GGUF_RUNG_FMA = 0,
    RLL_GGUF_RUNG_F16 = 1,
    RLL_GGUF_RUNG_I8  = 2,
};

enum rllGgufFormat : int
{
    RLL_GGUF_Q4_0 = 0,
    RLL_GGUF_Q8_0 = 1,
};

// --------------------------------------------------------------------------- float bits

RLL_GGUF_DEVICE float rllBitsToFloat(uint32_t bits)
{
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

RLL_GGUF_DEVICE uint32_t rllFloatToBits(float f)
{
    uint32_t bits;
    __builtin_memcpy(&bits, &f, sizeof(bits));
    return bits;
}

/// IEEE binary16 -> binary32. Every field is handled, including both zeroes, subnormals,
/// infinity and NaN, because a GGUF scale of 0 is a legitimate (if degenerate) block and
/// silently turning it into a subnormal would be a wrong result rather than a small one.
RLL_GGUF_DEVICE float rllHalfToFloat(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t       mant = h & 0x3FFu;

    if(exp == 0)
    {
        if(mant == 0)
            return rllBitsToFloat(sign);
        // Subnormal: value = mant * 2^-24. Normalise so the implicit bit is set, which is
        // what a binary32 normal encoding expects.
        int shift = 0;
        while((mant & 0x400u) == 0)
        {
            mant <<= 1;
            ++shift;
        }
        mant &= 0x3FFu;
        const uint32_t e = static_cast<uint32_t>(1 - shift);
        return rllBitsToFloat(sign | ((e + 112u) << 23) | (mant << 13));
    }
    if(exp == 31)
        return rllBitsToFloat(sign | 0x7F800000u | (mant << 13));
    return rllBitsToFloat(sign | ((exp + 112u) << 23) | (mant << 13));
}

/// binary32 -> binary16, nearest-even in the normal range.
///
/// The subnormal range divides by 2^-24 and rounds half *away from zero*, which is one ulp
/// from nearest-even on exact ties. That is stated rather than hidden: no GGUF scale in the
/// range this operator is used for lands on a tie, and the host check tests the normal range
/// exactly plus the two ends (zero and overflow).
RLL_GGUF_DEVICE uint16_t rllFloatToHalf(float f)
{
    const uint32_t x    = rllFloatToBits(f);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t fexp = (x >> 23) & 0xFFu;
    uint32_t       mant = x & 0x007FFFFFu;

    if(fexp == 0xFFu)
    {
        // Infinity or NaN: keep the payload's top bits so a NaN stays a NaN.
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? static_cast<uint32_t>(0x200) : 0u));
    }

    const int exp = static_cast<int>(fexp) - 127;
    if(exp > 15)
        return static_cast<uint16_t>(sign | 0x7C00u);   // overflow -> infinity
    if(exp >= -14)
    {
        uint32_t m   = mant >> 13;
        const uint32_t rem = mant & 0x1FFFu;
        if(rem > 0x1000u || (rem == 0x1000u && (m & 1u)))
        {
            ++m;
            if(m == 0x400u)
            {
                m = 0;
                if(exp + 1 > 15)
                    return static_cast<uint16_t>(sign | 0x7C00u);
                return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp + 1 + 15) << 10));
            }
        }
        return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp + 15) << 10)
                                     | static_cast<uint16_t>(m));
    }
    if(exp < -25)
        return sign;                                    // underflow -> zero

    // Subnormal: the smallest representable step is 2^-24.
    const double scaled = static_cast<double>(rllBitsToFloat(x & 0x7FFFFFFFu)) * 16777216.0;

    const double rounded = scaled + 0.5;
    const uint32_t q = rounded >= 1024.0 ? 1024u : static_cast<uint32_t>(rounded);
    if(q >= 1024u)
        return static_cast<uint16_t>(sign | 0x0400u);   // rounded up into the smallest normal
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(q));
}

// --------------------------------------------------------------------------- quantised dot

/// `v_dot4_i32_i8` where the device image has it, the body of `dot_scalar.hpp` otherwise.
RLL_GGUF_DEVICE int rllGgufSdot4(int a, int b, int acc)
{
#if RLL_GGUF_HAVE_SDOT4
    return __builtin_amdgcn_sdot4(a, b, acc, false);
#else
    return rllScalarSdot4(a, b, acc);
#endif
}

/// `v_dot2_f32_f16` on two packed half pairs, or the two fmaf the instruction is defined to
/// perform. The operands are bit patterns rather than `__half2` so this file needs no HIP
/// header on the host: rung 1's arithmetic is checkable without a GPU toolchain.
RLL_GGUF_DEVICE float rllGgufDot2(uint32_t a, uint32_t b, float acc)
{
#if RLL_GGUF_HAVE_FDOT2
    __half2 ha, hb;
    __builtin_memcpy(&ha, &a, sizeof(ha));
    __builtin_memcpy(&hb, &b, sizeof(hb));
    return __builtin_amdgcn_fdot2(ha, hb, acc, false);
#else
    const float a0 = rllHalfToFloat(static_cast<uint16_t>(a & 0xFFFFu));
    const float a1 = rllHalfToFloat(static_cast<uint16_t>(a >> 16));
    const float b0 = rllHalfToFloat(static_cast<uint16_t>(b & 0xFFFFu));
    const float b1 = rllHalfToFloat(static_cast<uint16_t>(b >> 16));
    return fmaf(a0, b0, fmaf(a1, b1, acc));
#endif
}

// --------------------------------------------------------------------------- dequantise

/// Q4_0: `out[j] = d * (low_nibble(qs[j]) - 8)`, `out[j + 16] = d * (high_nibble(qs[j]) - 8)`.
/// The offset of 8 is the format's zero point: a nibble of 8 means "this weight is zero".
RLL_GGUF_DEVICE void rllGgufDequantQ4_0(const rllBlockQ4_0& b, float out[RLL_QK4_0])
{
    const float d = rllHalfToFloat(b.d);
    for(int j = 0; j < RLL_QK4_0 / 2; ++j)
    {
        out[j]             = d * static_cast<float>(static_cast<int>(b.qs[j] & 0x0Fu) - 8);
        out[j + RLL_QK4_0 / 2] = d * static_cast<float>(static_cast<int>(b.qs[j] >> 4) - 8);
    }
}

/// Q8_0: `out[i] = d * qs[i]`.
RLL_GGUF_DEVICE void rllGgufDequantQ8_0(const rllBlockQ8_0& b, float out[RLL_QK8_0])
{
    const float d = rllHalfToFloat(b.d);
    for(int i = 0; i < RLL_QK8_0; ++i)
        out[i] = d * static_cast<float>(b.qs[i]);
}

// --------------------------------------------------------------------------- block dots

/// Quantise one activation block against its own scale, so rung 2's error is per block and
/// not per row: `x[i] ~= qx[i] * sx`, `|x[i] - qx[i] * sx| <= sx / 2`.
///
/// Returns the scale; a block of zeros returns 0 and the caller contributes nothing.
RLL_GGUF_DEVICE float rllGgufQuantiseActivations(const float* __restrict x, int n, int8_t* __restrict qx)
{
    float amax = 0.0f;
    for(int i = 0; i < n; ++i)
        amax = fmaxf(amax, fabsf(x[i]));
    if(amax == 0.0f)
    {
        for(int i = 0; i < n; ++i)
            qx[i] = 0;
        return 0.0f;
    }

    const float inv = 127.0f / amax;
    for(int i = 0; i < n; ++i)
    {
        const float s = x[i] * inv;
        int v = static_cast<int>(s + (s >= 0.0f ? 0.5f : -0.5f));   // half away from zero
        if(v > 127)
            v = 127;
        if(v < -127)
            v = -127;
        qx[i] = static_cast<int8_t>(v);
    }
    return amax / 127.0f;
}

RLL_GGUF_DEVICE int rllGgufPack4(const int8_t* __restrict q, int k)
{
    return static_cast<int>(static_cast<uint8_t>(q[k]))
           | (static_cast<int>(static_cast<uint8_t>(q[k + 1])) << 8)
           | (static_cast<int>(static_cast<uint8_t>(q[k + 2])) << 16)
           | (static_cast<int>(static_cast<uint8_t>(q[k + 3])) << 24);
}

/// One Q4_0 block against 32 activations, at rung RUNG.
template <int RUNG>
RLL_GGUF_DEVICE float rllGgufBlockDotQ4_0(const rllBlockQ4_0& b, const float* __restrict x)
{
    const float d = rllHalfToFloat(b.d);

    if constexpr(RUNG == RLL_GGUF_RUNG_I8)
    {
        int8_t qw[RLL_QK4_0];
        for(int j = 0; j < RLL_QK4_0 / 2; ++j)
        {
            qw[j]                   = static_cast<int8_t>(static_cast<int>(b.qs[j] & 0x0Fu) - 8);
            qw[j + RLL_QK4_0 / 2]   = static_cast<int8_t>(static_cast<int>(b.qs[j] >> 4) - 8);
        }
        int8_t qx[RLL_QK4_0];
        const float sx = rllGgufQuantiseActivations(x, RLL_QK4_0, qx);
        int acc = 0;
        for(int k = 0; k < RLL_QK4_0; k += 4)
            acc = rllGgufSdot4(rllGgufPack4(qw, k), rllGgufPack4(qx, k), acc);
        return static_cast<float>(acc) * d * sx;
    }
    else if constexpr(RUNG == RLL_GGUF_RUNG_F16)
    {
        float acc = 0.0f;
        for(int j = 0; j < RLL_QK4_0 / 2; j += 2)
        {
            const uint32_t w01 = static_cast<uint32_t>(
                rllFloatToHalf(d * static_cast<float>(static_cast<int>(b.qs[j] & 0x0Fu) - 8)))
                | (static_cast<uint32_t>(
                       rllFloatToHalf(d * static_cast<float>(static_cast<int>(b.qs[j + 1] & 0x0Fu) - 8)))
                   << 16);
            const uint32_t x01 = static_cast<uint32_t>(rllFloatToHalf(x[j]))
                | (static_cast<uint32_t>(rllFloatToHalf(x[j + 1])) << 16);
            acc = rllGgufDot2(w01, x01, acc);

            const uint32_t w23 = static_cast<uint32_t>(
                rllFloatToHalf(d * static_cast<float>(static_cast<int>(b.qs[j] >> 4) - 8)))
                | (static_cast<uint32_t>(
                       rllFloatToHalf(d * static_cast<float>(static_cast<int>(b.qs[j + 1] >> 4) - 8)))
                   << 16);
            const uint32_t x23
                = static_cast<uint32_t>(rllFloatToHalf(x[j + RLL_QK4_0 / 2]))
                | (static_cast<uint32_t>(rllFloatToHalf(x[j + 1 + RLL_QK4_0 / 2])) << 16);
            acc = rllGgufDot2(w23, x23, acc);
        }
        return acc;
    }
    else
    {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for(int j = 0; j < RLL_QK4_0 / 2; ++j)
        {
            const float lo = d * static_cast<float>(static_cast<int>(b.qs[j] & 0x0Fu) - 8);
            const float hi = d * static_cast<float>(static_cast<int>(b.qs[j] >> 4) - 8);
            acc[j & 1]         = fmaf(lo, x[j], acc[j & 1]);
            acc[2 + (j & 1)]   = fmaf(hi, x[j + RLL_QK4_0 / 2], acc[2 + (j & 1)]);
        }
        return (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
}

/// One Q8_0 block against 32 activations, at rung RUNG. The weights are already int8, so
/// rung 2 needs no widening here at all -- only the activation quantisation.
template <int RUNG>
RLL_GGUF_DEVICE float rllGgufBlockDotQ8_0(const rllBlockQ8_0& b, const float* __restrict x)
{
    const float d = rllHalfToFloat(b.d);

    if constexpr(RUNG == RLL_GGUF_RUNG_I8)
    {
        int8_t qx[RLL_QK8_0];
        const float sx = rllGgufQuantiseActivations(x, RLL_QK8_0, qx);
        int acc = 0;
        for(int k = 0; k < RLL_QK8_0; k += 4)
            acc = rllGgufSdot4(rllGgufPack4(b.qs, k), rllGgufPack4(qx, k), acc);
        return static_cast<float>(acc) * d * sx;
    }
    else if constexpr(RUNG == RLL_GGUF_RUNG_F16)
    {
        float acc = 0.0f;
        for(int k = 0; k < RLL_QK8_0; k += 2)
        {
            const uint32_t w = static_cast<uint32_t>(rllFloatToHalf(d * static_cast<float>(b.qs[k])))
                | (static_cast<uint32_t>(rllFloatToHalf(d * static_cast<float>(b.qs[k + 1]))) << 16);
            const uint32_t xp = static_cast<uint32_t>(rllFloatToHalf(x[k]))
                | (static_cast<uint32_t>(rllFloatToHalf(x[k + 1])) << 16);
            acc = rllGgufDot2(w, xp, acc);
        }
        return acc;
    }
    else
    {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for(int k = 0; k < RLL_QK8_0; ++k)
        {
            const float w = d * static_cast<float>(b.qs[k]);
            acc[k & 3] = fmaf(w, x[k], acc[k & 3]);
        }
        return (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
}

// --------------------------------------------------------------------------- row dot / gemv

/// One row of quantised weights against one activation vector, `nblocks` blocks of 32.
template <int RUNG>
RLL_GGUF_DEVICE float rllGgufRowDotT(int format, const void* __restrict w, const float* __restrict x,
                                     int nblocks)
{
    float acc = 0.0f;
    if(format == RLL_GGUF_Q4_0)
    {
        const rllBlockQ4_0* blocks = static_cast<const rllBlockQ4_0*>(w);
        for(int i = 0; i < nblocks; ++i)
            acc += rllGgufBlockDotQ4_0<RUNG>(blocks[i], x + i * RLL_QK4_0);
    }
    else
    {
        const rllBlockQ8_0* blocks = static_cast<const rllBlockQ8_0*>(w);
        for(int i = 0; i < nblocks; ++i)
            acc += rllGgufBlockDotQ8_0<RUNG>(blocks[i], x + i * RLL_QK8_0);
    }
    return acc;
}

/// Runtime rung selection, for the host path and for a caller that dispatches once per launch
/// instead of once per call.
RLL_GGUF_DEVICE float rllGgufRowDot(int format, int rung, const void* __restrict w,
                                    const float* __restrict x, int nblocks)
{
    switch(rung)
    {
    case RLL_GGUF_RUNG_I8:  return rllGgufRowDotT<RLL_GGUF_RUNG_I8>(format, w, x, nblocks);
    case RLL_GGUF_RUNG_F16: return rllGgufRowDotT<RLL_GGUF_RUNG_F16>(format, w, x, nblocks);
    default:                return rllGgufRowDotT<RLL_GGUF_RUNG_FMA>(format, w, x, nblocks);
    }
}

/// `y[row] = <dequant(w_row), x>` for `rows` rows of `k` values. `k` must be a whole number
/// of 32-value blocks; a partial block has no scale to read and is refused rather than
/// guessed at.
///
/// This is the decode-shaped case (one activation vector, many weight rows), which is the one
/// that matters for a model that has to fit in 8 GB. Prefill reuses it per row: the block
/// decode is not amortised across rows here, and saying so is cheaper than implying a tiling
/// that has not been written.
RLL_GGUF_DEVICE int rllGgufGemv(int format, int rung, const void* __restrict w,
                                const float* __restrict x, float* __restrict y, int rows, int k)
{
    if(k <= 0 || (k % 32) != 0 || rows <= 0)
        return -1;                                  // caller's error: nothing was launched
    const int nblocks = k / 32;
    for(int r = 0; r < rows; ++r)
    {
        const int stride = (format == RLL_GGUF_Q4_0) ? static_cast<int>(sizeof(rllBlockQ4_0))
                                                     : static_cast<int>(sizeof(rllBlockQ8_0));
        const void* row = static_cast<const uint8_t*>(w) + static_cast<size_t>(r) * nblocks * stride;
        y[r] = rllGgufRowDot(format, rung, row, x, nblocks);
    }
    return 0;
}

/// Which rung a caller gets for a device, given what the device can execute. Accuracy-first
/// callers pass FMA explicitly; this is the "use what the silicon has" answer, and it is the
/// same order `arch_caps.gguf_rung()` reports in Python.
RLL_GGUF_DEVICE int rllGgufBestRung(bool has_dot2_f16, bool has_dot4_i8)
{
    if(has_dot4_i8)
        return RLL_GGUF_RUNG_I8;
    if(has_dot2_f16)
        return RLL_GGUF_RUNG_F16;
    return RLL_GGUF_RUNG_FMA;
}

// --------------------------------------------------------------------------- Q4_K (opt-in)

#if defined(RLL_GGUF_EXPERIMENTAL_Q4K) && RLL_GGUF_EXPERIMENTAL_Q4K

/// The 6-bit scale/minute of sub-block `j` (0..7), as ggml's `get_scale_min_k4` splits them:
/// the first four live in the low six bits of `scales[j]` and `scales[j + 4]`; the last four
/// are split across the top two bits of `scales[j - 4]` / `scales[j]` and the low nibbles of
/// `scales[j + 4]`.
RLL_GGUF_DEVICE void rllGgufScaleMinK4(const uint8_t* __restrict scales, int j,
                                       uint8_t* __restrict sc, uint8_t* __restrict m)
{
    if(j < 4)
    {
        *sc = static_cast<uint8_t>(scales[j] & 63u);
        *m  = static_cast<uint8_t>(scales[j + 4] & 63u);
    }
    else
    {
        *sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
        *m  = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

/// Q4_K: eight sub-blocks of 32. For sub-block pair (2i, 2i+1) the 32 bytes of `qs` at that
/// point hold 64 values: the low nibbles are the first sub-block, the high nibbles the second.
RLL_GGUF_DEVICE void rllGgufDequantQ4K(const rllBlockQ4_K& b, float out[RLL_QK_K])
{
    const float d    = rllHalfToFloat(b.d);
    const float dmin = rllHalfToFloat(b.dmin);
    const uint8_t* q = b.qs;
    int is = 0;
    for(int j = 0; j < RLL_QK_K; j += 64)
    {
        uint8_t sc0, m0, sc1, m1;
        rllGgufScaleMinK4(b.scales, is + 0, &sc0, &m0);
        rllGgufScaleMinK4(b.scales, is + 1, &sc1, &m1);
        const float d1 = d * static_cast<float>(sc0);
        const float m_1 = dmin * static_cast<float>(m0);
        const float d2 = d * static_cast<float>(sc1);
        const float m_2 = dmin * static_cast<float>(m1);
        for(int l = 0; l < 32; ++l)
            out[j + l]      = d1 * static_cast<float>(q[l] & 0x0Fu) - m_1;
        for(int l = 0; l < 32; ++l)
            out[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4) - m_2;
        q += 32;
        is += 2;
    }
}

#endif  // RLL_GGUF_EXPERIMENTAL_Q4K

}  // namespace rocblaslt_nonwmma
