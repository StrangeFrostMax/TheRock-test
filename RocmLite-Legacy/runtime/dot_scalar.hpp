// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// RocmLite-Legacy: the scalar integer dot primitives, in one place.
//
// These are the bodies the kernels fall back to when the target has no `v_dot4`/`v_dot8`
// (gfx900, gfx803), and they are also the definition of what the *instruction* computes when it
// does exist. Keeping them here rather than inline in the kernel means the CPU model check
// compiles this exact code: a change in the wraparound or the sign extension cannot pass the
// test in one copy while the other copy stays wrong.
//
// Semantics, matching the ISA (and the vector dot descriptions in AMD's RDNA2 ISA guide):
//
//   * element i of the dot is the byte at bits [8i+7:8i] of the operand, sign- or zero-extended
//     per instruction (`v_dot4_i32_i8` sign, `v_dot4_u32_u8` zero), or the nibble at bits
//     [4i+3:4i] for the int4 forms;
//   * the accumulation is modulo 2^32 with clamp=0, which is what the kernels always request.
//     clamp=1 would saturate to [INT32_MIN, INT32_MAX] or [0, UINT32_MAX] instead, and is
//     deliberately not used: a saturated matmul is a different function.
//
// Compiled as plain C++ for the host tests, as device code inside HIP.

#pragma once

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define RLL_DOT_DEVICE __device__ __forceinline__
#define RLL_DOT_UNROLL _Pragma("unroll")
#else
#define RLL_DOT_DEVICE inline
#define RLL_DOT_UNROLL
#endif

namespace rocblaslt_nonwmma {

/// Accumulate *sum* onto *acc* modulo 2^32, without signed overflow (which would be UB and could
/// justify optimisations the instruction does not allow).
RLL_DOT_DEVICE int rllWrapAddI32(long long sum, int acc)
{
    return static_cast<int>(static_cast<unsigned>(static_cast<unsigned long long>(sum))
                            + static_cast<unsigned>(acc));
}

RLL_DOT_DEVICE unsigned rllWrapAddU32(long long sum, unsigned acc)
{
    return static_cast<unsigned>(static_cast<unsigned long long>(sum) + acc);
}

/// v_dot4_i32_i8: four signed bytes from each operand.
RLL_DOT_DEVICE int rllScalarSdot4(int a, int b, int acc)
{
    int sum = 0;
RLL_DOT_UNROLL
    for(int i = 0; i < 4; ++i)
    {
        const int ai = static_cast<signed char>((a >> (8 * i)) & 0xFF);
        const int bi = static_cast<signed char>((b >> (8 * i)) & 0xFF);
        sum += ai * bi;
    }
    return rllWrapAddI32(sum, acc);
}

/// v_dot4_u32_u8: four unsigned bytes from each operand.
RLL_DOT_DEVICE unsigned rllScalarUdot4(unsigned a, unsigned b, unsigned acc)
{
    int sum = 0;
RLL_DOT_UNROLL
    for(int i = 0; i < 4; ++i)
    {
        const int ai = static_cast<int>((a >> (8 * i)) & 0xFFu);
        const int bi = static_cast<int>((b >> (8 * i)) & 0xFFu);
        sum += ai * bi;
    }
    return rllWrapAddU32(sum, acc);
}

/// v_dot8_i32_i4: eight signed nibbles from each operand.
RLL_DOT_DEVICE int rllScalarSdot8(int a, int b, int acc)
{
    int sum = 0;
RLL_DOT_UNROLL
    for(int i = 0; i < 8; ++i)
    {
        const int ai = (((a >> (4 * i)) & 0xF) ^ 8) - 8;   // sign-extend a nibble
        const int bi = (((b >> (4 * i)) & 0xF) ^ 8) - 8;
        sum += ai * bi;
    }
    return rllWrapAddI32(sum, acc);
}

/// v_dot8_u32_u4: eight unsigned nibbles from each operand.
RLL_DOT_DEVICE unsigned rllScalarUdot8(unsigned a, unsigned b, unsigned acc)
{
    int sum = 0;
RLL_DOT_UNROLL
    for(int i = 0; i < 8; ++i)
    {
        const int ai = static_cast<int>((a >> (4 * i)) & 0xFu);
        const int bi = static_cast<int>((b >> (4 * i)) & 0xFu);
        sum += ai * bi;
    }
    return rllWrapAddU32(sum, acc);
}

}  // namespace rocblaslt_nonwmma
