// The RX 580's integer engine: packed arithmetic built from the instructions gfx803 actually has.
//
// Why this file exists
// -------------------
// Polaris has no matrix engine and -- unlike gfx906 and gfx1031 -- no dot-product instruction.
// `v_dot2_f32_f16`, `v_dot4_i32_i8` and `v_dot8_i32_i4` all arrive later; gfx803 is
// `FeatureISAVersion8_0_3`, and the absence is an absence from the compiler's model of the ISA,
// not from a summary of it (docs/gcn4.md, `FeatureVOP3PInsts` is `FeatureGFX9`). So there is no
// instruction here that multiplies four int8 pairs at once, and pretending otherwise is how a
// design inherits RDNA2 assumptions it cannot honour.
//
// What it *does* have, and what this header turns into products:
//
//   * `v_bcnt_u32_b32` (popcount) -- 32 binary products per instruction once the XNOR is folded
//     in. This is the fastest dot on the part, and nothing mainstream uses it;
//   * SDWA (`v_add_u32_sdwa`, `v_mul_..._sdwa`) -- sub-dword addressing, so a packed field can
//     be read in place instead of shifted and masked;
//   * `v_mul_i32_i24` / `v_mad_i32_i24` / `v_mad_u32_u24` -- a 24-bit multiply-add, which is how
//     an int8 product and an int4 product get computed when there is no dp4a;
//   * `v_sad_u8` / `v_qsad_pk_u16_u8` / `v_msad_u8` -- sum-of-absolute-differences over four
//     packed bytes in one instruction, which is a distance, not a product: it is here because
//     retrieval-shaped work (their avenue F) wants it and a dot instruction cannot do it;
//   * 16-bit instructions and unpacked D16 memory ops.
//
// The four primitives that matter, and what they cost per 32 products on this part:
//
//   pi_binary_dot32   1 popcount + 1 xnor  -> 32 products   (the reason to write BNN kernels)
//   pi_dot_i2x16      16 x mad             -> 16 products   (ternary/2-bit, packed 4:1 in memory)
//   pi_dot_i4x8        8 x mad             ->  8 products   (packed 2:1 in memory)
//   pi_dot_i8x4        4 x mad + 3 adds    ->  4 products   (no compression; bandwidth parity)
//
// Those counts are instruction *counts* derived from the ISA, not throughput: nothing in this
// repository has been timed, and this header makes no rate claim. What it does claim, and what
// `tests/packed_int_check.cpp` checks on the host, is that each primitive computes exactly the
// function named -- including the place where the function differs from the instruction's
// saturation or sign behaviour, which is stated per primitive below.
//
// Order and wrapping are contractual
// ----------------------------------
// Element 0 of a packed word is the *low* field, matching both the hardware's sub-dword byte
// order and the convention `runtime/dot_scalar.hpp` uses for the dot instructions that later
// parts have. Accumulation wraps modulo 2^32 the way `v_mad_i32_i24` does; a saturated matmul is
// a different function and is deliberately not offered.
//
// Compiles as plain C++ on the host (that is how it is tested) and as device code inside HIP.

#ifndef ROCMLITE_PACKED_INT_HPP
#define ROCMLITE_PACKED_INT_HPP

#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define ROCMLITE_PI_DEVICE __device__ __forceinline__
#else
#define ROCMLITE_PI_DEVICE inline
#endif

#if defined(__has_builtin)
#if __has_builtin(__builtin_amdgcn_sdot4)
#define ROCMLITE_PI_HAS_DOT4_BUILTIN 1
#endif
#endif
#ifndef ROCMLITE_PI_HAS_DOT4_BUILTIN
#define ROCMLITE_PI_HAS_DOT4_BUILTIN 0
#endif

// gfx803 has no dot instruction, so the guarded path below must never be taken there even though
// the compiler knows the builtin. `limits.hpp` maps the arch macro; this is the same fact stated
// where it is used.
#if defined(__gfx803__) || defined(__gfx900__) || defined(__gfx90c__) || defined(__gfx902__)
#undef ROCMLITE_PI_HAS_DOT4_BUILTIN
#define ROCMLITE_PI_HAS_DOT4_BUILTIN 0
#endif

namespace rocmlite {

/// Accumulate *sum* onto *acc* modulo 2^32 without signed overflow, which would be UB and could
/// justify an optimisation the instruction does not permit.
ROCMLITE_PI_DEVICE int pi_wrap_add_i32(long long sum, int acc)
{
    return static_cast<int>(static_cast<unsigned>(static_cast<unsigned long long>(sum))
                            + static_cast<unsigned>(acc));
}

// --------------------------------------------------------------------------- binary

/// Population count. On AMDGPU this lowers to `v_bcnt_u32_b32`; on the host it is a builtin.
ROCMLITE_PI_DEVICE int pi_popcount32(unsigned v)
{
    return __builtin_popcount(v);
}

/// XNOR: a bit is set where the two operands agree. That is the product of a +/-1 pair with the
/// sign folded out: agreement is +1, disagreement is -1.
ROCMLITE_PI_DEVICE unsigned pi_xnor32(unsigned a, unsigned b)
{
    return ~(a ^ b);
}

/// Sum of 32 binary products for vectors encoded as bits (1 -> +1, 0 -> -1), accumulated on *acc*.
/// Two's complement identity: sum = 2 * agreements - 32.
ROCMLITE_PI_DEVICE int pi_binary_dot32(unsigned a, unsigned b, int acc)
{
    return acc + 2 * pi_popcount32(pi_xnor32(a, b)) - 32;
}

/// The same dot for vectors encoded 0/1 with a 0/1 result: the number of positions where both are
/// set (an AND popcount). Distinct from `pi_binary_dot32` -- one counts agreement over +/-1, the
/// other counts set intersections over bits -- and both are used, which is why both exist.
ROCMLITE_PI_DEVICE int pi_and_popcount32(unsigned a, unsigned b, int acc)
{
    return acc + pi_popcount32(a & b);
}

/// A whole row of binary dot products. `nwords` words of 32 products each.
ROCMLITE_PI_DEVICE int pi_binary_dot_row(const unsigned* __restrict a, const unsigned* __restrict b,
                                         int nwords, int acc)
{
    for(int i = 0; i < nwords; ++i)
        acc = pi_binary_dot32(a[i], b[i], acc);
    return acc;
}

// --------------------------------------------------------------------------- 2-bit / ternary

/// Unpack sixteen 2-bit fields, sign-extended (two's complement: 0, 1, -2, -1). A ternary weight
/// set uses three of the four codes; the fourth is *not* remapped, because silently turning a
/// stray code into a zero would turn a corrupt tensor into a plausible-looking one.
ROCMLITE_PI_DEVICE void pi_unpack_i2x16(unsigned w, signed char out[16])
{
    for(int i = 0; i < 16; ++i)
    {
        const int raw = static_cast<int>((w >> (2 * i)) & 0x3u);
        out[i] = static_cast<signed char>((raw ^ 2) - 2);
    }
}

/// Sixteen 2-bit products accumulated on *acc*, wrapping modulo 2^32.
ROCMLITE_PI_DEVICE int pi_dot_i2x16(unsigned a, unsigned b, int acc)
{
    signed char av[16];
    signed char bv[16];
    pi_unpack_i2x16(a, av);
    pi_unpack_i2x16(b, bv);
    long long sum = 0;
    for(int i = 0; i < 16; ++i)
        sum += static_cast<long long>(av[i]) * bv[i];
    return pi_wrap_add_i32(sum, acc);
}

// --------------------------------------------------------------------------- 4-bit

/// Unpack eight 4-bit fields, sign-extended. Element i is the nibble at bits [4i+3:4i].
ROCMLITE_PI_DEVICE void pi_unpack_i4x8(unsigned w, signed char out[8])
{
    for(int i = 0; i < 8; ++i)
    {
        const int raw = static_cast<int>((w >> (4 * i)) & 0xFu);
        out[i] = static_cast<signed char>((raw ^ 8) - 8);
    }
}

/// Eight 4-bit products. This is the *unpack-first* route: the fields become int8 in registers and
/// four of them then go through `pi_dot_i8x4`. The alternative -- multiplying in place with
/// shifts and masks -- costs more instructions per product on a part with no dot, which is the
/// comparison `docs/polaris-int.md` records as open until it is measured.
ROCMLITE_PI_DEVICE int pi_dot_i4x8(unsigned a, unsigned b, int acc)
{
    signed char av[8];
    signed char bv[8];
    pi_unpack_i4x8(a, av);
    pi_unpack_i4x8(b, bv);
    long long sum = 0;
    for(int i = 0; i < 8; ++i)
        sum += static_cast<long long>(av[i]) * bv[i];
    return pi_wrap_add_i32(sum, acc);
}

/// Eight 4-bit weights against eight int8 activations -- the mixed-precision dot a quantised
/// matvec needs, and the reason `polaris_gemv.hpp` can keep the weights packed while the
/// activation is in registers at full int8. Eight products for eight `v_mad_i32_i24`: on gfx803
/// this is the widest dot the part has short of the binary one.
ROCMLITE_PI_DEVICE int pi_dot_i4x8_i8x8(unsigned w, unsigned a_lo, unsigned a_hi, int acc)
{
    signed char wv[8];
    pi_unpack_i4x8(w, wv);
    long long sum = 0;
    for(int i = 0; i < 4; ++i)
    {
        sum += static_cast<long long>(wv[i])
               * static_cast<signed char>((a_lo >> (8 * i)) & 0xFFu);
        sum += static_cast<long long>(wv[4 + i])
               * static_cast<signed char>((a_hi >> (8 * i)) & 0xFFu);
    }
    return pi_wrap_add_i32(sum, acc);
}

// --------------------------------------------------------------------------- 8-bit

/// Four signed 8-bit products: the function `v_dot4_i32_i8` computes, which gfx803 does not have.
/// The semantics deliberately match `runtime/dot_scalar.hpp`'s `rllScalarSdot4` -- the host check
/// runs both and asserts they agree, so the two copies cannot drift.
ROCMLITE_PI_DEVICE int pi_dot_i8x4(unsigned a, unsigned b, int acc)
{
    unsigned sum = 0;
    for(int i = 0; i < 4; ++i)
    {
        const int ai = static_cast<signed char>((a >> (8 * i)) & 0xFFu);
        const int bi = static_cast<signed char>((b >> (8 * i)) & 0xFFu);
        sum += static_cast<unsigned>(ai * bi);          // unsigned wrap is defined
    }
    return static_cast<int>(sum + static_cast<unsigned>(acc));
}

/// The dot4 instruction where the device has one. On gfx803 this is `pi_dot_i8x4`'s arithmetic;
/// the guard exists so the same source serves both cards, exactly as the runtime fallback does.
ROCMLITE_PI_DEVICE int pi_dot_i8x4_best(unsigned a, unsigned b, int acc)
{
#if ROCMLITE_PI_HAS_DOT4_BUILTIN
    return __builtin_amdgcn_sdot4(static_cast<int>(a), static_cast<int>(b), acc, false);
#else
    return pi_dot_i8x4(a, b, acc);
#endif
}

// --------------------------------------------------------------------------- distance

/// Sum of absolute differences over four packed bytes: `v_sad_u8` with a zero accumulator. Not a
/// product, and not replaceable by one -- which is exactly why it is worth having for
/// similarity and retrieval work, where the answer is a distance rather than a dot.
ROCMLITE_PI_DEVICE unsigned pi_sad_u8x4(unsigned a, unsigned b, unsigned acc)
{
    unsigned sum = acc;
    for(int i = 0; i < 4; ++i)
    {
        const int ai = static_cast<int>((a >> (8 * i)) & 0xFFu);
        const int bi = static_cast<int>((b >> (8 * i)) & 0xFFu);
        sum += static_cast<unsigned>(ai > bi ? ai - bi : bi - ai);
    }
    return sum;
}

/// A whole row of 4-byte SADs: `n` bytes, so `n / 4` dwords.
ROCMLITE_PI_DEVICE unsigned pi_sad_row(const unsigned* __restrict a, const unsigned* __restrict b,
                                       int ndwords, unsigned acc)
{
    for(int i = 0; i < ndwords; ++i)
        acc = pi_sad_u8x4(a[i], b[i], acc);
    return acc;
}

}  // namespace rocmlite

#endif  // ROCMLITE_PACKED_INT_HPP
