// The 580's integer engine, executed on the host against independent references.
//
// `compat/rocmlite/packed_int.hpp` is plain C++ when no HIP compiler defines `__HIPCC__`, so this
// file compiles the shipped primitives -- not copies of them -- and runs them here. Same
// arrangement as `kernel_model_check.cpp`; same limitation: no GPU, no wavefront, no LDS banks,
// and the per-instruction counts in `docs/polaris-int.md` are counts, not measurements.
//
// Four kinds of check:
//
//   1. the arithmetic, against references computed independently (long long, then wrapped);
//   2. the *semantics* that a wrong implementation would get wrong -- nibble/field order, sign
//      extension, the XNOR identity, unsigned wraparound -- each asserted directly;
//   3. agreement with `runtime/dot_scalar.hpp` on the one function both implement (the int8
//      quad), so the two copies cannot drift apart;
//   4. sensitivity: locally written wrong variants must differ from the reference. A check that
//      no bug can fail is not a check.
//
//   g++ -std=c++17 -O2 -I compat -I runtime tests/packed_int_check.cpp -o /tmp/packed_int_check
//   ROCMLITE_CHECK_NAMES=1 /tmp/packed_int_check

#include <rocmlite/packed_int.hpp>

#include "dot_scalar.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <random>

namespace {

int        failures = 0;
int        checks   = 0;
const bool wantNames = std::getenv("ROCMLITE_CHECK_NAMES") != nullptr;

void check(const char* name, bool ok, double detail = 0.0)
{
    ++checks;
    if(wantNames)
        std::printf("CHECK %s\n", name);
    if(!ok)
    {
        ++failures;
        std::printf("FAIL %s (%.9g)\n", name, detail);
    }
}

/// The modular sum an instruction produces: everything in int64, then wrapped to 32 bits.
int wrap(int64_t sum, int acc)
{
    const uint32_t low = static_cast<uint32_t>(static_cast<uint64_t>(sum)) + static_cast<uint32_t>(acc);
    return static_cast<int>(low);
}

int ref_popcount(unsigned v)
{
    int n = 0;
    for(int b = 0; b < 32; ++b)
        n += static_cast<int>((v >> b) & 1u);
    return n;
}

int ref_binary_dot(unsigned a, unsigned b, int acc)
{
    int64_t sum = 0;
    for(int i = 0; i < 32; ++i)
    {
        const int av = static_cast<int>((a >> i) & 1u) ? 1 : -1;
        const int bv = static_cast<int>((b >> i) & 1u) ? 1 : -1;
        sum += av * bv;
    }
    return wrap(sum, acc);
}

int ref_i2_dot(unsigned a, unsigned b, int acc)
{
    int64_t sum = 0;
    for(int i = 0; i < 16; ++i)
    {
        int av = static_cast<int>((a >> (2 * i)) & 0x3u);
        int bv = static_cast<int>((b >> (2 * i)) & 0x3u);
        av = av >= 2 ? av - 4 : av;              // two's complement sign extension
        bv = bv >= 2 ? bv - 4 : bv;
        sum += av * bv;
    }
    return wrap(sum, acc);
}

int ref_i4_dot(unsigned a, unsigned b, int acc)
{
    int64_t sum = 0;
    for(int i = 0; i < 8; ++i)
    {
        int av = static_cast<int>((a >> (4 * i)) & 0xFu);
        int bv = static_cast<int>((b >> (4 * i)) & 0xFu);
        av = av >= 8 ? av - 16 : av;
        bv = bv >= 8 ? bv - 16 : bv;
        sum += av * bv;
    }
    return wrap(sum, acc);
}

int ref_i8_dot(unsigned a, unsigned b, int acc)
{
    int64_t sum = 0;
    for(int i = 0; i < 4; ++i)
    {
        const int av = static_cast<signed char>((a >> (8 * i)) & 0xFFu);
        const int bv = static_cast<signed char>((b >> (8 * i)) & 0xFFu);
        sum += av * bv;
    }
    return wrap(sum, acc);
}

unsigned ref_sad(unsigned a, unsigned b, unsigned acc)
{
    uint32_t sum = acc;
    for(int i = 0; i < 4; ++i)
    {
        const int av = static_cast<int>((a >> (8 * i)) & 0xFFu);
        const int bv = static_cast<int>((b >> (8 * i)) & 0xFFu);
        sum += static_cast<uint32_t>(av > bv ? av - bv : bv - av);
    }
    return sum;
}

// --------------------------------------------------------------------------- wrong variants
// Written here, not in the header, so the sensitivity checks do not depend on the shipped code.

int wrong_binary_dot_no_xnor(unsigned a, unsigned b, int acc)
{
    return acc + 2 * rocmlite::pi_popcount32(a ^ b) - 32;   // forgot the NOT
}

int wrong_i2_dot_unsigned(unsigned a, unsigned b, int acc)
{
    int64_t sum = 0;
    for(int i = 0; i < 16; ++i)
        sum += static_cast<int64_t>((a >> (2 * i)) & 0x3u) * static_cast<int64_t>((b >> (2 * i)) & 0x3u);
    return wrap(sum, acc);
}

/// `b` unpacked in the opposite order: the pairing is what matters. Reversing *both* operands is
/// the same permutation on both sides and leaves the dot invariant -- the first version of this
/// mutant did exactly that and could not fail, which is why it is one-sided now.
int wrong_i4_dot_swapped(unsigned a, unsigned b, int acc)
{
    int64_t sum = 0;
    for(int i = 0; i < 8; ++i)
    {
        int av = static_cast<int>((a >> (4 * i)) & 0xFu);
        int bv = static_cast<int>((b >> (4 * (7 - i))) & 0xFu);
        av = av >= 8 ? av - 16 : av;
        bv = bv >= 8 ? bv - 16 : bv;
        sum += av * bv;
    }
    return wrap(sum, acc);
}

// --------------------------------------------------------------------------- checks

void binary(std::mt19937& rng)
{
    check("popcount matches a bit-by-bit count",
          rocmlite::pi_popcount32(0xF0F0F0F0u) == ref_popcount(0xF0F0F0F0u),
          rocmlite::pi_popcount32(0xF0F0F0F0u));
    check("popcount of all-ones is 32", rocmlite::pi_popcount32(0xFFFFFFFFu) == 32);
    check("popcount of zero is zero", rocmlite::pi_popcount32(0u) == 0);

    bool agree = true;
    for(int i = 0; i < 64; ++i)
    {
        const unsigned a = rng();
        const unsigned b = rng();
        if(rocmlite::pi_binary_dot32(a, b, 0) != ref_binary_dot(a, b, 0))
            agree = false;
        if(rocmlite::pi_and_popcount32(a, b, 0) != rocmlite::pi_popcount32(a & b))
            agree = false;
    }
    check("binary dot over +/-1 bits matches the direct sum", agree);

    // The identity the primitive is built on, stated as a check: perfect agreement is +32,
    // perfect disagreement is -32, and a half-way split is 0.
    check("identical words give +32", rocmlite::pi_binary_dot32(0xDEADBEEFu, 0xDEADBEEFu, 0) == 32);
    check("complementary words give -32",
          rocmlite::pi_binary_dot32(0xDEADBEEFu, ~0xDEADBEEFu, 0) == -32);
    check("a 16/16 split gives 0", rocmlite::pi_binary_dot32(0x0000FFFFu, 0xFFFFFFFFu, 0) == 0);

    unsigned a[3] = {0xAAAAAAAAu, 0x0F0F0F0Fu, 0x12345678u};
    unsigned b[3] = {0xAAAAAAAAu, 0xF0F0F0F0u, 0x12345678u};
    int64_t want = 0;
    for(int i = 0; i < 3; ++i)
        want += ref_binary_dot(a[i], b[i], 0);
    check("a binary row dot sums every word", rocmlite::pi_binary_dot_row(a, b, 3, 0) == wrap(want, 0));
    check("an empty row returns the accumulator", rocmlite::pi_binary_dot_row(a, b, 0, 7) == 7);

    check("sensitivity: dropping the XNOR changes the answer",
          wrong_binary_dot_no_xnor(0xAAAAAAAAu, 0x55555555u, 0)
              != ref_binary_dot(0xAAAAAAAAu, 0x55555555u, 0));
}

void two_bit(std::mt19937& rng)
{
    // Every code, in every field: the sign extension is the thing that is easy to get wrong.
    bool codes = true;
    for(int field = 0; field < 16; ++field)
    {
        for(unsigned code = 0; code < 4u; ++code)
        {
            signed char out[16];
            rocmlite::pi_unpack_i2x16(code << (2 * field), out);
            const int want = code >= 2u ? static_cast<int>(code) - 4 : static_cast<int>(code);
            for(int i = 0; i < 16; ++i)
                if(out[i] != (i == field ? want : 0))
                    codes = false;
        }
    }
    check("2-bit fields are two's complement, low field first", codes);

    bool agree = true;
    for(int i = 0; i < 64; ++i)
    {
        const unsigned a = rng();
        const unsigned b = rng();
        if(rocmlite::pi_dot_i2x16(a, b, 0) != ref_i2_dot(a, b, 0))
            agree = false;
    }
    check("2-bit dot matches the direct sum", agree);
    check("sensitivity: reading 2-bit fields as unsigned changes the answer",
          wrong_i2_dot_unsigned(0xFFFFFFFFu, 0xFFFFFFFFu, 0) != ref_i2_dot(0xFFFFFFFFu, 0xFFFFFFFFu, 0));
}

void four_bit(std::mt19937& rng)
{
    bool order = true;
    for(int field = 0; field < 8; ++field)
    {
        signed char out[8];
        rocmlite::pi_unpack_i4x8(0x1u << (4 * field), out);
        for(int i = 0; i < 8; ++i)
            if(out[i] != (i == field ? 1 : 0))
                order = false;
    }
    check("4-bit nibbles are element i at bits 4i, low field first", order);

    signed char neg[8];
    rocmlite::pi_unpack_i4x8(0x88888888u, neg);
    bool allMinusEight = true;
    for(signed char v : neg)
        allMinusEight = allMinusEight && (v == -8);
    check("a nibble of 8 is -8 (sign-extended, not zero-extended)", allMinusEight);

    bool agree = true;
    for(int i = 0; i < 64; ++i)
    {
        const unsigned a = rng();
        const unsigned b = rng();
        if(rocmlite::pi_dot_i4x8(a, b, 0) != ref_i4_dot(a, b, 0))
            agree = false;
    }
    check("4-bit dot matches the direct sum", agree);
    check("sensitivity: swapping the nibble order changes the answer",
          wrong_i4_dot_swapped(0x12345678u, 0x87654321u, 0)
              != ref_i4_dot(0x12345678u, 0x87654321u, 0));
}

void eight_bit(std::mt19937& rng)
{
    bool agree = true;
    for(int i = 0; i < 64; ++i)
    {
        const unsigned a = rng();
        const unsigned b = rng();
        if(rocmlite::pi_dot_i8x4(a, b, 0) != ref_i8_dot(a, b, 0))
            agree = false;
    }
    check("int8 quad dot matches the direct sum", agree);

    // The extremes, where a widening mistake shows: -128 * -128 = 16384, 127 * 127 = 16129.
    const unsigned allMin = 0x80808080u;
    const unsigned allMax = 0x7F7F7F7Fu;
    check("(-128)^2 over four bytes", rocmlite::pi_dot_i8x4(allMin, allMin, 0) == 4 * 16384,
          rocmlite::pi_dot_i8x4(allMin, allMin, 0));
    check("127^2 over four bytes", rocmlite::pi_dot_i8x4(allMax, allMax, 0) == 4 * 16129,
          rocmlite::pi_dot_i8x4(allMax, allMax, 0));
    check("+127 times -128 is -16256, and four of them wrap correctly",
          rocmlite::pi_dot_i8x4(allMax, allMin, 0) == 4 * -16256,
          rocmlite::pi_dot_i8x4(allMax, allMin, 0));

    // Wraparound, not saturation: this is the difference between an int32 accumulator and a
    // saturated one, and the primitive must wrap.
    const int nearMax = 0x7FFFFFF0;
    const int got = rocmlite::pi_dot_i8x4(allMax, allMax, nearMax);   // 4*16129 = 64516
    check("accumulation wraps modulo 2^32 rather than saturating",
          got == static_cast<int>(static_cast<uint32_t>(nearMax) + 64516u), got);
    check("the wrapped value is negative", got < 0, got);

    // Agreement with the runtime's copy of the same function, which the dot instructions on other
    // parts are defined to match.
    bool same = true;
    for(int i = 0; i < 64; ++i)
    {
        const unsigned a = rng();
        const unsigned b = rng();
        const int acc = static_cast<int>(rng());
        if(rocmlite::pi_dot_i8x4(a, b, acc)
           != rocblaslt_nonwmma::rllScalarSdot4(static_cast<int>(a), static_cast<int>(b), acc))
            same = false;
    }
    check("the int8 quad agrees with runtime/dot_scalar.hpp's sdot4", same);

    // On this part there is no instruction, so `pi_dot_i8x4_best` must be the scalar body; on a
    // part with one it is the instruction, and the two are defined to be the same function.
    bool best = true;
    for(int i = 0; i < 32; ++i)
    {
        const unsigned a = rng();
        const unsigned b = rng();
        if(rocmlite::pi_dot_i8x4_best(a, b, 0) != ref_i8_dot(a, b, 0))
            best = false;
    }
    check("the guarded int8 entry point computes the same function either way", best);
}

void distance(std::mt19937& rng)
{
    bool agree = true;
    for(int i = 0; i < 64; ++i)
    {
        const unsigned a = rng();
        const unsigned b = rng();
        if(rocmlite::pi_sad_u8x4(a, b, 0) != ref_sad(a, b, 0))
            agree = false;
    }
    check("SAD over four bytes matches the direct sum", agree);

    check("SAD of a word with itself is zero", rocmlite::pi_sad_u8x4(0x12345678u, 0x12345678u, 0) == 0);
    check("SAD of 0xFF against 0x00 four times is 1020",
          rocmlite::pi_sad_u8x4(0xFFFFFFFFu, 0u, 0) == 1020,
          rocmlite::pi_sad_u8x4(0xFFFFFFFFu, 0u, 0));

    unsigned a[2] = {0x01020304u, 0x0A0B0C0Du};
    unsigned b[2] = {0x04030201u, 0x0A0B0C0Du};
    const unsigned want = ref_sad(a[0], b[0], 0) + ref_sad(a[1], b[1], 0);
    check("a SAD row sums every dword", rocmlite::pi_sad_row(a, b, 2, 0) == want);
}

}  // namespace

int main()
{
    std::mt19937 rng(20261214u);
    binary(rng);
    two_bit(rng);
    four_bit(rng);
    eight_bit(rng);
    distance(rng);

    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
