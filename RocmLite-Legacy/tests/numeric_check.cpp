// CPU verification of the RocmLite numeric fallbacks.
//
// This is the only part of the project that is compiled and executed in the authoring
// environment: the codecs and the double-float arithmetic are plain C++, so g++ can check
// them against independent references. The device kernels that consume them still need a GPU.
//
//   g++ -std=c++17 -O2 -I compat tests/numeric_check.cpp -o /tmp/numeric_check && /tmp/numeric_check

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

#include "rocmlite/numeric.hpp"
#include "rocmlite/sparse24.hpp"

namespace {

int failures = 0;
int checks = 0;

void check(bool ok, const char* what, double detail = 0.0) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s (%.17g)\n", what, detail);
    }
}

// Independent e4m3 reference: bit fields straight from the spec, evaluated in double.
double ref_e4m3(uint8_t v) {
    const int s = (v >> 7) & 1;
    const int e = (v >> 3) & 0xF;
    const int m = v & 0x7;
    double value;
    if (e == 0xF && m == 0x7) return std::nan("");
    if (e == 0) {
        value = (m / 8.0) * std::ldexp(1.0, -6);
    } else {
        value = (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    }
    return s ? -value : value;
}

double ref_e5m2(uint8_t v) {
    const int s = (v >> 7) & 1;
    const int e = (v >> 2) & 0x1F;
    const int m = v & 0x3;
    double value;
    if (e == 0x1F) {
        if (m) return std::nan("");
        value = INFINITY;
    } else if (e == 0) {
        value = (m / 4.0) * std::ldexp(1.0, -14);
    } else {
        value = (1.0 + m / 4.0) * std::ldexp(1.0, e - 15);
    }
    return s ? -value : value;
}

// Reference encoder: the exhaustive scan the shipped encoder used to perform. Correct by
// construction (it evaluates every finite codepoint), therefore a trustworthy oracle for the
// O(1) bit-maths version that replaced it for device use.
uint8_t ref_encode_e4m3_scan(float x) {
    if (std::isnan(x)) return 0x7F;
    const bool neg = std::signbit(x);
    float a = std::fabs(x);
    if (a > 448.0f) a = 448.0f;
    uint8_t best = 0;
    float best_err = 1e30f;
    for (int code = 0; code <= 0x7E; ++code) {
        const float v = rocmlite::fp8_e4m3_to_float(static_cast<uint8_t>(code));
        const float err = std::fabs(v - a);
        const bool closer = err < best_err;
        const bool tie_even = (err == best_err) && ((code & 1) == 0) && ((best & 1) != 0);
        if (closer || tie_even) {
            best = static_cast<uint8_t>(code);
            best_err = err;
        }
    }
    return neg ? static_cast<uint8_t>(best | 0x80) : best;
}

uint8_t ref_encode_e5m2_scan(float x) {
    if (std::isnan(x)) return 0x7F;
    const bool neg = std::signbit(x);
    float a = std::fabs(x);
    if (std::isinf(a)) return static_cast<uint8_t>((neg ? 0x80 : 0x00) | 0x7C);
    if (a > 57344.0f) a = 57344.0f;
    uint8_t best = 0;
    float best_err = 1e30f;
    for (int code = 0; code <= 0x7B; ++code) {
        const float v = rocmlite::fp8_e5m2_to_float(static_cast<uint8_t>(code));
        const float err = std::fabs(v - a);
        const bool closer = err < best_err;
        const bool tie_even = (err == best_err) && ((code & 1) == 0) && ((best & 1) != 0);
        if (closer || tie_even) {
            best = static_cast<uint8_t>(code);
            best_err = err;
        }
    }
    return neg ? static_cast<uint8_t>(best | 0x80) : best;
}

void test_fp8_encoder_equivalence() {
    // 1. every finite codepoint round-trips
    for (int code = 0; code <= 0x7E; ++code) {
        const float v = rocmlite::fp8_e4m3_to_float(static_cast<uint8_t>(code));
        check(rocmlite::float_to_fp8_e4m3(v) == code, "e4m3 fast encoder round-trip", code);
    }
    for (int code = 0; code <= 0x7B; ++code) {
        const float v = rocmlite::fp8_e5m2_to_float(static_cast<uint8_t>(code));
        check(rocmlite::float_to_fp8_e5m2(v) == code, "e5m2 fast encoder round-trip", code);
    }

    // 2. midpoints resolve the same way as the scan (ties to even)
    for (int code = 0; code < 0x7E; ++code) {
        const float lo = rocmlite::fp8_e4m3_to_float(static_cast<uint8_t>(code));
        const float hi = rocmlite::fp8_e4m3_to_float(static_cast<uint8_t>(code + 1));
        const float mid = 0.5f * (lo + hi);
        check(rocmlite::float_to_fp8_e4m3(mid) == ref_encode_e4m3_scan(mid),
              "e4m3 midpoint matches the scan oracle", code);
    }

    // 3. random sweep over the whole range, including subnormals and saturation
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> uniform(-600.0f, 600.0f);
    std::uniform_real_distribution<float> small(-0.02f, 0.02f);
    int mismatches = 0;
    for (int i = 0; i < 20000; ++i) {
        const float x = (i % 3 == 0) ? small(rng) : uniform(rng);
        if (rocmlite::float_to_fp8_e4m3(x) != ref_encode_e4m3_scan(x)) ++mismatches;
        if (rocmlite::float_to_fp8_e5m2(x) != ref_encode_e5m2_scan(x)) ++mismatches;
    }
    check(mismatches == 0, "fast encoders agree with the scan oracle on 20k samples", mismatches);

    // 4. the extremes
    check(rocmlite::float_to_fp8_e4m3(448.0f) == 0x7E, "e4m3 encodes 448 as 0x7E");
    check(rocmlite::float_to_fp8_e4m3(-448.0f) == 0xFE, "e4m3 encodes -448 as 0xFE");
    check(rocmlite::float_to_fp8_e4m3(0.0f) == 0x00, "e4m3 encodes +0");
    check(rocmlite::float_to_fp8_e4m3(-0.0f) == 0x80, "e4m3 keeps the sign of -0");
    check(rocmlite::float_to_fp8_e4m3(std::ldexp(1.0f, -9)) == 0x01, "e4m3 smallest subnormal");
    check(rocmlite::float_to_fp8_e5m2(57344.0f) == 0x7B, "e5m2 encodes max finite as 0x7B");
}

void test_fp8() {
    // 1. every code decodes to the reference value
    for (int code = 0; code < 256; ++code) {
        const float got = rocmlite::fp8_e4m3_to_float(static_cast<uint8_t>(code));
        const double want = ref_e4m3(static_cast<uint8_t>(code));
        if (std::isnan(want)) {
            check(std::isnan(got), "e4m3 NaN code decodes to NaN", code);
        } else {
            check(static_cast<double>(got) == want, "e4m3 decode == reference", code);
        }
    }
    for (int code = 0; code < 256; ++code) {
        const float got = rocmlite::fp8_e5m2_to_float(static_cast<uint8_t>(code));
        const double want = ref_e5m2(static_cast<uint8_t>(code));
        if (std::isnan(want)) {
            check(std::isnan(got), "e5m2 NaN code decodes to NaN", code);
        } else {
            check(static_cast<double>(got) == want, "e5m2 decode == reference", code);
        }
    }

    // 2. encoding a representable value returns that codepoint (round-trip identity)
    for (int code = 0; code <= 0x7E; ++code) {
        const float v = rocmlite::fp8_e4m3_to_float(static_cast<uint8_t>(code));
        check(rocmlite::float_to_fp8_e4m3(v) == code, "e4m3 round-trip", code);
    }
    for (int code = 0; code <= 0x7B; ++code) {
        const float v = rocmlite::fp8_e5m2_to_float(static_cast<uint8_t>(code));
        check(rocmlite::float_to_fp8_e5m2(v) == code, "e5m2 round-trip", code);
    }

    // 3. saturation and sign handling
    check(rocmlite::fp8_e4m3_to_float(rocmlite::float_to_fp8_e4m3(1e6f)) == 448.0f, "e4m3 saturates to 448");
    check(rocmlite::fp8_e4m3_to_float(rocmlite::float_to_fp8_e4m3(-1e6f)) == -448.0f, "e4m3 negative saturates");
    check(std::isnan(rocmlite::fp8_e4m3_to_float(rocmlite::float_to_fp8_e4m3(std::nanf("")))), "e4m3 NaN in, NaN out");
    check(rocmlite::fp8_e5m2_to_float(rocmlite::float_to_fp8_e5m2(1e9f)) == 57344.0f, "e5m2 saturates to 57344");
    check(std::isinf(rocmlite::fp8_e5m2_to_float(rocmlite::float_to_fp8_e5m2(INFINITY))), "e5m2 inf survives");

    // 4. nearest, not truncating: values between codes round to the closer one
    const float lo = rocmlite::fp8_e4m3_to_float(0x38);  // 1.0
    const float hi = rocmlite::fp8_e4m3_to_float(0x39);  // 1.125
    check(rocmlite::float_to_fp8_e4m3(lo + 0.4f * (hi - lo)) == 0x38, "e4m3 rounds down below midpoint");
    check(rocmlite::float_to_fp8_e4m3(lo + 0.6f * (hi - lo)) == 0x39, "e4m3 rounds up above midpoint");

    // 5. per-tensor scaling keeps a small-magnitude tensor from flushing to zero
    rocmlite::quant_scale q = rocmlite::quant_scale::from_max(0.001f, rocmlite::fp8_e4m3_max());
    const float tiny = 0.0007f;
    const float back = rocmlite::dequantize_e4m3(rocmlite::quantize_e4m3(tiny, q), q);
    check(std::fabs(back - tiny) / tiny < 0.07f, "e4m3 scaled quantisation rel-err < 7%", back);
    const float unscaled = rocmlite::fp8_e4m3_to_float(rocmlite::float_to_fp8_e4m3(tiny));
    check(std::fabs(unscaled - tiny) / tiny > 0.2f, "unscaled tiny value would lose >20%", unscaled);
}

void test_bf16() {
    check(rocmlite::float_to_bf16(1.0f) == 0x3F80, "bf16(1.0) == 0x3F80", rocmlite::float_to_bf16(1.0f));
    check(rocmlite::float_to_bf16(-2.0f) == 0xC000, "bf16(-2.0) == 0xC000", rocmlite::float_to_bf16(-2.0f));
    check(rocmlite::bf16_to_float(0x3F80) == 1.0f, "bf16->float(0x3F80) == 1.0");

    // round-to-nearest-even: 1 + 2^-8 is exactly halfway between 1 and the next bf16
    const float halfway = 1.0f + std::ldexp(1.0f, -8);
    check(rocmlite::float_to_bf16(halfway) == 0x3F80, "bf16 ties to even (down)",
          rocmlite::float_to_bf16(halfway));
    const float above = 1.0f + std::ldexp(1.0f, -7) + std::ldexp(1.0f, -9);
    check(rocmlite::float_to_bf16(above) == 0x3F81, "bf16 rounds up past the tie", rocmlite::float_to_bf16(above));

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1000.0f, 1000.0f);
    double worst = 0.0;
    for (int i = 0; i < 2000; ++i) {
        const float x = dist(rng);
        const float back = rocmlite::bf16_to_float(rocmlite::float_to_bf16(x));
        const double rel = std::fabs(static_cast<double>(back) - x) / std::fabs(x);
        worst = std::max(worst, rel);
    }
    check(worst <= 0.004, "bf16 relative error <= 2^-8", worst);
}

void test_fp16() {
    // Exact points first: 1.0, -2.0, the largest finite value, and the value the f16 path is
    // rounded *from* (65520 is the first float that rounds to infinity, not 65519.x).
    check(rocmlite::float_to_fp16(1.0f) == 0x3C00, "fp16(1.0) == 0x3C00",
          rocmlite::float_to_fp16(1.0f));
    check(rocmlite::float_to_fp16(-2.0f) == 0xC000, "fp16(-2.0) == 0xC000",
          rocmlite::float_to_fp16(-2.0f));
    check(rocmlite::float_to_fp16(65504.0f) == 0x7BFF, "fp16(65504) == 0x7BFF (max finite)",
          rocmlite::float_to_fp16(65504.0f));
    check((rocmlite::float_to_fp16(65520.0f) & 0x7C00) == 0x7C00,
          "fp16(65520) overflows to infinity", rocmlite::float_to_fp16(65520.0f));
    check(rocmlite::fp16_to_float(0x7BFF) == 65504.0f, "fp16->float(0x7BFF) == 65504");
    check(std::isinf(rocmlite::fp16_to_float(0x7C00)), "fp16->float(0x7C00) is infinity");
    check(std::isnan(rocmlite::fp16_to_float(0x7E00)), "fp16->float(0x7E00) is NaN");
    check(rocmlite::fp16_to_float(0x0001) == std::ldexp(1.0f, -24),
          "fp16->float(0x0001) is the smallest subnormal, 2^-24",
          rocmlite::fp16_to_float(0x0001));

    // Round-to-nearest-even at the 11-bit boundary: 1 + 2^-11 is the tie, and it goes to even.
    const float tie = 1.0f + std::ldexp(1.0f, -11);
    check(rocmlite::float_to_fp16(tie) == 0x3C00, "fp16 ties to even (down)",
          rocmlite::float_to_fp16(tie));
    // A quarter-ulp above the tie rounds up (0x3C01), and the *next* tie -- 1 + 3*2^-11, one and a
    // half ulps -- goes to the even neighbour two ulps up (0x3C02). Both printed, not assumed.
    const float above = tie + std::ldexp(1.0f, -13);
    check(rocmlite::float_to_fp16(above) == 0x3C01, "fp16 rounds up past the tie",
          rocmlite::float_to_fp16(above));
    const float next_tie = 1.0f + 3 * std::ldexp(1.0f, -11);
    check(rocmlite::float_to_fp16(next_tie) == 0x3C02, "the next tie goes to even too",
          rocmlite::float_to_fp16(next_tie));

    // Every one of the 63488 finite halves must survive a decode/encode round trip unchanged.
    // Subnormals are the interesting part: the first version of the encoder was wrong there for
    // 2046 of them, and a codec that only passes on the normals would have hidden it.
    int bad = 0;
    for (int h = 0; h < 0x7C00; ++h) {
        const float v = rocmlite::fp16_to_float(static_cast<std::uint16_t>(h));
        if (rocmlite::float_to_fp16(v) != h) ++bad;
        const float nv = rocmlite::fp16_to_float(static_cast<std::uint16_t>(h | 0x8000));
        if (rocmlite::float_to_fp16(nv) != static_cast<std::uint16_t>(h | 0x8000)) ++bad;
    }
    check(bad == 0, "all 63488 finite halves round-trip through float", bad);

    // The general bound, in the two regimes the format has. Normals: 2^-11 relative, one half
    // ulp of an 11-bit significand. Subnormals: the ulp stops shrinking below 2^-24, so the bound
    // becomes *absolute* -- 2^-25, half a subnormal ulp -- and a relative bound there is simply
    // false (a first version of this check asserted one and failed at 0.7 %).
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    double worst_rel = 0.0, worst_abs = 0.0;
    for (int i = 0; i < 4000; ++i) {
        const float x = dist(rng) * std::ldexp(1.0f, (i % 24) - 12);
        const float back = rocmlite::fp16_to_float(rocmlite::float_to_fp16(x));
        if (std::fabs(x) >= std::ldexp(1.0f, -14))
            worst_rel = std::max(worst_rel, std::fabs(static_cast<double>(back) - x) / std::fabs(x));
        else
            worst_abs = std::max(worst_abs, std::fabs(static_cast<double>(back) - x));
    }
    check(worst_rel <= std::ldexp(1.0, -11), "fp16 normal range: relative error <= 2^-11", worst_rel);
    check(worst_abs <= std::ldexp(1.0, -25), "fp16 subnormal range: absolute error <= 2^-25",
          worst_abs);
}

void test_df64() {
    std::mt19937_64 rng(2024);
    std::uniform_real_distribution<double> dist(-1e6, 1e6);
    double worst_add = 0.0, worst_mul = 0.0;
    for (int i = 0; i < 5000; ++i) {
        const double a = dist(rng), b = dist(rng);
        const rocmlite::df64 da = rocmlite::df64_from_double(a);
        const rocmlite::df64 db = rocmlite::df64_from_double(b);

        // Conditioning: the error of an addition is meaningful relative to the operands,
        // not to the (possibly cancelling) result. Same for the product vs its factors.
        const double scale_add = std::fabs(a) + std::fabs(b);
        const double got_add = rocmlite::df64_to_double(rocmlite::df64_add(da, db));
        worst_add = std::max(worst_add, std::fabs(got_add - (a + b)) / std::max(1e-30, scale_add));

        const double scale_mul = std::fabs(a) * std::fabs(b);
        const double got_mul = rocmlite::df64_to_double(rocmlite::df64_mul(da, db));
        worst_mul = std::max(worst_mul, std::fabs(got_mul - (a * b)) / std::max(1e-30, scale_mul));
    }
    check(worst_add < 1e-14, "df64 add error relative to operands < 1e-14", worst_add);
        // df64 carries ~48 significant bits, so ~1e-14 is the expected floor for a product
    // (the neglected lo*lo term is 2^-48 relative); fp64 itself would be ~1e-16.
    check(worst_mul < 1e-13, "df64 mul error relative to factors < 1e-13", worst_mul);

    // The property that matters: df64 carries more than fp32 does on a hard cancellation.
    const double a = 1.0 + std::ldexp(1.0, -24);   // exactly half an ulp above 1.0
    const double b = -1.0;
    const float fp32 = static_cast<float>(a) + static_cast<float>(b);
    const double df = rocmlite::df64_to_double(
        rocmlite::df64_add(rocmlite::df64_from_double(a), rocmlite::df64_from_double(b)));
    check(fp32 == 0.0f, "fp32 loses the half-ulp entirely", fp32);
    check(std::fabs(df - std::ldexp(1.0, -24)) <= 1e-24 * 0.5, "df64 recovers it", df);
}

void test_sparse24() {
    // 2:4 pruned row: exactly two non-zeros per group of four
    const int k = 16;
    const float dense[k] = {0.5f, 0.0f, -1.5f, 0.0f,
                            0.0f, 2.0f, 0.0f, 3.0f,
                            4.0f, 5.0f, 0.0f, 0.0f,
                            0.0f, 0.0f, -6.0f, 7.0f};
    float packed[k / 2];
    uint8_t meta[k / 4];
    check(rocmlite::sparse24_compress(dense, k, packed, meta), "2:4 compress accepts a 2:4 tensor");

    float restored[k];
    check(rocmlite::sparse24_decompress(packed, meta, k, restored), "decompress accepts valid metadata");
    bool same = true;
    for (int i = 0; i < k; ++i) same = same && (restored[i] == dense[i]);
    check(same, "decompress(compress(x)) == x exactly");

    // the zero pattern must be exact, not approximate
    int zeros = 0;
    for (int i = 0; i < k; ++i) zeros += (restored[i] == 0.0f);
    check(zeros == k / 2, "exactly half the values stay zero", zeros);

    // the expanded dot product must equal the dense one
    float x[k];
    for (int i = 0; i < k; ++i) x[i] = 0.25f * static_cast<float>(i + 1);
    float dense_dot = 0.0f;
    for (int i = 0; i < k; ++i) dense_dot = std::fmaf(dense[i], x[i], dense_dot);
    float sparse_dot = 0.0f;
    check(rocmlite::sparse24_dot(packed, meta, x, k, &sparse_dot), "dot accepts valid metadata");
    check(sparse_dot == dense_dot, "sparse dot == dense dot", sparse_dot);

    // Malformed metadata must be rejected, not read past the packed buffer: this is the bug
    // class that turns a corrupt file into an out-of-bounds read.
    uint8_t bad_meta[k / 4];
    std::memcpy(bad_meta, meta, sizeof(bad_meta));
    bad_meta[1] = 0x07;   // three bits set: 3 of 4 in that group
    float scratch[k];
    check(!rocmlite::sparse24_decompress(packed, bad_meta, k, scratch), "decompress rejects a 3-of-4 mask");
    float dummy = 0.0f;
    check(!rocmlite::sparse24_dot(packed, bad_meta, x, k, &dummy), "dot rejects a 3-of-4 mask");
    bad_meta[1] = 0x06;   // bits 1 and 2: two bits, different positions
    check(rocmlite::sparse24_decompress(packed, bad_meta, k, scratch),
          "a 2-of-4 mask with different positions is accepted");
    bad_meta[2] = 0x00;                                      // zero bits: invalid
    check(!rocmlite::sparse24_decompress(packed, bad_meta, k, scratch), "decompress rejects a 0-of-4 mask");

    // a tensor that is not 2:4 must be rejected rather than silently mangled
    float bad[k];
    std::memcpy(bad, dense, sizeof(bad));
    bad[1] = 1.0f;  // group 0 already had positions 0 and 2: now three non-zeros
    check(!rocmlite::sparse24_compress(bad, k, packed, meta), "rejects a non-2:4 group");
    check(!rocmlite::sparse24_compress(dense, 15, packed, meta), "rejects a K that is not a multiple of 4");
}

}  // namespace

int main() {
    test_fp8();
    test_fp8_encoder_equivalence();
    test_bf16();
    test_fp16();
    test_df64();
    test_sparse24();
    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
