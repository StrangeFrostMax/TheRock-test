// RocmLite numeric fallbacks -- the "execute differently" layer, part 1.
//
// gfx1031 (RDNA2) has no MFMA, no WMMA, no fp8, no bf16 dot product, and fp64 runs at a
// small fraction of fp32. ROCm's newest features are written for parts that have them. Two
// ways to react: refuse to build (what the target table currently does for five libraries),
// or implement the *same semantics* with the instructions the card does have. This header
// is the second option, for the datum-level pieces.
//
// It is deliberately plain C++: no HIP types, no intrinsics, no <hip/hip_runtime.h>. That is
// what makes it testable on the CPU -- tests/test_numeric.py compiles this with g++ and checks
// the bit patterns against IEEE and against a double reference, so the arithmetic here is
// verified rather than asserted. The device-side kernels that *use* these functions are in
// wmma.hpp / the hipBLASLt fallback and are not verified in this environment.
//
// Encoding contracts:
//   fp8 e4m3 = OCP/`float8_e4m3fn`: 1 sign, 4 exp (bias 7), 3 mantissa, no infinities,
//              0x7F/0xFF are NaN, max finite 448.
//   fp8 e5m2 = IEEE-like: 1/5/2, bias 15, inf and NaN encodings, max finite 57344.
//   bf16     = top 16 bits of fp32, round-to-nearest-even.

#ifndef ROCMLITE_NUMERIC_HPP
#define ROCMLITE_NUMERIC_HPP

#include <cmath>
#include <cstdint>

namespace rocmlite {

// --------------------------------------------------------------------------- fp8 e4m3

inline float fp8_e4m3_to_float(uint8_t v) noexcept {
    const int sign = (v >> 7) & 0x1;
    const int exp = (v >> 3) & 0xF;
    const int mant = v & 0x7;
    float value;
    if (exp == 0xF && mant == 0x7) {
        value = std::nanf("");                       // only NaN encoding in e4m3fn
    } else if (exp == 0) {
        value = static_cast<float>(mant) * (1.0f / 8.0f) * std::ldexp(1.0f, -6);  // subnormal
    } else {
        value = (1.0f + static_cast<float>(mant) * (1.0f / 8.0f)) * std::ldexp(1.0f, exp - 7);
    }
    return sign ? -value : value;
}

// Nearest representable e4m3 value, ties to even. Implemented as a search over the 127
// finite codepoints against the (exact) decoder, which is slower than bit twiddling but is
// obviously correct: the result is provably the closest representable value.
inline uint8_t float_to_fp8_e4m3(float x) noexcept {
    if (std::isnan(x)) return 0x7F;
    const bool neg = std::signbit(x);
    float a = std::fabs(x);
    if (a > 448.0f) a = 448.0f;                      // saturate, do not overflow to NaN

    uint8_t best = 0;
    float best_err = 1e30f;
    for (int code = 0; code <= 0x7E; ++code) {       // 0x7F is NaN
        const float v = fp8_e4m3_to_float(static_cast<uint8_t>(code));
        const float err = std::fabs(v - a);
        const bool closer = err < best_err;
        const bool tie_but_even = (err == best_err) && ((code & 1) == 0) && ((best & 1) != 0);
        if (closer || tie_but_even) {
            best = static_cast<uint8_t>(code);
            best_err = err;
        }
    }
    return neg ? static_cast<uint8_t>(best | 0x80) : best;
}

inline float fp8_e5m2_to_float(uint8_t v) noexcept {
    const int sign = (v >> 7) & 0x1;
    const int exp = (v >> 2) & 0x1F;
    const int mant = v & 0x3;
    float value;
    if (exp == 0x1F) {
        value = mant ? std::nanf("") : INFINITY;
    } else if (exp == 0) {
        value = static_cast<float>(mant) * 0.25f * std::ldexp(1.0f, -14);
    } else {
        value = (1.0f + static_cast<float>(mant) * 0.25f) * std::ldexp(1.0f, exp - 15);
    }
    return sign ? -value : value;
}

inline uint8_t float_to_fp8_e5m2(float x) noexcept {
    if (std::isnan(x)) return 0x7F;
    const bool neg = std::signbit(x);
    float a = std::fabs(x);
    if (std::isinf(a)) return static_cast<uint8_t>((neg ? 0x80 : 0x00) | 0x7C);
    if (a > 57344.0f) a = 57344.0f;

    uint8_t best = 0;
    float best_err = 1e30f;
    for (int code = 0; code <= 0x7B; ++code) {       // 0x7C = inf, 0x7D..0x7F = NaN
        const float v = fp8_e5m2_to_float(static_cast<uint8_t>(code));
        const float err = std::fabs(v - a);
        const bool closer = err < best_err;
        const bool tie_but_even = (err == best_err) && ((code & 1) == 0) && ((best & 1) != 0);
        if (closer || tie_but_even) {
            best = static_cast<uint8_t>(code);
            best_err = err;
        }
    }
    return neg ? static_cast<uint8_t>(best | 0x80) : best;
}

// --------------------------------------------------------------------------- bf16

inline float bf16_to_float(uint16_t v) noexcept {
    const uint32_t bits = static_cast<uint32_t>(v) << 16;
    float f;
    static_assert(sizeof(f) == sizeof(bits), "float must be 32-bit");
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t float_to_bf16(float f) noexcept {
    uint32_t bits;
    __builtin_memcpy(&bits, &f, sizeof(bits));
    if (std::isnan(f)) return static_cast<uint16_t>((bits >> 16) | 0x0040);
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;                            // round to nearest, ties to even
    return static_cast<uint16_t>(bits >> 16);
}

// --------------------------------------------------------------------------- double-float
//
// Two fp32 values carrying ~48 significant bits. On gfx1031 this is how fp64-dependent code
// (iterative refinement, Kahan-style accumulations, some solver path) runs at fp32 speed with
// near-fp64 accuracy. It is *not* an IEEE double: exponent range is fp32's, and the error is
// ~1e-15 relative, not 1e-16. Callers that need a true double must use one.

struct df64 {
    float hi;
    float lo;
};

inline df64 df64_from_double(double d) noexcept {
    const float hi = static_cast<float>(d);
    return {hi, static_cast<float>(d - static_cast<double>(hi))};
}

inline double df64_to_double(df64 a) noexcept {
    return static_cast<double>(a.hi) + static_cast<double>(a.lo);
}

inline df64 df64_add(df64 a, df64 b) noexcept {
    const float s = a.hi + b.hi;
    const float v = s - a.hi;
    const float e = (a.hi - (s - v)) + (b.hi - v) + a.lo + b.lo;   // two-sum
    const float hi = s + e;
    return {hi, e - (hi - s)};
}

inline df64 df64_mul(df64 a, df64 b) noexcept {
    const float p = a.hi * b.hi;
    const float e = std::fmaf(a.hi, b.hi, -p) + (a.hi * b.lo + a.lo * b.hi);  // two-prod
    const float hi = p + e;
    return {hi, e - (hi - p)};
}

inline df64 df64_neg(df64 a) noexcept { return {-a.hi, -a.lo}; }

// --------------------------------------------------------------------------- quantisation policy
//
// The route for formats the hardware cannot compute in. A per-tensor scale (the same model
// PyTorch's fp8 path uses) maps a narrow format onto fp16 range, and the computation happens
// in fp16/bf16 with fp32 accumulation. `scale` is applied on the way in, `inv_scale` on the
// way out; keeping them explicit is what makes the reference checkable.

struct quant_scale {
    float scale;      // fp32 -> narrow format
    float inv_scale;  // narrow format -> fp32

    static quant_scale from_max(float abs_max, float format_max) noexcept {
        const float s = (abs_max > 0.0f && format_max > 0.0f) ? format_max / abs_max : 1.0f;
        return {s, 1.0f / s};
    }
};

inline float fp8_e4m3_max() noexcept { return 448.0f; }
inline float fp8_e5m2_max() noexcept { return 57344.0f; }

// Encode with a scale: value * scale, then to e4m3. Decode divides it back out.
inline uint8_t quantize_e4m3(float x, quant_scale q) noexcept { return float_to_fp8_e4m3(x * q.scale); }
inline float dequantize_e4m3(uint8_t v, quant_scale q) noexcept { return fp8_e4m3_to_float(v) * q.inv_scale; }

}  // namespace rocmlite

#endif  // ROCMLITE_NUMERIC_HPP
