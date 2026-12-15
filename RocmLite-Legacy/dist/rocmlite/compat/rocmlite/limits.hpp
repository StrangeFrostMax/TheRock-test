// What this GPU can do natively, and what RocmLite does instead.
//
// The edition's whole premise is that "latest ROCm feature" and "runs on this card" are two
// different questions. This header is the single place where the second one is answered, so
// kernels and shims can branch on `rocmlite::has(feature::wmma)` instead of on a dozen
// `#if defined(__gfx...)` tests scattered through the tree.
//
// Every capability below is a hardware fact from the ISA/LLVM documentation, not a build
// option. `route()` is the software answer: NATIVE when the instruction exists, EMULATED when
// RocmLite supplies an equivalent implementation, UNAVAILABLE when there is no honest way to
// do it (and callers must fail loudly rather than silently approximate).

#ifndef ROCMLITE_LIMITS_HPP
#define ROCMLITE_LIMITS_HPP

// --------------------------------------------------------------------------- arch detection
// Compilers define __gfxNNNN__ for each offload target being built.

#if defined(__gfx803__)
#define ROCMLITE_ARCH_GCN4 1
#define ROCMLITE_TARGET "gfx803"
#elif defined(__gfx900__) || defined(__gfx902__) || defined(__gfx90c__)
#define ROCMLITE_ARCH_GCN5 1
#define ROCMLITE_TARGET "gfx900"
#elif defined(__gfx906__)
#define ROCMLITE_ARCH_GCN51 1
#define ROCMLITE_TARGET "gfx906"
#elif defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__)
#define ROCMLITE_ARCH_RDNA1 1
#define ROCMLITE_TARGET "gfx1010"
#elif defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__)
#define ROCMLITE_ARCH_RDNA2 1
#define ROCMLITE_TARGET "gfx1031"
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
#define ROCMLITE_ARCH_RDNA3 1
#define ROCMLITE_TARGET "gfx1100"
#elif defined(__gfx1200__) || defined(__gfx1201__)
#define ROCMLITE_ARCH_RDNA4 1
#define ROCMLITE_TARGET "gfx1200"
#elif defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__)
#define ROCMLITE_ARCH_CDNA 1
#define ROCMLITE_TARGET "cdna"
#else
#define ROCMLITE_ARCH_UNKNOWN 1
#define ROCMLITE_TARGET "host-or-unknown"
#endif

// --------------------------------------------------------------------------- native features
// Overridable so the ISA assumption can be probed/corrected without editing this header.

#if defined(ROCMLITE_ARCH_GCN4)
#define ROCMLITE_NATIVE_PACKED_F16 0
#define ROCMLITE_NATIVE_DOT2_F16 0
#define ROCMLITE_NATIVE_DOT4_I8 0
#define ROCMLITE_NATIVE_FP8 0
#define ROCMLITE_NATIVE_FP64_FAST 0
#elif defined(ROCMLITE_ARCH_GCN5)
#define ROCMLITE_NATIVE_PACKED_F16 1   // Rapid Packed Math
#define ROCMLITE_NATIVE_DOT2_F16 0
#define ROCMLITE_NATIVE_DOT4_I8 0
#define ROCMLITE_NATIVE_FP8 0
#define ROCMLITE_NATIVE_FP64_FAST 0
#elif defined(ROCMLITE_ARCH_GCN51)
#define ROCMLITE_NATIVE_PACKED_F16 1
#define ROCMLITE_NATIVE_DOT2_F16 1   // v_dot2_f32_f16
#define ROCMLITE_NATIVE_DOT4_I8 1    // v_dot4_i32_i8
#define ROCMLITE_NATIVE_FP8 0
#define ROCMLITE_NATIVE_FP64_FAST 0  // 1:2 fp64, not the CDNA 1:1-ish rate
#elif defined(ROCMLITE_ARCH_RDNA1)
#define ROCMLITE_NATIVE_PACKED_F16 1
// RDNA1's ISA revision was not in the LLVM feature table that was checked (only 10.3.0 was),
// so this stays conservative: opt in with ROCMLITE_ASSUME_DOT2_F16 once someone assembles it.
// arch_caps.py marks the same target "unverified" - the two must not disagree.
#ifndef ROCMLITE_ASSUME_DOT2_F16
#define ROCMLITE_NATIVE_DOT2_F16 0
#define ROCMLITE_NATIVE_DOT4_I8 0
#define ROCMLITE_NATIVE_DOT8_I4 0
#else
#define ROCMLITE_NATIVE_DOT2_F16 1
#define ROCMLITE_NATIVE_DOT4_I8 1
#define ROCMLITE_NATIVE_DOT8_I4 1
#endif
#define ROCMLITE_NATIVE_MIXED_DOT_IU 0   // v_dot4_i32_iu8 needs dot8-insts: gfx11 and later
#elif defined(ROCMLITE_ARCH_RDNA2)
#define ROCMLITE_NATIVE_PACKED_F16 1
// LLVM gates v_dot2_f32_f16 on FeatureDot10Insts, and FeatureISAVersion10_3_0 (gfx1030 and
// gfx1031 alike) enables Dot1/Dot2/Dot5/Dot6/Dot7/Dot10. So RDNA2 does have the dot2
// instruction; an earlier revision of this header said it did not. bf16 dot2 is Dot9, which
// gfx10.3 lacks - that distinction is real and preserved.
#define ROCMLITE_NATIVE_DOT2_F16 1
#define ROCMLITE_NATIVE_DOT4_I8 1    // v_dot4_u32_u8 (Dot7) and signed v_dot4_i32_i8 (Dot1)
#define ROCMLITE_NATIVE_DOT8_I4 1    // v_dot8_u32_u4 / v_dot8_i32_i4: 8 unsigned/signed nibbles
// No mixed-signedness dot on RDNA2: v_dot4_i32_iu8 is gated on Dot8 (gfx11+), so a 4-bit-weight
// x 8-bit-activation inner loop has to widen the nibbles to int8 and use dot4.
#define ROCMLITE_NATIVE_MIXED_DOT_IU 0
#define ROCMLITE_NATIVE_FP8 0
#define ROCMLITE_NATIVE_FP64_FAST 0  // Navi22 fp64 is a small fraction of fp32
#elif defined(ROCMLITE_ARCH_RDNA3)
#define ROCMLITE_NATIVE_PACKED_F16 1
#define ROCMLITE_NATIVE_DOT2_F16 1
#define ROCMLITE_NATIVE_DOT4_I8 1
#define ROCMLITE_NATIVE_FP8 0
#define ROCMLITE_NATIVE_FP64_FAST 0
#elif defined(ROCMLITE_ARCH_RDNA4)
#define ROCMLITE_NATIVE_PACKED_F16 1
#define ROCMLITE_NATIVE_DOT2_F16 1
#define ROCMLITE_NATIVE_DOT4_I8 1
#define ROCMLITE_NATIVE_FP8 1
#define ROCMLITE_NATIVE_FP64_FAST 0
#elif defined(ROCMLITE_ARCH_CDNA)
#define ROCMLITE_NATIVE_PACKED_F16 1
#define ROCMLITE_NATIVE_DOT2_F16 1
#define ROCMLITE_NATIVE_DOT4_I8 1
#if defined(__gfx942__) || defined(__gfx950__)
#define ROCMLITE_NATIVE_FP8 1
#else
#define ROCMLITE_NATIVE_FP8 0
#endif
#define ROCMLITE_NATIVE_FP64_FAST 1
#else
#define ROCMLITE_NATIVE_PACKED_F16 1
#define ROCMLITE_NATIVE_DOT2_F16 0
#define ROCMLITE_NATIVE_DOT4_I8 0
#define ROCMLITE_NATIVE_FP8 0
#define ROCMLITE_NATIVE_FP64_FAST 1
#endif

// Matrix cores exist on CDNA (MFMA) and RDNA3+ (WMMA) only.
#if defined(ROCMLITE_ARCH_CDNA)
#define ROCMLITE_NATIVE_MFMA 1
#else
#define ROCMLITE_NATIVE_MFMA 0
#endif

#if defined(ROCMLITE_ARCH_RDNA3) || defined(ROCMLITE_ARCH_RDNA4)
#define ROCMLITE_NATIVE_WMMA 1
#else
#define ROCMLITE_NATIVE_WMMA 0
#endif

// Wavefront width decides the tile shape every kernel in the fallback layer assumes.
#if defined(ROCMLITE_ARCH_GCN4) || defined(ROCMLITE_ARCH_GCN5) || defined(ROCMLITE_ARCH_GCN51)
#define ROCMLITE_WAVE 64
#else
#define ROCMLITE_WAVE 32
#endif

// --------------------------------------------------------------------------- routes

namespace rocmlite {

enum class feature {
    mfma,            // matrix cores, CDNA
    wmma,            // wave matrix cores, RDNA3+
    packed_f16,      // 2x fp16 math rate
    dot2_f16,        // v_dot2_f32_f16
    dot4_i8,         // v_dot4_i32_i8 (int8 inference)
    fp8,             // e4m3/e5m2 arithmetic
    sparse24,        // hardware 2:4 structured sparsity
    fp64_fast        // >1:8 fp64 rate
};

enum class route {
    native,          // the instruction exists
    emulated,        // RocmLite provides an equivalent implementation
    unavailable      // no honest implementation; callers must fail, not approximate
};

constexpr bool has(feature f) {
    switch (f) {
        case feature::mfma:       return ROCMLITE_NATIVE_MFMA;
        case feature::wmma:       return ROCMLITE_NATIVE_WMMA;
        case feature::packed_f16: return ROCMLITE_NATIVE_PACKED_F16;
        case feature::dot2_f16:   return ROCMLITE_NATIVE_DOT2_F16;
        case feature::dot4_i8:    return ROCMLITE_NATIVE_DOT4_I8;
        case feature::fp8:        return ROCMLITE_NATIVE_FP8;
        case feature::sparse24:   return false;   // no RDNA2 or GCN part has it
        case feature::fp64_fast:  return ROCMLITE_NATIVE_FP64_FAST;
    }
    return false;
}

constexpr route route_of(feature f) {
    if (has(f)) return route::native;
    switch (f) {
        // These have real software equivalents in this layer.
        case feature::mfma:
        case feature::wmma:       return route::emulated;   // wmma.hpp: VALU tiling
        case feature::dot2_f16:   return route::emulated;   // packed fma pair, or allowlist
        case feature::dot4_i8:    return route::emulated;   // mad_u32_u24 synthesis
        case feature::fp8:        return route::emulated;   // numeric.hpp: scale to fp16
        case feature::sparse24:   return route::emulated;   // sparse24.hpp: expand + dense
        case feature::fp64_fast:  return route::emulated;   // numeric.hpp: double-float
        case feature::packed_f16: return route::emulated;   // fp32 on unpacked halves
    }
    return route::unavailable;
}

constexpr const char* name(route r) {
    return r == route::native ? "native" : (r == route::emulated ? "emulated" : "unavailable");
}

//: The card this build targets, as a string, for logs and for the SDK manifest.
constexpr const char* target_name() { return ROCMLITE_TARGET; }

}  // namespace rocmlite

#endif  // ROCMLITE_LIMITS_HPP
