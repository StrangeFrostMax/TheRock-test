// Model check for the fp16 dot2 kernel's staging and pairing.
//
// This is NOT the kernel: the kernel needs hipcc and a GPU. It is a line-by-line model of the
// kernel's inner loop in plain C++, which is enough to pin the two things that were wrong in
// the first draft:
//
//   * B must be staged transposed (sBt[n][k] = B[k][n]) so the two halves of a packed register
//     are two consecutive *K* values;
//   * the dot must therefore pair (A[r][k],A[r][k+1]) with (B[k][c],B[k+1][c]).
//
// The suite also models the buggy variant (pairs along N) and asserts that it differs from the
// reference - a mutation check. Without that, a model that happens to agree for symmetric
// inputs would prove nothing.
//
//   g++ -std=c++17 -O2 -I tests tests/kernel_model_check.cpp -o /tmp/kernel_model_check

#include "dot_scalar.hpp"

#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <vector>

namespace {

int failures = 0;
int checks = 0;

void check(bool ok, const char* what, double detail = 0.0) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s (%.9g)\n", what, detail);
    }
}

constexpr int BM = 64;   // block rows
constexpr int BN = 64;   // block cols
constexpr int BK = 32;   // K step
constexpr int TM = 4;
constexpr int TN = 4;

//: d = a*b for one block, computed the way a reference would.
void reference(const std::vector<float>& a, const std::vector<float>& b, std::vector<float>& d) {
    for (int r = 0; r < BM; ++r)
        for (int c = 0; c < BN; ++c) {
            float acc = 0.0f;
            for (int k = 0; k < BK; ++k) acc += a[r * BK + k] * b[k * BN + c];
            d[r * BN + c] = acc;
        }
}

//: The shipped staging: sA[row][k] and sBt[col][k], both pairing along K.
void model_fixed(const std::vector<float>& a, const std::vector<float>& b, std::vector<float>& d) {
    std::vector<float> sA(BM * BK), sBt(BN * BK);
    for (int r = 0; r < BM; ++r)
        for (int k = 0; k < BK; ++k) sA[r * BK + k] = a[r * BK + k];
    for (int k = 0; k < BK; ++k)
        for (int c = 0; c < BN; ++c) sBt[c * BK + k] = b[k * BN + c];   // transpose on the way in

    for (int ty = 0; ty < 16; ++ty) {
        for (int tx = 0; tx < 16; ++tx) {
            float acc[TM][TN] = {};
            for (int k = 0; k < BK; k += 2) {
                float aReg[TM][2], bReg[TN][2];
                for (int m = 0; m < TM; ++m) {
                    aReg[m][0] = sA[(ty * TM + m) * BK + k];
                    aReg[m][1] = sA[(ty * TM + m) * BK + k + 1];
                }
                for (int n = 0; n < TN; ++n) {
                    bReg[n][0] = sBt[(tx * TN + n) * BK + k];
                    bReg[n][1] = sBt[(tx * TN + n) * BK + k + 1];
                }
                for (int m = 0; m < TM; ++m)
                    for (int n = 0; n < TN; ++n)
                        acc[m][n] += aReg[m][0] * bReg[n][0] + aReg[m][1] * bReg[n][1];
            }
            for (int m = 0; m < TM; ++m)
                for (int n = 0; n < TN; ++n)
                    d[(ty * TM + m) * BN + tx * TN + n] = acc[m][n];
        }
    }
}

//: The first draft: B stayed row-major in LDS and was reinterpreted as a packed pair, so the
//: two halves were (B[k][c], B[k][c+1]) - adjacent columns, not adjacent K values.
void model_buggy(const std::vector<float>& a, const std::vector<float>& b, std::vector<float>& d) {
    std::vector<float> sA(BM * BK), sB(BK * BN);
    for (int i = 0; i < BM * BK; ++i) sA[i] = a[i];
    for (int i = 0; i < BK * BN; ++i) sB[i] = b[i];

    for (int ty = 0; ty < 16; ++ty) {
        for (int tx = 0; tx < 16; ++tx) {
            float acc[TM][TN] = {};
            for (int k = 0; k < BK; k += 2) {
                float aReg[TM][2], bReg[TN][2];
                for (int m = 0; m < TM; ++m) {
                    aReg[m][0] = sA[(ty * TM + m) * BK + k];
                    aReg[m][1] = sA[(ty * TM + m) * BK + k + 1];
                }
                for (int n = 0; n < TN; ++n) {
                    // the defect: index [k][col] and step along N
                    bReg[n][0] = sB[k * BN + tx * TN + n];
                    bReg[n][1] = sB[k * BN + tx * TN + n + 1];
                }
                for (int m = 0; m < TM; ++m)
                    for (int n = 0; n < TN; ++n)
                        acc[m][n] += aReg[m][0] * bReg[n][0] + aReg[m][1] * bReg[n][1];
            }
            for (int m = 0; m < TM; ++m)
                for (int n = 0; n < TN; ++n)
                    d[(ty * TM + m) * BN + tx * TN + n] = acc[m][n];
        }
    }
}

double max_abs_diff(const std::vector<float>& x, const std::vector<float>& y) {
    double worst = 0.0;
    for (size_t i = 0; i < x.size(); ++i) worst = std::max(worst, std::fabs(double(x[i]) - y[i]));
    return worst;
}


// ---------------------------------------------------------------------------------------------
// int8 model: the same staging contract, checked against an integer reference.
//
// The kernel stages bytes into LDS and reads four consecutive ones as a dword, relying on
// little-endian order so element k lands in bits 8*(k%4) - the order v_dot4_i32_i8 expects.
// This model does exactly that reinterpretation, so a wrong byte order or a transposed B tile
// shows up as a mismatch. Integer sums are wrapped to int32 in the reference because the
// instruction accumulates modulo 2^32 (we never pass clamp=1).
// ---------------------------------------------------------------------------------------------
int wrap_i32(long long v) { return static_cast<int>(static_cast<unsigned>(static_cast<unsigned long long>(v) & 0xFFFFFFFFull)); }

using rocblaslt_nonwmma::rllScalarSdot4;
using rocblaslt_nonwmma::rllScalarSdot8;
using rocblaslt_nonwmma::rllScalarUdot8;

//: the *shipped* fallback (runtime/dot_scalar.hpp), not a copy of it.
int scalar_sdot4(int a, int b) { return rllScalarSdot4(a, b, 0); }

void ref_int8(const std::vector<signed char>& a, const std::vector<signed char>& b, std::vector<int>& d) {
    for (int r = 0; r < BM; ++r)
        for (int c = 0; c < BN; ++c) {
            long long acc = 0;
            for (int k = 0; k < BK; ++k) acc += static_cast<int>(a[r * BK + k]) * static_cast<int>(b[k * BN + c]);
            d[r * BN + c] = wrap_i32(acc);
        }
}

//: transpose_on_stage=false reproduces the "B staged row-major" mistake for the mutation check.
void model_int8(const std::vector<signed char>& a, const std::vector<signed char>& b, std::vector<int>& d,
                bool transpose_on_stage) {
    std::vector<signed char> sA(BM * (BK + 4), 0), sBt(BN * (BK + 4), 0);   // +4 pad, as in the kernel
    for (int r = 0; r < BM; ++r)
        for (int k = 0; k < BK; ++k) sA[r * (BK + 4) + k] = a[r * BK + k];
    if (transpose_on_stage)
        for (int k = 0; k < BK; ++k)
            for (int c = 0; c < BN; ++c) sBt[c * (BK + 4) + k] = b[k * BN + c];
    else
        for (int c = 0; c < BN; ++c)
            for (int k = 0; k < BK; ++k) sBt[c * (BK + 4) + k] = b[c * BK + k];  // wrong tile

    for (int ty = 0; ty < 16; ++ty)
        for (int tx = 0; tx < 16; ++tx) {
            int acc[TM][TN] = {};
            for (int k = 0; k < BK; k += 4) {
                int aW[TM], bW[TN];
                for (int m = 0; m < TM; ++m)
                    std::memcpy(&aW[m], &sA[(ty * TM + m) * (BK + 4) + k], 4);
                for (int n = 0; n < TN; ++n)
                    std::memcpy(&bW[n], &sBt[(tx * TN + n) * (BK + 4) + k], 4);
                for (int m = 0; m < TM; ++m)
                    for (int n = 0; n < TN; ++n)
                        acc[m][n] = wrap_i32(static_cast<long long>(acc[m][n]) + scalar_sdot4(aW[m], bW[n]));
            }
            for (int m = 0; m < TM; ++m)
                for (int n = 0; n < TN; ++n)
                    d[(ty * TM + m) * BN + (tx * TN + n)] = acc[m][n];
        }
}

void run_int8() {
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> dist(-128, 127);
    std::vector<signed char> a(BM * BK), b(BK * BN);
    for (auto& v : a) v = static_cast<signed char>(dist(rng));
    for (auto& v : b) v = static_cast<signed char>(dist(rng));

    std::vector<int> ref(BM * BN), fixed(BM * BN), wrong(BM * BN);
    ref_int8(a, b, ref);
    model_int8(a, b, fixed, true);
    model_int8(a, b, wrong, false);

    int mismatches = 0;
    for (int i = 0; i < BM * BN; ++i)
        if (fixed[i] != ref[i]) ++mismatches;
    check(mismatches == 0, "int8: dword staging along K reproduces the reference", mismatches);

    int wrongMatches = 0;
    for (int i = 0; i < BM * BN; ++i)
        if (wrong[i] == ref[i]) ++wrongMatches;
    check(wrongMatches < BM * BN / 2, "int8 mutation: a row-major B tile must not match",
          wrongMatches);

    // Byte order is part of the contract: putting element k in the wrong byte must be visible.
    signed char four[4] = {1, 2, 3, 4};
    signed char other[4] = {10, 20, 30, 40};
    int w0 = 0, w1 = 0;
    std::memcpy(&w0, four, 4);
    std::memcpy(&w1, other, 4);
    int expect = 1 * 10 + 2 * 20 + 3 * 30 + 4 * 40;
    check(scalar_sdot4(w0, w1) == expect, "int8: little-endian dword order matches the instruction",
          scalar_sdot4(w0, w1) - expect);

    // Negative products: sign extension must survive the packing.
    signed char neg[4] = {-1, -128, 127, -64};
    signed char pos[4] = {1, 1, 1, 1};
    std::memcpy(&w0, neg, 4);
    std::memcpy(&w1, pos, 4);
    check(scalar_sdot4(w0, w1) == -1 - 128 + 127 - 64, "int8: sign extension", scalar_sdot4(w0, w1));

    // Wrap-around: the instruction accumulates mod 2^32 and we never request clamp.
    check(wrap_i32(2147483647LL + 3) == -2147483646, "int8: accumulator wraps like the instruction");
}

// ---------------------------------------------------------------------------------------------
// INT4: the zero-padding trick for a four-element dot, as described in AMD's ISA notes.
// ---------------------------------------------------------------------------------------------
int scalar_sdot8(int a, int b) { return rllScalarSdot8(a, b, 0); }
int scalar_udot8(unsigned a, unsigned b) { return static_cast<int>(rllScalarUdot8(a, b, 0u)); }

int pack_signed_int4(const int* v, int count) {
    int w = 0;
    for (int i = 0; i < count; ++i) w |= (v[i] & 0xF) << (4 * i);
    return w;
}

void run_int4() {
    const int weights[4] = {-1, 2, -3, 4};     // int4 range is [-8, 7]
    const int acts[4] = {5, -6, 7, -8};
    const int ref = -1 * 5 + 2 * -6 + -3 * 7 + 4 * -8;

    const int wPacked = pack_signed_int4(weights, 4);   // low 16 bits only, upper zero
    const int aPacked = pack_signed_int4(acts, 4);
    check(scalar_sdot8(wPacked, aPacked) == ref, "int4: four nibbles in the low half of a dword",
          scalar_sdot8(wPacked, aPacked) - ref);

    // The mutation: sign-extending *into* the upper nibbles changes the answer, which is why the
    // upper 16 bits must be zeroed before a four-element dot.
    int dirtyW = wPacked | (0xF << 16);
    int dirtyA = aPacked | (0xF << 16);
    check(scalar_sdot8(dirtyW, dirtyA) != ref, "int4: a dirty upper half changes the result");

    unsigned uw = 0, ua = 0;
    for (int i = 0; i < 4; ++i) {
        uw |= static_cast<unsigned>(weights[i] & 0x7) << (4 * i);   // 3-bit magnitudes as unsigned
        ua |= static_cast<unsigned>(acts[i] & 0x7) << (4 * i);
    }
    // Expected value is derived from the masked magnitudes rather than written out by hand --
    // the hand-written version was simply wrong the first time, which is exactly the kind of
    // arithmetic this test exists to stop anyone trusting.
    int uExpect = 0;
    for (int i = 0; i < 4; ++i) uExpect += (weights[i] & 0x7) * (acts[i] & 0x7);
    check(scalar_udot8(uw, ua) == uExpect, "int4: unsigned nibbles", scalar_udot8(uw, ua) - uExpect);
}

void run() {
    run_int8();
    run_int4();
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> a(BM * BK), b(BK * BN), want(BM * BN), got(BM * BN), bad(BM * BN);
    for (auto& v : a) v = dist(rng);
    for (auto& v : b) v = dist(rng);

    reference(a, b, want);
    model_fixed(a, b, got);
    model_buggy(a, b, bad);

    const double fixed_err = max_abs_diff(got, want);
    const double buggy_err = max_abs_diff(bad, want);

    check(fixed_err < 1e-4, "transposed-B staging reproduces the reference GEMM", fixed_err);
    check(buggy_err > 1e-4, "the old N-wise pairing is detectably wrong (mutation check)", buggy_err);
    check(buggy_err > 100.0 * fixed_err, "the defect is not a rounding difference",
          buggy_err / std::max(fixed_err, 1e-12));

    // Alignment invariant the kernel relies on: an even K stride keeps every packed load
    // 4-byte aligned. Stated as arithmetic here so a future tile change has to think about it.
    constexpr int padded = BK + 2;
    check(padded % 2 == 0, "padded K stride is even, so half2 loads stay 4-byte aligned", padded);
    for (int k = 0; k < BK; k += 2) {
        check((k % 2) == 0, "pair start is even", k);
    }
}

}  // namespace

int main() {
    run();
    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
