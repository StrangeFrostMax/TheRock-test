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

#include <cmath>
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

void run() {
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
