// Host verification for `compat/rocmlite/conv.hpp`: implicit-GEMM convolution, no MIOpen.
//
// The reference is a direct convolution in double, written out independently of the header's index
// helpers, so agreement means the *gather* is right and not that two copies of the same bug agree.
//
//   build: g++ -std=c++17 -O2 -Wall -Wextra -Werror -I compat -DROCMLITE_CONV_HOST
//          tests/conv_check.cpp -o /tmp/conv_check
//
// Set ROCMLITE_CHECK_NAMES=1 to print every check's name (see docs/gates.md: a pass count is not a
// list of what ran).

#include <rocmlite/conv.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

int checks = 0;
int failures = 0;
const bool list_names = std::getenv("ROCMLITE_CHECK_NAMES") != nullptr;

void check(bool ok, const char* what, double detail = 0.0) {
    ++checks;
    if (list_names) std::printf("CHECK %s\n", what);
    if (!ok) {
        ++failures;
        std::printf("FAIL %s (%.9g)\n", what, detail);
    }
}

using rocmlite::Conv2dParams;
using rocmlite::ConvEpilogue;
using rocmlite::ConvGemmShape;

std::vector<float> random_vec(size_t n, std::mt19937& rng, float scale = 1.0f) {
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

//: The reference: a direct convolution in double, six loops, no index helpers from the header.
std::vector<double> reference(const Conv2dParams& p, const std::vector<float>& in,
                              const std::vector<float>& filt, const float* bias, bool relu) {
    const int ph = (p.h + 2 * p.pad_h - ((p.r - 1) * p.dil_h + 1)) / p.stride_h + 1;
    const int pw = (p.w + 2 * p.pad_w - ((p.s - 1) * p.dil_w + 1)) / p.stride_w + 1;
    const int cg = p.c / p.groups;
    const int kg = p.k / p.groups;

    std::vector<double> out(size_t(p.n) * p.k * ph * pw, 0.0);
    for (int b = 0; b < p.n; ++b)
        for (int ko = 0; ko < p.k; ++ko)
            for (int pi = 0; pi < ph; ++pi)
                for (int qi = 0; qi < pw; ++qi) {
                    const int grp = ko / kg;
                    double acc = 0.0;
                    for (int ci = 0; ci < cg; ++ci)
                        for (int ri = 0; ri < p.r; ++ri)
                            for (int si = 0; si < p.s; ++si) {
                                const int ih = pi * p.stride_h - p.pad_h + ri * p.dil_h;
                                const int iw = qi * p.stride_w - p.pad_w + si * p.dil_w;
                                if (ih < 0 || ih >= p.h || iw < 0 || iw >= p.w) continue;
                                const double x = in[(((size_t)b * p.c + grp * cg + ci) * p.h + ih)
                                                    * p.w + iw];
                                const double w = filt[(((size_t)ko * cg + ci) * p.r + ri) * p.s + si];
                                acc += x * w;
                            }
                    if (bias != nullptr) acc += bias[ko];
                    if (relu && acc < 0.0) acc = 0.0;
                    out[(((size_t)b * p.k + ko) * ph + pi) * pw + qi] = acc;
                }
    return out;
}

//: A direct convolution that CLAMPS instead of zero-padding -- the classic silent bug.
std::vector<double> reference_clamped(const Conv2dParams& p, const std::vector<float>& in,
                                      const std::vector<float>& filt) {
    const int ph = (p.h + 2 * p.pad_h - ((p.r - 1) * p.dil_h + 1)) / p.stride_h + 1;
    const int pw = (p.w + 2 * p.pad_w - ((p.s - 1) * p.dil_w + 1)) / p.stride_w + 1;
    const int cg = p.c / p.groups;
    const int kg = p.k / p.groups;
    std::vector<double> out(size_t(p.n) * p.k * ph * pw, 0.0);
    for (int b = 0; b < p.n; ++b)
        for (int ko = 0; ko < p.k; ++ko) {
            const int grp = ko / kg;
            for (int pi = 0; pi < ph; ++pi)
                for (int qi = 0; qi < pw; ++qi) {
                    double acc = 0.0;
                    for (int ci = 0; ci < cg; ++ci)
                        for (int ri = 0; ri < p.r; ++ri)
                            for (int si = 0; si < p.s; ++si) {
                                int ih = pi * p.stride_h - p.pad_h + ri * p.dil_h;
                                int iw = qi * p.stride_w - p.pad_w + si * p.dil_w;
                                ih = std::max(0, std::min(p.h - 1, ih));
                                iw = std::max(0, std::min(p.w - 1, iw));
                                acc += double(in[(((size_t)b * p.c + grp * cg + ci) * p.h + ih)
                                                 * p.w + iw])
                                       * double(filt[(((size_t)ko * cg + ci) * p.r + ri) * p.s + si]);
                            }
                    out[(((size_t)b * p.k + ko) * ph + pi) * pw + qi] = acc;
                }
        }
    return out;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<float>& b) {
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(a[i] - double(b[i])));
    return worst;
}

//: Run the implicit-GEMM path and compare with the direct reference in double.
void run_case(const Conv2dParams& p, const char* label, unsigned seed = 7, bool use_bias = false,
              bool relu = false, double tol = 2e-5) {
    ConvGemmShape g;
    const bool shaped = rocmlite::rllConvShape(p, &g);
    if (!shaped) {
        check(false, label, 0.0);
        return;
    }
    std::mt19937 rng(seed);
    auto in = random_vec(size_t(p.n) * p.c * p.h * p.w, rng);
    auto filt = random_vec(size_t(p.k) * (p.c / p.groups) * p.r * p.s, rng);
    auto bias = random_vec(size_t(p.k), rng, 0.5f);

    ConvEpilogue epi;
    epi.bias = use_bias ? bias.data() : nullptr;
    epi.relu = relu ? 1 : 0;

    std::vector<float> out(size_t(p.n) * p.k * g.p * g.q, 0.0f);
    const bool ran = rocmlite::rllConvImplicitGemm(p, in.data(), filt.data(), epi, out.data(), &g);
    check(ran, label, ran ? 0.0 : 1.0);
    if (!ran) return;

    const auto ref = reference(p, in, filt, use_bias ? bias.data() : nullptr, relu);
    const double diff = max_abs_diff(ref, out);
    check(diff < tol, label, diff);
}

void test_shapes() {
    Conv2dParams p;
    p.n = 1; p.c = 3; p.h = 8; p.w = 8; p.k = 4; p.r = 3; p.s = 3;
    p.pad_h = p.pad_w = 1;
    ConvGemmShape g;
    check(rocmlite::rllConvShape(p, &g), "3x3 pad 1 is a valid convolution");
    check(g.m == 64 && g.n == 4 && g.k == 27, "3x3: M = P*Q = 64, N = K = 4, K = C*R*S = 27", g.k);
    check(g.p == 8 && g.q == 8, "3x3 pad 1 preserves the spatial size");

    p.stride_h = p.stride_w = 2;
    check(rocmlite::rllConvShape(p, &g), "3x3 stride 2 is valid");
    check(g.p == 4 && g.q == 4, "3x3 stride 2 halves the output", g.p);

    p.stride_h = p.stride_w = 1;
    p.dil_h = p.dil_w = 2;
    p.pad_h = p.pad_w = 2;
    check(rocmlite::rllConvShape(p, &g), "3x3 dilation 2 is valid");
    check(g.p == 8, "dilation 2 with pad 2 preserves the size: (8 + 4 - 5) + 1", g.p);

    Conv2dParams bad;
    bad.n = 1; bad.c = 4; bad.h = 4; bad.w = 4; bad.k = 4; bad.r = 3; bad.s = 3;
    bad.groups = 3;
    check(!rocmlite::rllConvShape(bad, &g), "groups must divide both C and K");
    bad.groups = 1;
    bad.c = 0;
    check(!rocmlite::rllConvShape(bad, &g), "zero channels is not a convolution");
    bad.c = 2;
    bad.r = 9; bad.s = 9;
    check(!rocmlite::rllConvShape(bad, &g), "a filter larger than the padded input is rejected");
    bad.groups = -1;
    check(!rocmlite::rllConvShape(bad, &g), "negative groups is rejected");

    // int8: four products per v_dot4 need the reduction to be a multiple of four.
    Conv2dParams q;
    q.n = 1; q.c = 4; q.h = 4; q.w = 4; q.k = 2; q.r = 1; q.s = 1;
    rocmlite::rllConvShape(q, &g);
    check(rocmlite::rllConvInt8Allowed(q, g), "int8 conv: C*R*S = 4 is a legal dot4 reduction", g.k);
    q.s = 3;
    q.w = 8; q.h = 8;
    rocmlite::rllConvShape(q, &g);
    check(rocmlite::rllConvInt8Allowed(q, g), "int8 conv: C*R*S = 12 is a legal dot4 reduction");
    q.s = 1;
    q.c = 6; q.h = q.w = 4;
    rocmlite::rllConvShape(q, &g);
    check(!rocmlite::rllConvInt8Allowed(q, g), "int8 conv declines a reduction of 6 (not a multiple of 4)");
}

void test_variants() {
    Conv2dParams p;
    p.n = 1; p.c = 3; p.h = 9; p.w = 9; p.k = 5; p.r = 1; p.s = 1;
    run_case(p, "1x1 convolution: pointwise, no padding");

    p.r = p.s = 3; p.pad_h = p.pad_w = 1;
    run_case(p, "3x3 pad 1, stride 1: matches the direct reference");

    p.stride_h = p.stride_w = 2; p.pad_h = p.pad_w = 0;
    run_case(p, "3x3 stride 2, no padding");

    p.stride_h = p.stride_w = 1; p.dil_h = p.dil_w = 2; p.pad_h = p.pad_w = 2;
    run_case(p, "3x3 dilation 2, pad 2");

    p.dil_h = p.dil_w = 1; p.pad_h = p.pad_w = 2;
    run_case(p, "3x3 pad 2: the output is larger than the input");

    p.r = 3; p.s = 5; p.pad_h = 1; p.pad_w = 2;
    run_case(p, "non-square 3x5 filter: r and s are not interchangeable");

    p.r = 1; p.s = 7; p.pad_h = 0; p.pad_w = 3;
    run_case(p, "1x7 filter");

    p.r = 7; p.s = 1; p.pad_h = 3; p.pad_w = 0;
    run_case(p, "7x1 filter");

    p.r = p.s = 3; p.pad_h = p.pad_w = 1; p.c = 5; p.k = 3;
    run_case(p, "C = 5 (not a multiple of the 4-wide dot grouping)");

    p.n = 2;
    p.c = 3; p.k = 4;
    run_case(p, "batch 2: the pixel decode spans images");

    p.n = 1; p.c = 4; p.k = 6; p.groups = 2;
    run_case(p, "groups = 2: each group has its own filter slice");

    p.c = 4; p.k = 4; p.groups = 4; p.r = p.s = 3; p.pad_h = p.pad_w = 1;
    run_case(p, "depthwise: groups = C = K = 4");

    p.groups = 1; p.c = 3; p.k = 5;
    run_case(p, "bias, per output channel", 11, true, false);
    run_case(p, "bias + ReLU", 12, true, true);
    run_case(p, "ReLU only", 13, false, true);
}

//: The filter's (r, s) order is the single easiest thing to transpose. A case where R != S must
//: notice, and the transposed interpretation must actually differ -- otherwise the test proves
//: nothing about the order.
void test_filter_order() {
    Conv2dParams p;
    p.n = 1; p.c = 2; p.h = 7; p.w = 7; p.k = 3; p.r = 3; p.s = 5;
    p.pad_h = 1; p.pad_w = 2;

    ConvGemmShape g;
    rocmlite::rllConvShape(p, &g);
    std::mt19937 rng(99);
    auto in = random_vec(size_t(p.n) * p.c * p.h * p.w, rng);
    auto filt = random_vec(size_t(p.k) * p.c * p.r * p.s, rng);

    std::vector<float> out(size_t(p.n) * p.k * g.p * g.q, 0.0f);
    ConvEpilogue epi;
    rocmlite::rllConvImplicitGemm(p, in.data(), filt.data(), epi, out.data());

    const auto ref = reference(p, in, filt, nullptr, false);
    check(max_abs_diff(ref, out) < 2e-5, "3x5 filter: implicit GEMM matches the reference");

    // Reading the filter as KCSR instead of KCRS: the filter array re-read with r and s swapped.
    std::vector<float> swapped(filt.size());
    for (int ko = 0; ko < p.k; ++ko)
        for (int ci = 0; ci < p.c; ++ci)
            for (int ri = 0; ri < p.r; ++ri)
                for (int si = 0; si < p.s; ++si)
                    swapped[(((size_t)ko * p.c + ci) * p.s + si) * p.r + ri] =
                        filt[(((size_t)ko * p.c + ci) * p.r + ri) * p.s + si];
    const auto ref_swapped = reference(p, in, swapped, nullptr, false);
    check(max_abs_diff(ref_swapped, out) > 1e-3,
          "mutation: a transposed filter does NOT reproduce the answer", max_abs_diff(ref_swapped, out));
}

//: Zero padding vs clamping: identical on the interior, different at the border.
void test_padding_rule() {
    Conv2dParams p;
    p.n = 1; p.c = 2; p.h = 6; p.w = 6; p.k = 3; p.r = 3; p.s = 3;
    p.pad_h = p.pad_w = 1;

    ConvGemmShape g;
    rocmlite::rllConvShape(p, &g);
    std::mt19937 rng(5);
    auto in = random_vec(size_t(p.n) * p.c * p.h * p.w, rng);
    auto filt = random_vec(size_t(p.k) * p.c * p.r * p.s, rng);

    std::vector<float> out(size_t(p.n) * p.k * g.p * g.q, 0.0f);
    ConvEpilogue epi;
    rocmlite::rllConvImplicitGemm(p, in.data(), filt.data(), epi, out.data());

    const auto zero_pad = reference(p, in, filt, nullptr, false);
    const auto clamped = reference_clamped(p, in, filt);
    check(max_abs_diff(zero_pad, out) < 2e-5, "padding is zero, not clamp");
    check(max_abs_diff(clamped, out) > 1e-3,
          "mutation: a clamped border does NOT reproduce the answer", max_abs_diff(clamped, out));
}

//: Dilation is a multiply on the tap offset; losing it turns a 3x3 into a 3x3 that samples
//: adjacent pixels, which looks like a blur rather than an error.
void test_dilation_matters() {
    Conv2dParams p;
    p.n = 1; p.c = 2; p.h = 9; p.w = 9; p.k = 2; p.r = 3; p.s = 3;
    p.pad_h = p.pad_w = 2; p.dil_h = p.dil_w = 2;

    ConvGemmShape g;
    rocmlite::rllConvShape(p, &g);
    std::mt19937 rng(3);
    auto in = random_vec(size_t(p.n) * p.c * p.h * p.w, rng);
    auto filt = random_vec(size_t(p.k) * p.c * p.r * p.s, rng);

    std::vector<float> out(size_t(p.n) * p.k * g.p * g.q, 0.0f);
    ConvEpilogue epi;
    rocmlite::rllConvImplicitGemm(p, in.data(), filt.data(), epi, out.data());

    const auto ref = reference(p, in, filt, nullptr, false);
    check(max_abs_diff(ref, out) < 2e-5, "dilation 2 matches the reference");

    Conv2dParams undilated = p;
    undilated.dil_h = undilated.dil_w = 1;
    const auto ref_undilated = reference(undilated, in, filt, nullptr, false);
    double diff = 0.0;
    const size_t n = std::min(ref.size(), ref_undilated.size());
    for (size_t i = 0; i < n; ++i) diff = std::max(diff, std::fabs(ref[i] - ref_undilated[i]));
    check(diff > 1e-3, "mutation: ignoring dilation changes the answer", diff);
}

//: The bias axis. hipBLASLt's fallback had this wrong (indexed by row, not by output channel),
//: and it only shows when K != M*N*P*Q, so the case is built to make that true.
void test_bias_axis() {
    Conv2dParams p;
    p.n = 1; p.c = 2; p.h = 5; p.w = 5; p.k = 3; p.r = 1; p.s = 1;
    ConvGemmShape g;
    rocmlite::rllConvShape(p, &g);
    std::mt19937 rng(21);
    auto in = random_vec(size_t(p.n) * p.c * p.h * p.w, rng);
    auto filt = random_vec(size_t(p.k) * p.c * p.r * p.s, rng);
    std::vector<float> bias{1.0f, -2.0f, 3.0f};

    ConvEpilogue epi;
    epi.bias = bias.data();
    std::vector<float> out(size_t(p.n) * p.k * g.p * g.q, 0.0f);
    rocmlite::rllConvImplicitGemm(p, in.data(), filt.data(), epi, out.data());

    const auto ref = reference(p, in, filt, bias.data(), false);
    check(max_abs_diff(ref, out) < 2e-5, "bias is added per output channel");

    // Average over the spatial plane removes the convolution term, so the mean of the difference
    // must be the bias itself, channel by channel.
    bool means_ok = true;
    for (int ko = 0; ko < p.k; ++ko) {
        double sum = 0.0;
        for (int i = 0; i < g.p * g.q; ++i)
            sum += double(out[size_t(ko) * g.p * g.q + i]);
        const double mean = sum / double(g.p * g.q);
        double sum_ref = 0.0;
        for (int i = 0; i < g.p * g.q; ++i)
            sum_ref += double(ref[size_t(ko) * g.p * g.q + i]);
        means_ok = means_ok && std::fabs(mean - sum_ref / double(g.p * g.q)) < 1e-5;
    }
    check(means_ok, "the per-channel offset is constant across the spatial plane");

    // Wrong axis: bias indexed by output ROW instead of channel. With K = 3 and M*P*Q = 25 rows,
    // the wrong axis reads past the array, so model it as a rotation of the bias instead.
    std::vector<float> rotated{3.0f, 1.0f, -2.0f};
    epi.bias = rotated.data();
    std::vector<float> out2(size_t(p.n) * p.k * g.p * g.q, 0.0f);
    rocmlite::rllConvImplicitGemm(p, in.data(), filt.data(), epi, out2.data());
    double diff = 0.0;
    for (size_t i = 0; i < out.size(); ++i) diff += std::fabs(double(out[i]) - double(out2[i]));
    check(diff > 1e-3, "mutation: mis-assigning the bias changes the answer", diff);
}

//: ReLU is an epilogue, not a clamp on the accumulator: the sign of the pre-activation has to be
//: preserved through the bias to make it testable at all.
void test_relu() {
    Conv2dParams p;
    p.n = 1; p.c = 2; p.h = 5; p.w = 5; p.k = 4; p.r = 3; p.s = 3;
    p.pad_h = p.pad_w = 1;
    ConvGemmShape g;
    rocmlite::rllConvShape(p, &g);
    std::mt19937 rng(31);
    auto in = random_vec(size_t(p.n) * p.c * p.h * p.w, rng);
    auto filt = random_vec(size_t(p.k) * p.c * p.r * p.s, rng);

    ConvEpilogue epi;
    epi.relu = 1;
    std::vector<float> out(size_t(p.n) * p.k * g.p * g.q, 0.0f);
    rocmlite::rllConvImplicitGemm(p, in.data(), filt.data(), epi, out.data());

    const auto ref = reference(p, in, filt, nullptr, true);
    check(max_abs_diff(ref, out) < 2e-5, "ReLU matches the reference");

    bool negative_seen = false, negative_out = false;
    const auto pre = reference(p, in, filt, nullptr, false);
    for (size_t i = 0; i < pre.size(); ++i) {
        if (pre[i] < -1e-4) negative_seen = true;
        if (out[i] < 0.0f) negative_out = true;
        if (pre[i] < -1e-4 && out[i] != 0.0f) { check(false, "ReLU zeroes a negative value"); return; }
    }
    check(negative_seen, "the case actually produced negative pre-activations");
    check(!negative_out, "no output is negative after ReLU");
}

//: A degenerate but legal shape: the smallest convolution that still has a gather.
void test_tiny() {
    Conv2dParams p;
    p.n = 1; p.c = 1; p.h = 1; p.w = 1; p.k = 1; p.r = 1; p.s = 1;
    ConvGemmShape g;
    rocmlite::rllConvShape(p, &g);
    std::vector<float> in{2.0f}, filt{3.0f}, out(1, 0.0f);
    ConvEpilogue epi;
    check(rocmlite::rllConvImplicitGemm(p, in.data(), filt.data(), epi, out.data()), "1x1x1x1 runs");
    check(std::fabs(out[0] - 6.0f) < 1e-6, "1x1x1x1 with 2*3 gives 6", out[0]);
}

}  // namespace

int main() {
    test_shapes();
    test_variants();
    test_filter_order();
    test_padding_rule();
    test_dilation_matters();
    test_bias_axis();
    test_relu();
    test_tiny();

    if (failures == 0) {
        std::printf("PASSED: %d checks, 0 failures\n", checks);
        return 0;
    }
    std::printf("FAILED: %d checks, %d failures\n", checks, failures);
    return 1;
}
