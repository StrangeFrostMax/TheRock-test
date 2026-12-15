// Host verification for `compat/rocmlite/conv.hpp`: implicit-GEMM convolution, no MIOpen.
//
// The reference is a direct convolution in double, written out independently of the header's index
// helpers, so agreement means the *gather* is right and not that two copies of the same bug agree.
// dgrad/wgrad are checked two ways: against their own direct double references, and by the
// **adjoint identity** -- <dy, conv(x, w)> must equal <dgrad(dy, w), x> and <wgrad(x, dy), w> for
// arbitrary x, dy. That identity is exact to rounding, needs no step size, and is impossible to
// satisfy by accident: it is the statement that the three passes differentiate the same function.
//
//   build: g++ -std=c++17 -O2 -Wall -Wextra -Werror -I compat -DROCMLITE_CONV_HOST
//          tests/conv_check.cpp -o /tmp/conv_check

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
using rocmlite::ConvLayout;
using rocmlite::ConvTile;

std::vector<float> random_vec(size_t n, std::mt19937& rng, float scale = 1.0f) {
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

// --- independent index math for the reference, written for this file only -------------------

size_t in_idx(const Conv2dParams& p, int b, int ch, int ih, int iw) {
    if (p.layout == ConvLayout::nchw) return (((size_t)b * p.c + ch) * p.h + ih) * p.w + iw;
    return (((size_t)b * p.h + ih) * p.w + iw) * p.c + ch;
}
size_t out_idx(const Conv2dParams& p, int ph, int pw, int b, int ko, int pi, int qi) {
    (void)ph; (void)pw;
    const int P = (p.h + 2 * p.pad_h - ((p.r - 1) * p.dil_h + 1)) / p.stride_h + 1;
    const int Q = (p.w + 2 * p.pad_w - ((p.s - 1) * p.dil_w + 1)) / p.stride_w + 1;
    if (p.layout == ConvLayout::nchw) return (((size_t)b * p.k + ko) * P + pi) * Q + qi;
    return (((size_t)b * P + pi) * Q + qi) * p.k + ko;
}
size_t filt_idx(const Conv2dParams& p, int ko, int ci, int ri, int si) {
    const int cg = p.c / p.groups;
    if (p.layout == ConvLayout::nchw) return (((size_t)ko * cg + ci) * p.r + ri) * p.s + si;
    return (((size_t)ko * p.r + ri) * p.s + si) * cg + ci;
}
int out_p(const Conv2dParams& p) {
    return (p.h + 2 * p.pad_h - ((p.r - 1) * p.dil_h + 1)) / p.stride_h + 1;
}
int out_q(const Conv2dParams& p) {
    return (p.w + 2 * p.pad_w - ((p.s - 1) * p.dil_w + 1)) / p.stride_w + 1;
}

//: Direct forward convolution in double.
std::vector<double> ref_forward(const Conv2dParams& p, const std::vector<float>& x,
                                const std::vector<float>& w, const float* bias, bool relu) {
    const int P = out_p(p), Q = out_q(p), cg = p.c / p.groups, kg = p.k / p.groups;
    std::vector<double> y((size_t)p.n * p.k * P * Q, 0.0);
    for (int b = 0; b < p.n; ++b)
        for (int ko = 0; ko < p.k; ++ko) {
            const int grp = ko / kg;
            for (int pi = 0; pi < P; ++pi)
                for (int qi = 0; qi < Q; ++qi) {
                    double acc = 0.0;
                    for (int ci = 0; ci < cg; ++ci)
                        for (int ri = 0; ri < p.r; ++ri)
                            for (int si = 0; si < p.s; ++si) {
                                const int ih = pi * p.stride_h - p.pad_h + ri * p.dil_h;
                                const int iw = qi * p.stride_w - p.pad_w + si * p.dil_w;
                                if (ih < 0 || ih >= p.h || iw < 0 || iw >= p.w) continue;
                                acc += double(x[in_idx(p, b, grp * cg + ci, ih, iw)])
                                       * double(w[filt_idx(p, ko, ci, ri, si)]);
                            }
                    if (bias) acc += bias[ko];
                    if (relu && acc < 0.0) acc = 0.0;
                    y[out_idx(p, P, Q, b, ko, pi, qi)] = acc;
                }
        }
    return y;
}

//: Direct dgrad in double: dx[c] = sum over k,r,s of dy[k] * w, where the tap lands on a stride.
std::vector<double> ref_dgrad(const Conv2dParams& p, const std::vector<float>& dy,
                              const std::vector<float>& w) {
    const int P = out_p(p), Q = out_q(p), cg = p.c / p.groups, kg = p.k / p.groups;
    std::vector<double> dx((size_t)p.n * p.c * p.h * p.w, 0.0);
    for (int b = 0; b < p.n; ++b)
        for (int c = 0; c < p.c; ++c) {
            const int grp = c / cg;
            for (int ih = 0; ih < p.h; ++ih)
                for (int iw = 0; iw < p.w; ++iw) {
                    double acc = 0.0;
                    for (int ko = 0; ko < kg; ++ko)
                        for (int ri = 0; ri < p.r; ++ri)
                            for (int si = 0; si < p.s; ++si) {
                                const int hnum = ih + p.pad_h - ri * p.dil_h;
                                const int wnum = iw + p.pad_w - si * p.dil_w;
                                if (hnum % p.stride_h != 0 || wnum % p.stride_w != 0) continue;
                                const int hp = hnum / p.stride_h, wq = wnum / p.stride_w;
                                if (hp < 0 || hp >= P || wq < 0 || wq >= Q) continue;
                                acc += double(dy[out_idx(p, P, Q, b, grp * kg + ko, hp, wq)])
                                       * double(w[filt_idx(p, grp * kg + ko, c - grp * cg, ri, si)]);
                            }
                    dx[in_idx(p, b, c, ih, iw)] = acc;
                }
        }
    return dx;
}

//: Direct wgrad in double.
std::vector<double> ref_wgrad(const Conv2dParams& p, const std::vector<float>& x,
                              const std::vector<float>& dy) {
    const int P = out_p(p), Q = out_q(p), cg = p.c / p.groups;
    std::vector<double> dw((size_t)p.k * cg * p.r * p.s, 0.0);
    for (int ko = 0; ko < p.k; ++ko) {
        const int grp = ko / (p.k / p.groups);
        for (int ci = 0; ci < cg; ++ci)
            for (int ri = 0; ri < p.r; ++ri)
                for (int si = 0; si < p.s; ++si) {
                    double acc = 0.0;
                    for (int b = 0; b < p.n; ++b)
                        for (int pi = 0; pi < P; ++pi)
                            for (int qi = 0; qi < Q; ++qi) {
                                const int ih = pi * p.stride_h - p.pad_h + ri * p.dil_h;
                                const int iw = qi * p.stride_w - p.pad_w + si * p.dil_w;
                                if (ih < 0 || ih >= p.h || iw < 0 || iw >= p.w) continue;
                                acc += double(dy[out_idx(p, P, Q, b, ko, pi, qi)])
                                       * double(x[in_idx(p, b, grp * cg + ci, ih, iw)]);
                            }
                    dw[filt_idx(p, ko, ci, ri, si)] = acc;
                }
    }
    return dw;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<float>& b) {
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(a[i] - double(b[i])));
    return worst;
}
double dot_dd(const std::vector<double>& a, const std::vector<float>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * double(b[i]);
    return s;
}
double sum_abs(const std::vector<double>& a) {
    double s = 0.0;
    for (double v : a) s += std::fabs(v);
    return s;
}

// --- cases ----------------------------------------------------------------------------------

void run_case(const Conv2dParams& p, const char* label, unsigned seed = 7, bool use_bias = false,
              bool relu = false, int wave = 32, double tol = 2e-5) {
    ConvGemmShape g;
    if (!rocmlite::rllConvShape(p, &g)) {
        check(false, label, 0.0);
        return;
    }
    std::mt19937 rng(seed);
    auto x = random_vec(size_t(p.n) * p.c * p.h * p.w, rng);
    auto w = random_vec(size_t(p.k) * (p.c / p.groups) * p.r * p.s, rng);
    auto bias = random_vec(size_t(p.k), rng, 0.5f);

    ConvEpilogue epi;
    epi.bias = use_bias ? bias.data() : nullptr;
    epi.relu = relu ? 1 : 0;

    std::vector<float> y(size_t(p.n) * p.k * g.p * g.q, 0.0f);
    const bool ran = rocmlite::rllConvForward(p, x.data(), w.data(), epi, y.data(), wave, &g);
    check(ran, label, ran ? 0.0 : 1.0);
    if (!ran) return;
    const auto ref = ref_forward(p, x, w, use_bias ? bias.data() : nullptr, relu);
    const double diff = max_abs_diff(ref, y);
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

    p.n = 2; p.c = 3; p.k = 4;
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

void test_nhwc() {
    Conv2dParams p;
    p.layout = ConvLayout::nhwc;
    p.n = 1; p.c = 4; p.h = 7; p.w = 7; p.k = 6; p.r = 3; p.s = 3;
    p.pad_h = p.pad_w = 1;
    run_case(p, "NHWC 3x3 pad 1: channels-last matches the reference", 21);

    p.stride_h = p.stride_w = 2;
    run_case(p, "NHWC 3x3 stride 2", 22);

    p.dil_h = p.dil_w = 2; p.pad_h = p.pad_w = 2;
    run_case(p, "NHWC 3x3 dilation 2", 23);

    p.dil_h = p.dil_w = 1; p.stride_h = p.stride_w = 1;
    p.r = 1; p.s = 1; p.pad_h = p.pad_w = 0;
    run_case(p, "NHWC 1x1 pointwise", 24);

    p.r = p.s = 3; p.pad_h = p.pad_w = 1;
    p.c = 6; p.k = 4;
    run_case(p, "NHWC with C = 6 (channels not a multiple of 4)", 25);

    p.c = 8; p.k = 8; p.groups = 2;
    run_case(p, "NHWC groups = 2", 26);

    p.c = 4; p.k = 4; p.groups = 4;
    run_case(p, "NHWC depthwise", 27);

    // The two layouts are the same convolution: permute the data and compare.
    Conv2dParams nchw = p;
    nchw.layout = ConvLayout::nchw;
    nchw.groups = 1;
    nchw.c = 4; nchw.k = 5; nchw.h = nchw.w = 6; nchw.r = nchw.s = 3;
    nchw.pad_h = nchw.pad_w = 1; nchw.stride_h = nchw.stride_w = 1;
    nchw.dil_h = nchw.dil_w = 1;
    Conv2dParams nhwc = nchw;
    nhwc.layout = ConvLayout::nhwc;

    std::mt19937 rng(31);
    auto x_nchw = random_vec(size_t(nchw.n) * nchw.c * nchw.h * nchw.w, rng);
    auto w_nchw = random_vec(size_t(nchw.k) * nchw.c * nchw.r * nchw.s, rng);

    std::vector<float> x_nhwc(x_nchw.size()), w_nhwc(w_nchw.size());
    for (int b = 0; b < nchw.n; ++b)
        for (int c = 0; c < nchw.c; ++c)
            for (int ih = 0; ih < nchw.h; ++ih)
                for (int iw = 0; iw < nchw.w; ++iw)
                    x_nhwc[in_idx(nhwc, b, c, ih, iw)] = x_nchw[in_idx(nchw, b, c, ih, iw)];
    for (int ko = 0; ko < nchw.k; ++ko)
        for (int ci = 0; ci < nchw.c; ++ci)
            for (int ri = 0; ri < nchw.r; ++ri)
                for (int si = 0; si < nchw.s; ++si)
                    w_nhwc[filt_idx(nhwc, ko, ci, ri, si)] = w_nchw[filt_idx(nchw, ko, ci, ri, si)];

    ConvGemmShape g1, g2;
    rocmlite::rllConvShape(nchw, &g1);
    rocmlite::rllConvShape(nhwc, &g2);
    std::vector<float> y1(size_t(nchw.n) * nchw.k * g1.p * g1.q, 0.0f);
    std::vector<float> y2(size_t(nhwc.n) * nhwc.k * g2.p * g2.q, 0.0f);
    ConvEpilogue epi;
    rocmlite::rllConvForward(nchw, x_nchw.data(), w_nchw.data(), epi, y1.data());
    rocmlite::rllConvForward(nhwc, x_nhwc.data(), w_nhwc.data(), epi, y2.data());

    double worst = 0.0;
    for (int b = 0; b < nchw.n; ++b)
        for (int ko = 0; ko < nchw.k; ++ko)
            for (int pi = 0; pi < g1.p; ++pi)
                for (int qi = 0; qi < g1.q; ++qi)
                    worst = std::max(worst,
                                     std::fabs(double(y1[out_idx(nchw, g1.p, g1.q, b, ko, pi, qi)])
                                               - double(y2[out_idx(nhwc, g2.p, g2.q, b, ko, pi, qi)])));
    check(worst < 1e-5, "NCHW and NHWC compute the same convolution on permuted data", worst);
}

//: The int8 claim, as arithmetic rather than prose.
void test_int8_packing() {
    Conv2dParams p;
    p.n = 1; p.c = 8; p.h = 8; p.w = 8; p.k = 4; p.r = 3; p.s = 3; p.pad_h = p.pad_w = 1;

    p.layout = ConvLayout::nchw;
    ConvGemmShape g;
    rocmlite::rllConvShape(p, &g);
    check(rocmlite::rllConvInt8Allowed(g), "int8 conv: C*R*S = 72 is a legal dot4 reduction");
    check(!rocmlite::rllConvInt8PacksNatively(p),
          "NCHW: four consecutive reduction steps are NOT four contiguous bytes");

    p.layout = ConvLayout::nhwc;
    check(rocmlite::rllConvInt8PacksNatively(p),
          "NHWC: four consecutive reduction steps are four contiguous bytes");

    // ... and the reason, measured on the index arithmetic rather than asserted: in NHWC,
    // advancing the reduction by one advances the *channel* and leaves the tap where it is, so the
    // four operands of one dot live in four consecutive bytes.
    int ci0, r0, s0, ci1, r1, s1;
    rocmlite::rllConvReduction(p, 8, &ci0, &r0, &s0);
    rocmlite::rllConvReduction(p, 9, &ci1, &r1, &s1);
    check(ci0 == 0 && ci1 == 1, "NHWC reduction order: the channel advances with kk", ci1);
    check(r0 == r1 && s0 == s1, "NHWC reduction order: the tap stays fixed across four channels");
    check(rocmlite::rllConvInputIndex(p, 0, 3, 1, 1) - rocmlite::rllConvInputIndex(p, 0, 2, 1, 1) == 1,
          "NHWC: adjacent channels are adjacent in memory");

    Conv2dParams nchw = p;
    nchw.layout = ConvLayout::nchw;
    check(rocmlite::rllConvInputIndex(nchw, 0, 3, 1, 1) - rocmlite::rllConvInputIndex(nchw, 0, 2, 1, 1)
              == nchw.h * nchw.w,
          "NCHW: adjacent channels are H*W apart, so a dot4 needs four loads", nchw.h * nchw.w);

    Conv2dParams c6 = p;
    c6.c = 6;
    check(!rocmlite::rllConvInt8PacksNatively(c6),
          "NHWC with C = 6 cannot pack four bytes: the group does not divide");

    Conv2dParams g2 = p;
    g2.c = 8; g2.k = 4; g2.groups = 4;   // C/groups = 2
    check(!rocmlite::rllConvInt8PacksNatively(g2),
          "NHWC grouped with C/groups = 2 cannot pack four bytes");

    Conv2dParams g4 = p;
    g4.c = 16; g4.k = 4; g4.groups = 4;  // C/groups = 4
    check(rocmlite::rllConvInt8PacksNatively(g4),
          "NHWC grouped with C/groups = 4 packs four bytes");

    Conv2dParams odd = p;
    odd.c = 7;
    rocmlite::rllConvShape(odd, &g);
    check(rocmlite::rllConvInt8PacksNatively(odd) || g.k % 4 != 0,
          "an unpacksable channel count also fails the reduction-multiple-of-4 rule", g.k);
}

//: Tile selection: any tile computes the same convolution, and every tile fits the LDS budget.
void test_tiles() {
    Conv2dParams p;
    p.n = 1; p.c = 8; p.h = 10; p.w = 10; p.k = 32; p.r = 3; p.s = 3; p.pad_h = p.pad_w = 1;
    ConvGemmShape g;
    rocmlite::rllConvShape(p, &g);

    // Single-buffered: the wave64 M tile is 128 rows.
    const ConvTile w32 = rocmlite::rllConvPickTile(32, g, 1);
    const ConvTile w64 = rocmlite::rllConvPickTile(64, g, 1);
    check(w32.bm == 64, "wave32 keeps a 64-row tile (16 accumulators per lane)", w32.bm);
    check(w32.bn == 32, "the N tile follows the channel count, not the fallback's 64", w32.bn);
    check(w64.bm == 128, "wave64 takes a 128-row tile when single-buffered", w64.bm);
    check(w64.bn == 32, "a 32-channel layer trims the N tile to 32: no half-empty tile", w64.bn);
    check(w32.bk == 32, "a 288-deep reduction uses a 32-step K tile", w32.bk);
    check(rocmlite::rllConvLdsBytes(w32, 1) <= 32768
              && rocmlite::rllConvLdsBytes(w64, 1) <= 32768,
          "both single-buffered tiles fit half the 64 kB LDS",
          double(rocmlite::rllConvLdsBytes(w64, 1)));

    // Double-buffered: the same budget now holds two copies, so the tile SHRINKS. That is the
    // entire cost of overlapping the gather with the multiply, and it is the picker's job.
    const ConvTile d32 = rocmlite::rllConvPickTile(32, g, 2);
    const ConvTile d64 = rocmlite::rllConvPickTile(64, g, 2);
    check(rocmlite::rllConvLdsBytes(d32, 2) <= 32768
              && rocmlite::rllConvLdsBytes(d64, 2) <= 32768,
          "both double-buffered tiles still fit half the 64 kB LDS",
          double(rocmlite::rllConvLdsBytes(d64, 2)));
    check(rocmlite::rllConvLdsBytes(d64, 2) == 2 * rocmlite::rllConvLdsBytes(d64, 1),
          "double buffering costs exactly twice the staged bytes");
    check(d64.bm <= w64.bm, "double buffering never grows the tile", d64.bm);
    // The K step is what gives way, not the M tile: a convolution has pixels to spare and every
    // block re-gathers its own A tile, so a smaller bm costs more traffic than a smaller bk. The
    // first version of this chooser halved bm (128 -> 64) instead of bk (32 -> 16) here.
    check(d64.bm == w64.bm && d64.bk <= w64.bk,
          "on a 288-deep reduction the K step halves and the M tile is kept", d64.bk);
    check(d32.bm == w32.bm,
          "the M tile is untouched by double buffering when the K step can absorb the cost",
          d32.bm);

    // The N tile is trimmed to the channel count: a 16-channel layer should not pay for 64.
    Conv2dParams narrow = p;
    narrow.k = 16;
    ConvGemmShape gn;
    rocmlite::rllConvShape(narrow, &gn);
    const ConvTile tn = rocmlite::rllConvPickTile(32, gn, 2);
    check(tn.bn == 16, "a 16-channel layer trims the N tile to 16", tn.bn);
    check(rocmlite::rllConvLdsBytes(tn, 2) < rocmlite::rllConvLdsBytes(d32, 2),
          "trimming the N tile shrinks the staged B tile");

    // Same answer for any tile: the tile is a partition, not an approximation.
    std::mt19937 rng(41);
    auto x = random_vec(size_t(p.n) * p.c * p.h * p.w, rng);
    auto w = random_vec(size_t(p.k) * p.c * p.r * p.s, rng);
    ConvEpilogue epi;
    std::vector<float> a(size_t(p.n) * p.k * g.p * g.q, 0.0f);
    std::vector<float> b(size_t(p.n) * p.k * g.p * g.q, 0.0f);
    rocmlite::rllConvForward(p, x.data(), w.data(), epi, a.data(), 32);
    rocmlite::rllConvForward(p, x.data(), w.data(), epi, b.data(), 64);
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(double(a[i] - b[i])));
    check(worst < 1e-6, "the wave32 and wave64 tiles agree element for element", worst);
}

//: dgrad/wgrad against their own direct references, in double.
void test_backward_reference() {
    Conv2dParams p;
    p.n = 1; p.c = 4; p.h = 7; p.w = 7; p.k = 5; p.r = 3; p.s = 3; p.pad_h = p.pad_w = 1;
    ConvGemmShape g;
    rocmlite::rllConvShape(p, &g);
    std::mt19937 rng(51);
    auto x = random_vec(size_t(p.n) * p.c * p.h * p.w, rng);
    auto w = random_vec(size_t(p.k) * p.c * p.r * p.s, rng);
    auto dy = random_vec(size_t(p.n) * p.k * g.p * g.q, rng);

    std::vector<float> dx(size_t(p.n) * p.c * p.h * p.w, 0.0f);
    check(rocmlite::rllConvDgrad(p, dy.data(), w.data(), dx.data()),
          "dgrad runs on a 3x3 pad 1 layer");
    check(max_abs_diff(ref_dgrad(p, dy, w), dx) < 2e-5, "dgrad matches the direct reference",
          max_abs_diff(ref_dgrad(p, dy, w), dx));

    std::vector<float> dw(size_t(p.k) * p.c * p.r * p.s, 0.0f);
    check(rocmlite::rllConvWgrad(p, x.data(), dy.data(), dw.data()),
          "wgrad runs on a 3x3 pad 1 layer");
    check(max_abs_diff(ref_wgrad(p, x, dy), dw) < 2e-5, "wgrad matches the direct reference",
          max_abs_diff(ref_wgrad(p, x, dy), dw));

    // Stride 2: the gradient is sparse, only taps whose offsets divide land.
    Conv2dParams s2 = p;
    s2.stride_h = s2.stride_w = 2;
    s2.pad_h = s2.pad_w = 0;
    ConvGemmShape g2;
    rocmlite::rllConvShape(s2, &g2);
    auto dy2 = random_vec(size_t(s2.n) * s2.k * g2.p * g2.q, rng);
    std::vector<float> dx2(size_t(s2.n) * s2.c * s2.h * s2.w, 0.0f);
    rocmlite::rllConvDgrad(s2, dy2.data(), w.data(), dx2.data());
    check(max_abs_diff(ref_dgrad(s2, dy2, w), dx2) < 2e-5,
          "dgrad with stride 2: only taps that divide the stride land",
          max_abs_diff(ref_dgrad(s2, dy2, w), dx2));

    // NHWC too, since the gather is layout-dependent.
    Conv2dParams nhwc = p;
    nhwc.layout = ConvLayout::nhwc;
    ConvGemmShape gn;
    rocmlite::rllConvShape(nhwc, &gn);
    std::vector<float> xh(x.size()), wh(w.size()), dyh(dy.size());
    for (int b = 0; b < nhwc.n; ++b)
        for (int c = 0; c < nhwc.c; ++c)
            for (int ih = 0; ih < nhwc.h; ++ih)
                for (int iw = 0; iw < nhwc.w; ++iw)
                    xh[in_idx(nhwc, b, c, ih, iw)] = x[in_idx(p, b, c, ih, iw)];
    for (int ko = 0; ko < nhwc.k; ++ko)
        for (int ci = 0; ci < nhwc.c; ++ci)
            for (int ri = 0; ri < nhwc.r; ++ri)
                for (int si = 0; si < nhwc.s; ++si)
                    wh[filt_idx(nhwc, ko, ci, ri, si)] = w[filt_idx(p, ko, ci, ri, si)];
    for (int b = 0; b < nhwc.n; ++b)
        for (int ko = 0; ko < nhwc.k; ++ko)
            for (int pi = 0; pi < gn.p; ++pi)
                for (int qi = 0; qi < gn.q; ++qi)
                    dyh[out_idx(nhwc, gn.p, gn.q, b, ko, pi, qi)] = dy[out_idx(p, g.p, g.q, b, ko, pi, qi)];

    std::vector<float> dxh(xh.size(), 0.0f), dwh(wh.size(), 0.0f);
    rocmlite::rllConvDgrad(nhwc, dyh.data(), wh.data(), dxh.data());
    check(max_abs_diff(ref_dgrad(nhwc, dyh, wh), dxh) < 2e-5, "NHWC dgrad matches the reference",
          max_abs_diff(ref_dgrad(nhwc, dyh, wh), dxh));
    rocmlite::rllConvWgrad(nhwc, xh.data(), dyh.data(), dwh.data());
    check(max_abs_diff(ref_wgrad(nhwc, xh, dyh), dwh) < 2e-5, "NHWC wgrad matches the reference",
          max_abs_diff(ref_wgrad(nhwc, xh, dyh), dwh));
}

//: The adjoint identity. <dy, conv(x, w)> == <dgrad(dy, w), x> == <wgrad(x, dy), w>
//: for arbitrary x and dy -- exact to rounding, no step size, and not satisfiable by accident.
void test_adjoint(int stride, ConvLayout layout, const char* label) {
    Conv2dParams p;
    p.layout = layout;
    p.n = 1; p.c = 4; p.h = 9; p.w = 9; p.k = 3; p.r = 3; p.s = 3;
    p.pad_h = p.pad_w = 1; p.stride_h = p.stride_w = stride;
    ConvGemmShape g;
    rocmlite::rllConvShape(p, &g);
    std::mt19937 rng(61 + stride);
    auto x = random_vec(size_t(p.n) * p.c * p.h * p.w, rng);
    auto w = random_vec(size_t(p.k) * p.c * p.r * p.s, rng);
    auto dy = random_vec(size_t(p.n) * p.k * g.p * g.q, rng);

    ConvEpilogue epi;
    std::vector<float> y(size_t(p.n) * p.k * g.p * g.q, 0.0f);
    rocmlite::rllConvForward(p, x.data(), w.data(), epi, y.data());

    std::vector<float> dx(x.size(), 0.0f), dw(w.size(), 0.0f);
    rocmlite::rllConvDgrad(p, dy.data(), w.data(), dx.data());
    rocmlite::rllConvWgrad(p, x.data(), dy.data(), dw.data());

    const double lhs = dot_dd(ref_forward(p, x, w, nullptr, false), dy);
    const double rhs_x = dot_dd(std::vector<double>(dx.begin(), dx.end()), x);
    const double rhs_w = dot_dd(std::vector<double>(dw.begin(), dw.end()), w);
    const double scale = std::max(1.0, std::fabs(lhs));
    check(std::fabs(lhs - rhs_x) < 1e-4 * scale, label, std::fabs(lhs - rhs_x) / scale);
    check(std::fabs(lhs - rhs_w) < 1e-4 * scale, label, std::fabs(lhs - rhs_w) / scale);
    // A zero gradient would satisfy the identity trivially, so require the vectors to be non-zero.
    check(sum_abs(std::vector<double>(dx.begin(), dx.end())) > 1e-3, "dgrad is not all zeros");
    check(sum_abs(std::vector<double>(dw.begin(), dw.end())) > 1e-3, "wgrad is not all zeros");
}

void test_backward() {
    test_adjoint(1, ConvLayout::nchw, "adjoint identity, stride 1, NCHW");
    test_adjoint(1, ConvLayout::nhwc, "adjoint identity, stride 1, NHWC");
    test_adjoint(2, ConvLayout::nchw, "adjoint identity, stride 2, NCHW");
    test_adjoint(2, ConvLayout::nhwc, "adjoint identity, stride 2, NHWC");
}

//: Mutations: each must change the answer or the test proves nothing.
void test_mutations() {
    Conv2dParams p;
    p.n = 1; p.c = 2; p.h = 7; p.w = 7; p.k = 3; p.r = 3; p.s = 5;
    p.pad_h = 1; p.pad_w = 2;
    ConvGemmShape g;
    rocmlite::rllConvShape(p, &g);
    std::mt19937 rng(99);
    auto x = random_vec(size_t(p.n) * p.c * p.h * p.w, rng);
    auto w = random_vec(size_t(p.k) * p.c * p.r * p.s, rng);

    std::vector<float> y(size_t(p.n) * p.k * g.p * g.q, 0.0f);
    ConvEpilogue epi;
    rocmlite::rllConvForward(p, x.data(), w.data(), epi, y.data());
    check(max_abs_diff(ref_forward(p, x, w, nullptr, false), y) < 2e-5,
          "3x5 filter: implicit GEMM matches the reference");

    // A transposed filter: the same numbers with r and s exchanged, and the padding exchanged with
    // them so the output keeps its shape. For a 3x5 filter this is a genuinely different operator,
    // and for the square 3x3 case it is the only mutation that cannot be detected -- which is why
    // the case is non-square.
    Conv2dParams pt = p;
    pt.r = p.s; pt.s = p.r; pt.pad_h = p.pad_w; pt.pad_w = p.pad_h;
    std::vector<float> wt(w.size());
    for (int ko = 0; ko < p.k; ++ko)
        for (int ci = 0; ci < p.c; ++ci)
            for (int ri = 0; ri < p.r; ++ri)
                for (int si = 0; si < p.s; ++si)
                    wt[filt_idx(pt, ko, ci, si, ri)] = w[filt_idx(p, ko, ci, ri, si)];
    ConvGemmShape gt;
    rocmlite::rllConvShape(pt, &gt);
    check(gt.p == g.p && gt.q == g.q, "the transposed case keeps the output shape", gt.q);
    std::vector<float> yt(size_t(pt.n) * pt.k * gt.p * gt.q, 0.0f);
    rocmlite::rllConvForward(pt, x.data(), wt.data(), epi, yt.data());
    double tdiff = 0.0;
    for (size_t i = 0; i < y.size(); ++i) tdiff = std::max(tdiff, std::fabs(double(y[i] - yt[i])));
    check(tdiff > 1e-3, "mutation: a transposed filter does NOT reproduce the answer", tdiff);

    // Clamped padding instead of zero.
    Conv2dParams clampable = p;
    ConvGemmShape gc;
    rocmlite::rllConvShape(clampable, &gc);
    std::vector<double> clamped(y.size(), 0.0);
    for (int b = 0; b < clampable.n; ++b)
        for (int ko = 0; ko < clampable.k; ++ko)
            for (int pi = 0; pi < gc.p; ++pi)
                for (int qi = 0; qi < gc.q; ++qi) {
                    double acc = 0.0;
                    for (int ci = 0; ci < clampable.c; ++ci)
                        for (int ri = 0; ri < clampable.r; ++ri)
                            for (int si = 0; si < clampable.s; ++si) {
                                int ih = pi * clampable.stride_h - clampable.pad_h + ri * clampable.dil_h;
                                int iw = qi * clampable.stride_w - clampable.pad_w + si * clampable.dil_w;
                                ih = std::max(0, std::min(clampable.h - 1, ih));
                                iw = std::max(0, std::min(clampable.w - 1, iw));
                                acc += double(x[in_idx(clampable, b, ci, ih, iw)])
                                       * double(w[filt_idx(clampable, ko, ci, ri, si)]);
                            }
                    clamped[out_idx(clampable, gc.p, gc.q, b, ko, pi, qi)] = acc;
                }
    check(max_abs_diff(ref_forward(p, x, w, nullptr, false), y) < 2e-5,
          "padding is zero, not clamp: the interior and the border both match");
    check(max_abs_diff(clamped, y) > 1e-3,
          "mutation: a clamped border does NOT reproduce the answer");

    // Dilation is a multiply on the tap.
    Conv2dParams dil;
    dil.n = 1; dil.c = 2; dil.h = 9; dil.w = 9; dil.k = 2; dil.r = 3; dil.s = 3;
    dil.pad_h = dil.pad_w = 2; dil.dil_h = dil.dil_w = 2;
    ConvGemmShape gd;
    rocmlite::rllConvShape(dil, &gd);
    auto xd = random_vec(size_t(dil.n) * dil.c * dil.h * dil.w, rng);
    auto wd = random_vec(size_t(dil.k) * dil.c * dil.r * dil.s, rng);
    std::vector<float> yd(size_t(dil.n) * dil.k * gd.p * gd.q, 0.0f);
    rocmlite::rllConvForward(dil, xd.data(), wd.data(), epi, yd.data());
    const auto ref_d = ref_forward(dil, xd, wd, nullptr, false);
    check(max_abs_diff(ref_d, yd) < 2e-5, "dilation 2 matches the reference");
    Conv2dParams und = dil;
    und.dil_h = und.dil_w = 1;
    const auto ref_und = ref_forward(und, xd, wd, nullptr, false);
    double diff = 0.0;
    const size_t n = std::min(ref_d.size(), ref_und.size());
    for (size_t i = 0; i < n; ++i) diff = std::max(diff, std::fabs(ref_d[i] - ref_und[i]));
    check(diff > 1e-3, "mutation: ignoring dilation changes the answer", diff);
}

void test_bias_and_relu() {
    Conv2dParams p;
    p.n = 1; p.c = 2; p.h = 5; p.w = 5; p.k = 3; p.r = 1; p.s = 1;
    ConvGemmShape g;
    rocmlite::rllConvShape(p, &g);
    std::mt19937 rng(21);
    auto x = random_vec(size_t(p.n) * p.c * p.h * p.w, rng);
    auto w = random_vec(size_t(p.k) * p.c * p.r * p.s, rng);
    std::vector<float> bias{1.0f, -2.0f, 3.0f};

    ConvEpilogue epi;
    epi.bias = bias.data();
    std::vector<float> y(size_t(p.n) * p.k * g.p * g.q, 0.0f);
    rocmlite::rllConvForward(p, x.data(), w.data(), epi, y.data());
    check(max_abs_diff(ref_forward(p, x, w, bias.data(), false), y) < 2e-5,
          "bias is added per output channel");

    std::vector<float> rotated{3.0f, 1.0f, -2.0f};
    epi.bias = rotated.data();
    std::vector<float> y2(size_t(p.n) * p.k * g.p * g.q, 0.0f);
    rocmlite::rllConvForward(p, x.data(), w.data(), epi, y2.data());
    double diff = 0.0;
    for (size_t i = 0; i < y.size(); ++i) diff += std::fabs(double(y[i]) - double(y2[i]));
    check(diff > 1e-3, "mutation: mis-assigning the bias changes the answer", diff);

    p.r = p.s = 3; p.pad_h = p.pad_w = 1; p.k = 4;
    ConvGemmShape g3;
    rocmlite::rllConvShape(p, &g3);
    auto x3 = random_vec(size_t(p.n) * p.c * p.h * p.w, rng);
    auto w3 = random_vec(size_t(p.k) * p.c * p.r * p.s, rng);
    ConvEpilogue re;
    re.relu = 1;
    std::vector<float> yr(size_t(p.n) * p.k * g3.p * g3.q, 0.0f);
    rocmlite::rllConvForward(p, x3.data(), w3.data(), re, yr.data());
    check(max_abs_diff(ref_forward(p, x3, w3, nullptr, true), yr) < 2e-5,
          "ReLU matches the reference");
    const auto pre = ref_forward(p, x3, w3, nullptr, false);
    bool negative_seen = false, negative_out = false;
    for (size_t i = 0; i < pre.size(); ++i) {
        if (pre[i] < -1e-4) negative_seen = true;
        if (yr[i] < 0.0f) negative_out = true;
    }
    check(negative_seen, "the case actually produced negative pre-activations");
    check(!negative_out, "no output is negative after ReLU");
}

void test_tiny() {
    Conv2dParams p;
    p.n = 1; p.c = 1; p.h = 1; p.w = 1; p.k = 1; p.r = 1; p.s = 1;
    ConvGemmShape g;
    rocmlite::rllConvShape(p, &g);
    std::vector<float> x{2.0f}, w{3.0f}, y(1, 0.0f);
    ConvEpilogue epi;
    check(rocmlite::rllConvForward(p, x.data(), w.data(), epi, y.data()), "1x1x1x1 runs");
    check(std::fabs(y[0] - 6.0f) < 1e-6, "1x1x1x1 with 2*3 gives 6", y[0]);

    std::vector<float> dy{5.0f}, dx(1, 0.0f), dw(1, 0.0f);
    check(rocmlite::rllConvDgrad(p, dy.data(), w.data(), dx.data()), "1x1x1x1 dgrad runs");
    check(std::fabs(dx[0] - 15.0f) < 1e-6, "1x1x1x1 dgrad: dx = dy*w = 15", dx[0]);
    check(rocmlite::rllConvWgrad(p, x.data(), dy.data(), dw.data()), "1x1x1x1 wgrad runs");
    check(std::fabs(dw[0] - 10.0f) < 1e-6, "1x1x1x1 wgrad: dw = x*dy = 10", dw[0]);
}


//: The double-buffered schedule, modelled on the host.
//:
//: The kernels stage the next K tile while multiplying the current one, in two LDS buffers. That
//: bookkeeping -- which buffer is live, whether the last partial tile is counted once, whether a
//: reduction shorter than one K tile works at all -- is pure logic, so it can be checked without a
//: GPU. This is the kernel's loop, transcribed, compared against the plain accumulate.
void test_double_buffered_schedule() {
    struct Case {
        Conv2dParams p;
        const char*  label;
    };
    Conv2dParams a;
    a.n = 1; a.c = 3; a.h = 7; a.w = 7; a.k = 2; a.r = 3; a.s = 3; a.pad_h = a.pad_w = 1;
    Conv2dParams b = a;
    b.c = 8; b.k = 3;    // k = 72: a K tile boundary that does not divide
    Conv2dParams c = a;
    c.r = 1; c.s = 1; c.pad_h = c.pad_w = 0; c.c = 5;  // k = 5: shorter than one K tile

    const Case cases[] = {{a, "double-buffered schedule, 27-step reduction"},
                          {b, "double-buffered schedule, 72-step reduction"},
                          {c, "double-buffered schedule, reduction shorter than one K tile"}};

    for (const Case& cs : cases) {
        const Conv2dParams& p = cs.p;
        ConvGemmShape g;
        rocmlite::rllConvShape(p, &g);
        const ConvTile t = rocmlite::rllConvPickTile(32, g, 2);

        std::mt19937 rng(77);
        auto x = random_vec(size_t(p.n) * p.c * p.h * p.w, rng);
        auto w = random_vec(size_t(p.k) * p.c * p.r * p.s, rng);

        // The plain accumulate, tile by tile, is the reference for the schedule.
        std::vector<float> plain(size_t(p.n) * p.k * g.p * g.q, 0.0f);
        ConvEpilogue epi;
        rocmlite::rllConvForward(p, x.data(), w.data(), epi, plain.data());

        // The kernel's schedule: two buffers, stage ahead, MAC behind.
        std::vector<float> staged(plain.size(), 0.0f);
        const int ldA = t.bk + 1, ldB = t.bn + 1;
        std::vector<float> bufA[2], bufB[2];
        for (int i = 0; i < 2; ++i) {
            bufA[i].assign(size_t(t.bm) * ldA, 0.0f);
            bufB[i].assign(size_t(t.bk) * ldB, 0.0f);
        }
        auto stage = [&](int buf, int kkBase, int mBase, int nBase, int grp) {
            for (int mi = 0; mi < t.bm; ++mi)
                for (int d = 0; d < t.bk; ++d) {
                    const int kk = kkBase + d;
                    float v = 0.0f;
                    if (mBase + mi < g.m && kk < g.k) {
                        int bi, pi, qi;
                        rocmlite::rllConvPixelOf(mBase + mi, g.p, g.q, &bi, &pi, &qi);
                        int ci, ri, si, ih, iw;
                        rocmlite::rllConvReduction(p, kk, &ci, &ri, &si);
                        rocmlite::rllConvTap(p, pi, qi, ri, si, &ih, &iw);
                        const int64_t src =
                            rocmlite::rllConvInputIndex(p, bi, grp * g.c_per_group + ci, ih, iw);
                        if (src >= 0) v = x[src];
                    }
                    bufA[buf][size_t(mi) * ldA + d] = v;
                }
            for (int d = 0; d < t.bk; ++d)
                for (int n = 0; n < t.bn; ++n) {
                    const int kk = kkBase + d;
                    float v = 0.0f;
                    if (kk < g.k && nBase + n < g.k_per_group) {
                        int ci, ri, si;
                        rocmlite::rllConvReduction(p, kk, &ci, &ri, &si);
                        v = w[filt_idx(p, grp * (p.k / p.groups) + nBase + n, ci, ri, si)];
                    }
                    bufB[buf][size_t(d) * ldB + n] = v;
                }
        };

        for (int grp = 0; grp < p.groups; ++grp)
            for (int mBase = 0; mBase < g.m; mBase += t.bm)
                for (int nBase = 0; nBase < g.k_per_group; nBase += t.bn) {
                    stage(0, 0, mBase, nBase, grp);
                    int cur = 0;
                    for (int kkBase = 0; kkBase < g.k; kkBase += t.bk) {
                        const int next = kkBase + t.bk;
                        if (next < g.k) stage(cur ^ 1, next, mBase, nBase, grp);
                        for (int d = 0; d < t.bk; ++d)
                            for (int mi = 0; mi < t.bm && mBase + mi < g.m; ++mi)
                                for (int n = 0; n < t.bn && nBase + n < g.k_per_group; ++n) {
                                    int bi, pi, qi;
                                    rocmlite::rllConvPixelOf(mBase + mi, g.p, g.q, &bi, &pi, &qi);
                                    staged[out_idx(p, g.p, g.q, bi,
                                                   grp * (p.k / p.groups) + nBase + n, pi, qi)] +=
                                        bufA[cur][size_t(mi) * ldA + d]
                                        * bufB[cur][size_t(d) * ldB + n];
                                }
                        cur ^= 1;
                    }
                }
        double worst = 0.0;
        for (size_t i = 0; i < plain.size(); ++i)
            worst = std::max(worst, std::fabs(double(plain[i] - staged[i])));
        check(worst < 1e-5, cs.label, worst);
    }
}

//: The fp16 factor path: exact against the *decoded* operands, and bounded against the originals.
void test_f16() {
    Conv2dParams p;
    p.n = 1; p.c = 4; p.h = 7; p.w = 7; p.k = 6; p.r = 3; p.s = 3; p.pad_h = p.pad_w = 1;
    ConvGemmShape g;
    rocmlite::rllConvShape(p, &g);

    std::mt19937 rng(81);
    auto x = random_vec(size_t(p.n) * p.c * p.h * p.w, rng);
    auto w = random_vec(size_t(p.k) * p.c * p.r * p.s, rng);

    std::vector<uint16_t> x16(x.size()), w16(w.size());
    std::vector<float> xd(x.size()), wd(w.size());
    for (size_t i = 0; i < x.size(); ++i) {
        x16[i] = rocmlite::float_to_fp16(x[i]);
        xd[i] = rocmlite::fp16_to_float(x16[i]);
    }
    for (size_t i = 0; i < w.size(); ++i) {
        w16[i] = rocmlite::float_to_fp16(w[i]);
        wd[i] = rocmlite::fp16_to_float(w16[i]);
    }

    std::vector<float> y(size_t(p.n) * p.k * g.p * g.q, 0.0f);
    ConvEpilogue epi;
    check(rocmlite::rllConvForwardF16(p, x16.data(), w16.data(), epi, y.data()),
          "fp16 forward runs");
    const auto decoded_ref = ref_forward(p, xd, wd, nullptr, false);
    // The pair sums are exact in fp32; the residue is the fp32 accumulation order the kernel
    // uses, not the pairing, so the tolerance is fp32's, not the reference's.
    check(max_abs_diff(decoded_ref, y) < 2e-5,
          "fp16 factors: matches a double reference of the decoded operands to fp32 rounding",
          max_abs_diff(decoded_ref, y));

    // Against the *originals*, the error is bounded by the quantisation, not by an epsilon: each
    // fp16 rounding is at most 2^-11 relative, so a product is off by at most about 2^-10 |x w|,
    // and the error of a sum of products is bounded by 2^-10 * sum |x w| -- which the test computes.
    const auto exact_ref = ref_forward(p, x, w, nullptr, false);
    double worst_ratio = 0.0;
    for (int b = 0; b < p.n; ++b)
        for (int ko = 0; ko < p.k; ++ko)
            for (int pi = 0; pi < g.p; ++pi)
                for (int qi = 0; qi < g.q; ++qi) {
                    double sum_abs = 0.0;
                    for (int ci = 0; ci < p.c; ++ci)
                        for (int ri = 0; ri < p.r; ++ri)
                            for (int si = 0; si < p.s; ++si) {
                                const int ih = pi * p.stride_h - p.pad_h + ri * p.dil_h;
                                const int iw = qi * p.stride_w - p.pad_w + si * p.dil_w;
                                if (ih < 0 || ih >= p.h || iw < 0 || iw >= p.w) continue;
                                sum_abs += std::fabs(double(x[in_idx(p, b, ci, ih, iw)])
                                                    * double(w[filt_idx(p, ko, ci, ri, si)]));
                            }
                    const double err = std::fabs(
                        exact_ref[out_idx(p, g.p, g.q, b, ko, pi, qi)]
                        - double(y[out_idx(p, g.p, g.q, b, ko, pi, qi)]));
                    if (sum_abs > 1e-6) worst_ratio = std::max(worst_ratio, err / sum_abs);
                }
    check(worst_ratio <= std::ldexp(1.0, -10) * 1.05,
          "fp16 factors: the error against the originals obeys the 2^-10 bound", worst_ratio);

    // An odd reduction length exercises the unpaired tail.
    Conv2dParams odd = p;
    odd.r = odd.s = 1; odd.pad_h = odd.pad_w = 0; odd.c = 3;
    ConvGemmShape go;
    rocmlite::rllConvShape(odd, &go);
    std::vector<uint16_t> xo(x.size()), wo(size_t(odd.k) * odd.c);
    for (size_t i = 0; i < x.size(); ++i) xo[i] = x16[i];
    for (size_t i = 0; i < wo.size(); ++i) wo[i] = rocmlite::float_to_fp16(w[i]);
    std::vector<float> yo(size_t(odd.n) * odd.k * go.p * go.q, 0.0f);
    check(rocmlite::rllConvForwardF16(odd, xo.data(), wo.data(), epi, yo.data()),
          "fp16 forward handles an odd reduction length");
    std::vector<float> xod(x.size()), wod(wo.size());
    for (size_t i = 0; i < x.size(); ++i) xod[i] = rocmlite::fp16_to_float(xo[i]);
    for (size_t i = 0; i < wo.size(); ++i) wod[i] = rocmlite::fp16_to_float(wo[i]);
    check(max_abs_diff(ref_forward(odd, xod, wod, nullptr, false), yo) < 2e-5,
          "an odd reduction length still matches the decoded reference",
          max_abs_diff(ref_forward(odd, xod, wod, nullptr, false), yo));
}

//: The filter layout conversion, which is a caller's job only if it is not provided.
void test_filter_conversion() {
    Conv2dParams nchw;
    nchw.n = 1; nchw.c = 4; nchw.h = 6; nchw.w = 6; nchw.k = 5; nchw.r = 3; nchw.s = 3;
    nchw.pad_h = nchw.pad_w = 1;
    Conv2dParams nhwc = nchw;
    nhwc.layout = ConvLayout::nhwc;

    std::mt19937 rng(91);
    auto x_n = random_vec(size_t(nchw.n) * nchw.c * nchw.h * nchw.w, rng);
    auto w_n = random_vec(size_t(nchw.k) * nchw.c * nchw.r * nchw.s, rng);
    const std::vector<float> w_l = rocmlite::rllConvFilterNchwToNhwc(nchw, w_n.data());

    ConvGemmShape g;
    rocmlite::rllConvShape(nchw, &g);
    std::vector<float> y_n(size_t(nchw.n) * nchw.k * g.p * g.q, 0.0f);
    ConvEpilogue epi;
    rocmlite::rllConvForward(nchw, x_n.data(), w_n.data(), epi, y_n.data());

    // Permute the activations and the filter, then run the channel-last path.
    std::vector<float> x_l(x_n.size());
    for (int b = 0; b < nchw.n; ++b)
        for (int c = 0; c < nchw.c; ++c)
            for (int ih = 0; ih < nchw.h; ++ih)
                for (int iw = 0; iw < nchw.w; ++iw)
                    x_l[in_idx(nhwc, b, c, ih, iw)] = x_n[in_idx(nchw, b, c, ih, iw)];
    std::vector<float> y_l(y_n.size(), 0.0f);
    rocmlite::rllConvForward(nhwc, x_l.data(), w_l.data(), epi, y_l.data());

    double worst = 0.0;
    for (int b = 0; b < nchw.n; ++b)
        for (int ko = 0; ko < nchw.k; ++ko)
            for (int pi = 0; pi < g.p; ++pi)
                for (int qi = 0; qi < g.q; ++qi)
                    worst = std::max(
                        worst, std::fabs(double(y_n[out_idx(nchw, g.p, g.q, b, ko, pi, qi)])
                                         - double(y_l[out_idx(nhwc, g.p, g.q, b, ko, pi, qi)])));
    check(worst < 1e-6, "the filter conversion makes the two layouts agree", worst);
}

//: The register-blocked inner loop the kernel actually runs, executed here.
//:
//: Everything above models the kernel's *schedule*. This checks the tile MAC itself -- the one
//: function both the device kernel and (since it is plain scalar code) the host can call. It was
//: previously only parsed by `device_syntax_check.cpp`, which cannot see a wrong accumulator
//: stride or a transposed operand.
void test_mac() {
    const int bm = 64, bn = 32, bk = 32;
    const int ldA = bk + 1, ldB = bn + 1;
    const int tm = bm / 16, tn = bn / 16;

    std::mt19937 rng(1234);
    auto A = random_vec(size_t(bm) * ldA, rng);
    auto B = random_vec(size_t(bk) * ldB, rng);

    double worst = 0.0;
    for (int lr = 0; lr < 16; ++lr)
        for (int lc = 0; lc < 16; ++lc) {
            float acc[8][4] = {};
            rocmlite::rllConvMac(&acc[0][0], tm, tn, A.data(), ldA, B.data(), ldB, bk, lr, lc);
            for (int i = 0; i < tm; ++i)
                for (int j = 0; j < tn; ++j) {
                    double ref = 0.0;
                    for (int kk = 0; kk < bk; ++kk)
                        ref += double(A[size_t(lr * tm + i) * ldA + kk])
                               * double(B[size_t(kk) * ldB + lc * tn + j]);
                    worst = std::max(worst, std::fabs(ref - double(acc[i][j])));
                }
        }
    check(worst < 1e-5, "the register-blocked tile MAC matches a direct sum", worst);

    // The fp16 pair MAC, with an *odd* K tile (5), so the unpaired tail step runs.
    const int b16k = 5;
    const int ldA16 = b16k + 1, ldB16 = bn + 1;
    std::vector<uint16_t> A16(size_t(bm) * ldA16), B16(size_t(b16k) * ldB16);
    std::vector<float> Ad(size_t(bm) * ldA16), Bd(size_t(b16k) * ldB16);
    for (size_t i = 0; i < A16.size(); ++i) {
        A16[i] = rocmlite::float_to_fp16(A[i % A.size()]);
        Ad[i] = rocmlite::fp16_to_float(A16[i]);
    }
    for (size_t i = 0; i < B16.size(); ++i) {
        B16[i] = rocmlite::float_to_fp16(B[i % B.size()]);
        Bd[i] = rocmlite::fp16_to_float(B16[i]);
    }
    double worst16 = 0.0;
    for (int lr = 0; lr < 16; ++lr)
        for (int lc = 0; lc < 16; ++lc) {
            float acc[8][4] = {};
            rocmlite::rllConvMacF16(&acc[0][0], tm, tn, A16.data(), ldA16, B16.data(), ldB16,
                                    b16k, lr, lc);
            for (int i = 0; i < tm; ++i)
                for (int j = 0; j < tn; ++j) {
                    double ref = 0.0;
                    for (int kk = 0; kk < b16k; ++kk)
                        ref += double(Ad[size_t(lr * tm + i) * ldA16 + kk])
                               * double(Bd[size_t(kk) * ldB16 + lc * tn + j]);
                    worst16 = std::max(worst16, std::fabs(ref - double(acc[i][j])));
                }
        }
    check(worst16 < 1e-5, "the fp16 pair MAC matches a direct sum, odd K tile included", worst16);
}
}  // namespace

int main() {
    test_shapes();
    test_variants();
    test_nhwc();
    test_int8_packing();
    test_tiles();
    test_double_buffered_schedule();
    test_f16();
    test_filter_conversion();
    test_mac();
    test_backward_reference();
    test_backward();
    test_mutations();
    test_bias_and_relu();
    test_tiny();

    if (failures == 0) {
        std::printf("PASSED: %d checks, 0 failures\n", checks);
        return 0;
    }
    std::printf("FAILED: %d checks, %d failures\n", checks, failures);
    return 1;
}
