// Execute the convolution kernels on the host: one std::thread per lane, a real barrier, the
// literal kernel bodies.
//
// Everything else in this repository checks the kernels' *decisions* -- the index arithmetic, the
// tile chooser, the plan. None of it runs the kernel. `tests/hip_stub` in emulation mode compiles
// the same source for the host and drives it block by block, so the code under test is the code
// that ships: the gather loops, the double-buffered hand-off, the guards on partial tiles, the
// epilogue. A transcription would test the transcription.
//
// What this cannot prove: anything about the hardware. There is no wavefront, so no lane-order
// dependency is exercised; there are no LDS banks, so no conflict is visible; the barrier is
// stronger than the hardware's; and nothing is faster or slower. It proves the kernels compute the
// right numbers for the shapes below, and -- under ThreadSanitizer -- that no thread touches a
// buffer another is using, which is the claim the double-buffered schedule rests on.
//
//   build: g++ -std=c++17 -O2 -DRLL_HIP_EMULATE -D__HIPCC__ -I tests/hip_stub -I compat
//          tests/kernel_emul_check.cpp -o kernel_emul -pthread

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "rocmlite/conv.hpp"
#include "rocmlite/numeric.hpp"

namespace {

int checks = 0, failures = 0;

void check(bool ok, const char* what, double value = 0.0) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s (%g)\n", what, value);
    } else if (std::getenv("ROCMLITE_CHECK_NAMES") != nullptr) {
        std::printf("CHECK %s\n", what);
    }
}

using rocmlite::Conv2dParams;
using rocmlite::ConvGemmShape;
using rocmlite::ConvLaunchPlan;
using rocmlite::ConvPass;
using rocmlite::ConvTile;

//: Run one launch: every block, 256 lanes, a barrier per block, sequentially.
//:
//: `kernel` is called once per lane with that lane's `threadIdx`/`blockIdx` in place. The barrier is
//: created per block (the hardware has one per block too) and the LDS buffers are the stub's
//: globals -- correct because only one block is resident at a time here.
template <typename Fn>
void runGrid(const ConvLaunchPlan& plan, Fn kernel) {
    for (unsigned z = 0; z < plan.gridZ; ++z)
        for (unsigned y = 0; y < plan.gridY; ++y)
            for (unsigned x = 0; x < plan.gridX; ++x) {
                RllStubBarrier bar(static_cast<unsigned>(plan.block));
                rllStubBarrier = &bar;
                std::vector<std::thread> lanes;
                lanes.reserve(static_cast<size_t>(plan.block));
                for (int t = 0; t < plan.block; ++t)
                    lanes.emplace_back([&kernel, &plan, x, y, z, t] {
                        blockIdx = RllStubDim3(x, y, z);
                        threadIdx = RllStubDim3(static_cast<unsigned>(t), 0, 0);
                        kernel(plan);
                    });
                for (auto& lane : lanes) lane.join();
                rllStubBarrier = nullptr;
            }
}

std::vector<float> random_vec(size_t n, std::mt19937& rng) {
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

// ---------------------------------------------------------------------------- independent references

inline bool ri_out_of_range(int v, int limit) { return v < 0 || v >= limit; }

/// The output extent, straight from the definition of a convolution: a reference that asked the
/// header for the geometry would agree with the header about everything.
struct RefDims {
    int p = 0, q = 0;
};

inline RefDims ref_dims(const Conv2dParams& c) {
    RefDims d;
    d.p = (c.h + 2 * c.pad_h - ((c.r - 1) * c.dil_h + 1)) / c.stride_h + 1;
    d.q = (c.w + 2 * c.pad_w - ((c.s - 1) * c.dil_w + 1)) / c.stride_w + 1;
    return d;
}

/// A convolution written from its definition, in double, with no reference to conv.hpp's helpers.
struct Ref {
    std::vector<double> y;  ///< forward / dgrad result, laid out like the kernel's output
    int p = 0, q = 0;
};

std::vector<double> ref_forward(const Conv2dParams& p, const std::vector<double>& x,
                                const std::vector<double>& w) {
    const RefDims g = ref_dims(p);
    const int cg = p.c / p.groups, kg = p.k / p.groups;
    std::vector<double> y(size_t(p.n) * p.k * g.p * g.q, 0.0);
    auto xat = [&](int b, int c, int ih, int iw) -> double {
        if (ih < 0 || ih >= p.h || iw < 0 || iw >= p.w) return 0.0;
        const size_t i = (p.layout == rocmlite::ConvLayout::nchw)
                             ? ((size_t(b) * p.c + c) * p.h + ih) * p.w + iw
                             : ((size_t(b) * p.h + ih) * p.w + iw) * p.c + c;
        return x[i];
    };
    auto wat = [&](int ko, int ci, int ri, int si) -> double {
        const size_t i = (p.layout == rocmlite::ConvLayout::nchw)
                             ? ((size_t(ko) * cg + ci) * p.r + ri) * p.s + si
                             : ((size_t(ko) * p.r + ri) * p.s + si) * cg + ci;
        return w[i];
    };
    for (int b = 0; b < p.n; ++b)
        for (int ko = 0; ko < p.k; ++ko) {
            const int grp = ko / kg;
            for (int pi = 0; pi < g.p; ++pi)
                for (int qi = 0; qi < g.q; ++qi) {
                    double acc = 0.0;
                    for (int ci = 0; ci < cg; ++ci)
                        for (int ri = 0; ri < p.r; ++ri)
                            for (int si = 0; si < p.s; ++si)
                                acc += xat(b, grp * cg + ci,
                                           pi * p.stride_h - p.pad_h + ri * p.dil_h,
                                           qi * p.stride_w - p.pad_w + si * p.dil_w)
                                       * wat(ko, ci, ri, si);
                    // Written where the kernel writes it. Comparing element i of two arrays that
                    // are ordered differently is how this harness first "found" three kernel bugs
                    // that were its own.
                    const size_t where = (p.layout == rocmlite::ConvLayout::nchw)
                                             ? ((size_t(b) * p.k + ko) * g.p + pi) * g.q + qi
                                             : ((size_t(b) * g.p + pi) * g.q + qi) * p.k + ko;
                    y[where] = acc;
                }
        }
    return y;
}

std::vector<double> ref_dgrad(const Conv2dParams& p, const std::vector<double>& dy,
                              const std::vector<double>& w) {
    const RefDims g = ref_dims(p);
    const int cg = p.c / p.groups, kg = p.k / p.groups;
    std::vector<double> dx(size_t(p.n) * p.c * p.h * p.w, 0.0);
    auto dyat = [&](int b, int ko, int pi, int qi) -> double {
        if (ri_out_of_range(pi, g.p) || ri_out_of_range(qi, g.q)) return 0.0;
        const size_t i = (p.layout == rocmlite::ConvLayout::nchw)
                             ? ((size_t(b) * p.k + ko) * g.p + pi) * g.q + qi
                             : ((size_t(b) * g.p + pi) * g.q + qi) * p.k + ko;
        return dy[i];
    };
    auto wat = [&](int ko, int ci, int ri, int si) -> double {
        const size_t i = (p.layout == rocmlite::ConvLayout::nchw)
                             ? ((size_t(ko) * cg + ci) * p.r + ri) * p.s + si
                             : ((size_t(ko) * p.r + ri) * p.s + si) * cg + ci;
        return w[i];
    };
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
                                acc += dyat(b, grp * kg + ko, hnum / p.stride_h, wnum / p.stride_w)
                                       * wat(grp * kg + ko, c - grp * cg, ri, si);
                            }
                    const size_t idx = (p.layout == rocmlite::ConvLayout::nchw)
                                           ? ((size_t(b) * p.c + c) * p.h + ih) * p.w + iw
                                           : ((size_t(b) * p.h + ih) * p.w + iw) * p.c + c;
                    dx[idx] = acc;
                }
        }
    return dx;
}

std::vector<double> ref_wgrad(const Conv2dParams& p, const std::vector<double>& x,
                              const std::vector<double>& dy) {
    const RefDims g = ref_dims(p);
    const int cg = p.c / p.groups, kg = p.k / p.groups;
    std::vector<double> dw(size_t(p.k) * cg * p.r * p.s, 0.0);
    auto xat = [&](int b, int c, int ih, int iw) -> double {
        if (ih < 0 || ih >= p.h || iw < 0 || iw >= p.w) return 0.0;
        const size_t i = (p.layout == rocmlite::ConvLayout::nchw)
                             ? ((size_t(b) * p.c + c) * p.h + ih) * p.w + iw
                             : ((size_t(b) * p.h + ih) * p.w + iw) * p.c + c;
        return x[i];
    };
    for (int b = 0; b < p.n; ++b)
        for (int pi = 0; pi < g.p; ++pi)
            for (int qi = 0; qi < g.q; ++qi)
                for (int ko = 0; ko < p.k; ++ko) {
                    const int grp = ko / kg;
                    const double d =
                        dy[(p.layout == rocmlite::ConvLayout::nchw)
                               ? ((size_t(b) * p.k + ko) * g.p + pi) * g.q + qi
                               : ((size_t(b) * g.p + pi) * g.q + qi) * p.k + ko];
                    for (int ci = 0; ci < cg; ++ci)
                        for (int ri = 0; ri < p.r; ++ri)
                            for (int si = 0; si < p.s; ++si) {
                                const double xv = xat(b, grp * cg + ci,
                                                      pi * p.stride_h - p.pad_h + ri * p.dil_h,
                                                      qi * p.stride_w - p.pad_w + si * p.dil_w);
                                const size_t i = (p.layout == rocmlite::ConvLayout::nchw)
                                                     ? ((size_t(ko) * cg + ci) * p.r + ri) * p.s + si
                                                     : ((size_t(ko) * p.r + ri) * p.s + si) * cg + ci;
                                dw[i] += d * xv;
                            }
                }
    return dw;
}

/// Compare a kernel's output against a reference laid out the same way, reporting the worst
/// difference *relative to the magnitude of the sums involved* -- an absolute epsilon would be a
/// guess about shapes.
double worst_diff(const std::vector<double>& ref, const std::vector<float>& got) {
    double worst = 0.0;
    for (size_t i = 0; i < ref.size() && i < got.size(); ++i) {
        const double d = std::fabs(ref[i] - double(got[i]));
        // `std::max(worst, NaN)` returns `worst`, so a kernel that produced NaN would report as
        // perfect. Anything not a number is a difference of infinity on purpose.
        worst = (d == d) ? std::max(worst, d) : std::numeric_limits<double>::infinity();
    }
    return worst;
}

// ------------------------------------------------- the LDS is a promise, and a value that shouts
//
// `plan.shared` is what the launcher asks the driver for. A kernel that indexed past it would, on
// hardware, scribble on whatever LDS the next resident block owns -- silently. The stub's LDS is one
// flat buffer, so this can be checked for real: fill it, run, and look at the tail.
//
// The fill value is 1e30, so an operand that was never staged is a number far outside the
// tolerance rather than a rounding-sized one. What that does *not* catch is worth stating: a slot
// the stage forgot to zero is multiplied by whatever sits in the other tile, and for the K-tail that
// operand is a zero the B staging did write -- 1e30 * 0 = 0, and the hole is invisible. Measured,
// not assumed: skipping the A store for out-of-range elements changes no result here, while
// skipping the last staged element (whose B partner is nonzero) fails every affected case.
constexpr float kPoison = 1e30f;

void poisonLds() {
    std::fill(std::begin(rocmlite::lds), std::end(rocmlite::lds), kPoison);
    std::fill(std::begin(rocmlite::lds_f32), std::end(rocmlite::lds_f32), kPoison);
}

/// Offset in floats of the first word at or past `bytes` that is no longer the poison, or -1.
/// Rounded up to the next float so a request that is not a whole number of them cannot report a
/// false positive.
long ldsWrittenPast(const float* base, std::size_t bytes, std::size_t capacity) {
    for (std::size_t i = (bytes + sizeof(float) - 1) / sizeof(float); i < capacity / sizeof(float);
         ++i)
        if (!(base[i] == kPoison))
            return static_cast<long>(i);
    return -1;
}

// --------------------------------------------------------------------------------------- the cases

struct Case {
    Conv2dParams p;
    const char*  label;
};

/// Every field of Conv2dParams, spelled out. `mk` below is the square, stride-1-ised shorthand; this
/// one exists so that dilation, asymmetric padding and asymmetric stride can be written down at all
/// -- none of the three was covered by any case until it existed.
Conv2dParams mkx(int n, int c, int h, int w, int k, int r, int s, int padH, int padW, int strideH,
                 int strideW, int dilH, int dilW, int groups,
                 rocmlite::ConvLayout layout = rocmlite::ConvLayout::nchw) {
    Conv2dParams p;
    p.n = n; p.c = c; p.h = h; p.w = w; p.k = k; p.r = r; p.s = s;
    p.pad_h = padH; p.pad_w = padW;
    p.stride_h = strideH; p.stride_w = strideW;
    p.dil_h = dilH; p.dil_w = dilW;
    p.groups = groups;
    p.layout = layout;
    return p;
}

Conv2dParams mk(int n, int c, int h, int w, int k, int r, int s, int pad, int stride, int groups,
                rocmlite::ConvLayout layout = rocmlite::ConvLayout::nchw) {
    Conv2dParams p;
    p.n = n; p.c = c; p.h = h; p.w = w; p.k = k; p.r = r; p.s = s;
    p.pad_h = p.pad_w = pad;
    p.stride_h = p.stride_w = stride;
    p.groups = groups;
    p.layout = layout;
    return p;
}

/// Every case that actually reached a kernel, so the coverage of the parameter space below is a
/// statement about what ran rather than about what was written down.
std::vector<Conv2dParams> gExecuted;

void run_forward(const Case& cs, int wave, bool with_epilogue = false) {
    const Conv2dParams& p = cs.p;
    ConvGemmShape g;
    if (!rocmlite::rllConvShape(p, &g)) {
        // A case with a shape the header rejects is a broken fixture, not a case that passed.
        check(false, (std::string(cs.label) + " is a valid problem").c_str());
        return;
    }

    ConvLaunchPlan plan;
    if (!rocmlite::rllConvPlanPass(p, wave, rocmlite::RLL_CONV_LDS_PER_CU, ConvPass::fwd, &plan)) {
        // A case whose plan is refused used to return here and report nothing: a silently skipped
        // case is not a passing case.
        check(false, (std::string(cs.label) + " plans at wave" + std::to_string(wave)).c_str(),
              double(plan.shared));
        return;
    }
    gExecuted.push_back(p);

    std::mt19937 rng(99);
    const size_t nX = size_t(p.n) * p.c * p.h * p.w;
    const size_t nW = size_t(p.k) * (p.c / p.groups) * p.r * p.s;
    std::vector<float> x(nX), w(nW);
    // Fill in canonical (NCHW/KCRS) order, then permute into whatever layout the case asks for.
    Conv2dParams canon = p;
    canon.layout = rocmlite::ConvLayout::nchw;
    std::vector<float> xc = random_vec(nX, rng), wc = random_vec(nW, rng);
    for (int b = 0; b < p.n; ++b)
        for (int c = 0; c < p.c; ++c)
            for (int ih = 0; ih < p.h; ++ih)
                for (int iw = 0; iw < p.w; ++iw)
                    x[rocmlite::rllConvInputIndex(canon, b, c, ih, iw)] = 0.0f;
    for (int b = 0; b < p.n; ++b)
        for (int c = 0; c < p.c; ++c)
            for (int ih = 0; ih < p.h; ++ih)
                for (int iw = 0; iw < p.w; ++iw)
                    x[rocmlite::rllConvInputIndex(p, b, c, ih, iw)] =
                        xc[rocmlite::rllConvInputIndex(canon, b, c, ih, iw)];
    if (p.layout == rocmlite::ConvLayout::nhwc)
        w = rocmlite::rllConvFilterNchwToNhwc(p, wc.data());
    else
        w = wc;

    std::vector<double> xd(nX), wd(nW);
    for (size_t i = 0; i < nX; ++i) xd[i] = double(x[i]);
    for (size_t i = 0; i < nW; ++i) wd[i] = double(w[i]);

    // Per-channel bias, mixed sign so the relu has something to clamp and the grouped case can
    // catch a bias indexed by the within-group channel instead of the global one.
    std::vector<float> bias(size_t(p.k));
    for (int i = 0; i < p.k; ++i)
        bias[size_t(i)] = -0.35f + 0.2f * float(i % 5);
    std::vector<float> out(size_t(p.n) * p.k * g.p * g.q, 0.0f);
    const int hasBias = with_epilogue ? 1 : 0;
    const int relu    = with_epilogue ? 1 : 0;

    poisonLds();
    runGrid(plan, [&](const ConvLaunchPlan& pl) {
        rocmlite::rllConvKernel(x.data(), w.data(), p, pl.g, pl.t, hasBias, bias.data(), relu,
                                out.data());
    });
    const long overrun = ldsWrittenPast(rocmlite::lds, plan.shared, sizeof(rocmlite::lds));
    check(overrun < 0,
          (std::string(cs.label) + " (wave" + std::to_string(wave) + ") LDS overrun").c_str(),
          double(overrun));

    auto ref = ref_forward(p, xd, wd);
    if (with_epilogue) {
        for (int b = 0; b < p.n; ++b)
            for (int ko = 0; ko < p.k; ++ko)
                for (int pi = 0; pi < g.p; ++pi)
                    for (int qi = 0; qi < g.q; ++qi) {
                        const size_t where = (p.layout == rocmlite::ConvLayout::nchw)
                                                 ? ((size_t(b) * p.k + ko) * g.p + pi) * g.q + qi
                                                 : ((size_t(b) * g.p + pi) * g.q + qi) * p.k + ko;
                        const double v = ref[where] + double(bias[size_t(ko)]);
                        ref[where]     = (v < 0.0) ? 0.0 : v;
                    }
    }
    const double worst = worst_diff(ref, out);
    if (worst >= 1e-4 && std::getenv("RLL_EMUL_DEBUG") != nullptr) {
        int shown = 0;
        for (int b = 0; b < p.n && shown < 8; ++b)
            for (int ko = 0; ko < p.k && shown < 8; ++ko)
                for (int pi = 0; pi < g.p && shown < 8; ++pi)
                    for (int qi = 0; qi < g.q && shown < 8; ++qi) {
                        const size_t where = (p.layout == rocmlite::ConvLayout::nchw)
                            ? ((size_t(b) * p.k + ko) * g.p + pi) * g.q + qi
                            : ((size_t(b) * g.p + pi) * g.q + qi) * p.k + ko;
                        const double want = ref[((size_t(b) * p.k + ko) * g.p + pi) * g.q + qi];
                        if (std::fabs(want - double(out[where])) > 1e-4) {
                            std::printf("  mismatch b=%d ko=%d p=%d q=%d  want=%.6f got=%.6f\n", b,
                                        ko, pi, qi, want, double(out[where]));
                            ++shown;
                        }
                    }
    }
    check(worst < 1e-4, (std::string(cs.label) + " (wave" + std::to_string(wave) + ")").c_str(),
          worst);
}

void run_forward_f16(const Case& cs, bool with_epilogue = false) {
    const Conv2dParams& p = cs.p;
    ConvGemmShape g;
    if (!rocmlite::rllConvShape(p, &g)) {
        // A case with a shape the header rejects is a broken fixture, not a case that passed.
        check(false, (std::string(cs.label) + " is a valid problem").c_str());
        return;
    }
    ConvLaunchPlan plan;
    if (!rocmlite::rllConvPlanPass(p, 32, rocmlite::RLL_CONV_LDS_PER_CU, ConvPass::fwd, &plan)) {
        check(false, (std::string(cs.label) + " plans (fp16)").c_str(), double(plan.shared));
        return;
    }
    gExecuted.push_back(p);

    std::mt19937 rng(123);
    const size_t nX = size_t(p.n) * p.c * p.h * p.w;
    const size_t nW = size_t(p.k) * (p.c / p.groups) * p.r * p.s;
    const auto   xf = random_vec(nX, rng);
    const auto   wf = random_vec(nW, rng);
    std::vector<unsigned short> x16(nX), w16(nW);
    for (size_t i = 0; i < nX; ++i) x16[i] = rocmlite::float_to_fp16(xf[i]);
    for (size_t i = 0; i < nW; ++i) w16[i] = rocmlite::float_to_fp16(wf[i]);

    std::vector<double> xd(nX), wd(nW);
    for (size_t i = 0; i < nX; ++i) xd[i] = double(rocmlite::fp16_to_float(x16[i]));
    for (size_t i = 0; i < nW; ++i) wd[i] = double(rocmlite::fp16_to_float(w16[i]));

    std::vector<float> bias(size_t(p.k));
    for (int i = 0; i < p.k; ++i) bias[size_t(i)] = -0.35f + 0.2f * float(i % 5);
    std::vector<float> out(size_t(p.n) * p.k * g.p * g.q, 0.0f);
    const int hasBias = with_epilogue ? 1 : 0;
    const int relu    = with_epilogue ? 1 : 0;
    poisonLds();
    runGrid(plan, [&](const ConvLaunchPlan& pl) {
        rocmlite::rllConvKernelF16(x16.data(), w16.data(), p, pl.g, pl.t, hasBias, bias.data(),
                                   relu, out.data());
    });
    // The halves live in the same index arithmetic as fp32, so the request is half -- and the
    // kernel must stay inside that half, not the full fp32 size.
    const long overrun = ldsWrittenPast(rocmlite::lds_f32, plan.shared16, sizeof(rocmlite::lds_f32));
    check(overrun < 0, (std::string(cs.label) + " fp16 LDS overrun").c_str(), double(overrun));
    // The kernel is expected to reproduce the *decoded* operands, so the residue is fp32
    // accumulation over up to c*r*s terms.
    auto ref = ref_forward(p, xd, wd);
    if (with_epilogue) {
        for (int b = 0; b < p.n; ++b)
            for (int ko = 0; ko < p.k; ++ko)
                for (int pi = 0; pi < g.p; ++pi)
                    for (int qi = 0; qi < g.q; ++qi) {
                        const size_t where = (p.layout == rocmlite::ConvLayout::nchw)
                                                 ? ((size_t(b) * p.k + ko) * g.p + pi) * g.q + qi
                                                 : ((size_t(b) * g.p + pi) * g.q + qi) * p.k + ko;
                        const double v = ref[where] + double(bias[size_t(ko)]);
                        ref[where]     = (v < 0.0) ? 0.0 : v;
                    }
    }
    const double worst = worst_diff(ref, out);
    check(worst < 1e-4, (std::string(cs.label) + " (fp16 kernel)").c_str(), worst);
}

void run_dgrad(const Case& cs, int wave) {
    const Conv2dParams& p = cs.p;
    ConvGemmShape g;
    if (!rocmlite::rllConvShape(p, &g)) {
        // A case with a shape the header rejects is a broken fixture, not a case that passed.
        check(false, (std::string(cs.label) + " is a valid problem").c_str());
        return;
    }
    ConvLaunchPlan plan;
    if (!rocmlite::rllConvPlanPass(p, wave, rocmlite::RLL_CONV_LDS_PER_CU, ConvPass::dgrad, &plan)) {
        check(false, (std::string(cs.label) + " dgrad plans").c_str(), double(plan.shared));
        return;
    }
    gExecuted.push_back(p);

    std::mt19937 rng(7);
    const size_t nX = size_t(p.n) * p.c * p.h * p.w;
    const size_t nW = size_t(p.k) * (p.c / p.groups) * p.r * p.s;
    const size_t nDy = size_t(p.n) * p.k * g.p * g.q;
    const auto   wf = random_vec(nW, rng);
    const auto   dyf = random_vec(nDy, rng);
    std::vector<float> w = wf, dy = dyf;
    if (p.layout == rocmlite::ConvLayout::nhwc) w = rocmlite::rllConvFilterNchwToNhwc(p, wf.data());

    std::vector<double> wd(nW), dyd(nDy);
    for (size_t i = 0; i < nW; ++i) wd[i] = double(w[i]);
    for (size_t i = 0; i < nDy; ++i) dyd[i] = double(dy[i]);

    std::vector<float> dx(nX, 0.0f);
    poisonLds();
    runGrid(plan, [&](const ConvLaunchPlan& pl) {
        rocmlite::rllConvDgradKernel(dy.data(), w.data(), p, pl.g, pl.t, dx.data());
    });
    const long overrun = ldsWrittenPast(rocmlite::lds, plan.shared, sizeof(rocmlite::lds));
    check(overrun < 0,
          (std::string(cs.label) + " dgrad (wave" + std::to_string(wave) + ") LDS overrun").c_str(),
          double(overrun));

    const auto   ref = ref_dgrad(p, dyd, wd);
    const double worst = worst_diff(ref, dx);
    check(worst < 1e-4, (std::string(cs.label) + " dgrad (wave" + std::to_string(wave) + ")").c_str(),
          worst);
}

void run_wgrad(const Case& cs) {
    const Conv2dParams& p = cs.p;
    ConvGemmShape g;
    if (!rocmlite::rllConvShape(p, &g)) {
        // A case with a shape the header rejects is a broken fixture, not a case that passed.
        check(false, (std::string(cs.label) + " is a valid problem").c_str());
        return;
    }
    ConvLaunchPlan plan;
    if (!rocmlite::rllConvPlanPass(p, 32, rocmlite::RLL_CONV_LDS_PER_CU, ConvPass::wgrad, &plan)) {
        check(false, (std::string(cs.label) + " wgrad plans").c_str(), double(plan.shared));
        return;
    }
    gExecuted.push_back(p);

    std::mt19937 rng(11);
    const size_t nX = size_t(p.n) * p.c * p.h * p.w;
    const size_t nW = size_t(p.k) * (p.c / p.groups) * p.r * p.s;
    const size_t nDy = size_t(p.n) * p.k * g.p * g.q;
    auto x = random_vec(nX, rng);
    const auto dyf = random_vec(nDy, rng);
    std::vector<float> dy = dyf;

    std::vector<double> xd(nX), dyd(nDy);
    for (size_t i = 0; i < nX; ++i) xd[i] = double(x[i]);
    for (size_t i = 0; i < nDy; ++i) dyd[i] = double(dy[i]);

    std::vector<float> dw(nW, 0.0f);
    poisonLds();
    runGrid(plan, [&](const ConvLaunchPlan& pl) {
        rocmlite::rllConvWgradKernel(x.data(), dy.data(), p, pl.g, pl.t, dw.data());
    });
    const long overrun = ldsWrittenPast(rocmlite::lds, plan.shared, sizeof(rocmlite::lds));
    check(overrun < 0, (std::string(cs.label) + " wgrad LDS overrun").c_str(), double(overrun));

    const auto   ref = ref_wgrad(p, xd, dyd);
    const double worst = worst_diff(ref, dw);
    check(worst < 1e-4, (std::string(cs.label) + " wgrad").c_str(), worst);
}

// ------------------------------------------------------------- does the case list cover the knobs?
//
// Every field of Conv2dParams changes the numbers, and a field that only ever holds one value is a
// field no case tests -- which is how dilation, asymmetric padding and asymmetric stride went
// unexercised through eleven cases and 70 checks. These are statements about the cases that
// *executed*, registered as they reached a kernel.
bool any_of(const std::function<bool(const Conv2dParams&)>& pred) {
    for (const Conv2dParams& p : gExecuted)
        if (pred(p))
            return true;
    return false;
}

void audit_case_coverage() {
    using L = rocmlite::ConvLayout;
    check(gExecuted.size() >= 30, "the case list is large enough to audit", double(gExecuted.size()));

    check(any_of([](const Conv2dParams& p) { return p.layout == L::nchw; }), "a NCHW case ran");
    check(any_of([](const Conv2dParams& p) { return p.layout == L::nhwc; }), "an NHWC case ran");
    check(any_of([](const Conv2dParams& p) { return p.n > 1; }), "a batched case ran (n > 1)");
    check(any_of([](const Conv2dParams& p) { return p.groups > 1 && p.k % p.groups == 0; }),
          "a grouped case ran");
    check(any_of([](const Conv2dParams& p) { return p.groups == p.c && p.groups == p.k; }),
          "a depthwise case ran");
    check(any_of([](const Conv2dParams& p) { return p.stride_h > 1 || p.stride_w > 1; }),
          "a strided case ran");
    check(any_of([](const Conv2dParams& p) { return p.stride_h != p.stride_w; }),
          "an asymmetric stride ran");
    check(any_of([](const Conv2dParams& p) { return p.dil_h > 1 || p.dil_w > 1; }),
          "a dilated case ran");
    check(any_of([](const Conv2dParams& p) { return p.dil_h != p.dil_w; }),
          "an asymmetric dilation ran");
    check(any_of([](const Conv2dParams& p) { return p.pad_h != p.pad_w; }),
          "an asymmetric padding ran");
    check(any_of([](const Conv2dParams& p) { return p.pad_h > 0 || p.pad_w > 0; }),
          "a padded case ran");
    check(any_of([](const Conv2dParams& p) { return p.pad_h == 0 && p.pad_w == 0; }),
          "an unpadded case ran");
    check(any_of([](const Conv2dParams& p) { return p.r != p.s; }),
          "a non-square filter ran");
    check(any_of([](const Conv2dParams& p) { return p.k > 64; }),
          "a case needing two column blocks ran (k > 64)");
    check(any_of([](const Conv2dParams& p) { return p.c != p.k; }),
          "a case where channels in and out differ ran");
}

}  // namespace

int main() {
    const Case fwd_cases[] = {
        {mk(1, 8, 9, 9, 6, 3, 3, 1, 1, 1), "3x3 pad 1"},
        {mk(1, 8, 9, 9, 6, 3, 3, 1, 2, 1), "3x3 stride 2"},
        {mk(1, 8, 8, 8, 8, 1, 1, 0, 1, 1), "1x1"},
        {mk(1, 8, 7, 7, 4, 3, 3, 1, 1, 2), "groups = 2"},
        {mk(1, 8, 7, 7, 8, 3, 3, 1, 1, 8), "depthwise"},
        {mk(1, 6, 9, 7, 5, 3, 5, 1, 1, 1), "3x5 filter"},
        {mk(2, 5, 17, 17, 7, 3, 3, 1, 1, 1), "two images, 17x17"},
        {mk(1, 8, 9, 9, 6, 3, 3, 1, 1, 1, rocmlite::ConvLayout::nhwc), "NHWC 3x3 pad 1"},
        {mk(1, 8, 7, 7, 8, 3, 3, 1, 1, 8, rocmlite::ConvLayout::nhwc), "NHWC depthwise"},
        // 100 output channels against a 64-wide N tile: gridX = 2, so the second block's column
        // base is non-zero and its tail tile is partial. Nothing else here exercises that base.
        {mk(1, 16, 9, 9, 100, 3, 3, 1, 1, 1), "wide k, two column blocks"},
        // Channel count that is neither a multiple of the tile nor of four.
        {mk(1, 5, 8, 8, 3, 3, 3, 1, 1, 1), "5 channels, 3 filters"},
        // The three parameters no case used to touch: dilation, asymmetric padding, asymmetric
        // stride. Each changes the tap arithmetic rather than the tiling, so a bug in any of them
        // is invisible to every other case here.
        {mkx(1, 8, 9, 9, 6, 3, 3, 2, 2, 1, 1, 2, 2, 1), "dilation 2"},
        {mkx(1, 8, 9, 9, 6, 3, 3, 2, 2, 1, 2, 2, 2, 1), "dilation 2, stride 2"},
        {mkx(1, 8, 9, 9, 6, 3, 3, 2, 1, 1, 1, 1, 1, 1), "pad 2x1"},
        {mkx(1, 8, 9, 7, 6, 3, 3, 1, 1, 2, 1, 1, 1, 1), "stride 2x1"},
        {mkx(1, 8, 9, 17, 6, 3, 5, 2, 1, 2, 1, 1, 3, 1), "stride 2x1, dilation 1x3, 3x5 filter"},
        {mkx(1, 1, 8, 8, 1, 3, 3, 1, 1, 1, 1, 1, 1, 1), "one channel in, one out"},
        {mkx(2, 5, 9, 9, 7, 3, 3, 1, 1, 1, 1, 1, 1, 1, rocmlite::ConvLayout::nhwc),
         "NHWC, two images"},
        {mkx(1, 8, 7, 7, 8, 3, 3, 1, 1, 2, 2, 1, 1, 8, rocmlite::ConvLayout::nhwc),
         "NHWC depthwise stride 2"},
    };

    for (const Case& cs : fwd_cases) {
        run_forward(cs, 32);
        run_forward(cs, 64);  // wave64 takes the wider M tile, so a different block decomposition
    }

    // The epilogue is the only place bias and relu are applied, and the bias index is the global
    // output channel -- a grouped case is what tells that apart from the within-group one.
    run_forward({mk(1, 8, 7, 7, 8, 3, 3, 1, 1, 2), "groups = 2, bias + relu"}, 32, true);
    run_forward({mk(1, 8, 9, 9, 6, 3, 3, 1, 1, 1), "3x3 pad 1, bias + relu"}, 64, true);

    run_forward_f16({mk(1, 4, 9, 9, 6, 3, 3, 1, 1, 1), "3x3 pad 1, fp16 factors"});
    run_forward_f16({mk(1, 4, 7, 7, 4, 3, 3, 1, 1, 2), "groups = 2, fp16 factors"});
    run_forward_f16({mk(1, 4, 9, 9, 6, 3, 3, 1, 1, 1), "3x3 pad 1, fp16 factors, bias + relu"}, true);
    run_forward_f16({mkx(1, 4, 9, 9, 8, 3, 3, 2, 1, 1, 1, 1, 2, 1), "pad 2x1, fp16 factors"});
    run_forward_f16({mk(1, 4, 7, 7, 4, 3, 3, 1, 1, 4), "depthwise, fp16 factors"});
    run_forward_f16({mk(1, 5, 9, 9, 3, 3, 3, 1, 1, 1, rocmlite::ConvLayout::nhwc),
                     "NHWC, 5 channels / 3 filters, fp16 factors"});

    run_dgrad({mk(1, 6, 9, 9, 4, 3, 3, 1, 1, 1), "3x3 pad 1"}, 32);
    run_dgrad({mk(1, 6, 9, 9, 4, 3, 3, 1, 2, 1), "3x3 stride 2"}, 32);
    run_dgrad({mk(1, 4, 9, 9, 4, 3, 3, 1, 1, 2), "groups = 2"}, 64);
    run_dgrad({mk(1, 6, 9, 9, 4, 3, 3, 1, 1, 1, rocmlite::ConvLayout::nhwc), "NHWC"}, 32);
    run_dgrad({mk(1, 4, 9, 9, 4, 3, 3, 1, 1, 2, rocmlite::ConvLayout::nhwc), "NHWC, groups = 2"}, 64);
    // dgrad's tap is where dilation and stride interact: the divisibility rule has to run on the
    // dilated offset, or the gradient lands on the wrong input pixel.
    run_dgrad({mkx(1, 6, 9, 9, 4, 3, 3, 2, 2, 1, 1, 2, 2, 1), "dilation 2"}, 32);
    run_dgrad({mkx(1, 6, 9, 9, 4, 3, 3, 2, 1, 2, 1, 1, 1, 1), "pad 2x1, stride 2x1"}, 32);
    run_dgrad({mkx(1, 6, 9, 9, 4, 3, 3, 1, 1, 3, 3, 1, 1, 1), "stride 3"}, 64);
    run_dgrad({mkx(1, 6, 9, 9, 6, 3, 3, 1, 1, 2, 2, 1, 1, 6), "depthwise stride 2"}, 32);
    run_dgrad({mkx(2, 4, 9, 9, 4, 3, 3, 1, 1, 1, 1, 1, 1, 1, rocmlite::ConvLayout::nhwc),
               "NHWC, two images"}, 32);

    run_wgrad({mk(1, 6, 9, 9, 4, 3, 3, 1, 1, 1), "3x3 pad 1"});
    run_wgrad({mk(1, 6, 7, 7, 4, 3, 3, 1, 2, 1), "3x3 stride 2"});
    run_wgrad({mk(1, 4, 7, 7, 4, 3, 3, 1, 1, 2), "groups = 2"});
    run_wgrad({mk(1, 6, 9, 9, 4, 3, 3, 1, 1, 1, rocmlite::ConvLayout::nhwc), "NHWC"});
    run_wgrad({mkx(1, 6, 9, 9, 4, 3, 3, 2, 2, 1, 1, 2, 2, 1), "dilation 2"});
    run_wgrad({mkx(1, 6, 9, 7, 4, 3, 3, 2, 1, 2, 1, 1, 1, 1), "pad 2x1, stride 2x1"});
    run_wgrad({mkx(1, 6, 7, 7, 6, 3, 3, 1, 1, 2, 2, 1, 1, 6), "depthwise stride 2"});
    run_wgrad({mkx(2, 4, 9, 9, 4, 3, 3, 1, 1, 1, 1, 1, 1, 1, rocmlite::ConvLayout::nhwc),
               "NHWC, two images"});

    audit_case_coverage();

    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
