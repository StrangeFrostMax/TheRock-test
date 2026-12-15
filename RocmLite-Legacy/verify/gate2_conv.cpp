// Gate 2 for the convolution: the launched kernel against a CPU reference.
//
// `tests/conv_check.cpp` proves the index arithmetic and the tiling on the host. It cannot prove
// that the *launched* kernel returns those numbers: the kernel needs hipcc, a device, and an LDS
// request the hardware accepts. That is this file's whole job, and it is deliberately the smallest
// program that can do it -- allocate, upload, launch through `rocmlite_runtime::conv*`, download,
// compare against a reference written here from the definition of a convolution.
//
// The reference below does not share a line with `conv.hpp`: no index helpers, no tiles, no gather.
// It is `y[b][ko][p][q] = sum_{ci,r,s} x[b][ci][ih][iw] * w[ko][ci][r][s]` with the taps clamped for
// padding, written once per layout. When a tiled kernel and a naive triple loop agree to rounding,
// the tiling is a partition and not an approximation.
//
// Build and run: `verify/gate2_conv.sh` does both (it needs hipcc, the ROCm prefix and a device).
// By hand, the two include paths are the repository's `compat` and `runtime` directories, and
// `runtime/conv_launch.cpp` is the launch path under test.
//
// What it does *not* do: time anything. One run without warm-up on a machine whose clocks are not
// fixed is not a benchmark, and per the standing rule nothing here makes a speed claim.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <rocmlite/conv.hpp>
#include <rocmlite/numeric.hpp>

#include "conv_launch.hpp"

#define RLL_HIP(expr)                                                                          \
    do                                                                                         \
    {                                                                                          \
        hipError_t _e = (expr);                                                                \
        if(_e != hipSuccess)                                                                   \
        {                                                                                      \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__,     \
                         __LINE__);                                                            \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while(0)

namespace {

using rocmlite::Conv2dParams;
using rocmlite::ConvGemmShape;
using rocmlite::ConvLayout;

int checks = 0;
int failures = 0;

void check(bool ok, const char* what, double value)
{
    ++checks;
    if(ok)
        std::printf("  ok    %-58s %10.3g\n", what, value);
    else
    {
        ++failures;
        std::printf("  FAIL  %-58s %10.3g\n", what, value);
    }
}

/// A device buffer that owns itself. hipMalloc here is fine: this is a gate runner, not the launch
/// path -- the capture contract applies to the code under test, which must never allocate.
struct Dev
{
    void*  p     = nullptr;
    size_t bytes = 0;

    explicit Dev(size_t n) : bytes(n)
    {
        RLL_HIP(hipMalloc(&p, n));
    }
    ~Dev()
    {
        if(p != nullptr)
            (void)hipFree(p);
    }
    Dev(const Dev&)            = delete;
    Dev& operator=(const Dev&) = delete;

    template <typename T>
    T* as()
    {
        return static_cast<T*>(p);
    }
};

std::vector<float> random_vec(size_t n, std::mt19937& rng)
{
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> v(n);
    for(auto& x : v)
        x = d(rng);
    return v;
}

// ---------------------------------------------------------------- the reference, written from scratch

/// `y[b][ko][p][q]`, evaluated in double, for one of the two layouts.
std::vector<double> reference_forward(const Conv2dParams& p, const std::vector<double>& x,
                                     const std::vector<double>& w)
{
    ConvGemmShape g;
    rocmlite::rllConvShape(p, &g);
    const int      cg = p.c / p.groups;
    const int      kg = p.k / p.groups;
    std::vector<double> y(size_t(p.n) * p.k * g.p * g.q, 0.0);

    auto xat = [&](int b, int c, int ih, int iw) -> double {
        if(ih < 0 || ih >= p.h || iw < 0 || iw >= p.w)
            return 0.0;
        const size_t i = (p.layout == ConvLayout::nchw)
                             ? ((size_t(b) * p.c + c) * p.h + ih) * p.w + iw
                             : ((size_t(b) * p.h + ih) * p.w + iw) * p.c + c;
        return x[i];
    };
    auto wat = [&](int ko, int ci, int ri, int si) -> double {
        const size_t i = (p.layout == ConvLayout::nchw)
                             ? ((size_t(ko) * cg + ci) * p.r + ri) * p.s + si
                             : ((size_t(ko) * p.r + ri) * p.s + si) * cg + ci;
        return w[i];
    };

    for(int b = 0; b < p.n; ++b)
        for(int ko = 0; ko < p.k; ++ko)
        {
            const int grp = ko / kg;
            for(int pi = 0; pi < g.p; ++pi)
                for(int qi = 0; qi < g.q; ++qi)
                {
                    double acc = 0.0;
                    for(int ci = 0; ci < cg; ++ci)
                        for(int ri = 0; ri < p.r; ++ri)
                            for(int si = 0; si < p.s; ++si)
                            {
                                const int ih = pi * p.stride_h - p.pad_h + ri * p.dil_h;
                                const int iw = qi * p.stride_w - p.pad_w + si * p.dil_w;
                                acc += xat(b, grp * cg + ci, ih, iw) * wat(ko, ci, ri, si);
                            }
                    // The forward output is (b, ko, pi, qi) in both layouts for the *logical*
                    // comparison; the byte offset differs and is the launcher's business.
                    y[((size_t(b) * p.k + ko) * g.p + pi) * g.q + qi] = acc;
                }
        }
    return y;
}

double worst_against(const std::vector<double>& ref, const std::vector<float>& got, int p_n, int p_k,
                     const ConvGemmShape& g, const Conv2dParams& p)
{
    double worst = 0.0;
    for(int b = 0; b < p_n; ++b)
        for(int ko = 0; ko < p_k; ++ko)
            for(int pi = 0; pi < g.p; ++pi)
                for(int qi = 0; qi < g.q; ++qi)
                {
                    const double want = ref[((size_t(b) * p_k + ko) * g.p + pi) * g.q + qi];
                    // The output offset is written out rather than taken from the header: reusing
                    // `rllConvOutIndex` here would let a wrong output layout cancel itself out.
                    const size_t where = (p.layout == ConvLayout::nchw)
                                             ? ((size_t(b) * p_k + ko) * g.p + pi) * g.q + qi
                                             : ((size_t(b) * g.p + pi) * g.q + qi) * p_k + ko;
                    const float have = got[where];
                    worst = std::max(worst, std::fabs(want - double(have)));
                }
    return worst;
}

// ------------------------------------------------------------------------------------- the cases

struct Case
{
    const char*  name;
    Conv2dParams p;
    bool         fp16;
    double       tol;  ///< absolute, on operands of magnitude <= 1 and sums of <= c*r*s terms
};

Case case_1x1()
{
    Conv2dParams p;
    p.n = 2;
    p.c = 16;
    p.h = 8;
    p.w = 8;
    p.k = 8;
    p.r = p.s = 1;
    return {"1x1", p, false, 1e-5};
}

Case case_3x3()
{
    Conv2dParams p;
    p.n = 1;
    p.c = 8;
    p.h = 9;
    p.w = 9;
    p.k = 6;
    p.r = p.s = 3;
    p.pad_h = p.pad_w = 1;
    return {"3x3 pad 1", p, false, 1e-5};
}

Case case_stride()
{
    Case c = case_3x3();
    c.name = "3x3 stride 2";
    c.p.stride_h = c.p.stride_w = 2;
    return c;
}

Case case_groups()
{
    Conv2dParams p;
    p.n = 1;
    p.c = 8;
    p.h = 7;
    p.w = 7;
    p.k = 4;
    p.r = p.s = 3;
    p.pad_h = p.pad_w = 1;
    p.groups = 2;
    return {"groups = 2", p, false, 1e-5};
}

Case case_depthwise()
{
    Conv2dParams p;
    p.n = 1;
    p.c = 8;
    p.h = 7;
    p.w = 7;
    p.k = 8;
    p.r = p.s = 3;
    p.pad_h = p.pad_w = 1;
    p.groups = 8;
    return {"depthwise", p, false, 1e-5};
}

Case case_nhwc()
{
    Case c = case_3x3();
    c.name = "NHWC 3x3 pad 1";
    c.p.layout = ConvLayout::nhwc;
    return c;
}

Case case_f16()
{
    Case c = case_3x3();
    c.name = "fp16 factors";
    c.fp16 = true;
    // Each fp16 rounding is <= 2^-11 relative, so a product carries <= ~2^-10, and a sum of
    // c*r*s = 72 terms of magnitude <= 1 adds up; 3e-3 is generous for this shape and still
    // tight enough to catch a wrong reduction.
    c.tol = 3e-3;
    return c;
}

// ------------------------------------------------------------------------------------ the runner

void run_forward(const Case& c)
{
    const Conv2dParams& p = c.p;
    ConvGemmShape       g;
    rocmlite::rllConvShape(p, &g);

    std::mt19937 rng(2024);
    const size_t nX = size_t(p.n) * p.c * p.h * p.w;
    const size_t nW = size_t(p.k) * (p.c / p.groups) * p.r * p.s;

    // The filter is built in the layout the params select, so the kernel gets what it expects and
    // the reference reads the same bytes.
    std::vector<float> xf = random_vec(nX, rng);
    Conv2dParams       permuted = p;  // for generating the NHWC input from the same numbers
    permuted.layout              = ConvLayout::nchw;
    std::vector<float> wf = random_vec(nW, rng);

    std::vector<float> x_host(nX);
    for(int b = 0; b < p.n; ++b)
        for(int cch = 0; cch < p.c; ++cch)
            for(int ih = 0; ih < p.h; ++ih)
                for(int iw = 0; iw < p.w; ++iw)
                    x_host[rocmlite::rllConvInputIndex(p, b, cch, ih, iw)] =
                        xf[rocmlite::rllConvInputIndex(permuted, b, cch, ih, iw)];

    std::vector<float> w_host(nW);
    if(p.layout == ConvLayout::nhwc)
        w_host = rocmlite::rllConvFilterNchwToNhwc(p, wf.data());
    else
        w_host = wf;

    std::vector<double> xd(nX), wd(nW);
    std::vector<float>  x_used = x_host, w_used = w_host;
    if(c.fp16)
    {
        std::vector<unsigned short> x16(nX), w16(nW);
        for(size_t i = 0; i < nX; ++i)
        {
            x16[i] = rocmlite::float_to_fp16(x_host[i]);
            x_used[i] = rocmlite::fp16_to_float(x16[i]);
        }
        for(size_t i = 0; i < nW; ++i)
        {
            w16[i] = rocmlite::float_to_fp16(w_host[i]);
            w_used[i] = rocmlite::fp16_to_float(w16[i]);
        }
        // The reference is taken on the *decoded* operands: the kernel is expected to compute those
        // exactly, and comparing against the originals instead would only measure the fp16 rounding.
        for(size_t i = 0; i < nX; ++i)
            xd[i] = double(x_used[i]);
        for(size_t i = 0; i < nW; ++i)
            wd[i] = double(w_used[i]);

        Dev dx(nX * sizeof(unsigned short)), dw(nW * sizeof(unsigned short));
        Dev dy(size_t(p.n) * p.k * g.p * g.q * sizeof(float));
        RLL_HIP(hipMemcpy(dx.p, x16.data(), dx.bytes, hipMemcpyHostToDevice));
        RLL_HIP(hipMemcpy(dw.p, w16.data(), dw.bytes, hipMemcpyHostToDevice));
        const bool launched = rocmlite_runtime::convForwardF16(
            p, dx.as<unsigned short>(), dw.as<unsigned short>(), nullptr, dy.as<float>(), 0,
            nullptr);
        check(launched, (std::string(c.name) + ": launched").c_str(), double(launched));
        std::vector<float> y_host(size_t(p.n) * p.k * g.p * g.q, 0.0f);
        RLL_HIP(hipMemcpy(y_host.data(), dy.p, dy.bytes, hipMemcpyDeviceToHost));
        const auto   ref   = reference_forward(p, xd, wd);
        const double worst = worst_against(ref, y_host, p.n, p.k, g, p);
        check(worst <= c.tol, c.name, worst);
        return;
    }

    for(size_t i = 0; i < nX; ++i)
        xd[i] = double(x_host[i]);
    for(size_t i = 0; i < nW; ++i)
        wd[i] = double(w_host[i]);

    Dev dx(nX * sizeof(float)), dw(nW * sizeof(float));
    Dev dy(size_t(p.n) * p.k * g.p * g.q * sizeof(float));
    RLL_HIP(hipMemcpy(dx.p, x_host.data(), dx.bytes, hipMemcpyHostToDevice));
    RLL_HIP(hipMemcpy(dw.p, w_host.data(), dw.bytes, hipMemcpyHostToDevice));
    const bool launched = rocmlite_runtime::convForward(p, dx.as<float>(), dw.as<float>(), nullptr,
                                                        dy.as<float>(), 0, nullptr);
    check(launched, (std::string(c.name) + ": launched").c_str(), double(launched));
    std::vector<float> y_host(size_t(p.n) * p.k * g.p * g.q, 0.0f);
    RLL_HIP(hipMemcpy(y_host.data(), dy.p, dy.bytes, hipMemcpyDeviceToHost));

    const auto   ref   = reference_forward(p, xd, wd);
    const double worst = worst_against(ref, y_host, p.n, p.k, g, p);
    check(worst <= c.tol, c.name, worst);
}

/// dgrad and wgrad: existence and refusal behaviour only. Their references are the adjoint identity,
/// which `tests/conv_check.cpp` proves on the host; re-deriving it here would test the reference.
void run_backward_smoke()
{
    Conv2dParams p;
    p.n = 1;
    p.c = 4;
    p.h = 6;
    p.w = 6;
    p.k = 4;
    p.r = p.s = 3;
    p.pad_h = p.pad_w = 1;
    ConvGemmShape g;
    rocmlite::rllConvShape(p, &g);

    Dev dxin(size_t(p.n) * p.c * p.h * p.w * sizeof(float));
    Dev dfilt(size_t(p.k) * p.c * p.r * p.s * sizeof(float));
    Dev ddy(size_t(p.n) * p.k * g.p * g.q * sizeof(float));
    Dev ddx(size_t(p.n) * p.c * p.h * p.w * sizeof(float));
    Dev ddw(size_t(p.k) * p.c * p.r * p.s * sizeof(float));

    std::mt19937 rng(7);
    const auto   xh = random_vec(size_t(p.n) * p.c * p.h * p.w, rng);
    const auto   wh = random_vec(size_t(p.k) * p.c * p.r * p.s, rng);
    const auto   dh = random_vec(size_t(p.n) * p.k * g.p * g.q, rng);
    RLL_HIP(hipMemcpy(dxin.p, xh.data(), dxin.bytes, hipMemcpyHostToDevice));
    RLL_HIP(hipMemcpy(dfilt.p, wh.data(), dfilt.bytes, hipMemcpyHostToDevice));
    RLL_HIP(hipMemcpy(ddy.p, dh.data(), ddy.bytes, hipMemcpyHostToDevice));

    const bool dg = rocmlite_runtime::convDgrad(p, ddy.as<float>(), dfilt.as<float>(),
                                                ddx.as<float>(), nullptr);
    const bool wg = rocmlite_runtime::convWgrad(p, dxin.as<float>(), ddy.as<float>(),
                                                ddw.as<float>(), nullptr);
    check(dg, "dgrad launched", double(dg));
    check(wg, "wgrad launched", double(wg));

    // The launcher must refuse rather than launch garbage: a null operand, and a shape that cannot
    // make sense. Each refusal is a clean false, not a crash and not a wrong tensor.
    check(!rocmlite_runtime::convForward(p, nullptr, dfilt.as<float>(), nullptr, ddx.as<float>(), 0,
                                         nullptr),
          "a null input is refused", 0.0);
    Conv2dParams bad = p;
    bad.c            = 0;
    check(!rocmlite_runtime::convForward(bad, dxin.as<float>(), dfilt.as<float>(), nullptr,
                                         ddx.as<float>(), 0, nullptr),
          "an invalid shape is refused", 0.0);
}

}  // namespace

int main()
{
    int devices = 0;
    if(hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    {
        std::printf("gate 2 (conv): SKIP (no HIP device)\n");
        return 0;
    }

    const int        device = 0;
    hipDeviceProp_t  props;
    RLL_HIP(hipGetDeviceProperties(&props, device));
    std::printf("gate 2 (conv): device 0 = %s, wave %d, LDS per block %zu B\n", props.gcnArchName,
                rocmlite_runtime::convWaveForDevice(device),
                rocmlite_runtime::convMaxSharedForDevice(device));

    rocmlite_runtime::convResetStats();

    std::printf("== forward against a double reference written from the definition ==\n");
    for(const Case& c : {case_1x1(), case_3x3(), case_stride(), case_groups(), case_depthwise(),
                         case_nhwc(), case_f16()})
        run_forward(c);

    std::printf("== backward and the refusals ==\n");
    run_backward_smoke();

    const auto stats = rocmlite_runtime::convStats();
    std::printf("launched %llu, rejected %llu, captured %llu\n", stats.launched, stats.rejected,
                stats.captured);
    // Six launched forwards (five fp32, one fp16) plus dgrad and wgrad; the four refusals must not
    // appear here. If the counts disagree the launcher is lying about what it did.
    check(stats.launched == 9, "launch count matches the cases (7 forward, dgrad, wgrad)",
          double(stats.launched));
    check(stats.rejected == 2, "rejection count matches the two refused calls",
          double(stats.rejected));

    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
