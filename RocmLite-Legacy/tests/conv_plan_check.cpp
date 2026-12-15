// The convolution's launch plan, checked on the host.
//
// The kernels take `ConvGemmShape` and `ConvTile` as arguments precisely so that the launcher and the
// kernel cannot disagree; what remains to check is the launcher's own arithmetic -- the grid, the
// shared-memory request, and the refusals -- plus the wave table that decides which tile gets picked.
// All of it is pure: no HIP, no device, nothing to run.
//
// The grid check is the one that matters. A grid that is one block short drops output rows and looks
// like a numerical bug; a grid that is one block too large writes outside the tensor. So the test
// asserts both directions: every output element is covered, and no block is entirely wasted.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "rocmlite/conv.hpp"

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

Conv2dParams base() {
    Conv2dParams p;
    p.n = 2;
    p.c = 64;
    p.h = 56;
    p.w = 56;
    p.k = 64;
    p.r = 3;
    p.s = 3;
    p.pad_h = p.pad_w = 1;
    return p;
}

//: The plan's own arithmetic: block size, shared bytes, and a grid that covers the output exactly.
void test_forward_plan() {
    const Conv2dParams p = base();
    ConvLaunchPlan plan;
    check(rocmlite::rllConvPlanPass(p, 32, rocmlite::RLL_CONV_LDS_PER_CU, ConvPass::fwd, &plan),
          "the forward plan is buildable on a 64 kB-LDS device");
    check(plan.block == 256, "the plan uses the kernels' 256 threads per block", plan.block);

    ConvGemmShape g;
    rocmlite::rllConvShape(p, &g);
    check(plan.g.m == g.m && plan.g.k == g.k, "the plan carries the shape the kernel needs");

    const ConvTile t = rocmlite::rllConvPickTile(32, g, 2);
    check(plan.t.bm == t.bm && plan.t.bn == t.bn && plan.t.bk == t.bk && plan.t.tm == t.tm
              && plan.t.tn == t.tn,
          "the plan's tile is the picker's tile, for the same wave and buffer count");
    check(plan.shared == static_cast<std::size_t>(rocmlite::rllConvLdsBytes(t, 2)),
          "the shared-memory request is exactly what two buffered tiles need",
          double(plan.shared));
    check(plan.shared <= rocmlite::RLL_CONV_LDS_BUDGET,
          "and it stays inside the picker's budget", double(plan.shared));

    // Coverage, both directions, per axis.
    check(plan.gridZ == static_cast<unsigned>(p.groups), "gridZ is one block per group", plan.gridZ);
    check(plan.gridX * plan.t.bn >= static_cast<unsigned>(g.k_per_group),
          "gridX covers every output channel", double(plan.gridX * plan.t.bn));
    check((plan.gridX - 1) * plan.t.bn < static_cast<unsigned>(g.k_per_group),
          "and no column block is entirely wasted", double((plan.gridX - 1) * plan.t.bn));
    check(plan.gridY * plan.t.bm >= static_cast<unsigned>(g.m),
          "gridY covers every output pixel", double(plan.gridY * plan.t.bm));
    check((plan.gridY - 1) * plan.t.bm < static_cast<unsigned>(g.m),
          "and no row block is entirely wasted", double((plan.gridY - 1) * plan.t.bm));
}

//: wave64 and wave32 pick different tiles, and the plan follows whichever it is given.
void test_wave_selects_the_tile() {
    const Conv2dParams p = base();
    ConvLaunchPlan w32, w64;
    check(rocmlite::rllConvPlanPass(p, 32, rocmlite::RLL_CONV_LDS_PER_CU, ConvPass::fwd, &w32)
              && rocmlite::rllConvPlanPass(p, 64, rocmlite::RLL_CONV_LDS_PER_CU, ConvPass::fwd,
                                           &w64),
          "both wave sizes have a plan");
    check(w64.t.bm > w32.t.bm, "wave64 takes the wider M tile", double(w64.t.bm));
    check(w64.gridY <= w32.gridY, "so it needs no more row blocks", double(w64.gridY));

    ConvLaunchPlan bad;
    check(!rocmlite::rllConvPlanPass(p, 48, rocmlite::RLL_CONV_LDS_PER_CU, ConvPass::fwd, &bad),
          "an impossible wave size is refused, not rounded");
    check(bad.reject != nullptr, "and it says why");
}

//: The backward plans tile the other axes, which is why the pass is an argument at all.
void test_backward_plans() {
    const Conv2dParams p = base();
    ConvGemmShape g;
    rocmlite::rllConvShape(p, &g);

    ConvLaunchPlan dg;
    check(rocmlite::rllConvPlanPass(p, 32, rocmlite::RLL_CONV_LDS_PER_CU, ConvPass::dgrad, &dg),
          "the dgrad plan is buildable");
    check(dg.gridY * dg.t.bm >= static_cast<unsigned>(p.n * p.h * p.w),
          "dgrad covers every input pixel", double(dg.gridY * dg.t.bm));
    check(dg.gridX * dg.t.bn >= static_cast<unsigned>(g.c_per_group),
          "dgrad covers every input channel", double(dg.gridX * dg.t.bn));

    ConvLaunchPlan wg;
    check(rocmlite::rllConvPlanPass(p, 32, rocmlite::RLL_CONV_LDS_PER_CU, ConvPass::wgrad, &wg),
          "the wgrad plan is buildable");
    check(wg.gridY * wg.t.bm >= static_cast<unsigned>(g.k_per_group),
          "wgrad covers every filter element", double(wg.gridY * wg.t.bm));
    check(wg.gridX * wg.t.bn >= static_cast<unsigned>(g.c_per_group * p.r * p.s),
          "and the whole reduction width", double(wg.gridX * wg.t.bn));
    check(wg.gridY != dg.gridY || wg.gridX != dg.gridX,
          "the three passes do not share one grid by accident");
}

//: Refusals. Each of these would be a wrong answer or a crash if it were launched instead.
void test_refusals() {
    Conv2dParams p = base();
    ConvLaunchPlan plan;

    Conv2dParams zero = p;
    zero.c = 0;
    check(!rocmlite::rllConvPlanPass(zero, 32, rocmlite::RLL_CONV_LDS_PER_CU, ConvPass::fwd, &plan),
          "a zero channel count is refused");
    check(plan.reject != nullptr && std::strstr(plan.reject, "invalid") != nullptr,
          "with a reason that says invalid, not unsupported");

    // A device with a tiny LDS limit: the smallest tile still has to fit, or nothing is launched.
    Conv2dParams huge = p;
    huge.h = huge.w = 512;
    check(!rocmlite::rllConvPlanPass(huge, 32, 4096, ConvPass::fwd, &plan),
          "a tile that cannot fit the device's LDS is refused, not launched");
    check(plan.shared > 4096, "and the plan reports the size it could not fit", double(plan.shared));
    check(std::strstr(plan.reject, "LDS") != nullptr, "naming LDS as the reason");

    // Every shape in the test suite must fit the real budget: a refusal here would mean the picker
    // and the budget disagreed, which is the failure this test exists for.
    bool allFit = true;
    for (int c : {1, 3, 8, 16, 64, 256})
        for (int kk : {1, 2, 16, 64, 128}) {
            Conv2dParams q = p;
            q.c = c;
            q.k = kk;
            ConvLaunchPlan ok;
            if (!rocmlite::rllConvPlanPass(q, 32, rocmlite::RLL_CONV_LDS_PER_CU, ConvPass::fwd, &ok))
                allFit = false;
            if (ok.shared > rocmlite::RLL_CONV_LDS_BUDGET)
                allFit = false;
        }
    check(allFit, "every channel count in the suite has a plan that fits the budget");

    check(!rocmlite::rllConvPlanPass(p, 32, rocmlite::RLL_CONV_LDS_PER_CU, ConvPass::fwd, nullptr),
          "a null plan is refused rather than dereferenced");
}

//: The wave table, target by target. This is the table the launcher acts on, so it is checked
//: against the capability model rather than trusted.
void test_wave_table() {
    const struct {
        const char* arch;
        int wave;
    } cases[] = {
        {"gfx803", 64},   {"gfx900", 64},   {"gfx902", 64},   {"gfx906", 64},
        {"gfx908", 64},   {"gfx90a", 64},   {"gfx90c", 64},   {"gfx1010", 32},
        {"gfx1030", 32},  {"gfx1031", 32},  {"gfx1032", 32},  {"gfx1100", 32},
        {"gfx1201", 32},  {"gfx1031:sramecc+", 32}, {"gfx90a:xnack-", 64},
        {"gfx803:sramecc-", 64},
        {"gfx9999", 0},   {"gfx0", 0},      {"", 0},          {"nonsense", 0},
    };
    for (const auto& cs : cases) {
        const int wave = rocmlite::rllConvWaveFromArch(cs.arch);
        check(wave == cs.wave, (std::string("wave size for ") + cs.arch).c_str(), double(wave));
    }
    check(rocmlite::rllConvWaveFromArch(nullptr) == 0, "a null arch name is unknown, not wave32");
}

}  // namespace

int main() {
    test_forward_plan();
    test_wave_selects_the_tile();
    test_backward_plans();
    test_refusals();
    test_wave_table();
    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
