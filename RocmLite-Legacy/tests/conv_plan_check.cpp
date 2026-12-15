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

    // The fp16 kernel stages halves into the same index arithmetic, so its request is half -- and
    // the launcher has to send *that* one. Asking the driver for the fp32 size is not a wrong
    // answer, it is a needlessly doubled LDS footprint, which costs resident blocks on hardware.
    check(plan.shared16 == plan.shared / 2,
          "the fp16 launch's LDS request is half the fp32 one for the same tile",
          double(plan.shared16));
    check(plan.shared16 == static_cast<std::size_t>(rocmlite::rllConvLdsBytes(t, 2, 2)),
          "and it is what two half-precision buffers actually need", double(plan.shared16));
    check(plan.shared16 > 0, "and it is not zero -- an empty request would be a lie too",
          double(plan.shared16));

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

//: A tile big enough that halving the request is a visible number, not a rounding.
void test_the_fp16_request_halves_a_big_tile() {
    Conv2dParams p = base();
    p.n = 1; p.c = 64; p.h = 33; p.w = 33; p.k = 64; p.r = 3; p.s = 3;
    ConvLaunchPlan plan;
    check(rocmlite::rllConvPlanPass(p, 64, rocmlite::RLL_CONV_LDS_PER_CU, ConvPass::fwd, &plan),
          "a 64-channel 33x33 layer plans on wave64");
    check(plan.shared - plan.shared16 == plan.shared16,
          "and there the two requests differ by exactly the tile's weight in bytes",
          double(plan.shared - plan.shared16));
    check(plan.shared16 * 2 == plan.shared && plan.shared16 < plan.shared,
          "so the fp16 kernel asks for half of what the fp32 one does");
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


//: Element-granularity coverage: every output element is written *exactly once* by the plan's grid.
//:
//: The per-axis tests above check the block counts; this walks the decomposition the kernel
//: actually uses -- `blockIdx.y * t.bm` for rows, `blockIdx.x * t.bn` for columns, `blockIdx.z` for
//: the group -- and counts writes per output element. A miss is an unwritten value (garbage in the
//: tensor); a double write is a race the tests cannot see any other way. It fails the moment a grid
//: is sized for one tile while the kernel walks another, which is exactly the divergence the plan
//: exists to prevent.
void test_the_grid_partitions_the_output() {
    struct Shape {
        Conv2dParams p;
        const char*  label;
    };
    // Deliberately awkward: 6160 pixels is not a multiple of either M tile (64 or 128), 100 output
    // channels is not a multiple of the 64-wide N tile, and 48*3*3 filter elements are not a
    // multiple of 64. Shapes that divide evenly would let a truncating grid pass by luck -- which
    // is exactly what `tests/test_plan_mutation.py` proves these values are for.
    Conv2dParams a;
    a.n = 2; a.c = 48; a.h = 55; a.w = 56; a.k = 100; a.r = 3; a.s = 3;
    a.pad_h = a.pad_w = 1;
    Conv2dParams b = a;  // an awkward shape: nothing divides evenly
    b.n = 1; b.c = 12; b.h = 7; b.w = 5; b.k = 5; b.r = 3; b.s = 5; b.pad_h = 1; b.pad_w = 2;
    b.groups = 1;
    Conv2dParams c = a;  // groups, so gridZ does real work
    c.groups = 2; c.c = 32; c.k = 16;
    const Shape shapes[] = {{a, "64x64 3x3, wave32"}, {b, "12 -> 5 channels, 3x5 filter"},
                            {c, "groups = 2"}};

    for (const Shape& sh : shapes) {
        const Conv2dParams& p = sh.p;
        ConvGemmShape g;
        rocmlite::rllConvShape(p, &g);

        for (int wave : {32, 64}) {
            // ---- forward: out[b][ko][pi][qi], counted through the plan's grid.
            {
                ConvLaunchPlan plan;
                // A refusal is not a pass: this test is about a plan that launches.
                check(rocmlite::rllConvPlanPass(p, wave, rocmlite::RLL_CONV_LDS_PER_CU,
                                                ConvPass::fwd, &plan),
                      (std::string(sh.label) + ": fwd wave" + std::to_string(wave)
                       + " has a launchable plan").c_str());
                if (plan.gridY == 0)
                    continue;
                std::vector<int> hits(size_t(p.n) * p.k * g.p * g.q, 0);
                for (unsigned gz = 0; gz < plan.gridZ; ++gz)
                    for (unsigned gy = 0; gy < plan.gridY; ++gy)
                        for (unsigned gx = 0; gx < plan.gridX; ++gx) {
                            const int mBase = int(gy) * plan.t.bm;
                            const int nBase = int(gx) * plan.t.bn;
                            for (int mi = mBase; mi < mBase + plan.t.bm && mi < g.m; ++mi) {
                                int b, pi, qi;
                                rocmlite::rllConvPixelOf(mi, g.p, g.q, &b, &pi, &qi);
                                for (int n = nBase; n < nBase + plan.t.bn; ++n) {
                                    if (n >= g.k_per_group) continue;
                                    ++hits[rocmlite::rllConvOutIndex(
                                        p, g, b, int(gz) * g.k_per_group + n, pi, qi)];
                                }
                            }
                        }
                int misses = 0, doubles = 0;
                for (int h : hits) {
                    if (h == 0) ++misses;
                    if (h > 1) ++doubles;
                }
                check(misses == 0,
                      (std::string(sh.label) + ": fwd wave" + std::to_string(wave)
                       + " writes every output element").c_str(), double(misses));
                check(doubles == 0,
                      (std::string(sh.label) + ": fwd wave" + std::to_string(wave)
                       + " writes none of them twice").c_str(), double(doubles));
            }

            // ---- dgrad: dx[b][c][ih][iw].
            {
                ConvLaunchPlan plan;
                check(rocmlite::rllConvPlanPass(p, wave, rocmlite::RLL_CONV_LDS_PER_CU,
                                                ConvPass::dgrad, &plan),
                      (std::string(sh.label) + ": dgrad wave" + std::to_string(wave)
                       + " has a launchable plan").c_str());
                if (plan.gridY == 0)
                    continue;
                std::vector<int> hits(size_t(p.n) * p.c * p.h * p.w, 0);
                const int pixels = p.n * p.h * p.w;
                for (unsigned gz = 0; gz < plan.gridZ; ++gz)
                    for (unsigned gy = 0; gy < plan.gridY; ++gy)
                        for (unsigned gx = 0; gx < plan.gridX; ++gx) {
                            const int mBase = int(gy) * plan.t.bm;
                            const int cBase = int(gx) * plan.t.bn;
                            for (int mi = mBase; mi < mBase + plan.t.bm && mi < pixels; ++mi) {
                                for (int ch = cBase; ch < cBase + plan.t.bn; ++ch) {
                                    if (ch >= g.c_per_group) continue;
                                    ++hits[size_t(mi) * p.c + (int(gz) * g.c_per_group + ch)];
                                }
                            }
                        }
                int misses = 0, doubles = 0;
                for (int h : hits) {
                    if (h == 0) ++misses;
                    if (h > 1) ++doubles;
                }
                check(misses == 0,
                      (std::string(sh.label) + ": dgrad wave" + std::to_string(wave)
                       + " writes every input element").c_str(), double(misses));
                check(doubles == 0,
                      (std::string(sh.label) + ": dgrad wave" + std::to_string(wave)
                       + " writes none of them twice").c_str(), double(doubles));
            }

            // ---- wgrad: dw[ko][ci][ri][si] over the whole filter.
            {
                ConvLaunchPlan plan;
                check(rocmlite::rllConvPlanPass(p, wave, rocmlite::RLL_CONV_LDS_PER_CU,
                                                ConvPass::wgrad, &plan),
                      (std::string(sh.label) + ": wgrad wave" + std::to_string(wave)
                       + " has a launchable plan").c_str());
                if (plan.gridX == 0 || plan.gridY == 0)
                    continue;
                const int nWidth = g.c_per_group * p.r * p.s;
                std::vector<int> hits(size_t(p.k) * (p.c / p.groups) * p.r * p.s, 0);
                for (unsigned gz = 0; gz < plan.gridZ; ++gz)
                    for (unsigned gy = 0; gy < plan.gridY; ++gy)
                        for (unsigned gx = 0; gx < plan.gridX; ++gx) {
                            const int kBase = int(gy) * plan.t.bm;
                            const int nBase = int(gx) * plan.t.bn;
                            for (int ko = kBase; ko < kBase + plan.t.bm; ++ko) {
                                if (ko >= g.k_per_group) continue;
                                for (int ni = nBase; ni < nBase + plan.t.bn; ++ni) {
                                    if (ni >= nWidth) continue;
                                    int ci, ri, si;
                                    rocmlite::rllConvReduction(p, ni, &ci, &ri, &si);
                                    ++hits[rocmlite::rllConvFilterIndex(
                                        p, g.c_per_group, int(gz) * g.k_per_group + ko, ci, ri, si)];
                                }
                            }
                        }
                int misses = 0, doubles = 0;
                for (int h : hits) {
                    if (h == 0) ++misses;
                    if (h > 1) ++doubles;
                }
                check(misses == 0,
                      (std::string(sh.label) + ": wgrad wave" + std::to_string(wave)
                       + " writes every filter element").c_str(), double(misses));
                check(doubles == 0,
                      (std::string(sh.label) + ": wgrad wave" + std::to_string(wave)
                       + " writes none of them twice").c_str(), double(doubles));
            }
        }
    }
}
}  // namespace

int main() {
    test_forward_plan();
    test_the_fp16_request_halves_a_big_tile();
    test_wave_selects_the_tile();
    test_backward_plans();
    test_refusals();
    test_wave_table();
    test_the_grid_partitions_the_output();
    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
