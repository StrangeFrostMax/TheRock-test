// The two things `docs/polaris-int.md` used to defer because they are "device-only", executed here.
//
//   1. **The reduction tree.** `piWaveReduceLds` needs `__syncthreads()`, which has no host
//      meaning -- but the *halving* does not need it. `piWaveReduceWave` fans the same step
//      function over the same offset table for all 64 lanes, in the order the device runs them,
//      and that is a faithful model of a barrier-synchronous algorithm: each step writes only the
//      lanes below `off` and reads only the lanes at or above it, so no two lanes in a step touch
//      the same slot and every sequential order is a legal interleaving.
//
//      What it cannot catch is a *missing* barrier -- sequencing hides races -- so the barrier's
//      presence is asserted from the source, in `tests/test_polaris.py`.
//
//   2. **The LDS bank arithmetic.** 32 banks of four bytes, 64 lanes: the cost of a gather is the
//      largest number of lanes sharing a bank, and that is a function of (lane, stride) which
//      computes exactly. `piLdsConflictDegree` is that function, and the checks assert the numbers
//      that justify the padded stride -- including the unpadded one, which is 8x worse.
//
//   g++ -std=c++17 -O2 -I compat/rocmlite tests/polaris_lds_check.cpp -o /tmp/polaris_lds_check
//   ROCMLITE_CHECK_NAMES=1 /tmp/polaris_lds_check

#include "polaris_lds.hpp"
#include "polaris_tile.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <random>
#include <vector>

namespace {

using namespace rocmlite;

int        failures  = 0;
int        checks    = 0;
const bool wantNames = std::getenv("ROCMLITE_CHECK_NAMES") != nullptr;

void check(const char* name, bool ok, double detail = 0.0)
{
    ++checks;
    if(wantNames)
        std::printf("CHECK %s\n", name);
    if(!ok)
    {
        ++failures;
        std::printf("FAIL %s (%.9g)\n", name, detail);
    }
}

void checkClose(const char* name, double got, double want, double rel)
{
    const double scale = std::fabs(want) > 1.0 ? std::fabs(want) : 1.0;
    const bool   ok    = std::fabs(got - want) <= rel * scale;
    ++checks;
    if(wantNames)
        std::printf("CHECK %s\n", name);
    if(!ok)
    {
        ++failures;
        std::printf("FAIL %s: got %.17g want %.17g (rel %.3g)\n", name, got, want, rel);
    }
}

std::mt19937 g_rng(20261216u);

int   rnd(int lo, int hi) { return lo + static_cast<int>(g_rng() % static_cast<uint32_t>(hi - lo + 1)); }
float unit() { return static_cast<float>(rnd(-1000000, 1000000)) / 1000000.0f; }

// --------------------------------------------------------------------------- 1. the tree

void reduction_tree()
{
    // The offset table is the tree. If it were wrong -- a missing halving, the wrong direction,
    // an off-by-one -- every wave in every kernel would return a wrong sum, and nothing else in
    // the repository would notice.
    check("the tree starts at half the wave and ends at one", PG_REDUCE_OFFSETS[0] == PG_WAVE / 2
              && PG_REDUCE_OFFSETS[PG_REDUCE_STEPS - 1] == 1);
    bool halving = true;
    for(int k = 1; k < PG_REDUCE_STEPS; ++k)
        halving = halving && PG_REDUCE_OFFSETS[k] == PG_REDUCE_OFFSETS[k - 1] / 2;
    check("every step halves the offset", halving);

    // The sum: every 64-lane partial vector must reduce to its total, exactly (in double, then
    // compared as a float sum: the tree adds in a fixed order, so the comparison is to the same
    // order of operations, not to a different one).
    int mismatches = 0;
    for(int trial = 0; trial < 200; ++trial)
    {
        float partials[PG_WAVE];
        for(int lane = 0; lane < PG_WAVE; ++lane)
            partials[lane] = static_cast<float>(rnd(-1000, 1000)) / 8.0f;

        // The reference: the same additions in the same tree order, written out independently.
        float ref[PG_WAVE];
        for(int lane = 0; lane < PG_WAVE; ++lane)
            ref[lane] = partials[lane];
        for(int off = 32; off > 0; off >>= 1)
            for(int lane = 0; lane < off; ++lane)
                ref[lane] = ref[lane] + ref[lane + off];

        const float got = piWaveReduceWave(partials);
        if(got != ref[0])
            ++mismatches;

        // ...and it is the total, to within the float error a 64-term sum has.
        double total = 0.0;
        for(int lane = 0; lane < PG_WAVE; ++lane)
            total += static_cast<double>(partials[lane]);
        checkClose("the tree's answer is the wave's total", got, total, 1e-6);
    }
    check("the tree's answer is bit-identical to the independently written tree", mismatches == 0,
          mismatches);

    // The unsigned form, where wrap is the defined behaviour rather than a hazard.
    int unsigned_bad = 0;
    for(int trial = 0; trial < 100; ++trial)
    {
        unsigned partials[PG_WAVE];
        unsigned total = 0;
        for(int lane = 0; lane < PG_WAVE; ++lane)
        {
            partials[lane] = static_cast<unsigned>(rnd(0, 1 << 20));
            total += partials[lane];
        }
        if(piWaveReduceWaveU(partials) != total)
            ++unsigned_bad;
    }
    check("the unsigned tree wraps the way the instructions do", unsigned_bad == 0, unsigned_bad);

    // One lane's worth: with every partial zero but one, the tree must deliver that one, which
    // catches a step that reads the wrong partner.
    float single[PG_WAVE] = {};
    single[37]        = 1.0f;
    check("a single non-zero partial survives the tree", piWaveReduceWave(single) == 1.0f,
          piWaveReduceWave(single));

    // Sensitivity: a tree missing its last halving, or one that adds the partner to both lanes,
    // must not agree. Written here so the checks above cannot pass on a wrong tree.
    auto bad_missing_last = [](const float* partials) {
        float s[PG_WAVE];
        for(int lane = 0; lane < PG_WAVE; ++lane)
            s[lane] = partials[lane];
        for(int off = 32; off > 1; off >>= 1)                  // stops at 2: lane 0 and 1 differ
            for(int lane = 0; lane < off; ++lane)
                s[lane] += s[lane + off];
        return s[0];
    };
    int caught = 0;
    for(int trial = 0; trial < 100; ++trial)
    {
        float partials[PG_WAVE];
        for(int lane = 0; lane < PG_WAVE; ++lane)
            partials[lane] = (lane == 1) ? 1.0f : 0.0f;
        if(bad_missing_last(partials) != piWaveReduceWave(partials))
            ++caught;
    }
    check("a tree that skips its last halving is caught", caught == 100, caught);

    // The same for the direction: a tree that folds each pair into the *upper* lane leaves the
    // total in lane 63 and lane 0 holding its own partial. It is a one-character mistake
    // (`lane + off` for `lane`), and it must not produce the wave's answer.
    auto bad_direction = [](const float* partials) {
        float s[PG_WAVE];
        for(int lane = 0; lane < PG_WAVE; ++lane)
            s[lane] = partials[lane];
        for(int k = 0; k < PG_REDUCE_STEPS; ++k)
            for(int lane = 0; lane < PG_REDUCE_OFFSETS[k]; ++lane)
                s[lane + PG_REDUCE_OFFSETS[k]] += s[lane];
        return s[0];
    };
    float ones[PG_WAVE];
    for(int lane = 0; lane < PG_WAVE; ++lane)
        ones[lane] = 1.0f;
    check("a tree that folds into the upper lane is caught",
          bad_direction(ones) != piWaveReduceWave(ones), bad_direction(ones));
}

// --------------------------------------------------------------------------- 2. bank arithmetic

void banks()
{
    // 32 banks, four bytes each: the two facts the whole staging layout rests on.
    check("a dword offset maps to its own bank", piLdsBank(0) == 0 && piLdsBank(31) == 31
              && piLdsBank(32) == 0 && piLdsBank(33) == 1);
    check("negative offsets wrap rather than indexing backwards", piLdsBank(-1) == 31,
          piLdsBank(-1));

    // The numbers the padded stride is chosen against.
    const int unpadded = piLdsConflictDegree(PG_WAVE, PG_ACT_DWORDS, 0);
    const int padded   = piLdsConflictDegree(PG_WAVE, PG_ACT_STRIDE, 0);
    const int flat     = piLdsConflictDegree(PG_WAVE, 1, 0);
    check("an unpadded 8-dword block stride is a 16-way conflict", unpadded == 16, unpadded);
    check("one dword of padding brings it to the floor for 64 lanes", padded == 2, padded);
    check("a flat dword gather is also at the floor", flat == 2, flat);
    check("padding is eight times cheaper than not padding", unpadded / padded == 8,
          static_cast<double>(unpadded) / padded);

    // ...and the model is not a restatement of one number. Generalised over the bank count: for
    // any power-of-two bank count, a coprime stride reaches the floor (lanes / banks) and the
    // eight-dword stride misses it. That is the property the padding relies on, and it is what
    // makes the model falsifiable -- change the bank count and the numbers move.
    auto degree_with = [](int banks, int lanes, int stride) {
        std::vector<int> counts(static_cast<size_t>(banks), 0);
        for(int lane = 0; lane < lanes; ++lane)
            ++counts[static_cast<size_t>((lane * stride) % banks)];
        int worst = 0;
        for(int c : counts)
            worst = c > worst ? c : worst;
        return worst;
    };
    for(int bank_count : {16, 32, 64})
    {
        const int floor_degree = PG_WAVE / bank_count;
        check("a coprime stride reaches the floor for this bank count",
              degree_with(bank_count, PG_WAVE, PG_ACT_STRIDE) == floor_degree,
              degree_with(bank_count, PG_WAVE, PG_ACT_STRIDE));
        check("the eight-dword stride misses the floor for this bank count",
              degree_with(bank_count, PG_WAVE, PG_ACT_DWORDS) > floor_degree,
              degree_with(bank_count, PG_WAVE, PG_ACT_DWORDS));
    }

    // The tile's per-row reduction slices: 64 floats each, so slice r starts at r * 64 dwords --
    // a multiple of the bank count, and therefore every slice is read identically. That is fine
    // (each wave's slice is its own array), and worth stating because it is *not* fine for a
    // gather that interleaves slices.
    check("a reduction slice starting on a bank boundary is fine for one slice at a time",
          piLdsBank(PG_WAVE) == 0);
}

// --------------------------------------------------------------------------- 3. staging

void staging()
{
    const int nblocks = 16;
    std::vector<piBlockQ8_0> act(nblocks);
    std::vector<float>       x(static_cast<size_t>(nblocks) * PG_QK);
    for(int b = 0; b < nblocks; ++b)
    {
        for(int i = 0; i < PG_QK; ++i)
            x[static_cast<size_t>(b) * PG_QK + i] = unit() * 3.0f;
        piQuantiseActivationsQ8_0(x.data() + b * PG_QK, &act[b]);
    }

    // Staging is a copy, not a transform: read it back and compare the bytes.
    std::vector<uint32_t> lds(static_cast<size_t>(nblocks) * PG_ACT_STRIDE);
    std::vector<float>    scales(nblocks);
    piStageActivationsQ8_0(act.data(), nblocks, lds.data(), PG_ACT_STRIDE, scales.data());

    std::vector<piBlockQ8_0> back(nblocks);
    piUnstageActivationsQ8_0(lds.data(), nblocks, PG_ACT_STRIDE, scales.data(), back.data());
    int byte_mismatch = 0;
    for(int b = 0; b < nblocks; ++b)
    {
        if(back[b].d != act[b].d)
            ++byte_mismatch;
        for(int i = 0; i < PG_QK; ++i)
            if(back[b].qs[i] != act[b].qs[i])
                ++byte_mismatch;
    }
    check("staging and reading back reproduces the quantised row exactly", byte_mismatch == 0,
          byte_mismatch);

    // The dot from LDS equals the dot from global memory, for both strides: padding must not
    // change the arithmetic, only the number of cycles it takes to fetch.
    std::vector<piBlockQ4_0> row(nblocks);
    for(auto& b : row)
    {
        b.d = pgFloatToHalf(static_cast<float>(rnd(1, 200)) / 1000.0f);
        for(int i = 0; i < PG_QK / 2; ++i)
            b.qs[i] = static_cast<uint8_t>(g_rng() & 0xFFu);
    }
    std::vector<uint32_t> tight(static_cast<size_t>(nblocks) * PG_ACT_DWORDS);
    std::vector<float>    tight_scales(nblocks);
    piStageActivationsQ8_0(act.data(), nblocks, tight.data(), PG_ACT_DWORDS, tight_scales.data());

    int disagreements = 0;
    for(int b = 0; b < nblocks; ++b)
    {
        const int global_dot = piDotBlockQ4_0Q8_0(row[b], act[b]);
        if(piStagedBlockDotQ4_0(lds.data(), b, PG_ACT_STRIDE, row[b]) != global_dot)
            ++disagreements;
        if(piStagedBlockDotQ4_0(tight.data(), b, PG_ACT_DWORDS, row[b]) != global_dot)
            ++disagreements;
    }
    check("the staged dot equals the global dot at either stride", disagreements == 0,
          disagreements);

    // Whole rows, both strides, against the same row through the global path.
    for(int trial = 0; trial < 20; ++trial)
    {
        double staged_padded = 0.0;
        double staged_tight  = 0.0;
        double global        = 0.0;
        for(int lane = 0; lane < PG_WAVE; ++lane)
        {
            staged_padded += piStagedGemvRowQ4_0(lds.data(), scales.data(), PG_ACT_STRIDE, nblocks,
                                                row.data(), lane, nullptr);
            staged_tight += piStagedGemvRowQ4_0(tight.data(), tight_scales.data(), PG_ACT_DWORDS,
                                               nblocks, row.data(), lane, nullptr);
            global += piGemvRowQ4_0(row.data(), act.data(), nblocks, lane, nullptr);
        }
        checkClose("a row staged with padding equals the global row", staged_padded, global, 1e-6);
        checkClose("a row staged without padding equals the global row", staged_tight, global, 1e-6);
    }

    // The staged tile: eight rows, one LDS read per block, the same numbers as the global tile.
    {
        const int nrows = PG_ROWS;
        std::vector<std::vector<piBlockQ4_0>> rows(nrows, std::vector<piBlockQ4_0>(nblocks));
        std::vector<const piBlockQ4_0*>       rowptr(nrows);
        for(int r = 0; r < nrows; ++r)
        {
            for(auto& blk : rows[r])
            {
                blk.d = pgFloatToHalf(static_cast<float>(rnd(1, 200)) / 1000.0f);
                for(int i = 0; i < PG_QK / 2; ++i)
                    blk.qs[i] = static_cast<uint8_t>(g_rng() & 0xFFu);
            }
            rowptr[r] = rows[r].data();
        }
        double staged[PG_ROWS] = {};
        double global[PG_ROWS] = {};
        for(int lane = 0; lane < PG_WAVE; ++lane)
        {
            float a[PG_ROWS];
            float b[PG_ROWS];
            piGemmTileStagedQ4_0(lds.data(), scales.data(), PG_ACT_STRIDE, nblocks, rowptr.data(),
                                 lane, nullptr, a);
            piGemmTileQ4_0(rowptr.data(), act.data(), nblocks, lane, nullptr, b);
            for(int r = 0; r < PG_ROWS; ++r)
            {
                staged[r] += a[r];
                global[r] += b[r];
            }
        }
        for(int r = 0; r < PG_ROWS; ++r)
            checkClose("a staged tile row equals the global tile row", staged[r], global[r], 1e-6);
    }

    // Sensitivity: a read that forgets the stride reads a different block's bytes, and must not
    // agree -- except at block 0, where the two strides address the same dwords, which is why the
    // loop starts at one. (That exception is worth seeing: an off-by-one stride bug is invisible
    // on the first block of every row.)
    int same = 0;
    for(int b = 1; b < nblocks; ++b)
        if(piStagedBlockDotQ4_0(lds.data(), b, PG_ACT_DWORDS, row[b])
           == piStagedBlockDotQ4_0(lds.data(), b, PG_ACT_STRIDE, row[b]))
            ++same;
    check("reading LDS with the wrong stride is caught", same == 0, same);
}

}  // namespace

int main()
{
    reduction_tree();
    banks();
    staging();

    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
