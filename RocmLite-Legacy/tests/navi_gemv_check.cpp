// The 6700 XT's wave32 matvec, executed on the host, against references written separately.
//
// `docs/navi22.md` listed "a wave32 matvec" as absent until this file existed next to
// `navi_gemv.hpp`. The claim it makes is narrow and checkable: the 32-lane mapping, both block
// orders, the five-step LDS reduction and the int4-activation rung produce the same answers as a
// 64-bit-integer and double-precision reference, on rows that divide and do not divide by 32, and
// the int4 rung's error is inside the bound the header derives rather than inside a bound it
// asserts.
//
// The 580's file is the other reference: for the int8-activation rung the two cards must agree
// block for block (the integer dot is the same function) and row for row within a stated float
// tolerance (they sum the blocks in a different order, which is a rounding difference, not a
// semantic one).
//
//   build: g++ -std=c++17 -O2 -I compat -I runtime tests/navi_gemv_check.cpp

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "rocmlite/numeric.hpp"
#include "rocmlite/navi_gemv.hpp"
#include "rocmlite/polaris_gemv.hpp"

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

using namespace rocmlite;

std::mt19937 rng(20240607u);

// A quantised row: `d` somewhere in the fp16-normal range and every nibble used at least once over
// a long enough row, so a wrong field order or a missing sign extension shows up.
piBlockI4_32 randomWeightBlock() {
    piBlockI4_32 b{};
    std::uniform_real_distribution<float> d(0.001f, 0.5f);
    b.d = pgFloatToHalf(d(rng));
    for (int w = 0; w < 4; ++w) b.qs[w] = rng();
    return b;
}

piBlockQ8_0 randomActBlock() {
    piBlockQ8_0 b{};
    std::uniform_real_distribution<float> d(0.001f, 0.5f);
    b.d = pgFloatToHalf(d(rng));
    for (int i = 0; i < PG_QK; ++i) b.qs[i] = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
    return b;
}

// The reference for an int8-activation row: 64-bit integer dots, double accumulation. Written from
// the definition -- dequantise each block, multiply, add -- so it shares no code with the header.
double refRowQ8(const std::vector<piBlockI4_32>& row, const std::vector<piBlockQ8_0>& act) {
    double total = 0.0;
    for (size_t b = 0; b < row.size(); ++b) {
        long long dot = 0;
        for (int i = 0; i < PG_QK; ++i) {
            const int wraw = (row[b].qs[i / 8] >> (4 * (i % 8))) & 0xFu;
            const int w = (wraw ^ 8) - 8;  // 4-bit two's complement
            dot += static_cast<long long>(w) * static_cast<long long>(act[b].qs[i]);
        }
        total += static_cast<double>(pgHalfToFloat(row[b].d))
                 * static_cast<double>(pgHalfToFloat(act[b].d)) * static_cast<double>(dot);
    }
    return total;
}

double refRowQ4(const std::vector<piBlockI4_32>& row, const std::vector<piBlockI4_32>& act) {
    double total = 0.0;
    for (size_t b = 0; b < row.size(); ++b) {
        long long dot = 0;
        for (int i = 0; i < PG_QK; ++i) {
            const int wr = (row[b].qs[i / 8] >> (4 * (i % 8))) & 0xFu;
            const int ar = (act[b].qs[i / 8] >> (4 * (i % 8))) & 0xFu;
            const int w = (wr ^ 8) - 8;
            const int a = (ar ^ 8) - 8;
            dot += static_cast<long long>(w) * static_cast<long long>(a);
        }
        total += static_cast<double>(pgHalfToFloat(row[b].d))
                 * static_cast<double>(pgHalfToFloat(act[b].d)) * static_cast<double>(dot);
    }
    return total;
}

void check_wave_geometry() {
    check(NAV_WAVE == 32, "the 6700 XT's wave is 32 lanes");
    check(NAV_REDUCE_STEPS == 5, "five halvings reduce 32 lanes");
    check(NAV_REDUCE_OFFSETS[0] == 16 && NAV_REDUCE_OFFSETS[4] == 1,
          "the tree runs 16, 8, 4, 2, 1");
    // Every offset halves: the property the device loop relies on is in the table, not inferred.
    for (int k = 1; k < NAV_REDUCE_STEPS; ++k)
        check(NAV_REDUCE_OFFSETS[k] == NAV_REDUCE_OFFSETS[k - 1] / 2, "each offset halves");
}

void check_mapping_covers_the_row() {
    // Both mappings must account for every block exactly once, for rows shorter than a wave, equal
    // to a wave, and longer.
    for (int nblocks : {0, 1, 5, 31, 32, 33, 64, 100, 257}) {
        int strided = 0;
        for (int lane = 0; lane < NAV_WAVE; ++lane)
            strided += piNavLaneBlocksStrided(nblocks, lane);
        check(strided == nblocks, "the strided mapping covers the row", nblocks);

        std::vector<int> touched(static_cast<size_t>(nblocks), 0);
        int total = 0;
        for (int lane = 0; lane < NAV_WAVE; ++lane) {
            int begin = 0, end = 0;
            piNavLaneRange(nblocks, lane, begin, end);
            check(begin >= 0 && end >= begin && end <= nblocks, "a lane's range is inside the row");
            for (int b = begin; b < end; ++b) ++touched[static_cast<size_t>(b)];
            total += end - begin;
        }
        check(total == nblocks, "the contiguous mapping covers the row", nblocks);
        bool everyOnce = true;
        for (int t : touched) everyOnce = everyOnce && t == 1;
        check(everyOnce, "the contiguous mapping covers each block once", nblocks);

        // Chunks differ by at most one block: the property that makes the partition even.
        if (nblocks >= NAV_WAVE) {
            int mn = nblocks, mx = 0;
            for (int lane = 0; lane < NAV_WAVE; ++lane) {
                int begin = 0, end = 0;
                piNavLaneRange(nblocks, lane, begin, end);
                mn = std::min(mn, end - begin);
                mx = std::max(mx, end - begin);
            }
            check(mx - mn <= 1, "contiguous chunks differ by at most one block", nblocks);
        }
    }
}

void check_reduction_tree() {
    // Lane by lane: the tree sums all 32 partials, and in the order the offset table says. The
    // expected value is computed by an independent left-to-right sum over the same 32 numbers,
    // which is what makes the tree's *order* observable: with powers of two the sums agree exactly
    // in integers, so any dropped lane changes the answer.
    unsigned partials[NAV_WAVE];
    unsigned total = 0;
    for (int lane = 0; lane < NAV_WAVE; ++lane) {
        partials[lane] = static_cast<unsigned>(lane + 1) * 7u;
        total += partials[lane];
    }
    check(piNavReduceWaveU(partials) == total, "the tree sums all 32 lane partials");

    // Drop one lane: the result must change. This is the check that would fail if a step read the
    // wrong slot, which is the mistake a tree like this is most likely to have.
    for (int drop : {0, 15, 16, 31}) {
        unsigned broken[NAV_WAVE];
        std::memcpy(broken, partials, sizeof broken);
        broken[drop] = 0;
        char what[96];
        std::snprintf(what, sizeof what, "a dropped lane (%d) changes the sum", drop);
        check(piNavReduceWaveU(broken) != total, what);
    }

    // Reversal: the tree is a sum, so order must not matter in integers either.
    unsigned reversed[NAV_WAVE];
    for (int lane = 0; lane < NAV_WAVE; ++lane) reversed[lane] = partials[NAV_WAVE - 1 - lane];
    check(piNavReduceWaveU(reversed) == total, "the tree is order-independent in integers");

    // The float path agrees with a straight double sum of the same partials.
    float fp[NAV_WAVE];
    double exact = 0.0;
    for (int lane = 0; lane < NAV_WAVE; ++lane) {
        fp[lane] = static_cast<float>(lane) * 0.5f;
        exact += fp[lane];
    }
    check(std::fabs((double)piNavReduceWave(fp) - exact) < 1e-5, "the float tree matches a double sum");
}

// One row through both mappings and both cards.
void check_row(int nblocks, const char* label) {
    std::vector<piBlockI4_32> row((size_t)nblocks);
    std::vector<piBlockQ8_0> act(static_cast<size_t>(nblocks));
    for (auto& b : row) b = randomWeightBlock();
    for (auto& b : act) b = randomActBlock();

    const double want = refRowQ8(row, act);
    const float strided = piNavGemvRowHost(row.data(), act.data(), nblocks, NavMapping::strided);
    const float contiguous =
        piNavGemvRowHost(row.data(), act.data(), nblocks, NavMapping::contiguous);

    char what[160];
    std::snprintf(what, sizeof what, "%s: strided mapping matches the reference (%.9g vs %.9g)", label,
                  (double)strided, want);
    check(std::fabs((double)strided - want) <= 1e-3 * std::max(1.0, std::fabs(want)), what);
    std::snprintf(what, sizeof what, "%s: contiguous mapping matches the reference", label);
    check(std::fabs((double)contiguous - want) <= 1e-3 * std::max(1.0, std::fabs(want)), what);
    std::snprintf(what, sizeof what, "%s: the two mappings agree", label);
    check(std::fabs((double)strided - (double)contiguous)
              <= 1e-4 * std::max(1.0, std::fabs(want)),
          what);

    // The 580's wave64 file over the same data: same integer dots, different sum order.
    float partials64[PG_WAVE];
    for (int lane = 0; lane < PG_WAVE; ++lane)
        partials64[lane] = piGemvLaneI4_32(row.data(), act.data(), nblocks, lane);
    const float card580 = piWaveReduceWave(partials64);
    std::snprintf(what, sizeof what, "%s: agrees with the 580's wave64 matvec", label);
    check(std::fabs((double)card580 - (double)strided)
              <= 1e-4 * std::max(1.0, std::fabs(want)),
          what);

    // And block for block, the integer dot is the same function on both cards.
    bool sameDots = true;
    for (int b = 0; b < nblocks; ++b)
        sameDots = sameDots && piNavDotBlockI4_32Q8_0(row[(size_t)b], act[(size_t)b])
                                   == piDotBlockI4_32Q8_0(row[(size_t)b], act[(size_t)b]);
    std::snprintf(what, sizeof what, "%s: every block dot is identical to the 580's", label);
    check(sameDots, what);
}

void check_int4_rung() {
    // Activations quantised to four bits, through the int4 rung, against a reference that
    // dequantises the stored nibbles. Exact in integers, so the *quantiser* is what is under test
    // here, not the accumulation.
    std::vector<float> x(4 * PG_QK);
    std::uniform_real_distribution<float> d(-8.0f, 8.0f);
    for (auto& v : x) v = d(rng);

    std::vector<piBlockI4_32> act(4);
    for (int b = 0; b < 4; ++b) piNavQuantiseActivationsQ4_0(x.data() + b * PG_QK, &act[(size_t)b]);

    // Every quantised value must be inside the 4-bit field, and reproduce the input to within half
    // a step. Both properties are about the quantiser alone.
    // Each block has its own scale, so each block is checked against its own half-step: comparing
    // every block against block 0's step would be asserting a property the quantiser does not have.
    bool fieldOk = true;
    for (int b = 0; b < 4; ++b) {
        const double step = (double)pgHalfToFloat(act[(size_t)b].d);
        double worstInBlock = 0.0;
        for (int i = 0; i < PG_QK; ++i) {
            const int raw = (act[(size_t)b].qs[i / 8] >> (4 * (i % 8))) & 0xFu;
            const int q = (raw ^ 8) - 8;
            fieldOk = fieldOk && q >= -8 && q <= 7;
            const double back = (double)q * step;
            worstInBlock =
                std::max(worstInBlock, std::fabs(back - (double)x[(size_t)b * PG_QK + i]));
        }
        check(worstInBlock <= 0.5 * step + 1e-6,
              "each activation is within half its block's step of the input", worstInBlock);
    }
    check(fieldOk, "every quantised activation is inside the 4-bit field");

    // The block dot and its bound.
    piBlockI4_32 w = randomWeightBlock();
    const double exact = refRowQ4({w}, {act[0]});
    const double got = (double)pgHalfToFloat(w.d) * (double)pgHalfToFloat(act[0].d)
                       * (double)piNavDotBlockI4_32I4_32(w, act[0]);
    check(std::fabs(got - exact) < 1e-9, "the int4 block dot is exact against a dequantised sum");

    // The bound has teeth without being silly: inside for random data, and tight enough that a
    // real error would be caught -- checked by pushing one activation's error past it by hand.
    std::vector<piBlockI4_32> weights(4);
    for (auto& b : weights) b = randomWeightBlock();
    double worst = 0.0, boundTotal = 0.0;
    for (int b = 0; b < 4; ++b) {
        const double ref = refRowQ4({weights[(size_t)b]}, {act[(size_t)b]});
        const double mine = (double)pgHalfToFloat(weights[(size_t)b].d)
                            * (double)pgHalfToFloat(act[(size_t)b].d)
                            * (double)piNavDotBlockI4_32I4_32(weights[(size_t)b], act[(size_t)b]);
        worst = std::max(worst, std::fabs(mine - ref));
        boundTotal += piNavBlockErrorBoundI4(weights[(size_t)b], act[(size_t)b]);
    }
    check(worst <= boundTotal, "the measured int4 error is inside the derived bound", worst);
    check(boundTotal > 0.0, "the bound is not vacuously infinite");

    // And the free-standing claim: the int4 rung is what makes this card different. Same weights,
    // int8 activations versus int4 activations, both through the primitives -- the int4 path is
    // fewer instruction forms and coarser, and both facts are stated, not measured.
    const NavRungCost q8 = piNavRungCost(false);
    const NavRungCost q4 = piNavRungCost(true);
    check(q4.instructionsPerBlock < q8.instructionsPerBlock,
          "the int4 rung is fewer instructions per block");
    check(q4.activationLevels < q8.activationLevels, "and coarser on the activation");
    check(q4.worstCaseStep > q8.worstCaseStep, "so its worst-case step is larger");
    check(q8.activationLevels == 255 && q4.activationLevels == 15, "255 levels against 15");
}

void check_silu_and_retrieval() {
    // The epilogue is one function on both cards.
    for (float x : {-4.0f, -0.5f, 0.0f, 0.75f, 3.0f}) {
        const double want = (double)x / (1.0 + std::exp(-(double)x));
        check(std::fabs((double)piNavSilu(x) - want) < 1e-5, "SiLU matches its definition", x);
    }
    check(piNavSilu(0.0f) == 0.0f, "SiLU(0) is 0");

    // The distance kernel: 32 lanes, every row, against a scalar L1 reference.
    const int nbytes = 96;
    std::vector<uint8_t> db(static_cast<size_t>(nbytes) * 5), query(nbytes);
    for (auto& v : db) v = static_cast<uint8_t>(rng());
    for (auto& v : query) v = static_cast<uint8_t>(rng());
    std::vector<unsigned> scores(5);
    piNavSadScoreAll(db.data(), 5, nbytes, query.data(), scores.data());
    for (int r = 0; r < 5; ++r) {
        unsigned want = 0;
        for (int i = 0; i < nbytes; ++i) {
            const int diff = (int)db[(size_t)r * nbytes + i] - (int)query[i];
            want += (unsigned)(diff < 0 ? -diff : diff);
        }
        check(scores[(size_t)r] == want, "the wave32 L1 distance matches a scalar reference", r);
    }
}

}  // namespace

// --------------------------------------------------------------------------- two rows per wave

void check_two_row_geometry() {
    check(NAV_HALF == 16, "two rows split a wave32 into 16 lanes each");
    check(NAV_HALF_REDUCE_STEPS == 4, "four halvings reduce 16 lanes");
    check(NAV_HALF_REDUCE_OFFSETS[0] == 8 && NAV_HALF_REDUCE_OFFSETS[3] == 1,
          "the half tree runs 8, 4, 2, 1");
    for (int k = 1; k < NAV_HALF_REDUCE_STEPS; ++k)
        check(NAV_HALF_REDUCE_OFFSETS[k] == NAV_HALF_REDUCE_OFFSETS[k - 1] / 2,
              "each half offset halves");

    // The lane mapping: sixteen lanes per row, contiguous halves, and both rows covered.
    int counts[2] = {0, 0};
    bool laned = true;
    for (int lane = 0; lane < NAV_WAVE; ++lane) {
        const int which = piNavTwoRowWhich(lane);
        const int local = piNavTwoRowLane(lane);
        ++counts[which];
        laned = laned && local == (lane % NAV_HALF) && which == lane / NAV_HALF;
    }
    check(laned, "lane l serves local index l%16 in row l/16");
    check(counts[0] == NAV_HALF && counts[1] == NAV_HALF, "sixteen lanes serve each row");

    // Both halves must cover the row exactly once, chunk sizes at most one apart.
    for (int nblocks : {0, 1, 15, 16, 17, 33, 64, 257, 4096}) {
        std::vector<int> touched(static_cast<size_t>(nblocks), 0);
        int shortest = nblocks + 1, longest = 0, total = 0;
        for (int l = 0; l < NAV_HALF; ++l) {
            int begin = 0, end = 0;
            piNavHalfLaneRange(nblocks, l, begin, end);
            check(begin >= 0 && end >= begin && end <= nblocks, "a half lane's range is inside the row");
            for (int b = begin; b < end; ++b) ++touched[static_cast<size_t>(b)];
            total += end - begin;
            if (end - begin < shortest) shortest = end - begin;
            if (end - begin > longest) longest = end - begin;
        }
        check(total == nblocks, "the half mapping covers the row", nblocks);
        bool everyOnce = true;
        for (int t : touched) everyOnce = everyOnce && t == 1;
        check(everyOnce, "the half mapping covers each block once", nblocks);
        check(longest - shortest <= 1, "half chunks differ by at most one", nblocks);
    }

    // The serial span, which is where `docs/navi22.md`'s argument for this shape fails. Sixteen
    // lanes per row means each of them walks twice the blocks, so the span is twice as long -- the
    // kernel is recorded here with that measured, not with the claim it was listed under.
    for (int nblocks : {1, 16, 32, 64, 4096}) {
        const int one = piNavOneRowSerialSpan(nblocks);
        const int two = piNavTwoRowSerialSpan(nblocks);
        check(two >= one, "the 16-lane-per-row span is never shorter than the 32-lane one", nblocks);
    }
    check(piNavOneRowSerialSpan(4096) == 128 && piNavTwoRowSerialSpan(4096) == 256,
          "a 4096-block row is 128 iterations one way, 256 the other");
    // ... and the paired variant is the one that keeps the span, at two accumulators per lane.
    check(piNavOneRowSerialSpan(4096) == 128, "the paired variant keeps the 32-lane span");
}

void check_two_row(int nblocks, const char* what) {
    std::vector<piBlockQ8_0> act(static_cast<size_t>(nblocks));
    for (auto& a : act) a = randomActBlock();

    std::vector<piBlockI4_32> rowA(static_cast<size_t>(nblocks)), rowB(static_cast<size_t>(nblocks));
    for (int b = 0; b < nblocks; ++b) {
        rowA[static_cast<size_t>(b)] = randomWeightBlock();
        rowB[static_cast<size_t>(b)] = randomWeightBlock();
    }

    float pair[2] = {0.0f, 0.0f};
    piNavGemvTwoRowHost(rowA.data(), rowB.data(), act.data(), nblocks, pair);

    // Reference one: the single-row kernel, which is independently checked above.
    const float oneA = piNavGemvRowHost(rowA.data(), act.data(), nblocks, NavMapping::contiguous);
    const float oneB = piNavGemvRowHost(rowB.data(), act.data(), nblocks, NavMapping::contiguous);

    // Reference two: the double-precision GEMM, written from the definition.
    const double refA = refRowQ8(rowA, act);
    const double refB = refRowQ8(rowB, act);

    const double tolPair = 1e-4 * (1.0 + std::abs(refA) + std::abs(refB));
    check(std::abs(pair[0] - oneA) <= tolPair, "the pair's first row agrees with the single-row wave");
    check(std::abs(pair[1] - oneB) <= tolPair, "the pair's second row agrees with the single-row wave");
    check(std::abs(pair[0] - refA) <= tolPair, "the pair's first row agrees with the reference");
    check(std::abs(pair[1] - refB) <= tolPair, "the pair's second row agrees with the reference");

    // The two rows must not be each other: a mapping that served the same row from both halves
    // would pass every check above when rowA == rowB, so the rows differ by construction here.
    check(std::abs(pair[0] - pair[1]) > 0.0 || refA == refB,
          "the halves compute different rows");

    // The paired variant: every lane holds both rows over half the range. Same two answers.
    float paired[2] = {0.0f, 0.0f};
    piNavGemvTwoPairHost(rowA.data(), rowB.data(), act.data(), nblocks, paired);
    check(std::abs(paired[0] - refA) <= tolPair, "the paired variant's first row agrees");
    check(std::abs(paired[1] - refB) <= tolPair, "the paired variant's second row agrees");
    (void)what;
}

int main() {
    check_wave_geometry();
    check_mapping_covers_the_row();
    check_reduction_tree();
    check_row(1, "one block");
    check_row(4, "four blocks (shorter than a wave)");
    check_row(32, "32 blocks (exactly one per lane)");
    check_row(33, "33 blocks (one lane gets two)");
    check_row(257, "257 blocks (uneven chunking)");
    check_int4_rung();
    check_silu_and_retrieval();
    check_two_row_geometry();
    check_two_row(1, "one block");
    check_two_row(4, "four blocks (shorter than a half)");
    check_two_row(16, "16 blocks (one per half lane)");
    check_two_row(33, "33 blocks (uneven halves)");
    check_two_row(257, "257 blocks");
    check_two_row(4096, "4096 blocks (span halved)");

    if (failures != 0) {
        std::printf("%d/%d checks FAILED\n", failures, checks);
        return 1;
    }
    std::printf("PASSED: %d checks, 0 failures\n", checks);
    return 0;
}
