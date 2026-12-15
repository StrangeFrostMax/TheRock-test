// The 580's workgroup tile, executed on the host against a reference GEMM and against the eight-row
// tile it extends.
//
// The three claims this file checks are the three `polaris_tile.hpp` left open:
//
//  1. **The tile spans waves.** 32 rows, wave `w` owning rows `[8w, 8w + 8)`, and the block range
//     split across all 256 lanes -- so a row is summed from four waves' partials and the answer must
//     still equal a double-precision GEMM written from the definition.
//  2. **The activation row is staged once**, and reading it from the stage produces the same numbers
//     as reading it from global. That is what makes the staging a copy rather than a transform.
//  3. **The split covers the row exactly once.** A block counted by two lanes is silently double
//     counted in the sum, which no tolerance would catch, so coverage is checked as a permutation.
//
// What this file cannot check: whether the extra barrier costs more than the four-fold span it buys.
// That is a measurement, and there is no GPU here. The header states both sides of it.
//
//   g++ -std=c++17 -O2 -I compat/rocmlite tests/polaris_wgtile_check.cpp -o /tmp/polaris_wgtile_check

#include "polaris_wgtile.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

std::mt19937 rng(20251215u);

/// A q4_0 weight block with every nibble value reachable and a scale in the fp16-normal range.
piBlockQ4_0 randomWeight() {
    piBlockQ4_0 b{};
    std::uniform_real_distribution<float> d(0.001f, 0.5f);
    b.d = pgFloatToHalf(d(rng));
    for(int i = 0; i < 16; ++i) b.qs[i] = static_cast<uint8_t>(rng());
    return b;
}

piBlockI4_32 randomI4Weight() {
    piBlockI4_32 b{};
    std::uniform_real_distribution<float> d(0.001f, 0.5f);
    b.d = pgFloatToHalf(d(rng));
    for(int i = 0; i < 4; ++i) b.qs[i] = rng();
    return b;
}

piBlockQ8_0 randomAct() {
    piBlockQ8_0 b{};
    std::uniform_real_distribution<float> d(0.001f, 0.5f);
    b.d = pgFloatToHalf(d(rng));
    for(int i = 0; i < PG_QK; ++i)
        b.qs[i] = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
    return b;
}

/// The double-precision reference, written from the definition rather than from the header: decode
/// the nibbles of a q4_0 block by hand, multiply, accumulate. Nothing here is shared with the tile.
double refRowQ4(const piBlockQ4_0* row, const std::vector<piBlockQ8_0>& act, int nblocks) {
    double total = 0.0;
    for(int b = 0; b < nblocks; ++b) {
        long long dot = 0;
        // ggml's q4_0 packs the first sixteen elements in the LOW nibbles and the second sixteen in
        // the HIGH nibbles of the same sixteen bytes -- not two elements per byte in order. Written
        // out from the layout rather than from `piDotBlockQ4_0Q8_0`, which is what makes this a
        // second opinion instead of a copy.
        for(int i = 0; i < PG_QK / 2; ++i) {
            const int byte = row[b].qs[i];
            dot += static_cast<long long>((byte & 0x0F) - 8) * static_cast<long long>(act[static_cast<size_t>(b)].qs[i]);
            dot += static_cast<long long>((byte >> 4) - 8) * static_cast<long long>(act[static_cast<size_t>(b)].qs[i + PG_QK / 2]);
        }
        total += static_cast<double>(pgHalfToFloat(row[b].d))
                 * static_cast<double>(pgHalfToFloat(act[static_cast<size_t>(b)].d))
                 * static_cast<double>(dot);
    }
    return total;
}

double refRowI4_32(const piBlockI4_32* row, const std::vector<piBlockQ8_0>& act, int nblocks) {
    double total = 0.0;
    for(int b = 0; b < nblocks; ++b) {
        long long dot = 0;
        for(int i = 0; i < PG_QK; ++i) {
            const int raw = (row[b].qs[i / 8] >> (4 * (i % 8))) & 0xF;
            const int w   = (raw ^ 8) - 8;
            dot += static_cast<long long>(w) * static_cast<long long>(act[static_cast<size_t>(b)].qs[i]);
        }
        total += static_cast<double>(pgHalfToFloat(row[b].d))
                 * static_cast<double>(pgHalfToFloat(act[static_cast<size_t>(b)].d))
                 * static_cast<double>(dot);
    }
    return total;
}

void check_geometry() {
    check("four waves per workgroup", PG_WG_WAVES == 4);
    check("256 lanes", PG_WG_LANES == 256);
    check("32 rows", PG_WG_ROWS == 32);
    check("eight lanes per row", PG_WG_SLICES == 8);
    check("two slices per wave", PG_WG_SLICES_PER_WAVE == 2);

    // The mapping is a bijection from lanes to (slice, row): a tile in which two lanes claimed the
    // same pair, or a pair went unclaimed, would compute some rows twice and others never -- and the
    // sum would still look plausible, which is why this is checked as a permutation.
    std::vector<int> seen(static_cast<size_t>(PG_WG_SLICES * PG_WG_ROWS), 0);
    for(int lane = 0; lane < PG_WG_LANES; ++lane)
        ++seen[static_cast<size_t>(piWgSliceOfLane(lane) * PG_WG_ROWS + piWgRowOfLane(lane))];
    bool once = true;
    for(int c : seen) once = once && (c == 1);
    check("every (slice, row) pair is covered exactly once", once);

    // Lane 0 is row 0 slice 0; lane 32 is row 0 slice 1 -- the pair the wave exchange combines.
    check("lane 0 serves row 0", piWgRowOfLane(0) == 0 && piWgSliceOfLane(0) == 0);
    check("lane 32 serves the same row", piWgRowOfLane(32) == 0 && piWgSliceOfLane(32) == 1);
    check("the pair lives inside one wave", piWgWaveOfSlice(0) == piWgWaveOfSlice(1));
    check("... and the next slice starts the next wave", piWgWaveOfSlice(2) == 1);

    // The wave exchange's partner must be inside the same wave and on the same row, for every lane.
    bool partnersOk = true;
    for(int lane = 0; lane < PG_WG_LANES; ++lane) {
        const int partner = lane ^ 32;
        partnersOk = partnersOk
                     && (partner / PG_WAVE == lane / PG_WAVE)          // same wave
                     && (piWgRowOfLane(partner) == piWgRowOfLane(lane)) // same row
                     && (piWgSliceOfLane(partner) != piWgSliceOfLane(lane));
    }
    check("lane ^ 32 is the partner in the same wave, on the same row", partnersOk);
}

void check_split_covers_the_row() {
    for(int nblocks : {0, 1, 7, 8, 255, 256, 257, 1000, 4096}) {
        std::vector<int> touched(static_cast<size_t>(nblocks), 0);
        int total = 0, shortest = nblocks + 1, longest = 0;
        for(int slice = 0; slice < PG_WG_SLICES; ++slice) {
            int begin = 0, end = 0;
            piWgSliceRange(nblocks, slice, begin, end);
            check("a slice's range is inside the row", begin >= 0 && end >= begin && end <= nblocks);
            for(int b = begin; b < end; ++b) ++touched[static_cast<size_t>(b)];
            total += end - begin;
            if(end - begin < shortest) shortest = end - begin;
            if(end - begin > longest) longest = end - begin;
        }
        check("the eight slices cover the row", total == nblocks, nblocks);
        bool everyOnce = true;
        for(int t : touched) everyOnce = everyOnce && (t == 1);
        check("each block is owned by one slice", everyOnce, nblocks);
        check("slice sizes differ by at most one", longest - shortest <= 1, nblocks);
    }
    // The span, as a number: eight slices instead of a wave's 64 lanes.
    check("4096 blocks: 512 per lane, one row", PG_WG_SPAN(4096) == 512);
    check("4096 blocks: 64 per wave lane, eight rows", PG_TILE_SPAN(4096) == 64);
}

void check_tile_against_reference(int nblocks) {
    const int rows = PG_WG_ROWS;
    std::vector<std::vector<piBlockQ4_0>> row_store(static_cast<size_t>(rows));
    std::vector<const piBlockQ4_0*>       row_ptrs(static_cast<size_t>(rows));
    for(int r = 0; r < rows; ++r) {
        row_store[static_cast<size_t>(r)].resize(static_cast<size_t>(nblocks));
        for(int b = 0; b < nblocks; ++b) row_store[static_cast<size_t>(r)][static_cast<size_t>(b)] = randomWeight();
        row_ptrs[static_cast<size_t>(r)] = row_store[static_cast<size_t>(r)].data();
    }
    std::vector<piBlockQ8_0> act(static_cast<size_t>(nblocks));
    for(auto& a : act) a = randomAct();

    std::vector<float> out(static_cast<size_t>(rows), 0.0f);
    piWgTileHostQ4_0(row_ptrs.data(), act.data(), nblocks, out.data());
    // 1e-4, not 1e-5: a 513-block row accumulates 513 contributions in fp32 and then sums eight
    // partials, so the rounding is the accumulation's, not the tile's. The eight-row tile's own check
    // uses 1e-5 for rows an order of magnitude shorter; the tolerance tracks the row length.
    for(int r = 0; r < rows; ++r)
        checkClose("the workgroup tile equals the reference GEMM", out[static_cast<size_t>(r)],
                   refRowQ4(row_store[static_cast<size_t>(r)].data(), act, nblocks), 1e-4);

    // The staged path: the same numbers out of a single stage read by all four waves.
    std::vector<uint32_t> bytes(static_cast<size_t>(nblocks) * PG_ACT_STRIDE, 0u);
    std::vector<float>    scales(static_cast<size_t>(nblocks), 0.0f);
    std::vector<float>    staged(static_cast<size_t>(rows), 0.0f);
    piWgTileHostStagedQ4_0(row_ptrs.data(), act.data(), nblocks, bytes.data(), scales.data(), staged.data());
    for(int r = 0; r < rows; ++r)
        checkClose("the staged tile equals the staging-free tile", staged[static_cast<size_t>(r)],
                   out[static_cast<size_t>(r)], 1e-4);

    // ... and the repacked layout, which must agree with the on-disk one element for element.
    std::vector<std::vector<piBlockI4_32>> i4_store(static_cast<size_t>(rows));
    std::vector<const piBlockI4_32*>       i4_ptrs(static_cast<size_t>(rows));
    for(int r = 0; r < rows; ++r) {
        i4_store[static_cast<size_t>(r)].resize(static_cast<size_t>(nblocks));
        for(int b = 0; b < nblocks; ++b) i4_store[static_cast<size_t>(r)][static_cast<size_t>(b)] = randomI4Weight();
        i4_ptrs[static_cast<size_t>(r)] = i4_store[static_cast<size_t>(r)].data();
    }
    std::vector<float> i4out(static_cast<size_t>(rows), 0.0f);
    piWgTileHostI4_32(i4_ptrs.data(), act.data(), nblocks, i4out.data());
    for(int r = 0; r < rows; ++r)
        checkClose("the I4_32 tile equals the reference GEMM", i4out[static_cast<size_t>(r)],
                   refRowI4_32(i4_store[static_cast<size_t>(r)].data(), act, nblocks), 1e-4);
}

/// The mutation that matters: if a wave summed a row it does not own, the four-partial sum would be
/// wrong for two rows and right for the rest. Shifting one row by hand is how that is shown to be
/// detectable rather than assumed to be.
void check_a_shifted_row_is_wrong(int nblocks) {
    const int rows = PG_WG_ROWS;
    std::vector<piBlockQ4_0> flat(static_cast<size_t>(rows) * static_cast<size_t>(nblocks));
    std::vector<const piBlockQ4_0*> row_ptrs(static_cast<size_t>(rows));
    for(int r = 0; r < rows; ++r) {
        for(int b = 0; b < nblocks; ++b) flat[static_cast<size_t>(r) * nblocks + b] = randomWeight();
        row_ptrs[static_cast<size_t>(r)] = &flat[static_cast<size_t>(r) * nblocks];
    }
    std::vector<piBlockQ8_0> act(static_cast<size_t>(nblocks));
    for(auto& a : act) a = randomAct();

    std::vector<float> out(static_cast<size_t>(rows), 0.0f);
    piWgTileHostQ4_0(row_ptrs.data(), act.data(), nblocks, out.data());

    // Swap two rows in the table the tile reads: every row's answer must move.
    std::swap(row_ptrs[3], row_ptrs[4]);
    std::vector<float> shifted(static_cast<size_t>(rows), 0.0f);
    piWgTileHostQ4_0(row_ptrs.data(), act.data(), nblocks, shifted.data());
    check("swapping two rows changes those rows' answers",
          shifted[3] != out[3] && shifted[4] != out[4]);
    check("and leaves the others alone", shifted[0] == out[0] && shifted[31] == out[31]);
}

void check_lds_budget() {
    // 4096 blocks, the length at which this tile is worth having: 144 kB of staged activations is
    // more than the 64 kB a CU has, so the tile is only usable when the row fits. Stated as a
    // number, because a kernel that asks for more LDS than exists fails to launch -- and it fails
    // at launch time on the target machine, which is the GPU session this check exists to save.
    check("a 512-block row fits a workgroup's LDS", piWgLdsBytes(512) < 65536, piWgLdsBytes(512));
    check("a 4096-block row does not", piWgLdsBytes(4096) > 65536, piWgLdsBytes(4096));
    // The staging-free tile has no such limit: it reads the activations from global, so the check
    // that the two paths agree is what lets a caller choose by length.
}

}  // namespace

int main() {
    check_geometry();
    check_split_covers_the_row();
    check_tile_against_reference(1);
    check_tile_against_reference(7);
    check_tile_against_reference(64);
    check_tile_against_reference(513);
    check_a_shifted_row_is_wrong(64);
    check_lds_budget();

    if(failures != 0) {
        std::printf("%d/%d checks FAILED\n", failures, checks);
        return 1;
    }
    std::printf("PASSED: %d checks, 0 failures\n", checks);
    return 0;
}
