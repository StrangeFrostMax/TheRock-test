// The tile that spans waves: thirty-two rows per workgroup, one accumulator per lane, one
// activation stage shared by four waves.
//
// What `polaris_tile.hpp` left open
// --------------------------------
// That file ends with a tile that lives inside one wave -- eight rows, eight accumulators per lane,
// the block range split across the wave's 64 lanes -- and says the next step is "staging a column of
// activations through LDS so several waves share it across a wider tile". `docs/polaris-int.md`
// records the same gap from the other side: "neither is a workgroup-wide reduction for a tile that
// spans waves".
//
// This file is that step, and the shape it takes was decided by arithmetic rather than by taste.
//
// The two ways to put 32 rows in a workgroup
// ------------------------------------------
// A workgroup here is four waves: 256 lanes. There are two things a lane can vary over, and only one
// of them produces a tile that spans waves:
//
//   * **Rows inside a lane** (what `polaris_tile.hpp` does, widened): a lane keeps 8 accumulators and
//     the wave's 64 lanes split the block range. Four such waves would be four *independent* tiles
//     of 8 rows, sharing nothing but an LDS stage; no sum would ever cross a wave, so there is no
//     workgroup-wide reduction to write.
//   * **Rows across lanes** (this file): `wg_lane -> (slice, row) = (wg_lane / 32, wg_lane % 32)`, so
//     each row is covered by eight lanes -- two in each of the four waves. Then a row's total is a
//     sum of four wave partials, which is a reduction that spans waves, and that is the thing that
//     did not exist.
//
// The second is what is here. The trade it makes is exact and can be stated in instruction counts:
//
//   * **One accumulator per lane instead of eight.** The work per lane is identical -- a lane covers
//     `ceil(nblocks / 8)` blocks for one row, where the eight-row tile covered `ceil(nblocks / 64)`
//     blocks for eight rows -- so the span is the same and the register footprint is 1 float instead
//     of 8. On a part whose occupancy is set by VGPRs, that is the whole reason to prefer it.
//   * **An activation stage read by four waves instead of one.** `piStageActivationsQ8_0` runs once
//     per workgroup rather than once per wave: four times fewer global reads of the row.
//   * **A cross-wave reduction that costs four adds per row**, plus one barrier, and a workgroup
//     granularity of 256 threads rather than a wave's 64 -- so a row count that is not a multiple of
//     32 leaves a partial workgroup, where the per-wave tile would have launched a wave of four rows
//     and got on with it.
//
// What is *not* claimed: that any of that is faster. The last two bullets are in different units --
// registers and barriers -- and only a GPU can price them against each other. What this file does is
// make both countable instead of hypothetical, which is what a host build can do.
//
// Why this is written when the header said it could not be
// -------------------------------------------------------
// `polaris_tile.hpp` said the next step "is device-only code that no host check can reach". That was
// true of the barrier and false of the algorithm: where a lane's blocks begin, which row a lane
// serves, how eight partials become one, and what the staged layout costs in bank conflicts are all
// integer arithmetic, and integer arithmetic runs on the host. Only the *cost* of the barrier needs
// silicon. So the algorithm is here, executed row by row in `tests/polaris_wgtile_check.cpp`, and the
// sentence is corrected at the place it was wrong.

#ifndef ROCMLITE_POLARIS_WGTILE_HPP
#define ROCMLITE_POLARIS_WGTILE_HPP

#include <cstdint>

#include "polaris_tile.hpp"
#include "polaris_lds.hpp"

namespace rocmlite {

/// Waves per workgroup. Four keeps the workgroup at 256 threads: two workgroups stay resident per CU
/// on a part with 2560 threads (`docs/gcn4.md`), and four is the smallest count whose cross-wave
/// reduction is amortised by the stage it shares.
constexpr int PG_WG_WAVES = 4;

/// Lanes in a workgroup: everything the tile's rows and slices are drawn from.
constexpr int PG_WG_LANES = PG_WG_WAVES * PG_WAVE;

/// Rows in a workgroup tile. Chosen equal to the lane count over the slice count so that one lane
/// serves exactly one row -- see `PG_WG_SLICES`.
constexpr int PG_WG_ROWS = 32;

/// Lanes covering one row: `256 / 32`. Two of them sit in each wave, which is what makes the
/// reduction cross waves at all.
constexpr int PG_WG_SLICES = PG_WG_LANES / PG_WG_ROWS;

static_assert(PG_WG_LANES == 256, "four wave64s");
static_assert(PG_WG_SLICES == 8, "eight lanes per row");
static_assert(PG_WG_SLICES % PG_WG_WAVES == 0, "the slices divide evenly across the waves");

/// Slices per wave: eight slices over four waves, so each wave holds two lanes of every row.
constexpr int PG_WG_SLICES_PER_WAVE = PG_WG_SLICES / PG_WG_WAVES;

/// The row a workgroup lane serves: `wg_lane % PG_WG_ROWS`.
constexpr int piWgRowOfLane(int wg_lane) { return wg_lane % PG_WG_ROWS; }

/// The slice of that row the lane covers: `wg_lane / PG_WG_ROWS`.
constexpr int piWgSliceOfLane(int wg_lane) { return wg_lane / PG_WG_ROWS; }

/// The wave a slice lives in. Slices `0..1` are wave 0, `2..3` wave 1, and so on -- so a lane's
/// wave is a function of its slice and the pair inside a wave are `lane ^ 32`, which is the LDS
/// exchange `piWgWavePair` performs.
constexpr int piWgWaveOfSlice(int slice) { return slice / PG_WG_SLICES_PER_WAVE; }

static_assert(piWgRowOfLane(0) == 0 && piWgSliceOfLane(0) == 0, "lane 0 is row 0, slice 0");
static_assert(piWgRowOfLane(255) == 31 && piWgSliceOfLane(255) == 7, "lane 255 is row 31, slice 7");
static_assert(piWgWaveOfSlice(0) == 0 && piWgWaveOfSlice(7) == 3, "the last slice is in the last wave");

/// The half-open block range slice `slice` owns: the row cut into `PG_WG_SLICES` even chunks.
/// `base`/`rem` rather than `slice * n / 8`, because those two differ by a gap when it does not divide.
inline void piWgSliceRange(int nblocks, int slice, int& begin, int& end)
{
    const int base = nblocks / PG_WG_SLICES;
    const int rem  = nblocks % PG_WG_SLICES;
    begin          = slice * base + (slice < rem ? slice : rem);
    end            = begin + base + (slice < rem ? 1 : 0);
}

/// One lane's partial for its row, over its slice. One float, one row: the register argument.
ROCMLITE_PG_DEVICE float piWgTileLaneQ4_0(const piBlockQ4_0* const* rows, const piBlockQ8_0* act,
                                          int nblocks, int wg_lane)
{
    const piBlockQ4_0* row = rows[piWgRowOfLane(wg_lane)];
    int                begin = 0, end = 0;
    piWgSliceRange(nblocks, piWgSliceOfLane(wg_lane), begin, end);

    float acc = 0.0f;
    for(int b = begin; b < end; ++b)
        acc += pgHalfToFloat(row[b].d) * pgHalfToFloat(act[b].d)
               * static_cast<float>(piDotBlockQ4_0Q8_0(row[b], act[b]));
    return acc;
}

/// The repacked layout: the same lane, the same slice, four wide integer forms per block.
ROCMLITE_PG_DEVICE float piWgTileLaneI4_32(const piBlockI4_32* const* rows, const piBlockQ8_0* act,
                                           int nblocks, int wg_lane)
{
    const piBlockI4_32* row = rows[piWgRowOfLane(wg_lane)];
    int                 begin = 0, end = 0;
    piWgSliceRange(nblocks, piWgSliceOfLane(wg_lane), begin, end);

    float acc = 0.0f;
    for(int b = begin; b < end; ++b)
        acc += pgHalfToFloat(row[b].d) * pgHalfToFloat(act[b].d)
               * static_cast<float>(piDotBlockI4_32Q8_0(row[b], act[b]));
    return acc;
}

/// The same lane, reading the workgroup's single stage instead of global memory.
ROCMLITE_PG_DEVICE float piWgTileLaneStagedQ4_0(const uint32_t* bytes, const float* scales, int stride,
                                                int nblocks, const piBlockQ4_0* const* rows,
                                                int wg_lane)
{
    const piBlockQ4_0* row = rows[piWgRowOfLane(wg_lane)];
    int                begin = 0, end = 0;
    piWgSliceRange(nblocks, piWgSliceOfLane(wg_lane), begin, end);

    float acc = 0.0f;
    for(int b = begin; b < end; ++b)
        acc += pgHalfToFloat(row[b].d) * scales[b]
               * static_cast<float>(piStagedBlockDotQ4_0(bytes, b, stride, row[b]));
    return acc;
}

/// The intra-wave step: the two lanes covering a row inside one wave combine, through LDS. Lanes
/// `[0, 32)` and `[32, 64)` of a wave are the two slices, so the partner is `lane ^ 32` and the
/// lower one keeps the sum. One barrier, one add -- and it is here rather than folded into the
/// cross-wave pass because the pair is *within* a wave, where the hardware exchanges for free.
ROCMLITE_PG_DEVICE float piWgWavePair(float acc, float* scratch, int lane)
{
    if(scratch == nullptr)
        return acc;
    scratch[lane] = acc;
    ROCMLITE_PG_BARRIER();
    if((lane & 32) == 0)
        acc += scratch[lane + 32];
    return acc;
}

/// The host model of that step: both lanes of every pair, in the order the device runs them.
inline void piWgWavePairWave(const float* partials, float out[PG_WG_ROWS])
{
    for(int lane = 0; lane < PG_WG_ROWS; ++lane)
        out[lane] = partials[lane] + partials[lane + 32];
}

/// The cross-wave reduction, which is the part `docs/polaris-int.md` said did not exist.
///
/// `partials[w][row]` is wave `w`'s pair-sum for `row`. Wave 0 does the rest: lanes `[0, 32)` each
/// own one row and add the four wave partials for it -- three adds and one barrier per row, against
/// the eight-lane split that made the row short in the first place.
inline void piWgReduceRows(const float partials[PG_WG_WAVES][PG_WG_ROWS], int lane, float* out)
{
    if(out == nullptr || lane >= PG_WG_ROWS)
        return;
    float sum = partials[0][lane];
    for(int w = 1; w < PG_WG_WAVES; ++w)
        sum += partials[w][lane];
    out[lane] = sum;
}

/// The host model of the cross-wave pass: all 32 lanes of wave 0, through the same function.
inline void piWgReduceRowsHost(const float partials[PG_WG_WAVES][PG_WG_ROWS], float out[PG_WG_ROWS])
{
    for(int lane = 0; lane < PG_WG_ROWS; ++lane)
        piWgReduceRows(partials, lane, out);
}

/// The whole tile on the host: 256 lanes of one-accumulator partials, the four intra-wave pairs,
/// the cross-wave sum. This is what `tests/polaris_wgtile_check.cpp` runs against a double GEMM.
inline void piWgTileHostQ4_0(const piBlockQ4_0* const* rows, const piBlockQ8_0* act, int nblocks,
                             float out[PG_WG_ROWS])
{
    float partials[PG_WG_WAVES][PG_WG_ROWS] = {};
    for(int wave = 0; wave < PG_WG_WAVES; ++wave)
    {
        float lane_partials[PG_WAVE];
        for(int lane = 0; lane < PG_WAVE; ++lane)
            lane_partials[lane] = piWgTileLaneQ4_0(rows, act, nblocks, wave * PG_WAVE + lane);
        float paired[PG_WG_ROWS];
        piWgWavePairWave(lane_partials, paired);
        for(int r = 0; r < PG_WG_ROWS; ++r)
            partials[wave][r] = paired[r];
    }
    piWgReduceRowsHost(partials, out);
}

inline void piWgTileHostI4_32(const piBlockI4_32* const* rows, const piBlockQ8_0* act, int nblocks,
                              float out[PG_WG_ROWS])
{
    float partials[PG_WG_WAVES][PG_WG_ROWS] = {};
    for(int wave = 0; wave < PG_WG_WAVES; ++wave)
    {
        float lane_partials[PG_WAVE];
        for(int lane = 0; lane < PG_WAVE; ++lane)
            lane_partials[lane] = piWgTileLaneI4_32(rows, act, nblocks, wave * PG_WAVE + lane);
        float paired[PG_WG_ROWS];
        piWgWavePairWave(lane_partials, paired);
        for(int r = 0; r < PG_WG_ROWS; ++r)
            partials[wave][r] = paired[r];
    }
    piWgReduceRowsHost(partials, out);
}

/// The staged variant on the host: one `piStageActivationsQ8_0` for the whole workgroup, then every
/// lane reads the stage.
inline void piWgTileHostStagedQ4_0(const piBlockQ4_0* const* rows, const piBlockQ8_0* act,
                                   int nblocks, uint32_t* bytes, float* scales,
                                   float out[PG_WG_ROWS])
{
    piStageActivationsQ8_0(act, nblocks, bytes, PG_ACT_STRIDE, scales);

    float partials[PG_WG_WAVES][PG_WG_ROWS] = {};
    for(int wave = 0; wave < PG_WG_WAVES; ++wave)
    {
        float lane_partials[PG_WAVE];
        for(int lane = 0; lane < PG_WAVE; ++lane)
            lane_partials[lane] = piWgTileLaneStagedQ4_0(bytes, scales, PG_ACT_STRIDE, nblocks, rows,
                                                        wave * PG_WAVE + lane);
        float paired[PG_WG_ROWS];
        piWgWavePairWave(lane_partials, paired);
        for(int r = 0; r < PG_WG_ROWS; ++r)
            partials[wave][r] = paired[r];
    }
    piWgReduceRowsHost(partials, out);
}

/// What the workgroup tile costs and buys, in the units published here.
///
///                              eight-row tile (per wave)   workgroup tile (this file)
///   rows per scheduling unit  8                           32
///   accumulators per lane     8                           1
///   blocks per lane           ceil(nblocks / 64)          ceil(nblocks / 8)
///   work per lane             same: 8 rows x n/64          same: 1 row x n/8
///   activation staging        once per wave                once per workgroup (4x fewer reads)
///   reductions per row        one 64-lane tree            one 2-lane exchange + 3 adds
///   barrier count per row     6 (the tree)                 2 (pair, then the cross-wave pass)
///   LDS                       nblocks*9 dwords + 64 floats nblocks*9 dwords + 128 floats
///   tail                      a wave of <= 8 rows          a workgroup of <= 32 rows
///
/// The work per lane is identical, which is the point: this is not a faster tile, it is the same tile
/// with its registers traded for a wider scheduling unit and a shared stage. The tail line is the
/// cost. A 36-row layer is two workgroups -- the second four rows full and 28 empty -- where the
/// per-wave tile would have launched four full waves and a fifth of four rows. Neither number is a
/// time and neither is measured.
constexpr int PG_WG_SPAN(int nblocks) { return nblocks / PG_WG_SLICES + (nblocks % PG_WG_SLICES != 0); }
constexpr int PG_TILE_SPAN(int nblocks)
{
    return nblocks / PG_WAVE + (nblocks % PG_WAVE != 0);
}

/// LDS the workgroup needs: the staged activation row, with the padding the staging already pays
/// for, plus the cross-wave partials.
///
/// No double-buffer parameter, unlike the convolution's `rllConvLdsBytes`: this kernel has one
/// stage per workgroup and reads it for the whole row, so a buffer count that is always 1 would only
/// be a place for a caller to be wrong.
inline int piWgLdsBytes(int nblocks)
{
    const int stage   = nblocks * PG_ACT_STRIDE * static_cast<int>(sizeof(uint32_t));
    const int scales  = nblocks * static_cast<int>(sizeof(float));
    const int partial = PG_WG_WAVES * PG_WG_ROWS * static_cast<int>(sizeof(float));
    return stage + scales + partial;
}

/// The bank behaviour of the cross-wave pass, modelled rather than asserted: the 32 lanes of wave 0
/// each read `partials[w][lane]` for four values of `w`, so with the row-major layout above each
/// read is 32 consecutive dwords -- conflict-free, and the reason the partials are laid out
/// row-major instead of wave-major.
inline int piWgPartialBanks(int pad_dwords)
{
    return piLdsConflictDegree(PG_WG_ROWS, 1, pad_dwords);
}

}  // namespace rocmlite

#endif  // ROCMLITE_POLARIS_WGTILE_HPP
