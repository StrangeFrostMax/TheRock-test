// The batched half of the 580's quantised kernels: eight output rows per wave, one activation read.
//
// Why a tile at all, when `polaris_gemv.hpp` already has a matvec
// -----------------------------------------------------------------
// A matvec re-reads the activation vector once per output row, which is free while the batch is
// one token and is *the* cost as soon as it is not. Eight rows per wave changes the ratio: the
// activation block is decoded once and multiplied against eight weight rows, so activation traffic
// drops by eight and weight traffic is unchanged -- which matters because the weights are the part
// that cannot be shared. On gfx803 (256 GB/s, 36 CUs) that is the difference between a prefill pass
// that streams the matrix once and one that streams it once per lane-quad.
//
// The nine accumulators (eight rows plus the activation fragment) are the register budget: eight
// floats plus the block under decode, comfortably inside a wave64 part's 256 VGPRs, which is why
// the tile is eight rows and not sixteen. Sixteen would double the arithmetic per activation read
// and halve the number of resident waves; the trade is unmeasured, and `docs/polaris-int.md`
// records it as such rather than picking a number and calling it tuned.
//
// What this is not
// ----------------
// It is not a tile that spans waves: the eight rows live inside one wave, and the wave's 64 lanes
// split the block range between them. A wider tile -- several waves sharing one staged activation
// row -- is in `polaris_wgtile.hpp`, and the sentence that used to stand here ("device-only code
// that no host check can reach") was wrong in a way worth recording: the *barrier* is device-only,
// the *algorithm* is not. Where a lane's blocks begin, which row it serves, how eight partials
// become one, and what the staged layout costs in bank conflicts are all integer arithmetic, and
// `tests/polaris_wgtile_check.cpp` runs all of it against a double GEMM. Only the barrier's cost
// needs silicon, and that is a measurement rather than a correctness question.
//
// Every function below is plain C++ on the host and is checked against a double reference GEMM and
// against the matvec (`tests/polaris_tile_check.cpp`).

#ifndef ROCMLITE_POLARIS_TILE_HPP
#define ROCMLITE_POLARIS_TILE_HPP

#include <cstdint>

#include "polaris_gemv.hpp"
#include "polaris_lds.hpp"

namespace rocmlite {

/// Output rows computed by one wave. Eight accumulators per lane plus the activation block under
/// decode is the register budget that keeps two waves resident per CU on a part with 256 VGPRs.
constexpr int PG_ROWS = 8;

/// Lane `lane`'s share of an eight-row tile, from the on-disk q4_0 layout.
///
/// The activation block is fetched once per block and used eight times. That single line is the
/// whole point of the tile, and `tests/test_polaris.py` checks the source for it: a "tile" whose
/// inner loop re-reads the activation is a matvec with extra steps, and it would still pass every
/// numerical check.
ROCMLITE_PG_DEVICE void piGemmTileLaneQ4_0(const piBlockQ4_0* const* rows, const piBlockQ8_0* act,
                                          int nblocks, int lane, float acc[PG_ROWS])
{
    for(int b = lane; b < nblocks; b += PG_WAVE)
    {
        const piBlockQ8_0 a  = act[b];                 // one read, eight uses
        const float       da = pgHalfToFloat(a.d);
        for(int r = 0; r < PG_ROWS; ++r)
        {
            acc[r] += pgHalfToFloat(rows[r][b].d) * da
                      * static_cast<float>(piDotBlockQ4_0Q8_0(rows[r][b], a));
        }
    }
}

/// The same tile from the repacked layout, where a block dot is four `pi_dot_i4x8_i8x8` and no
/// unpacking happens inside the row loop at all.
ROCMLITE_PG_DEVICE void piGemmTileLaneI4_32(const piBlockI4_32* const* rows, const piBlockQ8_0* act,
                                            int nblocks, int lane, float acc[PG_ROWS])
{
    for(int b = lane; b < nblocks; b += PG_WAVE)
    {
        const piBlockQ8_0 a  = act[b];
        const float       da = pgHalfToFloat(a.d);
        for(int r = 0; r < PG_ROWS; ++r)
        {
            acc[r] += pgHalfToFloat(rows[r][b].d) * da
                      * static_cast<float>(piDotBlockI4_32Q8_0(rows[r][b], a));
        }
    }
}

/// The tile with the activation row staged in LDS: one workgroup reads it once, every wave in the
/// workgroup reads it from there. Same eight rows, same arithmetic -- `piStagedBlockDotQ4_0`
/// instead of `piDotBlockQ4_0Q8_0` -- and `tests/polaris_lds_check.cpp` asserts the staged tile
/// produces the same numbers as the global one.
ROCMLITE_PG_DEVICE void piGemmTileLaneStagedQ4_0(const uint32_t* bytes, const float* scales,
                                                int stride, int nblocks,
                                                const piBlockQ4_0* const* rows, int lane,
                                                float acc[PG_ROWS])
{
    for(int b = lane; b < nblocks; b += PG_WAVE)
    {
        const float da = scales[b];
        for(int r = 0; r < PG_ROWS; ++r)
        {
            acc[r] += pgHalfToFloat(rows[r][b].d) * da
                      * static_cast<float>(piStagedBlockDotQ4_0(bytes, b, stride, rows[r][b]));
        }
    }
}

/// One wave's tile: the lane partials and the reduction, eight times over. On the device every
/// lane ends with all eight totals and lane 0 stores them; on the host the LDS tree is a
/// pass-through, so the caller sums the lanes -- exactly as `piGemvRowQ4_0` documents.
///
/// `scratch` must hold `PG_WAVE * PG_ROWS` floats: each row's reduction uses its own 64-float
/// slice, because the tree writes the slice before it reads it.
ROCMLITE_PG_DEVICE void piGemmTileQ4_0(const piBlockQ4_0* const* rows, const piBlockQ8_0* act,
                                       int nblocks, int lane, float* scratch, float out[PG_ROWS])
{
    float acc[PG_ROWS];
    for(int r = 0; r < PG_ROWS; ++r)
        acc[r] = 0.0f;
    piGemmTileLaneQ4_0(rows, act, nblocks, lane, acc);
    for(int r = 0; r < PG_ROWS; ++r)
        out[r] = piWaveReduceLds(acc[r], scratch ? scratch + r * PG_WAVE : nullptr, lane);
}

ROCMLITE_PG_DEVICE void piGemmTileI4_32(const piBlockI4_32* const* rows, const piBlockQ8_0* act,
                                        int nblocks, int lane, float* scratch, float out[PG_ROWS])
{
    float acc[PG_ROWS];
    for(int r = 0; r < PG_ROWS; ++r)
        acc[r] = 0.0f;
    piGemmTileLaneI4_32(rows, act, nblocks, lane, acc);
    for(int r = 0; r < PG_ROWS; ++r)
        out[r] = piWaveReduceLds(acc[r], scratch ? scratch + r * PG_WAVE : nullptr, lane);
}

ROCMLITE_PG_DEVICE void piGemmTileStagedQ4_0(const uint32_t* bytes, const float* scales, int stride,
                                             int nblocks, const piBlockQ4_0* const* rows, int lane,
                                             float* scratch, float out[PG_ROWS])
{
    float acc[PG_ROWS];
    for(int r = 0; r < PG_ROWS; ++r)
        acc[r] = 0.0f;
    piGemmTileLaneStagedQ4_0(bytes, scales, stride, nblocks, rows, lane, acc);
    for(int r = 0; r < PG_ROWS; ++r)
        out[r] = piWaveReduceLds(acc[r], scratch ? scratch + r * PG_WAVE : nullptr, lane);
}

/// Everything above assumes the row pointers point at `nblocks` blocks each and that the activation
/// row is at least as long; the launcher's job, stated here because a kernel that checks it would
/// spend a branch per block on a path where the caller already knows.
constexpr int PG_TILE_SCRATCH_FLOATS = PG_WAVE * PG_ROWS;

}  // namespace rocmlite

#endif  // ROCMLITE_POLARIS_TILE_HPP
