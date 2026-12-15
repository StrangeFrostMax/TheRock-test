// The 6700 XT's quantised matvec: wave32, and the ONE rung gfx803 does not have.
//
// `polaris_gemv.hpp` is the 580's matvec and is written for `PG_WAVE` = 64 lanes. It compiles and
// produces right numbers on a wave32 part -- the arithmetic does not care -- but it wastes half of
// every wave, and `docs/navi22.md` used to list "a wave32 matvec" as absent. This is that file.
//
// Three things are actually different, and only the first is about the width
// ---------------------------------------------------------------------------
//  1. Mapping. 32 lanes per row, so a lane takes twice as many blocks as before, and the LDS
//     reduction is five halvings instead of six. Both are parameterised here rather than copied
//     from the 64-lane file, and the reduction is *executed* on the host lane by lane
//     (`tests/navi_gemv_check.cpp`), not asserted.
//  2. Block order. With 32 lanes and a 64-lane-strided mapping, neighbouring lanes read 18-byte
//     blocks 576 bytes apart; with a contiguous-chunk mapping they read blocks 18 bytes apart, so
//     one 128-byte L2 sector serves about seven lanes instead of one. Both mappings are
//     implemented -- `piNavLaneBlocksStrided` and `piNavLaneRange` -- because the difference is an
//     argument about *which* memory a wave touches, not a measurement, and this repository does
//     not publish throughput claims. They agree exactly on every integer dot and within a stated
//     float tolerance overall, which is what the check asserts.
//  3. The int4 activation rung. This is the part with no gfx803 counterpart at all: gfx803 has no
//     instruction that multiplies two 4-bit fields, so `pi_dot_i4x8` there is eight `v_mad_i32_i24`
//     after an unpack. gfx1031 has `v_dot8_i32_i4` -- eight 4-bit products in one instruction --
//     which is what `pi_dot_i4x8` lowers to. So on the 6700 XT a 4-bit-weight x 4-bit-activation
//     block is four instructions instead of thirty-two multiplies, and this file offers that rung.
//
// The cost of the int4 rung, stated rather than discovered
// -------------------------------------------------------
// Quantising the *activation* to four bits is a real loss: 15 levels against 255. The error is
// bounded and the bound is checked, not claimed: with activations rounded to the nearest multiple
// of a shared step `d`, each element is off by at most `d/2`, so a block dot is off by at most
// `(d/2) * sum |w_i|`. `piNavBlockErrorBoundI4` computes that bound from the stored weights and
// scale, `tests/navi_gemv_check.cpp` asserts the actual error is inside it for every block of
// every case, and `piNavRungCost` states the trade in the only units this repository publishes --
// instructions and quantisation steps, never time.
//
// What is verified, and what is not
// ---------------------------------
// Everything in this file is plain C++ and runs on the host: the mappings, the reduction tree (lane
// by lane, through the same step function the device uses), the int4 quantiser, the error bound,
// and the row result against a double reference. The device-side barrier is one intrinsic and is
// checked for presence, not for semantics -- the same boundary `polaris_gemv.hpp` states.
//
// Nothing here has been through hipcc or a GPU, and nothing here is timed.

#ifndef ROCMLITE_NAVI_GEMV_HPP
#define ROCMLITE_NAVI_GEMV_HPP

#include <cstdint>

#include "packed_int.hpp"
#include "polaris_gemv.hpp"   // the block formats, the fp16 codec, the quantiser, SiLU

namespace rocmlite {

/// Compiles as plain C++ on the host and as device code inside HIP, exactly like the 580's file.
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define ROCMLITE_NAV_DEVICE __device__ __forceinline__
#else
#define ROCMLITE_NAV_DEVICE inline
#endif

/// gfx1031 is wave32. Stated once, because every mapping and every reduction below depends on it.
constexpr int NAV_WAVE = 32;

// --------------------------------------------------------------------------- lane mapping

/// Blocks `lane, lane + 32, ...` -- the mapping the 64-lane file uses, narrowed. Kept because it is
/// what a straight port produces, and because the check compares against it.
ROCMLITE_NAV_DEVICE int piNavLaneBlocksStrided(int nblocks, int lane)
{
    return nblocks <= lane ? 0 : (nblocks - lane + NAV_WAVE - 1) / NAV_WAVE;
}

/// The half-open block range `[begin, end)` lane `lane` owns under the contiguous mapping: the row
/// is cut into 32 chunks as evenly as it divides, and lane `l` takes chunk `l`.
///
/// `begin = l*n/32 + min(l, n%32)` and `end = begin + n/32 + (l < n%32)` -- the standard even
/// split, written out so that the sizes differ by at most one and every lane's chunk is non-empty
/// while `nblocks >= 32`.
ROCMLITE_NAV_DEVICE void piNavLaneRange(int nblocks, int lane, int& begin, int& end)
{
    const int base = nblocks / NAV_WAVE;
    const int rem  = nblocks % NAV_WAVE;
    begin          = lane * base + (lane < rem ? lane : rem);
    end            = begin + base + (lane < rem ? 1 : 0);
}

// --------------------------------------------------------------------------- block dots

/// One 32-element block, int4 weights against int8 activations: the same four
/// `pi_dot_i4x8_i8x8_best` calls the 580 makes, so the integer result is identical on both cards
/// and `packed_int_check.cpp` is the proof of that. On gfx1031 each of the four becomes a widening
/// plus two `v_dot4_i32_i8`; on gfx803 each is eight `v_mad_i32_i24`.
ROCMLITE_NAV_DEVICE int piNavDotBlockI4_32Q8_0(const piBlockI4_32& w, const piBlockQ8_0& a)
{
    int acc = 0;
    for(int j = 0; j < 4; ++j)
        acc = pi_dot_i4x8_i8x8_best(w.qs[j], pgLoad32(a.qs + 8 * j), pgLoad32(a.qs + 8 * j + 4),
                                    acc);
    return acc;
}

/// One 32-element block, int4 weights against int4 activations: four `pi_dot_i4x8`, i.e. 32
/// products. This is the rung no gfx803 code path has -- there, each `pi_dot_i4x8` is an unpack of
/// sixteen nibbles plus eight `v_mad_i32_i24`.
ROCMLITE_NAV_DEVICE int piNavDotBlockI4_32I4_32(const piBlockI4_32& w, const piBlockI4_32& a)
{
    int acc = 0;
    for(int j = 0; j < 4; ++j)
        acc = pi_dot_i4x8(w.qs[j], a.qs[j], acc);
    return acc;
}

// --------------------------------------------------------------------------- int4 activations

/// Quantise one block of fp32 activations into the same 4-bit layout the weights use: a shared
/// fp16 scale `d = max|x| / 7`, rounded to the nearest store-able half, and two's-complement
/// nibbles -- `piBlockI4_32`'s contract, which is *not* ggml's `block_q4_0` bias-by-8 convention.
/// The difference is invisible in a round trip and wrong by 8 per element in every dot, so the
/// check decodes the stored nibbles the way `pi_unpack_i4x8` does and compares against the input.
///
/// Seven is the largest magnitude a 4-bit two's-complement field holds (-8..7), so `amax/7` is the
/// step that keeps every quantised value inside the field; using 8 would make -8 reachable and +7
/// clamp in a way that is asymmetric about zero.
///
/// Returns the scale it stored, in the same "the stored value is what the inverse uses" discipline
/// as the int8 quantiser: the rounding of `d` to fp16 is applied *before* the division.
ROCMLITE_NAV_DEVICE float piNavQuantiseActivationsQ4_0(const float* x, piBlockI4_32* out)
{
    float amax = 0.0f;
    for(int i = 0; i < PG_QK; ++i)
    {
        const float a = x[i] < 0.0f ? -x[i] : x[i];
        amax          = a > amax ? a : amax;
    }
    for(int w = 0; w < 4; ++w)
        out->qs[w] = 0u;
    if(amax == 0.0f)
    {
        out->d = pgFloatToHalf(0.0f);
        return 0.0f;
    }
    out->d            = pgFloatToHalf(amax / 7.0f);
    const float d     = pgHalfToFloat(out->d);
    const float inv   = 1.0f / d;
    for(int i = 0; i < PG_QK; ++i)
    {
        const float v = x[i] * inv;
        int         q = static_cast<int>(v < 0.0f ? v - 0.5f : v + 0.5f);
        q             = q > 7 ? 7 : (q < -8 ? -8 : q);
        // Into the field: two's complement, which is how `pi_unpack_i4x8` reads it and how the
        // weights are stored by the repack. Not the disk format's bias-by-8.
        const unsigned field = static_cast<unsigned>(q) & 0xFu;
        out->qs[i / 8] |= field << (4 * (i % 8));
    }
    return d;
}

/// Quantise `n` fp32 activations, `n` a multiple of 32.
ROCMLITE_NAV_DEVICE void piNavQuantiseRowQ4_0(const float* x, piBlockI4_32* out, int n)
{
    for(int b = 0; b < n / PG_QK; ++b)
        piNavQuantiseActivationsQ4_0(x + b * PG_QK, out + b);
}

/// The most a 32-element int4-activation block dot can be wrong by: `(d_a / 2) * sum |w_i|`.
///
/// Why this bound and not a variance estimate: each activation is rounded to a multiple of `d_a`,
/// so its error is at most `d_a/2` in magnitude; the dot is a sum of `w_i * e_i`, so the error is
/// at most `(d_a/2) * sum |w_i|` by the triangle inequality, with no assumption about the
/// distribution of the errors. It is pessimistic for random data and exact for adversarial data,
/// which is the right side to be wrong on.
ROCMLITE_NAV_DEVICE double piNavBlockErrorBoundI4(const piBlockI4_32& w, const piBlockI4_32& a)
{
    double sumAbsW = 0.0;
    for(int j = 0; j < 4; ++j)
    {
        signed char wv[8];
        pi_unpack_i4x8(w.qs[j], wv);
        for(int i = 0; i < 8; ++i)
            sumAbsW += wv[i] < 0 ? -static_cast<double>(wv[i]) : static_cast<double>(wv[i]);
    }
    return 0.5 * static_cast<double>(pgHalfToFloat(a.d)) * sumAbsW;
}

// --------------------------------------------------------------------------- wave reduction

///: Five halvings for 32 lanes. The table is the one the device loop walks and the one the host
///: driver below walks; a magic 16 in the loop would let them disagree while both looked right.
constexpr int NAV_REDUCE_STEPS = 5;
constexpr int NAV_REDUCE_OFFSETS[NAV_REDUCE_STEPS] = {16, 8, 4, 2, 1};

static_assert(NAV_REDUCE_OFFSETS[0] == NAV_WAVE / 2, "the tree starts at half the wave");
static_assert(NAV_REDUCE_OFFSETS[NAV_REDUCE_STEPS - 1] == 1, "the tree ends at one lane");

/// The same step function the 64-lane file uses: lanes below `off` add their partner's partial.
/// Reusing it rather than writing a second one is the point -- there is one reduction semantics in
/// this repository, and the tree's *width* is what the wave size changes.
ROCMLITE_NAV_DEVICE void piNavReduceStepF(float* scratch, int lane, int off)
{
    if(lane < off)
        scratch[lane] += scratch[lane + off];
}

ROCMLITE_NAV_DEVICE void piNavReduceStepU(unsigned* scratch, int lane, int off)
{
    if(lane < off)
        scratch[lane] += scratch[lane + off];
}

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define ROCMLITE_NAV_BARRIER() __syncthreads()
#else
#define ROCMLITE_NAV_BARRIER() ((void)0)
#endif

/// The wave's reduction over LDS, five steps, with a barrier per step. `scratch` must hold at least
/// NAV_WAVE floats per wave in the workgroup; a null `scratch` means "I am one lane, give me the
/// partial", which is how the check drives the mapping without a wave.
ROCMLITE_NAV_DEVICE float piNavReduceLds(float acc, float* scratch, int lane)
{
    if(scratch == nullptr)
        return acc;
    scratch[lane] = acc;
    for(int k = 0; k < NAV_REDUCE_STEPS; ++k)
    {
        ROCMLITE_NAV_BARRIER();
        piNavReduceStepF(scratch, lane, NAV_REDUCE_OFFSETS[k]);
    }
    ROCMLITE_NAV_BARRIER();
    return scratch[0];
}

ROCMLITE_NAV_DEVICE unsigned piNavReduceLdsU(unsigned acc, unsigned* scratch, int lane)
{
    if(scratch == nullptr)
        return acc;
    scratch[lane] = acc;
    for(int k = 0; k < NAV_REDUCE_STEPS; ++k)
    {
        ROCMLITE_NAV_BARRIER();
        piNavReduceStepU(scratch, lane, NAV_REDUCE_OFFSETS[k]);
    }
    ROCMLITE_NAV_BARRIER();
    return scratch[0];
}

/// The same wave on the host: 32 lanes, every step, in the order the device runs them, calling the
/// same step function over the same offset table. Sequencing is a legal interleaving of the tree --
/// each step writes only lanes below `off` and reads only lanes at or above it -- so this is a
/// faithful model, not a second implementation. A *missing* barrier cannot be modelled this way,
/// which is why its presence is asserted from the source by `tests/test_polaris.py`.
ROCMLITE_NAV_DEVICE float piNavReduceWave(const float* partials)
{
    float scratch[NAV_WAVE];
    for(int lane = 0; lane < NAV_WAVE; ++lane)
        scratch[lane] = partials[lane];
    for(int k = 0; k < NAV_REDUCE_STEPS; ++k)
        for(int lane = 0; lane < NAV_WAVE; ++lane)
            piNavReduceStepF(scratch, lane, NAV_REDUCE_OFFSETS[k]);
    return scratch[0];
}

ROCMLITE_NAV_DEVICE unsigned piNavReduceWaveU(const unsigned* partials)
{
    unsigned scratch[NAV_WAVE];
    for(int lane = 0; lane < NAV_WAVE; ++lane)
        scratch[lane] = partials[lane];
    for(int k = 0; k < NAV_REDUCE_STEPS; ++k)
        for(int lane = 0; lane < NAV_WAVE; ++lane)
            piNavReduceStepU(scratch, lane, NAV_REDUCE_OFFSETS[k]);
    return scratch[0];
}

// --------------------------------------------------------------------------- per-lane work

/// Which mapping a lane uses. A template parameter rather than a runtime flag so that the device
/// build has one loop shape per kernel.
enum class NavMapping
{
    strided,
    contiguous,
};

/// Lane `lane`'s share of one output row in the int8-activation layout: blocks `[begin, end)` of
/// the row, each contributing `d_w * d_a * int_dot`, scaled into a float.
ROCMLITE_NAV_DEVICE float piNavGemvLaneI4_32(const piBlockI4_32* row, const piBlockQ8_0* act, int nblocks,
                                int lane, NavMapping mapping)
{
    int begin = 0, end = 0;
    if(mapping == NavMapping::strided)
        end = nblocks;
    else
        piNavLaneRange(nblocks, lane, begin, end);

    float acc = 0.0f;
    if(mapping == NavMapping::strided)
    {
        for(int b = lane; b < nblocks; b += NAV_WAVE)
            acc += pgHalfToFloat(row[b].d) * pgHalfToFloat(act[b].d)
                   * static_cast<float>(piNavDotBlockI4_32Q8_0(row[b], act[b]));
    }
    else
    {
        for(int b = begin; b < end; ++b)
            acc += pgHalfToFloat(row[b].d) * pgHalfToFloat(act[b].d)
                   * static_cast<float>(piNavDotBlockI4_32Q8_0(row[b], act[b]));
    }
    return acc;
}

/// The same row in the int4-activation rung: `d_w * d_a` times a four-instruction block dot.
ROCMLITE_NAV_DEVICE float piNavGemvLaneI4_32I4_32(const piBlockI4_32* row, const piBlockI4_32* act,
                                     int nblocks, int lane, NavMapping mapping)
{
    float acc = 0.0f;
    if(mapping == NavMapping::strided)
    {
        for(int b = lane; b < nblocks; b += NAV_WAVE)
            acc += pgHalfToFloat(row[b].d) * pgHalfToFloat(act[b].d)
                   * static_cast<float>(piNavDotBlockI4_32I4_32(row[b], act[b]));
    }
    else
    {
        int begin = 0, end = 0;
        piNavLaneRange(nblocks, lane, begin, end);
        for(int b = begin; b < end; ++b)
            acc += pgHalfToFloat(row[b].d) * pgHalfToFloat(act[b].d)
                   * static_cast<float>(piNavDotBlockI4_32I4_32(row[b], act[b]));
    }
    return acc;
}

/// One output row as the wave computes it. On the device every lane ends with the same value and
/// lane 0 stores it; on the host this returns the lane's reduced value, which the check compares
/// against the wave's.
ROCMLITE_NAV_DEVICE float piNavGemvRowI4_32(const piBlockI4_32* row, const piBlockQ8_0* act, int nblocks,
                               int lane, float* scratch, NavMapping mapping)
{
    return piNavReduceLds(piNavGemvLaneI4_32(row, act, nblocks, lane, mapping), scratch, lane);
}

ROCMLITE_NAV_DEVICE float piNavGemvRowI4_32I4_32(const piBlockI4_32* row, const piBlockI4_32* act, int nblocks,
                                    int lane, float* scratch, NavMapping mapping)
{
    return piNavReduceLds(piNavGemvLaneI4_32I4_32(row, act, nblocks, lane, mapping), scratch, lane);
}

/// The whole row on the host: 32 lanes' partials and the tree. This is what a launcher would get,
/// and what `tests/navi_gemv_check.cpp` compares against a double reference.
ROCMLITE_NAV_DEVICE float piNavGemvRowHost(const piBlockI4_32* row, const piBlockQ8_0* act, int nblocks,
                              NavMapping mapping)
{
    float partials[NAV_WAVE];
    for(int lane = 0; lane < NAV_WAVE; ++lane)
        partials[lane] = piNavGemvLaneI4_32(row, act, nblocks, lane, mapping);
    return piNavReduceWave(partials);
}

ROCMLITE_NAV_DEVICE float piNavGemvRowHostI4(const piBlockI4_32* row, const piBlockI4_32* act, int nblocks,
                                NavMapping mapping)
{
    float partials[NAV_WAVE];
    for(int lane = 0; lane < NAV_WAVE; ++lane)
        partials[lane] = piNavGemvLaneI4_32I4_32(row, act, nblocks, lane, mapping);
    return piNavReduceWave(partials);
}

/// The fused activation, shared with the 580's file: one function, so the two cards' epilogues
/// cannot drift apart.
ROCMLITE_NAV_DEVICE float piNavSilu(float x)
{
    return rocmlite::piSilu(x);
}

// --------------------------------------------------------------------------- retrieval

/// `v_sad_u8` over a 32-lane wave: lane `lane` takes dwords `lane, lane + 32, ...`.
ROCMLITE_NAV_DEVICE unsigned piNavSadLaneRow(const uint8_t* db, const uint8_t* query, int nbytes, int lane)
{
    const int ndwords = nbytes / 4;
    unsigned  acc     = 0;
    for(int i = lane; i < ndwords; i += NAV_WAVE)
        acc = pi_sad_u8x4(pgLoad32(db + 4 * i), pgLoad32(query + 4 * i), acc);
    return acc;
}

ROCMLITE_NAV_DEVICE unsigned piNavSadRow(const uint8_t* db, const uint8_t* query, int nbytes, int lane,
                            unsigned* scratch)
{
    return piNavReduceLdsU(piNavSadLaneRow(db, query, nbytes, lane), scratch, lane);
}

/// Every row's L1 distance, on the host, through the same lane function and the same tree.
ROCMLITE_NAV_DEVICE void piNavSadScoreAll(const uint8_t* db, int nrows, int nbytes, const uint8_t* query,
                             unsigned* scores)
{
    for(int r = 0; r < nrows; ++r)
    {
        unsigned partials[NAV_WAVE];
        for(int lane = 0; lane < NAV_WAVE; ++lane)
            partials[lane] = piNavSadLaneRow(db + static_cast<size_t>(r) * nbytes, query, nbytes,
                                             lane);
        scores[r] = piNavReduceWaveU(partials);
    }
}

// --------------------------------------------------------------------------- the trade, stated

/// What each rung costs in the only units published here: instructions per 32-element block, and
/// the quantisation step on the activation. Not a time, not a rate.
///
///   rung             gfx1031                         gfx803
///   int8 activation  4 widenings + 8 v_dot4_i32_i8    32 v_mad_i32_i24
///   int4 activation  4 v_dot8_i32_i4                  unpack + 32 v_mad_i32_i24
///
/// The int4 rung's advantage is on the card that has `v_dot8_i32_i4` and nowhere else; its cost is
/// that the activation keeps 15 levels instead of 255, which is why it is opt-in and why
/// `piNavBlockErrorBoundI4` exists.
struct NavRungCost
{
    int    instructionsPerBlock;  ///< instruction *forms*, from the ledger, not a measurement
    int    activationLevels;      ///< 255 for int8 activations, 15 for int4
    double worstCaseStep;         ///< half a quantisation step, as a fraction of max|x|
};

ROCMLITE_NAV_DEVICE NavRungCost piNavRungCost(bool int4Activations)
{
    return int4Activations ? NavRungCost{4, 15, 1.0 / 7.0 / 2.0}
                           : NavRungCost{12, 255, 1.0 / 127.0 / 2.0};
}

}  // namespace rocmlite

#endif  // ROCMLITE_NAVI_GEMV_HPP
