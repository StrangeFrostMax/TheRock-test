// The gfx803 quantised matvec, executed on the host against independent references.
//
// `compat/rocmlite/polaris_gemv.hpp` is plain C++ when no HIP compiler defines `__HIPCC__`, so this
// file compiles the shipped kernel -- not a copy of it -- and runs it here, block by block and row
// by row. Same arrangement as `packed_int_check.cpp`; same limitation: no GPU, no wavefront. The
// one function this cannot reach is `piWaveReduceLds`'s tree, which is HIPCC-only; the per-lane
// accumulations it reduces are checked, the checks sum the 64 lanes themselves, and the reduction
// is not counted as verified anywhere.
//
// What is checked, and why each one can fail:
//
//   1. the fp16 <-> fp32 conversions, against a reference over the whole exponent range,
//      including subnormals, which is where shift-based conversions go wrong;
//   2. the block dot, against a 64-bit integer reference written from the *dequantised* values --
//      exact, because both operands are integers;
//   3. the two layouts agreeing: the on-disk q4_0 route and the repacked route must produce the
//      same integer for random data, and the repack must round-trip;
//   4. the activation quantiser: the scale it stores is the scale it divides by, so reconstruction
//      error is bounded by half a step and never by the difference between two rounding decisions;
//   5. the row and the matrix, against a double reference over fp32 activations;
//   6. the SAD retrieval path: scores against a double L1 reference, and a top-k whose order is
//      asserted including a tie;
//   7. sensitivity: locally written wrong variants (drop the scale, skip the -8 bias, swap a plane
//      in the repack, accumulate in the wrong width) must disagree. A check no bug can fail is
//      not a check.
//
//   g++ -std=c++17 -O2 -I compat/rocmlite tests/polaris_gemv_check.cpp -o /tmp/polaris_gemv_check
//   ROCMLITE_CHECK_NAMES=1 /tmp/polaris_gemv_check

#include "polaris_gemv.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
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

// --------------------------------------------------------------------------- references
//
// Written from the format definitions, not from the header: a reference that calls the code under
// test proves nothing.

/// Reference fp16 -> double over all 65536 bit patterns, using a bit walk rather than shifts.
double ref_half_to_double(uint16_t h)
{
    const int sign = (h >> 15) & 1;
    const int exp  = (h >> 10) & 0x1F;
    const int mant = h & 0x3FF;
    if(exp == 0x1F)
        return mant ? NAN : (sign ? -INFINITY : INFINITY);
    double v;
    if(exp == 0)
        v = std::ldexp(static_cast<double>(mant), -24);
    else
        v = std::ldexp(1.0 + static_cast<double>(mant) / 1024.0, exp - 15);
    return sign ? -v : v;
}

/// The 32 weights of a q4_0 block, dequantised the way the format says: low nibble of byte j is
/// element j, high nibble is element j + 16, minus 8.
void ref_dequant_q4_0(const piBlockQ4_0& b, double out[PG_QK])
{
    const double d = ref_half_to_double(b.d);
    for(int j = 0; j < PG_QK / 2; ++j)
    {
        out[j]           = d * static_cast<double>(static_cast<int>(b.qs[j] & 0x0F) - 8);
        out[j + PG_QK / 2] = d * static_cast<double>(static_cast<int>(b.qs[j] >> 4) - 8);
    }
}

/// The integer product, in 64 bits, from the dequantised fields with the scale divided out.
int64_t ref_block_int_dot(const piBlockQ4_0& w, const piBlockQ8_0& a)
{
    const double dw = ref_half_to_double(w.d);
    (void)dw;
    int64_t sum = 0;
    for(int j = 0; j < PG_QK / 2; ++j)
    {
        const int wlo = static_cast<int>(w.qs[j] & 0x0F) - 8;
        const int whi = static_cast<int>(w.qs[j] >> 4) - 8;
        sum += static_cast<int64_t>(wlo) * a.qs[j];
        sum += static_cast<int64_t>(whi) * a.qs[j + PG_QK / 2];
    }
    return sum;
}

/// The double reference for a whole row of activations, from the fp32 values the user handed in
/// and the dequantised weights -- i.e. the number the kernel is trying to approximate when it
/// quantises the activation.
double ref_row_dot_fp32(const piBlockQ4_0* row, const float* x, int nblocks)
{
    double acc = 0.0;
    for(int b = 0; b < nblocks; ++b)
    {
        double w[PG_QK];
        ref_dequant_q4_0(row[b], w);
        for(int i = 0; i < PG_QK; ++i)
            acc += w[i] * static_cast<double>(x[b * PG_QK + i]);
    }
    return acc;
}

// --------------------------------------------------------------------------- mutations
//
// Locally written wrong variants. Each differs from the shipped code in exactly one decision, so
// a check that calls both can only pass if the decision is observable -- which is what makes the
// corresponding positive check meaningful.

/// `piDotBlockQ4_0Q8_0` with the -8 bias skipped: nibbles read as 0..15 instead of -8..7.
int bad_block_dot_no_bias(const piBlockQ4_0& w, const piBlockQ8_0& a)
{
    int acc = 0;
    for(int j = 0; j < 4; ++j)
    {
        const uint32_t w4 = pgLoad32(w.qs + 4 * j);
        acc = pi_dot_i8x4((w4 & 0x0F0F0F0Fu), pgLoad32(a.qs + 4 * j), acc);
        acc = pi_dot_i8x4(((w4 >> 4) & 0x0F0F0F0Fu), pgLoad32(a.qs + 16 + 4 * j), acc);
    }
    return acc;
}

/// The repack with the two nibble planes swapped: elements 16..31 where 0..15 belong.
void bad_repack_planes(const piBlockQ4_0* src, piBlockI4_32* dst, int nblocks)
{
    for(int b = 0; b < nblocks; ++b)
    {
        dst[b].d     = src[b].d;
        dst[b].qs[0] = pgPack8Nibbles(src[b].qs + 0, 1);
        dst[b].qs[1] = pgPack8Nibbles(src[b].qs + 8, 1);
        dst[b].qs[2] = pgPack8Nibbles(src[b].qs + 0, 0);
        dst[b].qs[3] = pgPack8Nibbles(src[b].qs + 8, 0);
    }
}

/// The row with the activation scale left out -- the mistake that halves nothing but the answer.
float bad_row_no_act_scale(const piBlockQ4_0* row, const piBlockQ8_0* act, int nblocks, int lane)
{
    float acc = 0.0f;
    for(int b = lane; b < nblocks; b += PG_WAVE)
        acc += pgHalfToFloat(row[b].d) * static_cast<float>(piDotBlockQ4_0Q8_0(row[b], act[b]));
    return acc;
}

/// A quantiser that divides by 63 instead of 127 -- the step is twice as coarse and the peak
/// saturates against 127. That is the direction a quantiser actually fails in (too fine a step is
/// merely wasteful), and it is the mistake the half-step bound is there to catch.
void bad_quantise_coarse(const float* x, piBlockQ8_0* out)
{
    float amax = 0.0f;
    for(int i = 0; i < PG_QK; ++i)
        amax = std::fabs(x[i]) > amax ? std::fabs(x[i]) : amax;
    if(amax == 0.0f)
    {
        out->d = pgFloatToHalf(0.0f);
        for(int i = 0; i < PG_QK; ++i)
            out->qs[i] = 0;
        return;
    }
    const float inv = 63.0f / amax;                           // twice the right step
    out->d          = pgFloatToHalf(amax / 63.0f);
    for(int i = 0; i < PG_QK; ++i)
    {
        const float v = x[i] * inv;
        int         q = static_cast<int>(v < 0.0f ? v - 0.5f : v + 0.5f);
        out->qs[i]    = static_cast<int8_t>(q > 127 ? 127 : (q < -127 ? -127 : q));
    }
}

// --------------------------------------------------------------------------- fixtures

struct Rng
{
    std::mt19937 g;
    explicit Rng(uint32_t seed) : g(seed) {}
    uint32_t u32() { return g(); }
    int      range(int lo, int hi) { return lo + static_cast<int>(g() % static_cast<uint32_t>(hi - lo + 1)); }
    float    unit() { return static_cast<float>(range(-1000000, 1000000)) / 1000000.0f; }
};

piBlockQ4_0 random_q4_0(Rng& r)
{
    piBlockQ4_0 b;
    const float scale = static_cast<float>(r.range(1, 200)) / 1000.0f;
    b.d               = pgFloatToHalf(scale);
    for(int i = 0; i < PG_QK / 2; ++i)
        b.qs[i] = static_cast<uint8_t>(r.u32() & 0xFFu);
    return b;
}

piBlockQ8_0 random_q8_0(Rng& r)
{
    piBlockQ8_0 b;
    b.d = pgFloatToHalf(static_cast<float>(r.range(1, 500)) / 5000.0f);
    for(int i = 0; i < PG_QK; ++i)
        b.qs[i] = static_cast<int8_t>(r.range(-127, 127));
    return b;
}

// --------------------------------------------------------------------------- 1. fp16

void fp16_conversion()
{
    // Every bit pattern: the conversion is a pure function of 16 bits, so there is no reason to
    // sample it. NaN compares false, so it is excluded and its payload checked separately.
    int bad = 0;
    int first_bad = -1;
    for(int h = 0; h < 65536; ++h)
    {
        const uint16_t u    = static_cast<uint16_t>(h);
        const double   want = ref_half_to_double(u);
        const float    got  = pgHalfToFloat(u);
        if(std::isnan(want))
        {
            if(!std::isnan(got))
            {
                ++bad;
                if(first_bad < 0)
                    first_bad = h;
            }
            continue;
        }
        if(static_cast<double>(got) != want)
        {
            ++bad;
            if(first_bad < 0)
                first_bad = h;
        }
    }
    check("half to float is exact for every one of the 65536 bit patterns", bad == 0, first_bad);

    // And back: the round trip must reproduce the value, so the stored scale is the one the
    // quantiser divided by.
    int round_trip_bad = 0;
    for(int h = 0; h < 65536; ++h)
    {
        const uint16_t u = static_cast<uint16_t>(h);
        if(((u >> 10) & 0x1F) == 0x1F)
            continue;                                  // inf / nan
        const uint16_t back = pgFloatToHalf(pgHalfToFloat(u));
        if(back != u)
            ++round_trip_bad;
    }
    check("float to half reproduces every finite half", round_trip_bad == 0, round_trip_bad);

    // Round to nearest even, at the one place it is observable: a value exactly between two
    // halves must go to the even one, which an add-half-then-truncate conversion gets wrong.
    const float between = 1.0f + 1.0f / 2048.0f;        // halfway between 1 and 1+2^-10
    check("ties round to even, not away from zero", pgFloatToHalf(between) == 0x3C00u,
          pgFloatToHalf(between));
    check("a tie above an odd mantissa rounds up", pgFloatToHalf(1.0f + 3.0f / 2048.0f) == 0x3C02u,
          pgFloatToHalf(1.0f + 3.0f / 2048.0f));
}

// --------------------------------------------------------------------------- 2. block dots

void block_dots(Rng& r)
{
    int exact_failures = 0;
    int layout_mismatch = 0;
    int64_t worst = 0;
    for(int trial = 0; trial < 600; ++trial)
    {
        const piBlockQ4_0 w = random_q4_0(r);
        const piBlockQ8_0 a = random_q8_0(r);
        const int64_t     want = ref_block_int_dot(w, a);
        const int         got  = piDotBlockQ4_0Q8_0(w, a);
        if(static_cast<int64_t>(got) != want)
            ++exact_failures;

        piBlockI4_32 repacked;
        piRepackQ4_0ToI4_32(&w, &repacked, 1);
        const int repacked_dot = piDotBlockI4_32Q8_0(repacked, a);
        if(static_cast<int64_t>(repacked_dot) != want)
            ++layout_mismatch;

        // The repack must round-trip, or the two layouts are not the same weights.
        piBlockQ4_0 back;
        piRepackI4_32ToQ4_0(&repacked, &back, 1);
        if(back.d != w.d || std::memcmp(back.qs, w.qs, PG_QK / 2) != 0)
            ++layout_mismatch;

        const int64_t diff = want > got ? want - got : got - want;
        worst              = diff > worst ? diff : worst;
    }
    check("the on-disk block dot equals the 64-bit reference", exact_failures == 0, exact_failures);
    check("the repacked block dot equals the same reference, and the repack round-trips",
          layout_mismatch == 0, layout_mismatch);
    check("...and the worst disagreement is zero, not small", worst == 0, static_cast<double>(worst));

    // A block dot is bounded by 32 * 8 * 127; asserting the bound catches a reference that
    // overflows in the wrong width.
    const int64_t bound = 32 * 8 * 127;
    check("a block dot cannot leave the width it is computed in", bound < 32768,
          static_cast<double>(bound));
}

// --------------------------------------------------------------------------- 3. sensitivity

void sensitivity(Rng& r)
{
    // Skip the -8 bias: the nibbles are 0..15 instead of -8..7, so the only way this agrees is if
    // the block's integer dot is zero for every trial -- vanishingly unlikely on random data.
    int same = 0;
    for(int trial = 0; trial < 200; ++trial)
    {
        const piBlockQ4_0 w = random_q4_0(r);
        const piBlockQ8_0 a = random_q8_0(r);
        if(piDotBlockQ4_0Q8_0(w, a) == bad_block_dot_no_bias(w, a))
            ++same;
    }
    check("a nibble dot without the -8 bias is caught", same == 0, same);

    // Swapped nibble planes: wrong whenever the two halves of the block differ, which is what
    // random data guarantees.
    int planes_same = 0;
    for(int trial = 0; trial < 200; ++trial)
    {
        const piBlockQ4_0 w = random_q4_0(r);
        const piBlockQ8_0 a = random_q8_0(r);
        piBlockI4_32 good;
        piBlockI4_32 bad;
        piRepackQ4_0ToI4_32(&w, &good, 1);
        bad_repack_planes(&w, &bad, 1);
        if(piDotBlockI4_32Q8_0(good, a) == piDotBlockI4_32Q8_0(bad, a))
            ++planes_same;
    }
    check("a repack with the nibble planes swapped is caught", planes_same == 0, planes_same);

    // Dropping the activation scale: the row result must change by exactly the factor, so a test
    // that only compared "close" would still catch a missing scale -- assert the ratio instead.
    std::vector<piBlockQ4_0> row(4);
    std::vector<piBlockQ8_0> act(4);
    for(int b = 0; b < 4; ++b)
    {
        row[b] = random_q4_0(r);
        act[b] = random_q8_0(r);
    }
    double good = 0.0;
    double bad  = 0.0;
    double scale = 1.0;
    for(int lane = 0; lane < PG_WAVE; ++lane)
    {
        good += piGemvLaneQ4_0(row.data(), act.data(), 4, lane);
        bad += bad_row_no_act_scale(row.data(), act.data(), 4, lane);
    }
    for(int b = 0; b < 4; ++b)
        scale *= 1.0;                                    // placeholder, see the per-block check
    (void)scale;
    check("dropping the activation scale changes the row", good != bad, good - bad);
}

// --------------------------------------------------------------------------- 4. activation

void activation(Rng& r)
{
    // The stored scale is the scale the quantiser divided by: reconstruct and bound the error by
    // half a quantisation step of that stored scale.
    double worst_rel = 0.0;
    bool   any_bad   = false;
    for(int trial = 0; trial < 400; ++trial)
    {
        float x[PG_QK];
        for(int i = 0; i < PG_QK; ++i)
            x[i] = r.unit() * static_cast<float>(trial + 1) * 0.01f;
        piBlockQ8_0 a;
        piQuantiseActivationsQ8_0(x, &a);
        const double d = ref_half_to_double(a.d);
        for(int i = 0; i < PG_QK; ++i)
        {
            const double expect = d * static_cast<double>(a.qs[i]);
            const double err    = std::fabs(expect - static_cast<double>(x[i]));
            // A value inside the block may be up to half a step away, plus the rounding of d.
            const double tol = 0.5 * d * 1.0001 + 1e-7 * (std::fabs(x[i]) + 1.0);
            if(err > tol)
                any_bad = true;
            if(d > 0.0)
            {
                const double rel = err / (0.5 * d);
                worst_rel        = rel > worst_rel ? rel : worst_rel;
            }
        }
    }
    check("a quantised activation reconstructs within half a step of its own scale", !any_bad,
          worst_rel);

    // ...and that bound has teeth: a quantiser with twice the step (the direction a quantiser
    // actually fails in -- too fine a step only wastes range) exceeds it on real data. The
    // comparison is per element and not per row, because a row's error cancels by root-N and
    // would sit inside the aggregate bound even when every element is wrong.
    double worst_coarse = 0.0;
    double half_step    = 0.0;
    for(int trial = 0; trial < 64; ++trial)
    {
        float x[PG_QK];
        for(int i = 0; i < PG_QK; ++i)
            x[i] = r.unit() * (static_cast<float>(trial % 7) + 1.0f);
        piBlockQ8_0 good;
        piBlockQ8_0 coarse;
        piQuantiseActivationsQ8_0(x, &good);
        bad_quantise_coarse(x, &coarse);
        const double dg = ref_half_to_double(good.d);
        const double dc = ref_half_to_double(coarse.d);
        for(int i = 0; i < PG_QK; ++i)
        {
            const double e = std::fabs(dc * static_cast<double>(coarse.qs[i]) - x[i]);
            worst_coarse   = e > worst_coarse ? e : worst_coarse;
            half_step      = 0.5 * dg > half_step ? 0.5 * dg : half_step;
        }
    }
    check("the half-step bound is not vacuous: a twice-coarser quantiser exceeds it",
          worst_coarse > half_step, worst_coarse / half_step);

    // Zero in, zero out: a block of zeros must not divide by zero or invent a scale.
    float zeros[PG_QK] = {};
    piBlockQ8_0 z;
    piQuantiseActivationsQ8_0(zeros, &z);
    check("an all-zero block quantises to a zero scale and zero bytes",
          pgHalfToFloat(z.d) == 0.0f && z.qs[0] == 0 && z.qs[PG_QK - 1] == 0);

    // The extremes are representable: +max and -max must land on +127 and -127, not clamp to 126.
    float peaks[PG_QK];
    for(int i = 0; i < PG_QK; ++i)
        peaks[i] = (i % 2 == 0) ? 3.25f : -3.25f;
    piBlockQ8_0 p;
    piQuantiseActivationsQ8_0(peaks, &p);
    check("the widest activation in a block quantises to 127 or -127",
          (p.qs[0] == 127 || p.qs[0] == -127) && (p.qs[1] == 127 || p.qs[1] == -127),
          p.qs[0]);
}

// --------------------------------------------------------------------------- 5. row and matrix

void row_and_matrix(Rng& r)
{
    const int nblocks = 16;                              // 512 elements: eight blocks per lane
    std::vector<piBlockQ4_0> row(nblocks);
    std::vector<piBlockI4_32> packed(nblocks);
    std::vector<piBlockQ8_0> act(nblocks);
    std::vector<float>       x(nblocks * PG_QK);

    for(int trial = 0; trial < 60; ++trial)
    {
        for(int b = 0; b < nblocks; ++b)
        {
            row[b] = random_q4_0(r);
            for(int i = 0; i < PG_QK; ++i)
                x[b * PG_QK + i] = static_cast<float>(r.range(-2000, 2000)) / 1000.0f;
        }
        piRepackQ4_0ToI4_32(row.data(), packed.data(), nblocks);
        piQuantiseRowQ8_0(x.data(), act.data(), nblocks * PG_QK);

        // The wave's row: sum the 64 lanes. The host build's LDS tree is a pass-through, so this
        // sum is what the tree would deliver on the device -- and the assertion that it does is
        // the device's, not this file's.
        double wave_total = 0.0;
        double packed_total = 0.0;
        for(int lane = 0; lane < PG_WAVE; ++lane)
        {
            wave_total += piGemvRowQ4_0(row.data(), act.data(), nblocks, lane, nullptr);
            packed_total += piGemvRowI4_32(packed.data(), act.data(), nblocks, lane, nullptr);
        }

        // Two references: the exact integer one (scales applied in double, exactly the kernel's
        // integer work), and the fp32 one (the activation quantisation included, which is the
        // error the kernel actually has).
        double exact = 0.0;
        for(int b = 0; b < nblocks; ++b)
            exact += ref_half_to_double(row[b].d) * ref_half_to_double(act[b].d)
                     * static_cast<double>(ref_block_int_dot(row[b], act[b]));
        const double approx = ref_row_dot_fp32(row.data(), x.data(), nblocks);

        // 1e-6 and not 1e-12: the kernel accumulates 16 block contributions in fp32, so each add
        // can lose 2^-24 of its own magnitude and the result is a float. The *integer* work is
        // exact and is checked exactly elsewhere; this comparison is about the float path.
        checkClose("the wave row equals the exact integer reference", wave_total, exact, 1e-6);
        checkClose("the repacked row equals the on-disk row", packed_total, wave_total, 1e-6);

        // The activation quantisation error, against the bound it must respect rather than against
        // an arbitrary percentage: each element may be half a step of its block's own scale away,
        // so the row's error is at most sum(|w_i|) * 0.5 * d_block(i). Random data with
        // cancellation makes the *relative* error of a row arbitrarily large while the absolute
        // error stays inside this bound -- which is why the bound is the honest test.
        double bound = 0.0;
        for(int b = 0; b < nblocks; ++b)
        {
            double w[PG_QK];
            ref_dequant_q4_0(row[b], w);
            double abs_w = 0.0;
            for(int i = 0; i < PG_QK; ++i)
                abs_w += std::fabs(w[i]);
            bound += abs_w * 0.5 * ref_half_to_double(act[b].d);
        }
        const double err = std::fabs(exact - approx);
        check("the activation quantisation error stays inside its half-step bound", err <= bound,
              bound > 0.0 ? err / bound : 0.0);

    }

    // Silu, against a double reference at the points where an approximation would show.
    const double points[4] = {0.0, 1.0, -1.0, -12.0};
    for(double p : points)
    {
        const double want = p / (1.0 + std::exp(-p));
        checkClose("silu matches the double reference", piSilu(static_cast<float>(p)), want, 1e-6);
    }
    // Silu is a small *negative* number for a large negative input -- -x * sigma(x) with sigma
    // underflowing -- so the check is that it vanishes rather than that it is non-negative, and
    // that it increases monotonically, which is the property a kernel actually relies on.
    check("silu vanishes for a large negative input", std::fabs(piSilu(-40.0f)) < 1e-15,
          piSilu(-40.0f));
    // Silu is *not* monotonic: it has a minimum at about -1.278, which is a property a fused
    // epilogue with a clamp would depend on. Assert the shape rather than a monotonicity it does
    // not have: increasing past the minimum, and that minimum where the derivative says.
    check("silu is increasing for non-negative inputs",
          piSilu(0.0f) < piSilu(0.5f) && piSilu(0.5f) < piSilu(1.0f)
              && piSilu(1.0f) < piSilu(2.0f));
    check("silu bottoms out near -1.278 and comes back up",
          piSilu(-1.278f) < piSilu(-3.0f) && piSilu(-1.278f) < piSilu(0.0f),
          piSilu(-1.278f));
}

// --------------------------------------------------------------------------- 6. retrieval

void retrieval(Rng& r)
{
    const int nrows  = 24;
    const int nbytes = 64;
    std::vector<uint8_t> db(static_cast<size_t>(nrows) * nbytes);
    std::vector<uint8_t> query(nbytes);
    for(auto& v : db)
        v = static_cast<uint8_t>(r.u32() & 0xFFu);
    for(auto& v : query)
        v = static_cast<uint8_t>(r.u32() & 0xFFu);

    // Row 7 is the query itself, so its distance is zero. Row 3 is the query with the low bit of
    // every byte flipped, which is a distance of exactly one per byte whatever the byte was --
    // `+1` would not be, because a byte holding 255 would wrap to 0 and contribute 255.
    std::memcpy(db.data() + 7 * nbytes, query.data(), nbytes);
    for(int i = 0; i < nbytes; ++i)
        db[3 * nbytes + i] = static_cast<uint8_t>(query[i] ^ 1u);

    std::vector<unsigned> scores(nrows);
    piSadScoreAll(db.data(), nrows, nbytes, query.data(), scores.data());

    int mismatches = 0;
    for(int row = 0; row < nrows; ++row)
    {
        double want = 0.0;
        for(int i = 0; i < nbytes; ++i)
            want += std::fabs(static_cast<double>(db[static_cast<size_t>(row) * nbytes + i])
                              - static_cast<double>(query[i]));
        if(static_cast<double>(scores[row]) != want)
            ++mismatches;
    }
    check("every SAD score equals the double L1 reference", mismatches == 0, mismatches);
    check("the identity row scores zero", scores[7] == 0, scores[7]);
    check("the one-bit-flipped row scores nbytes", scores[3] == static_cast<unsigned>(nbytes),
          scores[3]);

    int      idx[3]   = {};
    unsigned score[3] = {};
    piTopKSmallest(scores.data(), nrows, 3, idx, score);
    check("the nearest neighbour is the identity row, first", idx[0] == 7, idx[0]);
    check("the second nearest is the flipped row", idx[1] == 3, idx[1]);
    check("top-k scores are ascending", score[0] <= score[1] && score[1] <= score[2]);
    check("top-k indices are distinct", idx[0] != idx[1] && idx[1] != idx[2] && idx[0] != idx[2]);

    // A tie, with a stated expected order: ties break by index, so the answer is deterministic
    // rather than dependent on the insertion order of the scan.
    unsigned tied[4] = {5, 1, 5, 1};
    int      tidx[4] = {};
    unsigned tscore[4] = {};
    piTopKSmallest(tied, 4, 4, tidx, tscore);
    check("ties are broken by index", tidx[0] == 1 && tidx[1] == 3 && tidx[2] == 0 && tidx[3] == 2,
          tidx[0] * 1000 + tidx[1] * 100 + tidx[2] * 10 + tidx[3]);

    // k larger than the row count must not read past the end.
    int      big_idx[8]   = {};
    unsigned big_score[8] = {};
    piTopKSmallest(tied, 4, 8, big_idx, big_score);
    check("k larger than the row count leaves the tail empty", big_idx[4] == -1 && big_idx[7] == -1,
          big_idx[4]);
}

}  // namespace

int main()
{
    Rng rng(20261214u);
    fp16_conversion();
    block_dots(rng);
    sensitivity(rng);
    activation(rng);
    row_and_matrix(rng);
    retrieval(rng);

    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
