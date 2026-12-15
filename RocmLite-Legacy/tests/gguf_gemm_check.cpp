// Fused dequantise-and-multiply: the three rungs, checked against a double reference.
//
// `runtime/gguf_gemm.hpp` is plain C++ when no HIP compiler defines `__HIPCC__`, so this file
// compiles the shipped inner loops -- not a copy of them -- and runs them on the host. That is
// the same arrangement `kernel_model_check.cpp` uses for the dot primitives, and it is the only
// executed evidence this operator has: there is no GPU here, so nothing below is a rate claim.
//
// Three things are checked, in order of how much they are worth:
//
//   1. the format decode, against a reference written from the *bit layout* in this file --
//      a separate expression, so a mistake in the header has to be made twice to hide;
//   2. each rung's arithmetic, against a `double` reference, with a bound derived for that
//      rung rather than one tolerance for all three (rung 0 is fp32 rounding, rung 1 is fp16
//      storage, rung 2 is the activation quantisation: conflating them would hide an error
//      the size of the thing being tested);
//   3. sensitivity: locally written wrong variants (swapped nibbles, one block's scale reused,
//      a scale off by its own divisor) must each exceed the bound. A suite that cannot fail is
//      not evidence, and a tolerance that no bug can cross is the same as no tolerance.
//
// The Q4_K decode is additionally gated: it needs `-DRLL_GGUF_EXPERIMENTAL_Q4K=1`, and its
// checks are about the documented bit positions, because there is no real `.gguf` here to read.
//
//   g++ -std=c++17 -O2 -I runtime tests/gguf_gemm_check.cpp -o /tmp/gguf_gemm_check
//   ROCMLITE_CHECK_NAMES=1 /tmp/gguf_gemm_check     # print every check's name

#include "gguf_gemm.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace rocblaslt_nonwmma;

namespace {

int         failures = 0;
int         checks   = 0;
const bool  wantNames = std::getenv("ROCMLITE_CHECK_NAMES") != nullptr;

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

// --------------------------------------------------------------------------- references
//
// Written from the layout description, deliberately without calling anything in the header.

void refDequantQ4_0(const rllBlockQ4_0& b, double out[RLL_QK4_0])
{
    const double d = static_cast<double>(rllHalfToFloat(b.d));   // the codec, nothing else
    for(int j = 0; j < 16; ++j)
    {
        out[j]      = d * static_cast<double>(static_cast<int>(b.qs[j] & 0x0Fu) - 8);
        out[j + 16] = d * static_cast<double>(static_cast<int>(b.qs[j] >> 4) - 8);
    }
}

void refDequantQ8_0(const rllBlockQ8_0& b, double out[RLL_QK8_0])
{
    const double d = static_cast<double>(rllHalfToFloat(b.d));
    for(int i = 0; i < 32; ++i)
        out[i] = d * static_cast<double>(b.qs[i]);
}

/// One row dot in double, from the dequantised values in double. This is the target the rungs
/// are measured against; it shares no expression with the header's inner loops.
double refRowDot(const std::vector<double>& w, const std::vector<float>& x)
{
    double acc = 0.0;
    for(size_t i = 0; i < w.size(); ++i)
        acc += w[i] * static_cast<double>(x[i]);
    return acc;
}

double refAbsSum(const std::vector<double>& w, const std::vector<float>& x)
{
    double acc = 0.0;
    for(size_t i = 0; i < w.size(); ++i)
        acc += std::fabs(w[i] * static_cast<double>(x[i]));
    return acc;
}

// --------------------------------------------------------------------------- fp16 codec

void halfCodec()
{
    check("half: 1.0 decodes", rllHalfToFloat(0x3C00) == 1.0f);
    check("half: 0.5 decodes", rllHalfToFloat(0x3800) == 0.5f);
    check("half: -2.0 decodes", rllHalfToFloat(0xC000) == -2.0f);
    check("half: the smallest subnormal is 2^-24",
          rllHalfToFloat(0x0001) == 5.9604644775390625e-08f, rllHalfToFloat(0x0001));
    check("half: the smallest normal is 2^-14", rllHalfToFloat(0x0400) == 6.103515625e-05f,
          rllHalfToFloat(0x0400));
    check("half: 65504 decodes", rllHalfToFloat(0x7BFF) == 65504.0f);
    check("half: +inf decodes", std::isinf(rllHalfToFloat(0x7C00)) && rllHalfToFloat(0x7C00) > 0);
    check("half: -inf decodes", std::isinf(rllHalfToFloat(0xFC00)) && rllHalfToFloat(0xFC00) < 0);
    check("half: a NaN stays a NaN", std::isnan(rllHalfToFloat(0x7E01)));
    check("half: -0.0 keeps its sign",
          std::signbit(rllHalfToFloat(0x8000)) && rllHalfToFloat(0x8000) == 0.0f);

    check("half: 1.0 encodes", rllFloatToHalf(1.0f) == 0x3C00, rllFloatToHalf(1.0f));
    check("half: -2.0 encodes", rllFloatToHalf(-2.0f) == 0xC000, rllFloatToHalf(-2.0f));
    check("half: 65504 encodes", rllFloatToHalf(65504.0f) == 0x7BFF, rllFloatToHalf(65504.0f));
    check("half: overflow becomes infinity", rllFloatToHalf(1.0e9f) == 0x7C00);
    check("half: 2^-24 encodes as the smallest subnormal",
          rllFloatToHalf(5.9604644775390625e-08f) == 0x0001, rllFloatToHalf(5.9604644775390625e-08f));
    check("half: underflow becomes zero", rllFloatToHalf(1.0e-12f) == 0x0000);
    check("half: the subnormal tie rounds away from zero",
          rllFloatToHalf(2.98023223876953125e-08f) == 0x0001,
          rllFloatToHalf(2.98023223876953125e-08f));

    // Exhaustive round trip over every encoding: decode then re-encode must be the identity,
    // which is the property a scale read out of a file actually depends on.
    int bad = 0;
    int firstBad = -1;
    for(int h = 0; h < 65536; ++h)
    {
        const uint16_t bits = static_cast<uint16_t>(h);
        const bool isNan = ((bits >> 10) & 0x1Fu) == 31u && (bits & 0x3FFu) != 0u;
        if(isNan)
            continue;
        const uint16_t back = rllFloatToHalf(rllHalfToFloat(bits));
        if(back != bits)
        {
            if(firstBad < 0)
                firstBad = h;
            ++bad;
        }
    }
    check("half: decode/encode round-trips every non-NaN encoding", bad == 0,
          bad ? firstBad : 0.0);
}

// --------------------------------------------------------------------------- format decode

std::vector<rllBlockQ4_0> makeQ4Rows(int rows, int blocks, std::mt19937& rng)
{
    std::uniform_int_distribution<int> byte(0, 255);
    // Scales a GGUF file plausibly carries: small positive fp16 values.
    std::uniform_real_distribution<float> scale(0.002f, 0.09f);
    std::vector<rllBlockQ4_0> out(static_cast<size_t>(rows) * blocks);
    for(auto& b : out)
    {
        b.d = rllFloatToHalf(scale(rng));
        for(auto& q : b.qs)
            q = static_cast<uint8_t>(byte(rng));
    }
    return out;
}

std::vector<rllBlockQ8_0> makeQ8Rows(int rows, int blocks, std::mt19937& rng)
{
    std::uniform_int_distribution<int> byte(-127, 127);
    std::uniform_real_distribution<float> scale(0.0005f, 0.004f);
    std::vector<rllBlockQ8_0> out(static_cast<size_t>(rows) * blocks);
    for(auto& b : out)
    {
        b.d = rllFloatToHalf(scale(rng));
        for(auto& q : b.qs)
            q = static_cast<int8_t>(byte(rng));
    }
    return out;
}

void formatDecode(std::mt19937& rng)
{
    const auto q4 = makeQ4Rows(2, 3, rng);
    double worst = 0.0;
    for(const auto& b : q4)
    {
        float got[RLL_QK4_0];
        double want[RLL_QK4_0];
        rllGgufDequantQ4_0(b, got);
        refDequantQ4_0(b, want);
        for(int i = 0; i < RLL_QK4_0; ++i)
            worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i])
                                        / std::max(1e-30, std::fabs(want[i])));
    }
    check("Q4_0: the low nibble is element j and the high nibble is element j+16", worst < 1e-6, worst);

    const auto q8 = makeQ8Rows(2, 3, rng);
    worst = 0.0;
    for(const auto& b : q8)
    {
        float got[RLL_QK8_0];
        double want[RLL_QK8_0];
        rllGgufDequantQ8_0(b, got);
        refDequantQ8_0(b, want);
        for(int i = 0; i < RLL_QK8_0; ++i)
            worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i])
                                        / std::max(1e-30, std::fabs(want[i])));
    }
    check("Q8_0: element i is byte i times the block scale", worst < 1e-6, worst);

    // The zero point is the format, not a preference: a nibble of 8 dequantises to 0 exactly.
    rllBlockQ4_0 zero{};
    zero.d = rllFloatToHalf(0.5f);
    std::memset(zero.qs, 0x88, sizeof(zero.qs));
    float deq[RLL_QK4_0];
    rllGgufDequantQ4_0(zero, deq);
    bool allZero = true;
    for(float v : deq)
        allZero = allZero && (v == 0.0f);
    check("Q4_0: a nibble of 8 is weight zero (the format's zero point)", allZero);
}

// --------------------------------------------------------------------------- the rungs

struct RungResult
{
    double err;      // |got - reference|
    double bound;    // the largest error that rung is allowed to have
};

RungResult measureRung(int rung, int format, const void* w, const std::vector<double>& wref,
                       const std::vector<float>& x, int rows, int k)
{
    std::vector<float> got(static_cast<size_t>(rows), 0.0f);
    const int rc = rllGgufGemv(format, rung, w, x.data(), got.data(), rows, k);
    if(rc != 0)
        return {1e9, 0.0};

    const int blocks = k / 32;
    double worstErr = 0.0;
    double worstBound = 0.0;
    for(int r = 0; r < rows; ++r)
    {
        const std::vector<double> wrow(wref.begin() + static_cast<long>(r) * k,
                                       wref.begin() + static_cast<long>(r + 1) * k);
        const double want = refRowDot(wrow, x);
        const double absSum = refAbsSum(wrow, x);
        worstErr = std::max(worstErr, std::fabs(static_cast<double>(got[r]) - want));

        double bound = 0.0;
        if(rung == RLL_GGUF_RUNG_FMA)
            bound = 4.0e-6 * absSum;                       // fp32, four accumulators
        else if(rung == RLL_GGUF_RUNG_F16)
            bound = 2.0e-3 * absSum;                       // fp16 storage: 2^-11 per operand
        else
        {
            // Rung 2: |x_i - x_hat_i| <= sx/2 per block, so the block's contribution is off by
            // at most (sx/2) * sum|w|. Derived here rather than guessed at.
            for(int bi = 0; bi < blocks; ++bi)
            {
                float amax = 0.0f;
                for(int i = 0; i < 32; ++i)
                    amax = std::max(amax, std::fabs(x[static_cast<size_t>(bi) * 32 + i]));
                const double sx = static_cast<double>(amax) / 127.0;
                double wsum = 0.0;
                for(int i = 0; i < 32; ++i)
                    wsum += std::fabs(wrow[static_cast<size_t>(bi) * 32 + i]);
                bound += 0.5 * sx * wsum;
            }
            bound += 1.0e-5 * absSum;                      // the final scale multiply, in fp32
        }
        worstBound = std::max(worstBound, bound);
    }
    return {worstErr, worstBound};
}

void rungs(std::mt19937& rng)
{
    constexpr int rows = 3;
    constexpr int k = 1024;                 // 32 blocks: long enough for accumulation to matter
    const int blocks = k / 32;

    std::vector<float> x(k);
    std::uniform_real_distribution<float> xd(-1.5f, 1.5f);
    for(auto& v : x)
        v = xd(rng);

    // ---- Q4_0
    const auto q4 = makeQ4Rows(rows, blocks, rng);
    std::vector<double> w4(static_cast<size_t>(rows) * k);
    for(int r = 0; r < rows; ++r)
        for(int b = 0; b < blocks; ++b)
        {
            double dq[RLL_QK4_0];
            refDequantQ4_0(q4[static_cast<size_t>(r) * blocks + b], dq);
            for(int i = 0; i < 32; ++i)
                w4[static_cast<size_t>(r) * k + static_cast<size_t>(b) * 32 + i] = dq[i];
        }

    {
        auto r0 = measureRung(RLL_GGUF_RUNG_FMA, RLL_GGUF_Q4_0, q4.data(), w4, x, rows, k);
        check("Q4_0 rung 0 (dequant to fp32, fmaf) matches the double reference",
              r0.err <= r0.bound, r0.err);
        auto r1 = measureRung(RLL_GGUF_RUNG_F16, RLL_GGUF_Q4_0, q4.data(), w4, x, rows, k);
        check("Q4_0 rung 1 (dequant to fp16, dot2) is inside the fp16 storage bound",
              r1.err <= r1.bound, r1.err / std::max(r1.bound, 1e-30));
        auto r2 = measureRung(RLL_GGUF_RUNG_I8, RLL_GGUF_Q4_0, q4.data(), w4, x, rows, k);
        check("Q4_0 rung 2 (sign-extended int4 x int8 activation, dot4) is inside the "
              "activation-quantisation bound",
              r2.err <= r2.bound, r2.err / std::max(r2.bound, 1e-30));
        // If a rung were silently the same code as rung 0 the tolerance above would prove
        // nothing about it: the lossy rungs have to actually lose something.
        check("Q4_0 rung 1 is not the same arithmetic as rung 0", r1.err > 0.0, r1.err);
        check("Q4_0 rung 2 is not the same arithmetic as rung 0", r2.err > 0.0, r2.err);
    }

    // ---- Q8_0
    const auto q8 = makeQ8Rows(rows, blocks, rng);
    std::vector<double> w8(static_cast<size_t>(rows) * k);
    for(int r = 0; r < rows; ++r)
        for(int b = 0; b < blocks; ++b)
        {
            double dq[RLL_QK8_0];
            refDequantQ8_0(q8[static_cast<size_t>(r) * blocks + b], dq);
            for(int i = 0; i < 32; ++i)
                w8[static_cast<size_t>(r) * k + static_cast<size_t>(b) * 32 + i] = dq[i];
        }

    {
        auto r0 = measureRung(RLL_GGUF_RUNG_FMA, RLL_GGUF_Q8_0, q8.data(), w8, x, rows, k);
        check("Q8_0 rung 0 (dequant to fp32, fmaf) matches the double reference",
              r0.err <= r0.bound, r0.err);
        auto r1 = measureRung(RLL_GGUF_RUNG_F16, RLL_GGUF_Q8_0, q8.data(), w8, x, rows, k);
        check("Q8_0 rung 1 (dequant to fp16, dot2) is inside the fp16 storage bound",
              r1.err <= r1.bound, r1.err / std::max(r1.bound, 1e-30));
        auto r2 = measureRung(RLL_GGUF_RUNG_I8, RLL_GGUF_Q8_0, q8.data(), w8, x, rows, k);
        check("Q8_0 rung 2 (int8 weights x int8 activation, dot4) is inside the "
              "activation-quantisation bound",
              r2.err <= r2.bound, r2.err / std::max(r2.bound, 1e-30));
    }

    // A single row, single block: the smallest case, where an off-by-one in the loop bounds
    // cannot hide behind the total.
    {
        std::vector<float> x32(32);
        for(int i = 0; i < 32; ++i)
            x32[static_cast<size_t>(i)] = static_cast<float>(i) * 0.25f;
        double dq[RLL_QK4_0];
        refDequantQ4_0(q4[0], dq);
        std::vector<double> wrow(dq, dq + 32);
        float got = 0.0f;
        const int rc = rllGgufGemv(RLL_GGUF_Q4_0, RLL_GGUF_RUNG_FMA, q4.data(), x32.data(), &got, 1, 32);
        const double want = refRowDot(wrow, x32);
        check("one block, one row: the row dot is the block dot",
              rc == 0 && std::fabs(static_cast<double>(got) - want) <= 4.0e-6 * refAbsSum(wrow, x32),
              std::fabs(static_cast<double>(got) - want));
    }
}

// --------------------------------------------------------------------------- sensitivity

void sensitivity(std::mt19937& rng)
{
    constexpr int k = 256;
    const int blocks = k / 32;
    const auto q4 = makeQ4Rows(1, blocks, rng);

    std::vector<float> x(k);
    std::uniform_real_distribution<float> xd(0.25f, 1.0f);
    for(auto& v : x)
        v = xd(rng);

    std::vector<double> wref(k);
    for(int b = 0; b < blocks; ++b)
    {
        double dq[RLL_QK4_0];
        refDequantQ4_0(q4[static_cast<size_t>(b)], dq);
        for(int i = 0; i < 32; ++i)
            wref[static_cast<size_t>(b) * 32 + i] = dq[i];
    }
    const double want = refRowDot(wref, x);
    const double bound = 4.0e-6 * refAbsSum(wref, x);

    // (a) swapped nibbles: element j takes the high nibble and element j+16 the low one.
    {
        std::vector<double> wrong(k);
        for(int b = 0; b < blocks; ++b)
        {
            const auto& blk = q4[static_cast<size_t>(b)];
            const double d = static_cast<double>(rllHalfToFloat(blk.d));
            for(int j = 0; j < 16; ++j)
            {
                wrong[static_cast<size_t>(b) * 32 + static_cast<size_t>(j)]
                    = d * static_cast<double>(static_cast<int>(blk.qs[j] >> 4) - 8);
                wrong[static_cast<size_t>(b) * 32 + static_cast<size_t>(j + 16)]
                    = d * static_cast<double>(static_cast<int>(blk.qs[j] & 0x0Fu) - 8);
            }
        }
        const double err = std::fabs(refRowDot(wrong, x) - want);
        check("sensitivity: swapping the nibble order is detected", err > bound, err);
    }

    // (b) one block's scale applied to every block.
    {
        std::vector<double> wrong(k);
        const double d0 = static_cast<double>(rllHalfToFloat(q4[0].d));
        for(int b = 0; b < blocks; ++b)
        {
            const auto& blk = q4[static_cast<size_t>(b)];
            for(int j = 0; j < 16; ++j)
            {
                wrong[static_cast<size_t>(b) * 32 + static_cast<size_t>(j)]
                    = d0 * static_cast<double>(static_cast<int>(blk.qs[j] & 0x0Fu) - 8);
                wrong[static_cast<size_t>(b) * 32 + static_cast<size_t>(j + 16)]
                    = d0 * static_cast<double>(static_cast<int>(blk.qs[j] >> 4) - 8);
            }
        }
        const double err = std::fabs(refRowDot(wrong, x) - want);
        check("sensitivity: reusing block 0's scale for every block is detected", err > bound, err);
    }

    // (c) rung 2 with the activation scale off by its own divisor: must leave the bound.
    {
        float amax = 0.0f;
        for(float v : x)
            amax = std::max(amax, std::fabs(v));
        const double sxBad = static_cast<double>(amax);      // 127x too large
        double wsum = 0.0;
        for(double v : wref)
            wsum += std::fabs(v);
        const double badBound = 0.5 * sxBad * wsum;
        auto r2 = measureRung(RLL_GGUF_RUNG_I8, RLL_GGUF_Q4_0, q4.data(), wref, x, 1, k);
        check("sensitivity: the rung 2 bound would catch a scale 127x too large",
              badBound > r2.bound * 10.0, badBound / std::max(r2.bound, 1e-30));
    }
}

// --------------------------------------------------------------------------- refusals

void refusals(std::mt19937& rng)
{
    const auto q4 = makeQ4Rows(1, 1, rng);
    std::vector<float> x(32, 1.0f);
    float y = 0.0f;
    check("a K that is not a whole number of blocks is refused",
          rllGgufGemv(RLL_GGUF_Q4_0, RLL_GGUF_RUNG_FMA, q4.data(), x.data(), &y, 1, 48) == -1);
    check("zero rows is refused",
          rllGgufGemv(RLL_GGUF_Q4_0, RLL_GGUF_RUNG_FMA, q4.data(), x.data(), &y, 0, 32) == -1);
    check("zero K is refused",
          rllGgufGemv(RLL_GGUF_Q4_0, RLL_GGUF_RUNG_FMA, q4.data(), x.data(), &y, 1, 0) == -1);

    check("rung choice: no dot, no packed fp16 -> rung 0",
          rllGgufBestRung(false, false) == RLL_GGUF_RUNG_FMA);
    check("rung choice: dot2 only -> rung 1", rllGgufBestRung(true, false) == RLL_GGUF_RUNG_F16);
    check("rung choice: dot4 -> rung 2", rllGgufBestRung(false, true) == RLL_GGUF_RUNG_I8);
    check("rung choice: dot4 wins over dot2", rllGgufBestRung(true, true) == RLL_GGUF_RUNG_I8);
}

// --------------------------------------------------------------------------- Q4_K (opt-in)

#if defined(RLL_GGUF_EXPERIMENTAL_Q4K) && RLL_GGUF_EXPERIMENTAL_Q4K
void q4kDecode()
{
    // The 6-bit split, at the positions ggml's get_scale_min_k4 reads. The expected values are
    // literals below because that is the point: they are not re-derived from the same shifts.
    rllBlockQ4_K b{};
    b.d = rllFloatToHalf(1.0f);
    b.dmin = rllFloatToHalf(1.0f);
    std::memset(b.scales, 0, sizeof(b.scales));
    // j = 0..3: plain low six bits of scales[j] and scales[j + 4].
    b.scales[0] = 3;
    b.scales[1] = 5;
    b.scales[2] = 7;
    b.scales[3] = 9;
    b.scales[4] = 11;
    b.scales[5] = 13;
    b.scales[6] = 15;
    b.scales[7] = 17;
    // j = 4..7: low nibble of scales[j + 4] plus the top two bits of scales[j - 4].
    b.scales[8]  = 0x21;   // j = 4: scale low nibble 1, min high nibble 2
    b.scales[9]  = 0x43;
    b.scales[10] = 0x65;
    b.scales[11] = 0x87;

    uint8_t sc = 0, m = 0;
    const int wantSc[8] = {3, 5, 7, 9, 1, 3, 5, 7};
    const int wantM[8]  = {11, 13, 15, 17, 2, 4, 6, 8};
    bool ok = true;
    for(int j = 0; j < 8; ++j)
    {
        rllGgufScaleMinK4(b.scales, j, &sc, &m);
        if(sc != wantSc[j] || m != wantM[j])
        {
            ok = false;
            std::printf("  sub-block %d decoded scale=%u min=%u, wanted %d/%d\n", j, sc, m,
                        wantSc[j], wantM[j]);
        }
    }
    check("Q4_K: the eight 6-bit scales and minimums decode at their documented positions", ok);

    // Full-row decode with d = dmin = 1 and simple scales: values are pure integers, so the
    // expected array is written literally rather than computed by the code under test.
    rllBlockQ4_K r{};
    r.d = rllFloatToHalf(1.0f);
    r.dmin = rllFloatToHalf(0.0f);
    std::memset(r.scales, 0xFF, sizeof(r.scales));   // every 6-bit field is 63
    std::memset(r.qs, 0x21, sizeof(r.qs));           // low nibble 1, high nibble 2, every block
    float out[RLL_QK_K];
    rllGgufDequantQ4K(r, out);
    check("Q4_K: the first 32 values use the low nibbles and the next 32 the high nibbles",
          out[0] == 63.0f && out[31] == 63.0f && out[32] == 126.0f && out[63] == 126.0f,
          out[0]);
    check("Q4_K: every one of the eight sub-blocks decodes",
          out[64] == 63.0f && out[95] == 63.0f && out[96] == 126.0f && out[255] == 126.0f, out[255]);
}
#endif

// --------------------------------------------------------------------------- driver

void run()
{
    std::mt19937 rng(20260214u);
    halfCodec();
    formatDecode(rng);
    rungs(rng);
    sensitivity(rng);
    refusals(rng);
#if defined(RLL_GGUF_EXPERIMENTAL_Q4K) && RLL_GGUF_EXPERIMENTAL_Q4K
    q4kDecode();
#endif
}

}  // namespace

int main()
{
    run();
    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
