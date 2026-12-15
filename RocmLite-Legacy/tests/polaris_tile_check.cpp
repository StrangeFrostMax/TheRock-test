// The 580's eight-row tile, executed on the host against a reference GEMM and against the matvec.
//
// Same arrangement as `polaris_gemv_check.cpp`: the shipped source, compiled as plain C++, run
// here. The host build's LDS tree is a pass-through, so each check sums the 64 lane partials
// itself and says so; the reduction is the device's claim, not this file's.
//
// The tile's *reason to exist* -- one activation read per block instead of one per row -- is a
// property of the source, not of the numbers: a tile that re-read inside the row loop computes
// exactly the same values. That check therefore lives in `tests/test_polaris.py`, where a source
// mutation can be counted against it.
//
//   g++ -std=c++17 -O2 -I compat/rocmlite tests/polaris_tile_check.cpp -o /tmp/polaris_tile_check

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

double ref_half_to_double(uint16_t h)
{
    const int sign = (h >> 15) & 1;
    const int exp  = (h >> 10) & 0x1F;
    const int mant = h & 0x3FF;
    if(exp == 0x1F)
        return mant ? NAN : (sign ? -INFINITY : INFINITY);
    const double v = exp == 0 ? std::ldexp(static_cast<double>(mant), -24)
                              : std::ldexp(1.0 + static_cast<double>(mant) / 1024.0, exp - 15);
    return sign ? -v : v;
}

/// A whole row of dequantised weights, in double.
void ref_row(const piBlockQ4_0* row, int nblocks, std::vector<double>& out)
{
    out.assign(static_cast<size_t>(nblocks) * PG_QK, 0.0);
    for(int b = 0; b < nblocks; ++b)
    {
        const double d = ref_half_to_double(row[b].d);
        for(int j = 0; j < PG_QK / 2; ++j)
        {
            out[static_cast<size_t>(b) * PG_QK + j] = d * ((row[b].qs[j] & 0x0F) - 8);
            out[static_cast<size_t>(b) * PG_QK + j + PG_QK / 2] = d * ((row[b].qs[j] >> 4) - 8);
        }
    }
}

/// The block's integer product in 64 bits, from the format definition.
int64_t ref_block_int_dot(const piBlockQ4_0& w, const piBlockQ8_0& a)
{
    int64_t sum = 0;
    for(int j = 0; j < PG_QK / 2; ++j)
    {
        sum += static_cast<int64_t>((w.qs[j] & 0x0F) - 8) * a.qs[j];
        sum += static_cast<int64_t>((w.qs[j] >> 4) - 8) * a.qs[j + PG_QK / 2];
    }
    return sum;
}

std::mt19937 g_rng(20261215u);

int   rnd(int lo, int hi) { return lo + static_cast<int>(g_rng() % static_cast<uint32_t>(hi - lo + 1)); }
float unit() { return static_cast<float>(rnd(-1000000, 1000000)) / 1000000.0f; }

piBlockQ4_0 random_q4_0()
{
    piBlockQ4_0 b;
    b.d = pgFloatToHalf(static_cast<float>(rnd(1, 200)) / 1000.0f);
    for(int i = 0; i < PG_QK / 2; ++i)
        b.qs[i] = static_cast<uint8_t>(g_rng() & 0xFFu);
    return b;
}

// --------------------------------------------------------------------------- the tile

void tile()
{
    const int nblocks = 12;
    std::vector<std::vector<piBlockQ4_0>> rows(PG_ROWS, std::vector<piBlockQ4_0>(nblocks));
    std::vector<const piBlockQ4_0*>       rowptr(PG_ROWS);
    std::vector<std::vector<piBlockI4_32>> packed(PG_ROWS, std::vector<piBlockI4_32>(nblocks));
    std::vector<const piBlockI4_32*>      packedptr(PG_ROWS);
    std::vector<piBlockQ8_0>              act(nblocks);
    std::vector<float>                    x(static_cast<size_t>(nblocks) * PG_QK);

    for(int trial = 0; trial < 40; ++trial)
    {
        for(int r = 0; r < PG_ROWS; ++r)
        {
            for(int b = 0; b < nblocks; ++b)
                rows[r][b] = random_q4_0();
            rowptr[r] = rows[r].data();
            piRepackQ4_0ToI4_32(rows[r].data(), packed[r].data(), nblocks);
            packedptr[r] = packed[r].data();
        }
        for(int i = 0; i < nblocks * PG_QK; ++i)
            x[i] = unit() * 4.0f;
        piQuantiseRowQ8_0(x.data(), act.data(), nblocks * PG_QK);

        // The wave: 64 lane partials summed per row.
        std::vector<double> wave(PG_ROWS, 0.0);
        std::vector<double> wave_packed(PG_ROWS, 0.0);
        for(int lane = 0; lane < PG_WAVE; ++lane)
        {
            float out_q4[PG_ROWS];
            float out_i4[PG_ROWS];
            piGemmTileQ4_0(rowptr.data(), act.data(), nblocks, lane, nullptr, out_q4);
            piGemmTileI4_32(packedptr.data(), act.data(), nblocks, lane, nullptr, out_i4);
            for(int r = 0; r < PG_ROWS; ++r)
            {
                wave[r] += out_q4[r];
                wave_packed[r] += out_i4[r];
            }
        }

        // Reference 1: the integer work in double, from the dequantised weights and the *stored*
        // activation bytes -- exact by construction, so a mismatch is a bug and not rounding.
        std::vector<double> wrow;
        for(int r = 0; r < PG_ROWS; ++r)
        {
            // 1e-5, not 1e-6: the tile accumulates twelve block contributions in fp32, and a row
            // whose terms cancel can lose relative precision that the float has no bits left for.
            // The *integer* work is exact and is asserted exactly elsewhere; this is the float
            // scaling path.
            double exact = 0.0;
            for(int b = 0; b < nblocks; ++b)
                exact += ref_half_to_double(rows[r][b].d) * ref_half_to_double(act[b].d)
                         * static_cast<double>(ref_block_int_dot(rows[r][b], act[b]));
            checkClose("a tile row equals the exact double reference", wave[r], exact, 1e-5);
            checkClose("the repacked tile equals the on-disk tile", wave_packed[r], wave[r], 1e-5);
        }

        // Reference 2: the matvec. Eight independent `piGemvRowQ4_0` calls must produce the tile,
        // or the tile indexes its rows wrongly -- which is the mistake a GEMM reference written
        // from the same idea as the kernel would not catch.
        for(int r = 0; r < PG_ROWS; ++r)
        {
            double matvec = 0.0;
            for(int lane = 0; lane < PG_WAVE; ++lane)
                matvec += piGemvRowQ4_0(rowptr[r], act.data(), nblocks, lane, nullptr);
            checkClose("a tile row equals the same row through the matvec", wave[r], matvec, 1e-6);
        }

        // The tile against the fp32 reference (activation quantisation included): inside the
        // bound the quantiser implies, per row.
        for(int r = 0; r < PG_ROWS; ++r)
        {
            ref_row(rows[r].data(), nblocks, wrow);
            double fp32_ref = 0.0;
            double bound    = 0.0;
            for(int b = 0; b < nblocks; ++b)
            {
                double abs_w = 0.0;
                for(int i = 0; i < PG_QK; ++i)
                {
                    const double w = wrow[static_cast<size_t>(b) * PG_QK + i];
                    fp32_ref += w * static_cast<double>(x[static_cast<size_t>(b) * PG_QK + i]);
                    abs_w += std::fabs(w);
                }
                bound += abs_w * 0.5 * ref_half_to_double(act[b].d);
            }
            check("a tile row stays inside the activation-quantisation bound",
                  std::fabs(wave[r] - fp32_ref) <= bound,
                  bound > 0.0 ? std::fabs(wave[r] - fp32_ref) / bound : 0.0);
        }
    }
}

}  // namespace

int main()
{
    tile();

    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
