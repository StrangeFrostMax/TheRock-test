// Tiled attention, executed on the host against the untiled kernel that ships.
//
// `attention.hpp` listed "tiled KV over LDS" with the others under "cannot be validated without a
// GPU". The numbers can be. This file runs the tiled path and compares it, element for element,
// against `rllAttentionRow` -- the reference is the shipped implementation, so the comparison is
// between two kernels rather than between a kernel and a spreadsheet.
//
// What is checked:
//   * a KV length that divides the tile and one that does not (the tail),
//   * a KV length shorter than one tile, i.e. the loop never reaches a full stage,
//   * every mask kind, ALiBi, GQA and a paged cache -- the tiled path must inherit all of them,
//     because it calls the same `rllAttentionAllowed` and `rllKvRow`,
//   * a fully masked row (zero, not NaN), through the tiled path's own `l == 0` branch,
//   * the read counts and the LDS footprint, as arithmetic,
//   * mutation: a stage that is one tile stale must change the answer.
//
//   g++ -std=c++17 -O2 -I compat -DROCMLITE_ATTENTION_HOST tests/attention_tile_check.cpp

#define ROCMLITE_ATTENTION_HOST 1
#include "rocmlite/attention.hpp"
#include "rocmlite/attention_tile.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

using rocmlite::AttentionMask;
using rocmlite::AttentionParams;

int        checks    = 0;
int        failures  = 0;
const bool wantNames = std::getenv("ROCMLITE_CHECK_NAMES") != nullptr;

void check(const char* name, bool ok, double detail = 0.0)
{
    ++checks;
    if(wantNames)
        std::printf("CHECK %s\n", name);
    if(!ok)
    {
        ++failures;
        std::printf("FAIL %s (%.17g)\n", name, detail);
    }
}

std::mt19937 rng(20251215u);

std::vector<float> randomRows(int rows, int hd)
{
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float>                     v(static_cast<std::size_t>(rows) * hd);
    for(auto& x : v) x = d(rng);
    return v;
}

/// A paged cache with a scrambled block table: the same trick `attention_check.cpp` uses, so that an
/// identity mapping cannot hide a gather bug.
struct Paged
{
    std::vector<float> data;
    std::vector<int>   table;
    int                block_size = 4;
    int                num_blocks = 0;
    int                kv_len     = 0;
    int                hd         = 0;
};

Paged makePaged(int kv_len, int hd, int kv_heads)
{
    Paged p;
    p.hd         = hd;
    p.kv_len     = kv_len;
    p.block_size = 4;
    p.num_blocks = (kv_len + p.block_size - 1) / p.block_size;
    p.data       = randomRows(kv_heads * p.num_blocks * p.block_size, hd);
    p.table.resize(static_cast<std::size_t>(p.num_blocks));
    for(int i = 0; i < p.num_blocks; ++i) p.table[static_cast<std::size_t>(i)] = i;
    // A deterministic scramble: reverse, then rotate by one.
    std::reverse(p.table.begin(), p.table.end());
    if(p.num_blocks > 1) std::rotate(p.table.begin(), p.table.begin() + 1, p.table.end());
    return p;
}

AttentionParams baseParams(int q_len, int kv_len, int hd, int q_heads, int kv_heads)
{
    AttentionParams p;
    p.q_len    = q_len;
    p.kv_len   = kv_len;
    p.head_dim = hd;
    p.q_heads  = q_heads;
    p.kv_heads = kv_heads;
    p.scale    = 1.0f / std::sqrt(static_cast<float>(hd));
    return p;
}

/// One query row through both paths, returning the larger absolute difference.
double compareRow(const AttentionParams& p, const std::vector<float>& q, const void* k, const void* v,
                  int qh, int qi)
{
    const int hd = p.head_dim;
    std::vector<float> ref(static_cast<std::size_t>(hd), 0.0f);
    std::vector<float> tiled(static_cast<std::size_t>(hd), 0.0f);
    std::vector<float> acc(static_cast<std::size_t>(hd), 0.0f);
    std::vector<float> kstage(static_cast<std::size_t>(rocmlite::RLL_ATT_KV_TILE) * hd, 0.0f);
    std::vector<float> vstage(static_cast<std::size_t>(rocmlite::RLL_ATT_KV_TILE) * hd, 0.0f);

    const float* q_row = q.data() + (static_cast<std::size_t>(qh) * p.q_len + qi) * hd;
    rocmlite::rllAttentionRow(q_row, k, v, ref.data(), p, qh, qi, acc.data());
    rocmlite::rllAttentionTileRowHost(q_row, k, v, tiled.data(), p, qh, qi, acc.data(), kstage.data(),
                                      vstage.data());

    double worst = 0.0;
    for(int d = 0; d < hd; ++d) worst = std::max(worst, std::fabs(static_cast<double>(ref[static_cast<std::size_t>(d)])
                                                                  - static_cast<double>(tiled[static_cast<std::size_t>(d)])));
    return worst;
}

void check_lengths_and_masks()
{
    const int hd = 16;
    for(int kv_len : {1, 7, 8, 9, 33, 64, 65})
    {
        const int          q_len = 3;
        const auto         q     = randomRows(q_len, hd);
        const auto         kv    = randomRows(kv_len, hd);
        AttentionParams    p     = baseParams(q_len, kv_len, hd, 2, 2);

        double worst = 0.0;
        for(int qh = 0; qh < p.q_heads; ++qh)
            for(int qi = 0; qi < q_len; ++qi)
                worst = std::max(worst, compareRow(p, q, kv.data(), kv.data(), qh, qi));
        check("tiled equals untiled for a plain cache, any kv length", worst < 1e-5, worst);

        for(auto mask : {AttentionMask::causal, AttentionMask::sliding})
        {
            AttentionParams m = p;
            m.mask   = mask;
            m.window = 4;
            worst    = 0.0;
            for(int qh = 0; qh < m.q_heads; ++qh)
                for(int qi = 0; qi < q_len; ++qi)
                    worst = std::max(worst, compareRow(m, q, kv.data(), kv.data(), qh, qi));
            check("tiled equals untiled under a mask", worst < 1e-5, worst);
        }
    }
}

void check_alibi_and_gqa()
{
    const int hd = 16, q_len = 4, kv_len = 37;
    const auto q  = randomRows(q_len, hd);
    const auto kv = randomRows(kv_len, hd);

    AttentionParams p = baseParams(q_len, kv_len, hd, 4, 2);  // GQA, 2:1
    std::vector<float> slopes{0.5f, -0.25f, 0.1f, 0.0f};
    p.alibi_slope = slopes.data();

    double worst = 0.0;
    for(int qh = 0; qh < p.q_heads; ++qh)
        for(int qi = 0; qi < q_len; ++qi)
            worst = std::max(worst, compareRow(p, q, kv.data(), kv.data(), qh, qi));
    check("tiled equals untiled with ALiBi and GQA", worst < 1e-5, worst);
}

void check_paged()
{
    const int hd = 16, q_len = 2, kv_len = 30, kv_heads = 2;
    const auto q = randomRows(q_len, hd);
    Paged      pg = makePaged(kv_len, hd, kv_heads);

    AttentionParams p = baseParams(q_len, kv_len, hd, 2, kv_heads);
    p.block_table     = pg.table.data();
    p.block_size      = pg.block_size;
    p.num_blocks      = pg.num_blocks;

    double worst = 0.0;
    for(int qh = 0; qh < p.q_heads; ++qh)
        for(int qi = 0; qi < q_len; ++qi)
            worst = std::max(worst, compareRow(p, q, pg.data.data(), pg.data.data(), qh, qi));
    check("tiled equals untiled through a paged, scrambled cache", worst < 1e-5, worst);
}

void check_fully_masked_row()
{
    const int hd = 8, q_len = 1, kv_len = 12;
    const auto q  = randomRows(q_len, hd);
    const auto kv = randomRows(kv_len, hd);

    std::vector<std::uint8_t> custom(static_cast<std::size_t>(q_len) * kv_len, 0);  // everything masked
    AttentionParams           p = baseParams(q_len, kv_len, hd, 1, 1);
    p.mask                     = AttentionMask::custom;
    p.custom_mask              = custom.data();

    std::vector<float> ref(static_cast<std::size_t>(hd), 0.0f), tiled(static_cast<std::size_t>(hd), 0.0f);
    std::vector<float> acc(static_cast<std::size_t>(hd), 0.0f);
    std::vector<float> kstage(static_cast<std::size_t>(rocmlite::RLL_ATT_KV_TILE) * hd, 0.0f);
    std::vector<float> vstage(static_cast<std::size_t>(rocmlite::RLL_ATT_KV_TILE) * hd, 0.0f);

    rocmlite::rllAttentionRow(q.data(), kv.data(), kv.data(), ref.data(), p, 0, 0, acc.data());
    rocmlite::rllAttentionTileRowHost(q.data(), kv.data(), kv.data(), tiled.data(), p, 0, 0, acc.data(),
                                      kstage.data(), vstage.data());

    bool zero = true, nan = false;
    for(int d = 0; d < hd; ++d)
    {
        zero = zero && (tiled[static_cast<std::size_t>(d)] == 0.0f);
        nan  = nan || std::isnan(tiled[static_cast<std::size_t>(d)]);
    }
    check("a fully masked row is zero, not NaN, through the tiled path", zero && !nan);

    // Mutation: leave one KV element unmasked and the row must stop being zero. Without this, a
    // branch that never ran and a branch that returned zero would be indistinguishable.
    custom[5] = 1;
    rocmlite::rllAttentionTileRowHost(q.data(), kv.data(), kv.data(), tiled.data(), p, 0, 0, acc.data(),
                                      kstage.data(), vstage.data());
    bool stillZero = true;
    for(int d = 0; d < hd; ++d) stillZero = stillZero && (tiled[static_cast<std::size_t>(d)] == 0.0f);
    check("unmasking one position makes the row non-zero", !stillZero);
}

/// A stage that is one tile stale -- i.e. the loop that forgot to re-stage -- must change the answer.
/// This is the tiled path's equivalent of a missing barrier, which sequencing cannot model.
void check_a_stale_stage_is_wrong()
{
    const int hd = 16, kv_len = 32;
    const auto q  = randomRows(1, hd);
    const auto kv = randomRows(kv_len, hd);
    AttentionParams p = baseParams(1, kv_len, hd, 1, 1);

    std::vector<float> acc(static_cast<std::size_t>(hd), 0.0f);
    std::vector<float> kstage(static_cast<std::size_t>(rocmlite::RLL_ATT_KV_TILE) * hd, 0.0f);
    std::vector<float> vstage(static_cast<std::size_t>(rocmlite::RLL_ATT_KV_TILE) * hd, 0.0f);
    std::vector<float> correct(static_cast<std::size_t>(hd), 0.0f);
    std::vector<float> stale(static_cast<std::size_t>(hd), 0.0f);

    rocmlite::rllAttentionTileRowHost(q.data(), kv.data(), kv.data(), correct.data(), p, 0, 0,
                                      acc.data(), kstage.data(), vstage.data());

    // The same loop with the staging call hoisted out: stage the first tile once, then apply it to
    // every tile's indices.
    rocmlite::RllAttTileState st{-INFINITY, 0.0f, 0.0f, 0.0f};
    for(int d = 0; d < hd; ++d) acc[static_cast<std::size_t>(d)] = 0.0f;
    rocmlite::rllAttentionStageKv(kv.data(), kv.data(), p, 0, 0, rocmlite::RLL_ATT_KV_TILE,
                                  kstage.data(), vstage.data());
    for(int j0 = 0; j0 < p.kv_len; j0 += rocmlite::RLL_ATT_KV_TILE)
    {
        const int count = (p.kv_len - j0 < rocmlite::RLL_ATT_KV_TILE) ? (p.kv_len - j0)
                                                                      : rocmlite::RLL_ATT_KV_TILE;
        rocmlite::rllAttentionTileApplyTile(q.data(), p, 0, 0, j0, count, kstage.data(), vstage.data(),
                                           acc.data(), st);
    }
    const float inv = st.l == 0.0f ? 0.0f : 1.0f / st.l;
    for(int d = 0; d < hd; ++d) stale[static_cast<std::size_t>(d)] = acc[static_cast<std::size_t>(d)] * inv;

    double worst = 0.0;
    for(int d = 0; d < hd; ++d)
        worst = std::max(worst, std::fabs(static_cast<double>(correct[static_cast<std::size_t>(d)])
                                          - static_cast<double>(stale[static_cast<std::size_t>(d)])));
    check("a stage that is not refreshed per tile gives a different answer", worst > 1e-4, worst);
}

void check_cost_arithmetic()
{
    const auto c = rocmlite::rllAttentionTileCost(64, 4096, 128);
    check("untiled reads are q_rows * kv_len * hd * 2", c.readsUntilied == 64LL * 4096 * 128 * 2);
    check("tiled reads are kv_len * hd * 2", c.readsTiled == 4096LL * 128 * 2);
    check("the ratio is the query tile", c.readsUntilied / c.readsTiled == rocmlite::RLL_ATT_Q_TILE);
    check("LDS is 8 kB at head_dim 128", c.ldsBytes == 8192, c.ldsBytes);
    check("the stage fits a CU's 64 kB", c.ldsBytes < 65536);
    check("512 barriers for 4096 kv at tile 8", c.barriers == 512, c.barriers);
    // The honest line: the tiling does not reduce the accumulators, and the cost struct says so.
    check("accumulators per thread are still head_dim", c.accumulatorsPerThread == 128);
}

}  // namespace

int main()
{
    check_lengths_and_masks();
    check_alibi_and_gqa();
    check_paged();
    check_fully_masked_row();
    check_a_stale_stage_is_wrong();
    check_cost_arithmetic();

    if(failures != 0)
    {
        std::printf("%d/%d checks FAILED\n", failures, checks);
        return 1;
    }
    std::printf("PASSED: %d checks, 0 failures\n", checks);
    return 0;
}
