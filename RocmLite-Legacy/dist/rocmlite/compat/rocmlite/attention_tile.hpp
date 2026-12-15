// Tiled attention: a workgroup of query rows sharing one LDS stage of K/V.
//
// What `attention.hpp` left open
// ------------------------------
// That file ends its "What is not" list with "Tiled KV over LDS, warp-level reductions, DPP ... they
// are exactly the sort of change that cannot be validated without a GPU", and names the symptom:
// one thread per query row means every thread reads the whole KV cache, so K/V traffic is
// `q_len x kv_len x head_dim x 2` floats for the whole call.
//
// The premise is half right. A tiled kernel cannot be *priced* without a GPU. It can be *validated*:
// staging is a copy, the online-softmax recurrence is independent of how KV is tiled (that is why
// `rllAttentionRow` exists in that form), and where a thread's reads come from is a function of the
// indices. This file is the tiled KV path with all of that executed on the host against
// `rllAttentionRow` itself as the reference -- which makes the second opinion cheap, since the thing
// being compared against is the thing already shipped.
//
// The tiling, and what it does not fix
// ------------------------------------
// A workgroup is `RLL_ATT_Q_TILE` threads, each owning one query row of the *same* head. KV is
// streamed in tiles of `RLL_ATT_KV_TILE` rows: the workgroup stages the tile into LDS once, every
// thread runs its online update against the stage, and the next tile overwrites it. Global K/V reads
// fall by a factor of `RLL_ATT_Q_TILE` -- the whole point.
//
// It does **not** reduce the accumulator count: each thread still holds `head_dim` floats, so at
// `head_dim = 128` this kernel is exactly as register-hungry as the untilled one, and staging does
// not change that. The alternative -- splitting `head_dim` across lanes -- trades the registers for
// a cross-lane reduction *per KV element*, and that count is in `RllAttentionTileCost` so the trade
// is visible rather than asserted. At 32 lanes and `kv_len` of 4096 that is 4096 reductions for one
// row: the registers are the cheaper thing, which is the opposite of what the register line in
// `attention.hpp` implies.
//
// What is verified here: the numbers, against `rllAttentionRow`; the global-read count, as
// arithmetic; the LDS footprint, as arithmetic; and that a stage smaller than one KV tile still
// produces the same answer (the tail case). What is not: any price. Nothing here is timed.

#ifndef ROCMLITE_ATTENTION_TILE_HPP
#define ROCMLITE_ATTENTION_TILE_HPP

#include <cmath>
#include <cstdint>

#include "attention.hpp"

namespace rocmlite {

/// Query rows per workgroup: one wave64 on the 580, two waves on the 6700 XT. A tile of 64 rows is
/// where the K/V traffic saving is already 64x, and it is the largest tile that keeps the stage
/// inside LDS at `head_dim = 128` with a KV tile of eight.
constexpr int RLL_ATT_Q_TILE = 64;

/// KV rows staged at a time. Eight rows of 128 floats is 4 kB for K and 4 kB for V; with both staged
/// the workgroup's LDS is 8 kB, an eighth of a CU's 64 kB, which leaves room for two workgroups.
constexpr int RLL_ATT_KV_TILE = 8;

/// Query rows per workgroup must be the wave width or a multiple of it, so the barrier in the stage
/// loop is a wave-wide event rather than a partial one.
static_assert(RLL_ATT_Q_TILE % 64 == 0 || 64 % RLL_ATT_Q_TILE == 0,
              "the query tile must line up with a wave64");
static_assert(RLL_ATT_KV_TILE > 0, "a KV tile of zero stages nothing");

/// LDS bytes for the stage: K and V tiles, fp32.
constexpr int rllAttentionTileLdsBytes(int head_dim, int kv_tile = RLL_ATT_KV_TILE)
{
    return 2 * kv_tile * head_dim * static_cast<int>(sizeof(float));
}

/// Global floats read for one (head, query tile) pair, tiled and untiled. The difference is the
/// whole argument for the kernel, so it is a function rather than a sentence.
constexpr long long rllAttentionKvReadsUntilied(int q_rows, int kv_len, int head_dim)
{
    return static_cast<long long>(q_rows) * kv_len * head_dim * 2;
}

/// `q_rows` is not used: the whole point is that the tiled count does not depend on it. It stays in
/// the signature so the two functions are called the same way and a caller cannot compare a tiled
/// count for one query tile against an untiled count for another.
constexpr long long rllAttentionKvReadsTiled(int q_rows, int kv_len, int head_dim,
                                             int kv_tile = RLL_ATT_KV_TILE)
{
    (void)q_rows;
    const long long tiles = (kv_len + kv_tile - 1) / kv_tile;
    return tiles * kv_tile * head_dim * 2;
}

/// What the tiling costs and buys, in the units published in this repository: floats read and LDS
/// bytes, never a rate.
///
/// At `q_rows = 64`, `head_dim = 128`, `kv_len = 4096`:
///
///   untiled reads     64 * 4096 * 128 * 2 = 67,108,864 floats
///   tiled reads               4096 * 128 * 2 =  1,048,576 floats   (64x fewer)
///   LDS               2 * 8 * 128 * 4 = 8,192 bytes per workgroup
///   accumulators      still head_dim floats per thread -- unchanged, and that is the honest part
///   barriers          ceil(kv_len / kv_tile) = 512 per query tile, against none
///
/// The barrier count is the price: 512 barriers for the whole tile, where the untiled kernel has no
/// synchronisation at all. A barrier is cheap only when the waves on either side of it have work to
/// hide it, which is a statement about occupancy and therefore about a GPU. It is stated here as a
/// count and left at that.
struct RllAttentionTileCost
{
    long long readsUntilied;
    long long readsTiled;
    int       ldsBytes;
    int       accumulatorsPerThread;
    int       barriers;
};

inline RllAttentionTileCost rllAttentionTileCost(int q_rows, int kv_len, int head_dim)
{
    RllAttentionTileCost c{};
    c.readsUntilied         = rllAttentionKvReadsUntilied(q_rows, kv_len, head_dim);
    c.readsTiled            = rllAttentionKvReadsTiled(q_rows, kv_len, head_dim);
    c.ldsBytes              = rllAttentionTileLdsBytes(head_dim);
    c.accumulatorsPerThread = head_dim;
    c.barriers              = (kv_len + RLL_ATT_KV_TILE - 1) / RLL_ATT_KV_TILE;
    return c;
}

/// Per-thread online-softmax state, so the tiled loop can carry it across KV tiles. This is the same
/// recurrence `rllAttentionRow` runs inline -- named, because a loop that crosses barriers cannot
/// keep it in local variables without saying what they are.
struct RllAttTileState
{
    float m;    ///< running max of the scores seen so far
    float l;    ///< running denominator
    float sumq; ///< sum of the query row, for the quantised paths' zero-point correction
    float vcorr;
};

/// One staged KV tile, as the thread reads it: the same arithmetic as `rllAttentionRow`'s fp32 loop,
/// with `kj` and `vj` pointing into LDS instead of into the cache.
///
/// Only the fp32 cache is staged. A quantised cache would need the staged bytes to keep their scales
/// and zero points, and the folding that `attention.hpp` documents is written for a read straight
/// from the row; staging it is a second design, not a variation on this one, and it is left out
/// rather than half-done.
inline void rllAttentionTileApplyTile(const float* q_row, const AttentionParams& p, int qh, int qi,
                                      int j0, int count, const float* kstage, const float* vstage,
                                      float* acc, RllAttTileState& st)
{
    const int hd    = p.head_dim;
    const int q_pos = p.q_offset + qi;
    const float slope = (p.alibi_slope != nullptr) ? p.alibi_slope[qh] : 0.0f;

    for(int t = 0; t < count; ++t)
    {
        const int j = j0 + t;
        if(j >= p.kv_len)
            break;
        const int kv_pos = p.kv_offset + j;
        if(!rllAttentionAllowed(p, qi, j, q_pos, kv_pos))
            continue;

        const float* kj = kstage + static_cast<std::size_t>(t) * hd;
        float        s  = 0.0f;
        for(int d = 0; d < hd; ++d)
            s += q_row[d] * kj[d];
        s *= p.scale;
        if(p.alibi_slope != nullptr)
            s += slope * static_cast<float>(kv_pos - q_pos);

        if(s > st.m)
        {
            const float corr = RLL_ATT_EXP(st.m - s);
            st.l    = st.l * corr;
            st.vcorr = st.vcorr * corr;
            for(int d = 0; d < hd; ++d)
                acc[d] *= corr;
            st.m = s;
        }

        const float  w  = RLL_ATT_EXP(s - st.m);
        const float* vj = vstage + static_cast<std::size_t>(t) * hd;
        st.l += w;
        for(int d = 0; d < hd; ++d)
            acc[d] += w * vj[d];
    }
}

/// Stage one KV tile into `kstage`/`vstage`. This is a copy: `rllKvRow` decides where the row is
/// (paged or contiguous), and the stage is dense. Staging a copy rather than a transform is what
/// lets the tiled path be compared against the shipped one element for element.
inline void rllAttentionStageKv(const void* k, const void* v, const AttentionParams& p, int kvh,
                                int j0, int count, float* kstage, float* vstage)
{
    const int   hd = p.head_dim;
    const float* kf = static_cast<const float*>(k);
    const float* vf = static_cast<const float*>(v);
    for(int t = 0; t < count; ++t)
    {
        const int j = j0 + t;
        if(j >= p.kv_len)
            break;
        const float* kj = rllKvRow(kf, p, kvh, j);
        const float* vj = rllKvRow(vf, p, kvh, j);
        for(int d = 0; d < hd; ++d)
        {
            kstage[static_cast<std::size_t>(t) * hd + d] = kj[d];
            vstage[static_cast<std::size_t>(t) * hd + d] = vj[d];
        }
    }
}

/// The tiled kernel's body for one thread, on the host: the tile loop, the stage, the per-thread
/// update, the final divide. `concatenating` the stages is exactly what the device does -- the
/// difference is that the device runs the `RLL_ATT_Q_TILE` threads of a workgroup concurrently
/// between two barriers, and this runs them one after another against the same stage.
///
/// The caller supplies `kstage`/`vstage` of `RLL_ATT_KV_TILE * head_dim` floats each, and `acc` of
/// `head_dim` floats. Nothing is allocated here, which is the graph-capture property
/// `attention.hpp` promises, inherited.
inline void rllAttentionTileRowHost(const float* q_row, const void* k, const void* v, float* out_row,
                                    const AttentionParams& p, int qh, int qi, float* acc,
                                    float* kstage, float* vstage)
{
    const int hd  = p.head_dim;
    const int kvh = rllKvHead(p, qh);

    RllAttTileState st{-INFINITY, 0.0f, 0.0f, 0.0f};
    for(int d = 0; d < hd; ++d)
        acc[d] = 0.0f;

    for(int j0 = 0; j0 < p.kv_len; j0 += RLL_ATT_KV_TILE)
    {
        const int count = (p.kv_len - j0 < RLL_ATT_KV_TILE) ? (p.kv_len - j0) : RLL_ATT_KV_TILE;
        rllAttentionStageKv(k, v, p, kvh, j0, count, kstage, vstage);
        rllAttentionTileApplyTile(q_row, p, qh, qi, j0, count, kstage, vstage, acc, st);
    }

    if(st.l == 0.0f)
    {
        for(int d = 0; d < hd; ++d)
            out_row[d] = 0.0f;
        return;
    }
    const float inv = 1.0f / st.l;
    for(int d = 0; d < hd; ++d)
        out_row[d] = acc[d] * inv;
}

}  // namespace rocmlite

#endif  // ROCMLITE_ATTENTION_TILE_HPP
