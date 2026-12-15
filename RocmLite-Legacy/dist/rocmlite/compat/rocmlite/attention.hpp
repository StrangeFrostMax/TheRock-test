// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// RocmLite-Legacy: fused attention for targets with no matrix cores
// (gfx1031 / Navi 22, RDNA2, wave32; gfx803 / Polaris, GCN4, wave64).
//
// What this is
// ------------
// One implementation of scaled-dot-product attention, written as an algorithm rather than a
// kernel body, so the *same* code runs:
//
//   * on the host, against a naive reference, under `-DROCMLITE_ATTENTION_HOST` (this is what
//     `tests/attention_check.cpp` exercises), and
//   * on the device inside `rllAttentionKernel` below.
//
// That split is deliberate. Attention is where a mask or a scaling mistake is invisible: the
// numbers still look plausible, and nobody notices until a model talks nonsense. Making the math
// host-testable means every variant here is compared against a double-precision reference on every
// commit, instead of being "obviously right" in a kernel nobody can run in CI.
//
// Supported shapes and variants (all tested):
//   * multi-head (MHA), multi-query (MQA) and grouped-query (GQA) attention
//   * no mask, causal, and sliding-window masks
//   * ALiBi-style per-head linear position bias
//   * prefill (q_len > 1) and decode (q_len == 1)
//   * contiguous KV, and paged KV through a block table (vLLM-style)
//   * **int8 and int4 KV cache**: 4x and 8x less memory than fp32, dequantised inside the
//     score, with the same masks, bias, paging and capture behaviour as the fp32 path
//   * chunked prefill: q_offset / kv_offset place the tile inside a longer sequence
//   * any head_dim up to RLL_ATTENTION_MAX_HEAD_DIM, any sequence length
//
// Numerics: fp32 scores and fp32 accumulation, log-sum-exp in the *streaming* form (the same
// recurrence a flash-attention kernel uses), so a large score cannot overflow the way a naive
// exp() would. The device exp is `__expf` (approximately 2 ulp); the host path uses `expf`, which
// is why the tests can demand close agreement with a double reference.
//
// What this is not: a tuned kernel. One thread computes one query row, which costs head_dim
// accumulators per thread; that is a correctness-first layout, exactly like the GEMM fallback.
// Tiling over KV with LDS staging lives in `attention_tile.hpp` -- it is *validated* there against
// this file, and what still waits for a GPU is its price, not its correctness. Packed fp16 scores
// on parts that have VOP3P and DPP for the reductions are still unwritten.
//
// Graph capture: the kernel below allocates nothing, synchronises nothing, and touches no stream
// state, so it is recordable into a HIP graph with no special handling. `docs/graphs.md` states
// the contract and `tests/test_kernel_static.py` enforces it.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define RLL_ATT_DEVICE __device__ __forceinline__
#define RLL_ATT_EXP __expf
#else
#define RLL_ATT_DEVICE inline
#define RLL_ATT_EXP std::exp
#endif

#ifndef RLL_ATTENTION_MAX_HEAD_DIM
#define RLL_ATTENTION_MAX_HEAD_DIM 128
#endif

namespace rocmlite {

/// The mask kinds a caller can ask for. `custom` is the escape hatch: the caller supplies
/// `custom_mask` as a (q_len x kv_len) byte array in the same logical index space as the scores.
enum class AttentionMask : int
{
    none = 0,
    causal = 1,
    sliding = 2,
    custom = 3,
};

/// Storage format of the K/V cache. fp32 is the plain path; u8 and u4 are asymmetric
/// quantisation with a per-row (per kv head, per token) or uniform scale and a zero point.
///
/// The memory argument is the reason this exists: at 8 kv heads, head_dim 128 and 32k tokens a
/// K+V cache is 256 MiB in fp32, 64 MiB in int8 and 32 MiB in int4. Attention quality is a
/// separate question the caller answers by choosing the scale and zero point; this header only
/// guarantees that the dequantisation is exact and that the mask/bias/gather still apply.
enum class KvDtype : int
{
    f32 = 32,
    u8  = 8,
    u4  = 4,
};

/// Bytes per stored element, for sizing the cache a caller has to allocate.
inline int rllKvBytesPerElement(KvDtype d)
{
    return d == KvDtype::f32 ? 4 : (d == KvDtype::u8 ? 1 : 0);  // u4 packs two per byte
}

/// Bytes for one row of `head_dim` elements.
inline int rllKvRowBytes(KvDtype d, int head_dim)
{
    if(d == KvDtype::f32)
        return head_dim * 4;
    if(d == KvDtype::u8)
        return head_dim;
    return (head_dim + 1) / 2;  // two nibbles per byte, low nibble first
}

struct AttentionParams
{
    int q_len    = 0;   ///< query rows in this call
    int kv_len   = 0;   ///< key/value rows available
    int head_dim = 0;
    int q_heads  = 0;
    int kv_heads = 0;   ///< == q_heads: MHA; == 1: MQA; divides q_heads: GQA

    /// Position of q[0] and kv[0] in the longer sequence. Needed for chunked prefill and for a
    /// kv cache that already holds earlier tokens: the mask is decided by absolute positions, not
    /// by the array indices.
    int q_offset  = 0;
    int kv_offset = 0;

    float scale = 1.0f;  ///< usually 1/sqrt(head_dim)

    AttentionMask mask = AttentionMask::none;
    int           window = 0;  ///< sliding: keep kv within `window` positions of q (inclusive)
    const float*  alibi_slope = nullptr;  ///< per-q-head slope; bias is slope * (kv_pos - q_pos)
    const std::uint8_t* custom_mask = nullptr;  ///< [qi * kv_len + j], 0 = masked

    /// Quantised KV. When `kv_dtype` is not f32, `k`/`v` point at the packed buffers, and the
    /// scale is either uniform (`kv_scale_per_row == 0`, index 0) or per (kv head, token)
    /// (`kv_scale_per_row != 0`, index `kvh * kv_len + j`).
    ///
    /// Dequantisation is asymmetric: value = (stored - zero) * scale. The kernel does not
    /// materialise a dequantised row -- it folds the zero point into a correction term, so the
    /// score is `scale_qk * k_scale * (sum(q * stored) - k_zero * sum(q))` and the V accumulation
    /// subtracts one running `sum(w * v_scale * v_zero)` at the end. That keeps one thread's
    /// register use the same as the fp32 path instead of doubling it with scratch rows.
    KvDtype      kv_dtype         = KvDtype::f32;
    const float* k_scale          = nullptr;
    const float* v_scale          = nullptr;
    /// One flag for both caches: K and V are the same shape and normally come from the same
    /// quantiser. When set, **both** `k_scale` and `v_scale` must point at `kv_heads * kv_len`
    /// floats -- a uniform buffer here is an out-of-bounds read (a real one, caught with ASan).
    int          kv_scale_per_row = 0;
    int          k_zero           = 0;  // 0..255 for u8, 0..15 for u4
    int          v_zero           = 0;

    /// Paged KV. When `block_table` is non-null, logical kv index j lives at physical slot
    /// `block_table[j / block_size] * block_size + (j % block_size)`, and the KV buffer holds
    /// `kv_heads * num_blocks * block_size` rows. `block_size == 0` means contiguous KV.
    const int* block_table = nullptr;
    int        block_size  = 0;
    int        num_blocks  = 0;
};

/// Does position `kv_pos` contribute to a query at `q_pos`? One definition, used by the reference,
/// the host tests and the kernel, so a mask cannot mean two different things.
RLL_ATT_DEVICE bool rllAttentionAllowed(const AttentionParams& p, int qi, int j, int q_pos,
                                        int kv_pos)
{
    switch(p.mask)
    {
    case AttentionMask::none:
        return true;
    case AttentionMask::causal:
        return kv_pos <= q_pos;
    case AttentionMask::sliding:
        if(kv_pos > q_pos)
            return false;
        return (q_pos - kv_pos) <= p.window;
    case AttentionMask::custom:
        return p.custom_mask != nullptr && p.custom_mask[qi * p.kv_len + j] != 0;
    }
    return false;
}

/// Which kv head serves query head `qh` (GQA/MQA mapping).
RLL_ATT_DEVICE int rllKvHead(const AttentionParams& p, int qh)
{
    if(p.kv_heads >= p.q_heads)
        return qh;
    const int group = p.q_heads / p.kv_heads;
    return group > 0 ? qh / group : 0;
}

/// Row pointer for logical kv index `j` of head `kvh`, honouring the block table if present.
RLL_ATT_DEVICE const float* rllKvRow(const float* base, const AttentionParams& p, int kvh, int j)
{
    const std::size_t hd = static_cast<std::size_t>(p.head_dim);
    if(p.block_table == nullptr)
        return base + (static_cast<std::size_t>(kvh) * p.kv_len + j) * hd;

    const int phys = p.block_table[j / p.block_size] * p.block_size + (j % p.block_size);
    const std::size_t capacity = static_cast<std::size_t>(p.num_blocks) * p.block_size;
    return base + (static_cast<std::size_t>(kvh) * capacity + phys) * hd;
}

/// Row pointer for a quantised cache: same indexing rule as rllKvRow, scaled by the row size.
///
/// `base` is element 0 of the WHOLE cache, for every head -- both helpers add `kvh * kv_len`
/// (or `kvh * num_blocks * block_size`) themselves. Handing a per-head pointer to
/// rllAttentionRow counts the head twice and reads past the buffer. The kernel does this
/// correctly; a host caller has to as well.
RLL_ATT_DEVICE const std::uint8_t* rllKvRowBytes(const void* base, const AttentionParams& p,
                                                 int kvh, int j)
{
    const std::size_t rowBytes = static_cast<std::size_t>(rllKvRowBytes(p.kv_dtype, p.head_dim));
    std::size_t       linear;
    if(p.block_table == nullptr)
    {
        linear = static_cast<std::size_t>(kvh) * p.kv_len + j;
    }
    else
    {
        const int phys = p.block_table[j / p.block_size] * p.block_size + (j % p.block_size);
        linear = static_cast<std::size_t>(kvh) * (static_cast<std::size_t>(p.num_blocks) * p.block_size)
                 + phys;
    }
    return static_cast<const std::uint8_t*>(base) + linear * rowBytes;
}

/// Uniform scale (index 0) or per (kv head, token) scale.
RLL_ATT_DEVICE float rllKvScale(const float* scales, const AttentionParams& p, int kvh, int j)
{
    if(scales == nullptr)
        return 1.0f;
    return scales[p.kv_scale_per_row ? (kvh * p.kv_len + j) : 0];
}

/// One stored element of a quantised row: low nibble first for u4.
RLL_ATT_DEVICE int rllKvElement(const std::uint8_t* row, int d, KvDtype dt)
{
    if(dt == KvDtype::u8)
        return row[d];
    return (row[d >> 1] >> ((d & 1) * 4)) & 0xF;
}

/// One query row of attention, streaming over kv.
///
/// `acc` must hold `head_dim` floats of scratch (the running output accumulator). The recurrence is
/// the standard online-softmax one, so the result is independent of how kv is tiled.
RLL_ATT_DEVICE void rllAttentionRow(const float* q_row, const void* k, const void* v,
                                    float* out_row, const AttentionParams& p, int qh, int qi,
                                    float* acc)
{
    const int hd  = p.head_dim;
    const int kvh = rllKvHead(p, qh);

    const float slope = (p.alibi_slope != nullptr) ? p.alibi_slope[qh] : 0.0f;
    const int   q_pos = p.q_offset + qi;

    for(int d = 0; d < hd; ++d)
        acc[d] = 0.0f;

    float m = -INFINITY;  // running max
    float l = 0.0f;       // running denominator

    if(p.kv_dtype == KvDtype::f32)
    {
        const float* kf = static_cast<const float*>(k);
        const float* vf = static_cast<const float*>(v);
        for(int j = 0; j < p.kv_len; ++j)
        {
            const int kv_pos = p.kv_offset + j;
            if(!rllAttentionAllowed(p, qi, j, q_pos, kv_pos))
                continue;

            const float* kj = rllKvRow(kf, p, kvh, j);
            float        s  = 0.0f;
            for(int d = 0; d < hd; ++d)
                s += q_row[d] * kj[d];
            s *= p.scale;
            if(p.alibi_slope != nullptr)
                s += slope * static_cast<float>(kv_pos - q_pos);

            if(s > m)
            {
                const float corr = RLL_ATT_EXP(m - s);
                l                = l * corr;
                for(int d = 0; d < hd; ++d)
                    acc[d] *= corr;
                m = s;
            }

            const float  w  = RLL_ATT_EXP(s - m);
            const float* vj = rllKvRow(vf, p, kvh, j);
            l += w;
            for(int d = 0; d < hd; ++d)
                acc[d] += w * vj[d];
        }
    }
    else
    {
        // Quantised cache. The zero points are folded out instead of being subtracted per element:
        //   score = scale * k_scale_j * (sum(q * stored_k) - k_zero * sum(q))
        //   out   = (sum_j w_j*v_scale_j*(stored_v - v_zero)) / l   -> one running correction
        // which keeps the register footprint identical to the fp32 path.
        float sumq = 0.0f;
        for(int d = 0; d < hd; ++d)
            sumq += q_row[d];

        float vcorr = 0.0f;  // running sum_j w * v_scale * v_zero

        for(int j = 0; j < p.kv_len; ++j)
        {
            const int kv_pos = p.kv_offset + j;
            if(!rllAttentionAllowed(p, qi, j, q_pos, kv_pos))
                continue;

            const std::uint8_t* kj  = rllKvRowBytes(k, p, kvh, j);
            const float         ksc = rllKvScale(p.k_scale, p, kvh, j);

            float dot = 0.0f;
            for(int d = 0; d < hd; ++d)
                dot += q_row[d] * static_cast<float>(rllKvElement(kj, d, p.kv_dtype));

            float s = p.scale * ksc * (dot - static_cast<float>(p.k_zero) * sumq);
            if(p.alibi_slope != nullptr)
                s += slope * static_cast<float>(kv_pos - q_pos);

            if(s > m)
            {
                const float corr = RLL_ATT_EXP(m - s);
                l                = l * corr;
                vcorr            = vcorr * corr;
                for(int d = 0; d < hd; ++d)
                    acc[d] *= corr;
                m = s;
            }

            const float w  = RLL_ATT_EXP(s - m);
            const float wv = w * rllKvScale(p.v_scale, p, kvh, j);
            const std::uint8_t* vj = rllKvRowBytes(v, p, kvh, j);

            l += w;
            vcorr += wv * static_cast<float>(p.v_zero);
            for(int d = 0; d < hd; ++d)
                acc[d] += wv * static_cast<float>(rllKvElement(vj, d, p.kv_dtype));
        }

        if(l == 0.0f)
        {
            for(int d = 0; d < hd; ++d)
                out_row[d] = 0.0f;
            return;
        }

        const float inv = 1.0f / l;
        for(int d = 0; d < hd; ++d)
            out_row[d] = (acc[d] - vcorr) * inv;
        return;
    }

    // Every position masked is possible (a kv window that ends before the query begins). Attention
    // over nothing is defined here as zero rather than NaN, and the test pins that.
    if(l == 0.0f)
    {
        for(int d = 0; d < hd; ++d)
            out_row[d] = 0.0f;
        return;
    }

    const float inv = 1.0f / l;
    for(int d = 0; d < hd; ++d)
        out_row[d] = acc[d] * inv;
}

// -------------------------------------------------------------------------------------------
// Device kernel
// -------------------------------------------------------------------------------------------
// One thread per query row. Simple, correct, and capture-safe: no allocation, no barrier, no
// stream API. Grid: (q_len, q_heads); block: 64 threads (two waves on RDNA, one on GCN).
//
// Layouts, all row-major with a leading contiguous head_dim:
//   q   : [q_heads][q_len][head_dim]           (or [q_len][q_heads][head_dim] if q_interleaved)
//   k,v : [kv_heads][kv_len][head_dim]         (or a paged buffer, see AttentionParams)
//   out : same layout as q
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
__global__ __launch_bounds__(64) void rllAttentionKernel(const float* __restrict__ q,
                                                         const void* __restrict__ k,
                                                         const void* __restrict__ v,
                                                         float* __restrict__ out,
                                                         AttentionParams p)
{
    const int qi = blockIdx.x;
    const int qh = blockIdx.y;
    if(qi >= p.q_len || qh >= p.q_heads)
        return;

    float acc[RLL_ATTENTION_MAX_HEAD_DIM];
    static_assert(RLL_ATTENTION_MAX_HEAD_DIM <= 256, "acc lives in registers; keep it bounded");

    const float* q_row = q + (static_cast<std::size_t>(qh) * p.q_len + qi) * p.head_dim;
    float*       o_row = out + (static_cast<std::size_t>(qh) * p.q_len + qi) * p.head_dim;

    rllAttentionRow(q_row, k, v, o_row, p, qh, qi, acc);
}
#endif

}  // namespace rocmlite
