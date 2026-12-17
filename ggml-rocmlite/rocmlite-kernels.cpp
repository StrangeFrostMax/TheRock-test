// RocmLite backend kernels for llama.cpp / ggml.
//
// Uses the RocmLite-Legacy device primitives vendored under ./rocmlite/:
//   - gguf_gemm.hpp : ggml block layouts (rllBlockQ4_K), half conversion
//                     (rllHalfToFloat), K-quant scale/min unpacking
//                     (rllGgufScaleMinK4) and the gguf dot primitives
//   - dot_scalar.hpp: the scalar integer dot definitions pulled in by gguf_gemm.hpp
//
// The kernels below are wave32 (RDNA2 / gfx1031) native: one wave per output row
// (per token tile for prefill), lane-coalesced reads of the quantised blocks.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define RLL_GGUF_EXPERIMENTAL_Q4K 1
#include "rocmlite/gguf_gemm.hpp"

#include "rocmlite-kernels.h"

using namespace rocblaslt_nonwmma;

namespace {

// ggml block_q6_K, layout identical to ggml-common.h:
//   ql[128], qh[64], scales[16] (int8), d (fp16) -> 210 bytes
struct rlBlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    uint16_t d;
};
static_assert(sizeof(rlBlockQ6_K) == 210, "block_q6_K is 128+64+16+2 bytes");

__device__ __forceinline__ float rl_q4k_elem(const rllBlockQ4_K * blk, int off) {
    const int c      = off >> 6;   // 0..3 group of 64 values
    const int within = off & 63;
    const int sub    = within >> 5; // 0 = low nibble, 1 = high nibble
    const int l      = within & 31;
    uint8_t sc, mn;
    rllGgufScaleMinK4(blk->scales, 2 * c + sub, &sc, &mn);
    const float d    = rllHalfToFloat(blk->d);
    const float dmin = rllHalfToFloat(blk->dmin);
    const uint8_t qb = blk->qs[c * 32 + l];
    const int q      = sub == 0 ? (qb & 0x0F) : (qb >> 4);
    return d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(mn);
}

__device__ __forceinline__ float rl_q6k_elem(const rlBlockQ6_K * blk, int off) {
    const int h    = off >> 7;        // 0..1 half of the super-block
    const int r    = off & 127;
    const int l    = r & 31;
    const int part = r >> 5;          // 0..3
    const int is   = l >> 4;
    const uint8_t * ql = blk->ql + h * 64;
    const uint8_t * qh = blk->qh + h * 32;
    const int8_t  * sc = blk->scales + h * 8;
    int q, scv;
    if (part == 0) {
        q   = (ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4);
        scv = sc[is + 0];
    } else if (part == 1) {
        q   = (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4);
        scv = sc[is + 2];
    } else if (part == 2) {
        q   = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
        scv = sc[is + 4];
    } else {
        q   = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
        scv = sc[is + 6];
    }
    return rllHalfToFloat(blk->d) * static_cast<float>(scv) * static_cast<float>(q - 32);
}

// ggml block_q8_0: d (fp16), qs[32] (int8) -> 34 bytes.
struct rlBlockQ8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(rlBlockQ8_0) == 34, "block_q8_0 is 2+32 bytes");

// ggml block_q5_0: d (fp16), qh[4], qs[16] -> 22 bytes.
struct rlBlockQ5_0 {
    uint16_t d;
    uint8_t  qh[4];
    uint8_t  qs[16];
};
static_assert(sizeof(rlBlockQ5_0) == 22, "block_q5_0 is 2+4+16 bytes");

__device__ __forceinline__ float rl_q8_0_elem(const rlBlockQ8_0 * blk, int off) {
    return rllHalfToFloat(blk->d) * static_cast<float>(blk->qs[off]);
}

__device__ __forceinline__ float rl_q5_0_elem(const rlBlockQ5_0 * blk, int off) {
    const uint32_t qh = static_cast<uint32_t>(blk->qh[0])
                      | (static_cast<uint32_t>(blk->qh[1]) << 8)
                      | (static_cast<uint32_t>(blk->qh[2]) << 16)
                      | (static_cast<uint32_t>(blk->qh[3]) << 24);
    const int j = off & 15;
    int q;
    if (off < 16) {
        q = (blk->qs[j] & 0x0F) | static_cast<int>(((qh >> j) << 4) & 0x10);
    } else {
        q = (blk->qs[j] >> 4) | static_cast<int>((qh >> (j + 12)) & 0x10);
    }
    return rllHalfToFloat(blk->d) * static_cast<float>(q - 16);
}

// ---------------------------------------------------------------------------
// Q4_K matrix x high-bit activations:
//   y[tok, row] = sum_k dequant(W[row, k]) * X[tok, k]
// One wave (32 lanes) handles one output row and BT tokens.
// Within a 256-value block, lane l owns 4 bytes of qs (8 values):
//   chunk c = l / 8 (of 4), byte offset within chunk t0 = 4 * (l % 8)
//   low  nibbles -> sub-block 2c,   values at base + 0..3
//   high nibbles -> sub-block 2c+1, values at base + 32..35
//   32 lanes * 8 values = 256 values, each covered exactly once.
// ---------------------------------------------------------------------------
template <int BT>
__global__ __launch_bounds__(32)
void rl_mul_mat_q4k_kernel(const uint8_t * __restrict__ W,
                           const float * __restrict__ X,
                           float * __restrict__ Y,
                           int N, int K, int M, int64_t w_row_stride) {
    const int row  = blockIdx.x;
    const int m0   = blockIdx.y * BT;
    const int lane = threadIdx.x;
    if (row >= N) {
        return;
    }

    const int nblocks = K / 256;
    const int c       = lane >> 3;
    const int t0      = (lane & 7) * 4;

    float acc[BT];
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        acc[t] = 0.0f;
    }

    const uint8_t * wrow = W + static_cast<int64_t>(row) * w_row_stride;
    for (int b = 0; b < nblocks; ++b) {
        const rllBlockQ4_K * blk = reinterpret_cast<const rllBlockQ4_K *>(wrow + static_cast<int64_t>(b) * 144);
        const float d    = rllHalfToFloat(blk->d);
        const float dmin = rllHalfToFloat(blk->dmin);

        uint8_t sc0, mn0, sc1, mn1;
        rllGgufScaleMinK4(blk->scales, 2 * c + 0, &sc0, &mn0);
        rllGgufScaleMinK4(blk->scales, 2 * c + 1, &sc1, &mn1);
        const float dl = d * static_cast<float>(sc0);
        const float ml = dmin * static_cast<float>(mn0);
        const float dh = d * static_cast<float>(sc1);
        const float mh = dmin * static_cast<float>(mn1);

        const uint32_t w4 = *reinterpret_cast<const uint32_t *>(blk->qs + c * 32 + t0);
        const float w0 = dl * static_cast<float>((w4 >>  0) & 0x0F) - ml;
        const float w1 = dl * static_cast<float>((w4 >>  8) & 0x0F) - ml;
        const float w2 = dl * static_cast<float>((w4 >> 16) & 0x0F) - ml;
        const float w3 = dl * static_cast<float>((w4 >> 24) & 0x0F) - ml;
        const float w4h = dh * static_cast<float>((w4 >>  4) & 0x0F) - mh;
        const float w5 = dh * static_cast<float>((w4 >> 12) & 0x0F) - mh;
        const float w6 = dh * static_cast<float>((w4 >> 20) & 0x0F) - mh;
        const float w7 = dh * static_cast<float>((w4 >> 28) & 0x0F) - mh;

        const int base = b * 256 + c * 64 + t0;
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                const float * xp = X + static_cast<int64_t>(tok) * K + base;
                acc[t] = fmaf(w0,  xp[0],  acc[t]);
                acc[t] = fmaf(w1,  xp[1],  acc[t]);
                acc[t] = fmaf(w2,  xp[2],  acc[t]);
                acc[t] = fmaf(w3,  xp[3],  acc[t]);
                acc[t] = fmaf(w4h, xp[32], acc[t]);
                acc[t] = fmaf(w5,  xp[33], acc[t]);
                acc[t] = fmaf(w6,  xp[34], acc[t]);
                acc[t] = fmaf(w7,  xp[35], acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < BT; ++t) {
        float v = acc[t];
        v += __shfl_xor(v, 16);
        v += __shfl_xor(v,  8);
        v += __shfl_xor(v,  4);
        v += __shfl_xor(v,  2);
        v += __shfl_xor(v,  1);
        acc[t] = v;
    }

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                Y[static_cast<int64_t>(tok) * N + row] = acc[t];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Q6_K matrix x high-bit activations.
// Lane l owns 8 values per 256-value block:
//   half h (0/1): positions h*128 + l + {0, 32, 64, 96}
// ---------------------------------------------------------------------------
template <int BT>
__global__ __launch_bounds__(32)
void rl_mul_mat_q6k_kernel(const uint8_t * __restrict__ W,
                           const float * __restrict__ X,
                           float * __restrict__ Y,
                           int N, int K, int M, int64_t w_row_stride) {
    const int row  = blockIdx.x;
    const int m0   = blockIdx.y * BT;
    const int l    = threadIdx.x;
    if (row >= N) {
        return;
    }

    const int nblocks = K / 256;
    const int is      = l >> 4;

    float acc[BT];
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        acc[t] = 0.0f;
    }

    const uint8_t * wrow = W + static_cast<int64_t>(row) * w_row_stride;
    for (int b = 0; b < nblocks; ++b) {
        const rlBlockQ6_K * blk = reinterpret_cast<const rlBlockQ6_K *>(wrow + static_cast<int64_t>(b) * 210);
        const float d = rllHalfToFloat(blk->d);
        float w[8];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t * ql = blk->ql + h * 64;
            const uint8_t * qh = blk->qh + h * 32;
            const int8_t  * sc = blk->scales + h * 8;
            const int q1 = static_cast<int>((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = static_cast<int>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            w[h * 4 + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            w[h * 4 + 1] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            w[h * 4 + 2] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            w[h * 4 + 3] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }

        const int base = b * 256 + l;
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                const float * xp = X + static_cast<int64_t>(tok) * K + base;
                acc[t] = fmaf(w[0], xp[  0], acc[t]);
                acc[t] = fmaf(w[1], xp[ 32], acc[t]);
                acc[t] = fmaf(w[2], xp[ 64], acc[t]);
                acc[t] = fmaf(w[3], xp[ 96], acc[t]);
                acc[t] = fmaf(w[4], xp[128], acc[t]);
                acc[t] = fmaf(w[5], xp[160], acc[t]);
                acc[t] = fmaf(w[6], xp[192], acc[t]);
                acc[t] = fmaf(w[7], xp[224], acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < BT; ++t) {
        float v = acc[t];
        v += __shfl_xor(v, 16);
        v += __shfl_xor(v,  8);
        v += __shfl_xor(v,  4);
        v += __shfl_xor(v,  2);
        v += __shfl_xor(v,  1);
        acc[t] = v;
    }

    if (l == 0) {
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                Y[static_cast<int64_t>(tok) * N + row] = acc[t];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Q8_0 / Q5_0 matrix x high-bit activations (32-value blocks, one value per lane).
// ---------------------------------------------------------------------------
template <int QT, int BT>
__global__ __launch_bounds__(32)
void rl_mul_mat_qsmall_kernel(const uint8_t * __restrict__ W,
                              const float * __restrict__ X,
                              float * __restrict__ Y,
                              int N, int K, int M, int64_t w_row_stride) {
    const int row  = blockIdx.x;
    const int m0   = blockIdx.y * BT;
    const int lane = threadIdx.x;
    if (row >= N) {
        return;
    }
    const int nblocks = K / 32;
    float acc[BT];
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        acc[t] = 0.0f;
    }
    const uint8_t * wrow = W + static_cast<int64_t>(row) * w_row_stride;
    for (int b = 0; b < nblocks; ++b) {
        float w;
        if (QT == 2) {
            const rlBlockQ8_0 * blk = reinterpret_cast<const rlBlockQ8_0 *>(wrow + static_cast<int64_t>(b) * 34);
            w = rl_q8_0_elem(blk, lane);
        } else {
            const rlBlockQ5_0 * blk = reinterpret_cast<const rlBlockQ5_0 *>(wrow + static_cast<int64_t>(b) * 22);
            w = rl_q5_0_elem(blk, lane);
        }
        const int base = b * 32 + lane;
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                acc[t] = fmaf(w, X[static_cast<int64_t>(tok) * K + base], acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        float v = acc[t];
        v += __shfl_xor(v, 16);
        v += __shfl_xor(v,  8);
        v += __shfl_xor(v,  4);
        v += __shfl_xor(v,  2);
        v += __shfl_xor(v,  1);
        acc[t] = v;
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                Y[static_cast<int64_t>(tok) * N + row] = acc[t];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// MoE expert matmul (MUL_MAT_ID) for Q4_K / Q6_K / Q8_0 / Q5_0 experts.
// grid = (N, n_expert_used, n_tokens), block = 32 (one wave per (row, slot, token)).
// ---------------------------------------------------------------------------
template <int QT>
__global__ __launch_bounds__(32)
void rl_mul_mat_id_kernel(const uint8_t * __restrict__ W,
                          const float * __restrict__ X,
                          const int32_t * __restrict__ ids,
                          float * __restrict__ Y,
                          int N, int K, int n_expert_used, int n_tokens, int ne11,
                          int64_t w_row_stride, int64_t w_expert_stride, int64_t ids_row_stride) {
    const int row  = blockIdx.x;
    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    const int lane = threadIdx.x;
    if (row >= N) {
        return;
    }
    const int expert = *reinterpret_cast<const int32_t *>(
        reinterpret_cast<const char *>(ids) + static_cast<int64_t>(tok) * ids_row_stride + slot * 4);
    const int64_t out_off = (static_cast<int64_t>(tok) * n_expert_used + slot) * N + row;
    if (expert < 0) {
        if (lane == 0) {
            Y[out_off] = 0.0f;
        }
        return;
    }
    const int i11 = slot % ne11;
    const float * xrow = X + (static_cast<int64_t>(tok) * ne11 + i11) * K;
    const uint8_t * wrow = W + static_cast<int64_t>(expert) * w_expert_stride
                             + static_cast<int64_t>(row) * w_row_stride;
    float acc = 0.0f;
    if (QT == 0) {
        const int nblocks = K / 256;
        const int c  = lane >> 3;
        const int t0 = (lane & 7) * 4;
        for (int b = 0; b < nblocks; ++b) {
            const rllBlockQ4_K * blk = reinterpret_cast<const rllBlockQ4_K *>(wrow + static_cast<int64_t>(b) * 144);
            const float d    = rllHalfToFloat(blk->d);
            const float dmin = rllHalfToFloat(blk->dmin);
            uint8_t sc0, mn0, sc1, mn1;
            rllGgufScaleMinK4(blk->scales, 2 * c + 0, &sc0, &mn0);
            rllGgufScaleMinK4(blk->scales, 2 * c + 1, &sc1, &mn1);
            const float dl = d * static_cast<float>(sc0);
            const float ml = dmin * static_cast<float>(mn0);
            const float dh = d * static_cast<float>(sc1);
            const float mh = dmin * static_cast<float>(mn1);
            const uint32_t w4 = *reinterpret_cast<const uint32_t *>(blk->qs + c * 32 + t0);
            const float w0 = dl * static_cast<float>((w4 >>  0) & 0x0F) - ml;
            const float w1 = dl * static_cast<float>((w4 >>  8) & 0x0F) - ml;
            const float w2 = dl * static_cast<float>((w4 >> 16) & 0x0F) - ml;
            const float w3 = dl * static_cast<float>((w4 >> 24) & 0x0F) - ml;
            const float w4h = dh * static_cast<float>((w4 >>  4) & 0x0F) - mh;
            const float w5 = dh * static_cast<float>((w4 >> 12) & 0x0F) - mh;
            const float w6 = dh * static_cast<float>((w4 >> 20) & 0x0F) - mh;
            const float w7 = dh * static_cast<float>((w4 >> 28) & 0x0F) - mh;
            const float * xp = xrow + b * 256 + c * 64 + t0;
            acc = fmaf(w0,  xp[ 0], acc);
            acc = fmaf(w1,  xp[ 1], acc);
            acc = fmaf(w2,  xp[ 2], acc);
            acc = fmaf(w3,  xp[ 3], acc);
            acc = fmaf(w4h, xp[32], acc);
            acc = fmaf(w5,  xp[33], acc);
            acc = fmaf(w6,  xp[34], acc);
            acc = fmaf(w7,  xp[35], acc);
        }
    } else if (QT == 1) {
        const int nblocks = K / 256;
        const int l  = lane;
        const int is = l >> 4;
        for (int b = 0; b < nblocks; ++b) {
            const rlBlockQ6_K * blk = reinterpret_cast<const rlBlockQ6_K *>(wrow + static_cast<int64_t>(b) * 210);
            const float d = rllHalfToFloat(blk->d);
            float w[8];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t * ql = blk->ql + h * 64;
                const uint8_t * qh = blk->qh + h * 32;
                const int8_t  * sc = blk->scales + h * 8;
                const int q1 = static_cast<int>((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                w[h * 4 + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                w[h * 4 + 1] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                w[h * 4 + 2] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                w[h * 4 + 3] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
            }
            const float * xp = xrow + b * 256 + l;
            acc = fmaf(w[0], xp[  0], acc);
            acc = fmaf(w[1], xp[ 32], acc);
            acc = fmaf(w[2], xp[ 64], acc);
            acc = fmaf(w[3], xp[ 96], acc);
            acc = fmaf(w[4], xp[128], acc);
            acc = fmaf(w[5], xp[160], acc);
            acc = fmaf(w[6], xp[192], acc);
            acc = fmaf(w[7], xp[224], acc);
        }
    } else {
        const int nblocks = K / 32;
        for (int b = 0; b < nblocks; ++b) {
            float w;
            if (QT == 2) {
                const rlBlockQ8_0 * blk = reinterpret_cast<const rlBlockQ8_0 *>(wrow + static_cast<int64_t>(b) * 34);
                w = rl_q8_0_elem(blk, lane);
            } else {
                const rlBlockQ5_0 * blk = reinterpret_cast<const rlBlockQ5_0 *>(wrow + static_cast<int64_t>(b) * 22);
                w = rl_q5_0_elem(blk, lane);
            }
            acc = fmaf(w, xrow[b * 32 + lane], acc);
        }
    }
    acc += __shfl_xor(acc, 16);
    acc += __shfl_xor(acc,  8);
    acc += __shfl_xor(acc,  4);
    acc += __shfl_xor(acc,  2);
    acc += __shfl_xor(acc,  1);
    if (lane == 0) {
        Y[out_off] = acc;
    }
}

// ---------------------------------------------------------------------------
// General GET_ROWS: supports strided views and sliced table dims 2/3
// (ggml semantics: dst[nc, ne10, src0.ne2, src0.ne3]).
// QT: 0=Q4_K, 1=Q6_K, 2=Q8_0, 3=Q5_0, 4=F32, 5=F16.
// ---------------------------------------------------------------------------
template <int QT>
__global__ __launch_bounds__(256)
void rl_get_rows_gen_kernel(const char * __restrict__ src0,
                            const char * __restrict__ src1,
                            float * __restrict__ dst,
                            int64_t nc, int64_t n_rows,
                            int64_t ne10, int64_t ne11, int64_t ne12,
                            int64_t s0nb1, int64_t s0nb2, int64_t s0nb3,
                            int64_t s1nb0, int64_t s1nb1, int64_t s1nb2,
                            int64_t total) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; g < total; g += stride) {
        const int64_t d = g % nc;
        int64_t r = g / nc;
        const int64_t i10 = r % ne10; r /= ne10;
        const int64_t i11 = r % ne11;
        const int64_t i12 = r / ne11;
        const int32_t idx = *reinterpret_cast<const int32_t *>(
            src1 + i10 * s1nb0 + i11 * s1nb1 + i12 * s1nb2);
        float v = 0.0f;
        if (idx >= 0 && idx < n_rows) {
            const char * row = src0 + static_cast<int64_t>(idx) * s0nb1 + i11 * s0nb2 + i12 * s0nb3;
            if (QT == 0) {
                v = rl_q4k_elem(reinterpret_cast<const rllBlockQ4_K *>(row + (d >> 8) * 144), static_cast<int>(d & 255));
            } else if (QT == 1) {
                v = rl_q6k_elem(reinterpret_cast<const rlBlockQ6_K *>(row + (d >> 8) * 210), static_cast<int>(d & 255));
            } else if (QT == 2) {
                v = rl_q8_0_elem(reinterpret_cast<const rlBlockQ8_0 *>(row + (d >> 5) * 34), static_cast<int>(d & 31));
            } else if (QT == 3) {
                v = rl_q5_0_elem(reinterpret_cast<const rlBlockQ5_0 *>(row + (d >> 5) * 22), static_cast<int>(d & 31));
            } else if (QT == 4) {
                v = *reinterpret_cast<const float *>(row + d * 4);
            } else {
                v = rllHalfToFloat(*reinterpret_cast<const uint16_t *>(row + d * 2));
            }
        }
        dst[g] = v;
    }
}

// ---------------------------------------------------------------------------
// GET_ROWS (embedding lookup) with on-the-fly dequantisation to F32.
// ---------------------------------------------------------------------------
template <int QT>
__global__ __launch_bounds__(256)
void rl_get_rows_kernel(const uint8_t * __restrict__ W,
                        const int32_t * __restrict__ idx,
                        float * __restrict__ dst,
                        int n_embd, int n_rows, int64_t w_row_stride) {
    const int tok = blockIdx.x;
    const int row = idx[tok];
    if (row < 0 || row >= n_rows) {
        for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
            dst[static_cast<int64_t>(tok) * n_embd + d] = 0.0f;
        }
        return;
    }
    const uint8_t * wrow = W + static_cast<int64_t>(row) * w_row_stride;
    float * out = dst + static_cast<int64_t>(tok) * n_embd;
    for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
        float v;
        if (QT == 0 || QT == 1) {
            const int b   = d >> 8;
            const int off = d & 255;
            if (QT == 0) {
                v = rl_q4k_elem(reinterpret_cast<const rllBlockQ4_K *>(wrow + static_cast<int64_t>(b) * 144), off);
            } else {
                v = rl_q6k_elem(reinterpret_cast<const rlBlockQ6_K *>(wrow + static_cast<int64_t>(b) * 210), off);
            }
        } else {
            const int b   = d >> 5;
            const int off = d & 31;
            if (QT == 2) {
                v = rl_q8_0_elem(reinterpret_cast<const rlBlockQ8_0 *>(wrow + static_cast<int64_t>(b) * 34), off);
            } else {
                v = rl_q5_0_elem(reinterpret_cast<const rlBlockQ5_0 *>(wrow + static_cast<int64_t>(b) * 22), off);
            }
        }
        out[d] = v;
    }
}

template <int BT>
void launch_mul_mat_q4k(const uint8_t * w, const float * x, float * y,
                        int N, int K, int M, int64_t w_row_stride) {
    const dim3 grid(N, (M + BT - 1) / BT);
    rl_mul_mat_q4k_kernel<BT><<<grid, 32>>>(w, x, y, N, K, M, w_row_stride);
}

template <int BT>
void launch_mul_mat_q6k(const uint8_t * w, const float * x, float * y,
                        int N, int K, int M, int64_t w_row_stride) {
    const dim3 grid(N, (M + BT - 1) / BT);
    rl_mul_mat_q6k_kernel<BT><<<grid, 32>>>(w, x, y, N, K, M, w_row_stride);
}

template <int QT, int BT>
void launch_mul_mat_qsmall(const uint8_t * w, const float * x, float * y,
                           int N, int K, int M, int64_t w_row_stride) {
    const dim3 grid(N, (M + BT - 1) / BT);
    rl_mul_mat_qsmall_kernel<QT, BT><<<grid, 32>>>(w, x, y, N, K, M, w_row_stride);
}

template <int QT, int BT>
void dispatch_mul_mat(const uint8_t * w, const float * x, float * y,
                      int N, int K, int M, int64_t w_row_stride) {
    if (QT == 0) {
        launch_mul_mat_q4k<BT>(w, x, y, N, K, M, w_row_stride);
    } else if (QT == 1) {
        launch_mul_mat_q6k<BT>(w, x, y, N, K, M, w_row_stride);
    } else {
        launch_mul_mat_qsmall<QT, BT>(w, x, y, N, K, M, w_row_stride);
    }
}

// ---------------------------------------------------------------------------
// RMS_NORM: one block per row.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void rl_rms_norm_kernel(const char * __restrict__ xp, float * __restrict__ y,
                        int n, int ne1, int ne2, int ne3,
                        int64_t snb1, int64_t snb2, int64_t snb3, float eps) {
    const int row = blockIdx.x;
    const int i0r = row % ne1;
    const int r1  = row / ne1;
    const int i1r = r1 % ne2;
    const int i2r = r1 / ne2;
    const char * srow = xp + static_cast<int64_t>(i0r) * snb1 + static_cast<int64_t>(i1r) * snb2
                           + static_cast<int64_t>(i2r) * snb3;
    const float * xr = reinterpret_cast<const float *>(srow);
    float * yr       = y + static_cast<int64_t>(row) * n;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i];
        sum = fmaf(v, v, sum);
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor(sum, off);
    }
    __shared__ float sh[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sh[warp] = sum;
    }
    __syncthreads();
    const int nwarps = blockDim.x >> 5;
    if (warp == 0) {
        float total = lane < nwarps ? sh[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            total += __shfl_xor(total, off);
        }
        if (lane == 0) {
            sh[0] = total;
        }
    }
    __syncthreads();
    const float inv = rsqrtf(sh[0] / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        yr[i] = xr[i] * inv;
    }
}

// ---------------------------------------------------------------------------
// Elementwise F32 ops (flat, contiguous).
// ---------------------------------------------------------------------------
__device__ __forceinline__ float rl_gelu_tanh(float v) {
    return 0.5f * v * (1.0f + tanhf(0.7978845608028654f * v * (1.0f + 0.044715f * v * v)));
}

__device__ __forceinline__ float rl_gelu_erf(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
}

__device__ __forceinline__ float rl_gelu_quick(float v) {
    return v / (1.0f + expf(-1.702f * v));
}

__device__ __forceinline__ float rl_silu(float v) {
    return v / (1.0f + expf(-v));
}

template <int OP>
__device__ __forceinline__ float rl_glu_act(float v) {
    if constexpr (OP == 0) return fmaxf(v, 0.0f);       // REGLU
    else if constexpr (OP == 1) return rl_gelu_tanh(v);  // GEGLU
    else if constexpr (OP == 2) return rl_silu(v);       // SWIGLU
    else if constexpr (OP == 4) return rl_gelu_erf(v);   // GEGLU_ERF
    else if constexpr (OP == 5) return rl_gelu_quick(v); // GEGLU_QUICK
    else return rl_silu(v);
}

__global__ __launch_bounds__(256)
void rl_soft_max_kernel(const float * __restrict__ x, float * __restrict__ y,
                        int64_t ne0, int64_t rows, float scale) {
    const int64_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float * xr = x + row * ne0;
    float * yr = y + row * ne0;
    __shared__ float sh[256];
    const int tid = threadIdx.x;
    float lmax = -INFINITY;
    for (int64_t i = tid; i < ne0; i += blockDim.x) {
        const float v = xr[i] * scale;
        lmax = fmaxf(lmax, v);
    }
    sh[tid] = lmax;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            sh[tid] = fmaxf(sh[tid], sh[tid + s]);
        }
        __syncthreads();
    }
    const float mx = sh[0];
    float lsum = 0.0f;
    for (int64_t i = tid; i < ne0; i += blockDim.x) {
        const float e = expf(xr[i] * scale - mx);
        yr[i] = e;
        lsum += e;
    }
    sh[tid] = lsum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            sh[tid] += sh[tid + s];
        }
        __syncthreads();
    }
    const float inv = 1.0f / sh[0];
    for (int64_t i = tid; i < ne0; i += blockDim.x) {
        yr[i] *= inv;
    }
}

__global__ __launch_bounds__(128)
void rl_argsort_kernel(const float * __restrict__ x, int32_t * __restrict__ y,
                       int64_t ne0, int64_t rows, int desc) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    const float * xr = x + row * ne0;
    int32_t * yr = y + row * ne0;
    for (int64_t i = 0; i < ne0; ++i) {
        yr[i] = static_cast<int32_t>(i);
    }
    for (int64_t i = 1; i < ne0; ++i) {
        const int32_t key = yr[i];
        const float kv = xr[key];
        int64_t j = i - 1;
        while (j >= 0) {
            const int32_t cj = yr[j];
            const float cv = xr[cj];
            const bool better = desc ? (kv > cv) : (kv < cv);
            if (!better) {
                break;
            }
            yr[j + 1] = cj;
            --j;
        }
        yr[j + 1] = key;
    }
}

__global__ __launch_bounds__(256)
void rl_repeat_kernel(const char * __restrict__ src, char * __restrict__ dst, int elem_bytes,
                      int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                      int64_t s0, int64_t s1, int64_t s2, int64_t s3, int64_t total) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int64_t t = idx;
        const int64_t i0 = t % d0; t /= d0;
        const int64_t i1 = t % d1; t /= d1;
        const int64_t i2 = t % d2; t /= d2;
        const int64_t i3 = t;
        const int64_t si = (i0 % s0) + (i1 % s1) * s0 + (i2 % s2) * s0 * s1 + (i3 % s3) * s0 * s1 * s2;
        if (elem_bytes == 4) {
            reinterpret_cast<uint32_t *>(dst)[idx] = reinterpret_cast<const uint32_t *>(src)[si];
        } else {
            reinterpret_cast<uint16_t *>(dst)[idx] = reinterpret_cast<const uint16_t *>(src)[si];
        }
    }
}

__global__ __launch_bounds__(256)
void rl_concat_kernel(const char * __restrict__ a, const char * __restrict__ b, char * __restrict__ dst,
                      int elem_bytes, int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                      int64_t a0, int64_t a1, int64_t a2, int64_t a3,
                      int64_t b0, int64_t b1, int64_t b2, int64_t b3,
                      int64_t anb0, int64_t anb1, int64_t anb2, int64_t anb3,
                      int64_t bnb0, int64_t bnb1, int64_t bnb2, int64_t bnb3,
                      int dim, int64_t total) {
    (void) b0; (void) b1; (void) b2; (void) b3; (void) d3;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int64_t t = idx;
        const int64_t c0 = t % d0; t /= d0;
        const int64_t c1 = t % d1; t /= d1;
        const int64_t c2 = t % d2; t /= d2;
        const int64_t c3 = t;
        int64_t c[4] = { c0, c1, c2, c3 };
        const int64_t alen = (dim == 0) ? a0 : (dim == 1 ? a1 : (dim == 2 ? a2 : a3));
        const char * src;
        if (c[dim] < alen) {
            src = a + (c0 * anb0 + c1 * anb1 + c2 * anb2 + c3 * anb3);
        } else {
            c[dim] -= alen;
            src = b + (c[0] * bnb0 + c[1] * bnb1 + c[2] * bnb2 + c[3] * bnb3);
        }
        if (elem_bytes == 4) {
            reinterpret_cast<uint32_t *>(dst)[idx] = *reinterpret_cast<const uint32_t *>(src);
        } else {
            reinterpret_cast<uint16_t *>(dst)[idx] = *reinterpret_cast<const uint16_t *>(src);
        }
    }
}

__global__ __launch_bounds__(256)
void rl_unary_kernel(const float * __restrict__ x, float * __restrict__ y, int64_t n, int op) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = x[i];
        float r;
        switch (op) {
            case 1:  r = rl_gelu_tanh(v); break;
            case 2:  r = rl_gelu_erf(v);  break;
            case 3:  r = rl_gelu_quick(v); break;
            case 4:  r = fmaxf(v, 0.0f);  break;
            case 5:  r = tanhf(v);        break;
            default: r = rl_silu(v);      break;
        }
        y[i] = r;
    }
}

__global__ __launch_bounds__(256)
void rl_scale_kernel(const float * __restrict__ x, float * __restrict__ y, int64_t n, float scale, float bias) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        y[i] = fmaf(x[i], scale, bias);
    }
}

template <int OP>
__global__ __launch_bounds__(256)
void rl_glu_kernel(const float * __restrict__ a, const float * __restrict__ b,
                   float * __restrict__ y, int64_t nc, int64_t nr, int swapped) {
    const int64_t total = nc * nr;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int64_t r = idx / nc;
        const int64_t i = idx - r * nc;
        float gate, up;
        if (b != nullptr) {
            gate = a[idx];
            up   = b[idx];
        } else {
            const int64_t row = r * 2 * nc;
            const int64_t g = swapped ? (row + nc + i) : (row + i);
            const int64_t u = swapped ? (row + i) : (row + nc + i);
            gate = a[g];
            up   = a[u];
        }
        y[idx] = rl_glu_act<OP>(gate) * up;
    }
}

template <int OP>
__global__ __launch_bounds__(256)
void rl_binary_f32_kernel(const char * __restrict__ ap, const char * __restrict__ bp, float * __restrict__ dst,
                          int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
                          int64_t anb0, int64_t anb1, int64_t anb2, int64_t anb3,
                          int64_t bnb0, int64_t bnb1, int64_t bnb2, int64_t bnb3,
                          int64_t total) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t r1 = i / ne0;
    const int64_t i1 = r1 % ne1;
    const int64_t r2 = r1 / ne1;
    const int64_t i2 = r2 % ne2;
    const int64_t i3 = r2 / ne2;
    const float av = *reinterpret_cast<const float *>(ap + i0 * anb0 + i1 * anb1 + i2 * anb2 + i3 * anb3);
    const float bv = *reinterpret_cast<const float *>(bp + i0 * bnb0 + i1 * bnb1 + i2 * bnb2 + i3 * bnb3);
    dst[i] = OP == 0 ? av + bv : av * bv;
}

template <int OP>
__global__ __launch_bounds__(256)
void rl_binary_f32_flat_kernel(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ dst, int64_t total) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float av = a[i];
        const float bv = b[i];
        dst[i] = OP == 0 ? av + bv : av * bv;
    }
}

// ---------------------------------------------------------------------------
// RoPE (NORMAL / NEOX), F32 contiguous.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float rl_rope_yarn_ramp(float low, float high, int i0) {
    const float y = (static_cast<float>(i0 / 2) - low) / fmaxf(0.001f, high - low);
    return 1.0f - fminf(1.0f, fmaxf(0.0f, y));
}

__global__ __launch_bounds__(128)
void rl_rope_kernel(const char * __restrict__ srcp, const int32_t * __restrict__ pos,
                    const float * __restrict__ ff, float * __restrict__ dst,
                    int ne0, int ne1, int ne2, int n_dims, int n_offs, int mode,
                    float freq_scale, float ext_factor, float attn_factor,
                    float corr0, float corr1, float theta_scale,
                    int64_t snb1, int64_t snb2, int64_t snb3) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int i1r = row % ne1;
    const int i2r = row / ne1;
    const int token = i2r % ne2;
    const int * pos_i = pos;
    const float * xr = reinterpret_cast<const float *>(
        srcp + static_cast<int64_t>(i1r) * snb1 + static_cast<int64_t>(i2r) * snb2);
    float * yr = dst + static_cast<int64_t>(row) * ne0;
    (void) snb3; (void) pos_i;

    if (tid < n_dims / 2) {
        const int t = tid;
        const int i0 = 2 * t;
        float theta = static_cast<float>(pos[token]);
        for (int k = 0; k < t; ++k) {
            theta *= theta_scale;
        }
        const float f = ff ? ff[t] : 1.0f;
        const float theta_extrap = theta / f;
        const float theta_interp = freq_scale * theta_extrap;
        float th = theta_interp;
        float mscale = attn_factor;
        if (ext_factor != 0.0f) {
            const float ramp_mix = rl_rope_yarn_ramp(corr0, corr1, i0) * ext_factor;
            th = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
            mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
        }
        const float c = cosf(th) * mscale;
        const float s = sinf(th) * mscale;
        const int off = (mode == 0) ? (n_offs + i0) : (n_offs + i0 / 2);
        const int n_off = (mode == 0) ? 1 : (n_dims / 2);
        const float x0 = xr[off];
        const float x1 = xr[off + n_off];
        yr[off] = x0 * c - x1 * s;
        yr[off + n_off] = x0 * s + x1 * c;
    }
    for (int i = tid; i < ne0; i += blockDim.x) {
        if (i < n_offs || i >= n_offs + n_dims) {
            yr[i] = xr[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Generic strided copy / cast / cont (F32 / F16).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void rl_copy_kernel(const char * __restrict__ src, int src_f16,
                    char * __restrict__ dst, int dst_f16,
                    int64_t ne0, int64_t ne1, int64_t ne2,
                    int64_t snb1, int64_t snb2, int64_t snb3,
                    int64_t dnb1, int64_t dnb2, int64_t dnb3,
                    int64_t total) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t r1 = i / ne0;
    const int64_t i1 = r1 % ne1;
    const int64_t r2 = r1 / ne1;
    const int64_t i2 = r2 % ne2;
    const int64_t i3 = r2 / ne2;
    const char * sp = src + i0 * (src_f16 ? 2 : 4) + i1 * snb1 + i2 * snb2 + i3 * snb3;
    char * dp = dst + i0 * (dst_f16 ? 2 : 4) + i1 * dnb1 + i2 * dnb2 + i3 * dnb3;
    const float v = src_f16 ? rllHalfToFloat(*reinterpret_cast<const uint16_t *>(sp))
                            : *reinterpret_cast<const float *>(sp);
    if (dst_f16) {
        *reinterpret_cast<uint16_t *>(dp) = rllFloatToHalf(v);
    } else {
        *reinterpret_cast<float *>(dp) = v;
    }
}

// ---------------------------------------------------------------------------
// SET_ROWS: dst[row_idx, i02, i03] = src[i, i02, i03]
// ---------------------------------------------------------------------------
template <int DST_F16, int SRC_F16, int IDX_I64>
__global__ __launch_bounds__(128)
void rl_set_rows_kernel(char * __restrict__ dst, const char * __restrict__ src, const char * __restrict__ idx,
                        int nc, int ne02, int ne03, int ne11, int ne12,
                        int64_t dnb1, int64_t dnb2, int64_t dnb3,
                        int64_t snb1, int64_t snb2, int64_t snb3,
                        int64_t inb1, int64_t inb2) {
    const int i = blockIdx.x;
    const int i02 = blockIdx.y;
    const int i03 = blockIdx.z;
    const int i11 = i02 % ne11;
    const int i12 = i03 % ne12;
    int64_t row_idx;
    if (IDX_I64) {
        row_idx = *reinterpret_cast<const int64_t *>(idx + static_cast<int64_t>(i) * 8 + i11 * inb1 + i12 * inb2);
    } else {
        row_idx = *reinterpret_cast<const int32_t *>(idx + static_cast<int64_t>(i) * 4 + i11 * inb1 + i12 * inb2);
    }
    const char * srow = src + static_cast<int64_t>(i) * snb1 + i02 * snb2 + i03 * snb3;
    char * drow = dst + row_idx * dnb1 + i02 * dnb2 + i03 * dnb3;
    for (int c = threadIdx.x; c < nc; c += blockDim.x) {
        const float v = SRC_F16 ? rllHalfToFloat(*reinterpret_cast<const uint16_t *>(srow + c * 2))
                                : *reinterpret_cast<const float *>(srow + c * 4);
        if (DST_F16) {
            *reinterpret_cast<uint16_t *>(drow + c * 2) = rllFloatToHalf(v);
        } else {
            *reinterpret_cast<float *>(drow + c * 4) = v;
        }
    }
}

// ---------------------------------------------------------------------------
// GET_ROWS from F32 / F16 tables.
// ---------------------------------------------------------------------------
template <int SRC_F16, int IDX_I64>
__global__ __launch_bounds__(256)
void rl_get_rows_t_kernel(const char * __restrict__ table, const char * __restrict__ idx,
                          float * __restrict__ dst, int n_embd, int n_rows) {
    const int tok = blockIdx.x;
    int64_t row;
    if (IDX_I64) {
        row = *reinterpret_cast<const int64_t *>(idx + static_cast<int64_t>(tok) * 8);
    } else {
        row = *reinterpret_cast<const int32_t *>(idx + static_cast<int64_t>(tok) * 4);
    }
    float * out = dst + static_cast<int64_t>(tok) * n_embd;
    if (row < 0 || row >= n_rows) {
        for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
            out[d] = 0.0f;
        }
        return;
    }
    const char * src = table + row * n_embd * (SRC_F16 ? 2 : 4);
    for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
        out[d] = SRC_F16 ? rllHalfToFloat(*reinterpret_cast<const uint16_t *>(src + d * 2))
                         : *reinterpret_cast<const float *>(src + d * 4);
    }
}

// Decode FA (<=4 warps/block, n_batch small): packed f16x2 K/V loads and a
// V_DOT2_F32_F16 KQ dot (Q packed to half2 once). Same mapping family as the
// prefill vec kernel (d = lane*2 + e*64). ALiBi/mask/softcap preserved.
// Gate: GGML_ROCMLITE_FA_DVEC (default on, '0' opts out).
__global__ __launch_bounds__(128)
void rl_flash_attn_dvec_kernel(const float * __restrict__ Q,
                               const uint16_t * __restrict__ K,
                               const uint16_t * __restrict__ V,
                               const uint16_t * __restrict__ MASK,
                               float * __restrict__ DST,
                               int DK, int DV, int n_head, int n_head_kv, int n_batch, int n_kv,
                               int k_ne3, int v_ne3,
                               int64_t q_nb1, int64_t q_nb2, int64_t q_nb3,
                               int64_t k_nb1, int64_t k_nb2, int64_t k_nb3,
                               int64_t v_nb1, int64_t v_nb2, int64_t v_nb3,
                               int64_t m_nb1, int64_t m_nb2, int64_t m_nb3,
                               int m_ne1, int m_ne2, int m_ne3,
                               int64_t d_nb1, int64_t d_nb2, int64_t d_nb3,
                               float scale, float max_bias, float logit_softcap) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int h  = blockIdx.x;
    const int b  = blockIdx.y;
    const int s  = blockIdx.z;
    const int rk2 = n_head / n_head_kv;
    const int kh = h / rk2;
    const int nq2 = DK / 64;
    const int nv2 = DV / 64;

    float qv[8];
    __half2 qh[8];
    const char * qrow = reinterpret_cast<const char *>(Q) + b * q_nb1 + h * q_nb2 + s * q_nb3;
    for (int e = 0; e < nq2; ++e) {
        const int d = lane*2 + e*64;
        qv[e*2+0] = d < DK ? *reinterpret_cast<const float *>(qrow + d * 4) : 0.0f;
        qv[e*2+1] = (d+1) < DK ? *reinterpret_cast<const float *>(qrow + (d+1) * 4) : 0.0f;
        qh[e] = __halves2half2(__float2half_rn(qv[e*2+0]), __float2half_rn(qv[e*2+1]));
    }
    float av[8];
    for (int e = 0; e < nv2*2; ++e) av[e] = 0.0f;

    float slope = 1.0f;
    if (max_bias > 0.0f) {
        int n_head_log2 = 1;
        while ((n_head_log2 << 1) <= n_head) { n_head_log2 <<= 1; }
        const float m0 = powf(2.0f, -max_bias / static_cast<float>(n_head_log2));
        const float m1 = powf(2.0f, -(max_bias / 2.0f) / static_cast<float>(n_head_log2));
        slope = h < n_head_log2 ? powf(m0, static_cast<float>(h + 1))
                                : powf(m1, static_cast<float>(2 * (h - n_head_log2) + 1));
    }
    const int k_s = s % k_ne3;
    const int v_s = s % v_ne3;
    const int m_b = b % m_ne1;
    const int m_h = h % m_ne2;
    const int m_s = s % m_ne3;
    const char * mask_row = MASK ? (reinterpret_cast<const char *>(MASK) + m_b * m_nb1 + m_h * m_nb2 + m_s * m_nb3) : nullptr;

    float M = -INFINITY;
    float S = 0.0f;
    const float lg2e = 1.4426950408889634f;
    const int kv_limit = (mask_row && m_ne1 == n_batch) ? (n_kv - n_batch + b + 1) : n_kv;
    const int kv_lim = kv_limit > n_kv ? n_kv : (kv_limit < 0 ? 0 : kv_limit);

    for (int ic = warp; ic < kv_lim; ic += 4) {
        float mv = 0.0f;
        if (mask_row) {
            const float m = rllHalfToFloat(*reinterpret_cast<const uint16_t *>(mask_row + static_cast<int64_t>(ic) * 2));
            if (m == -INFINITY) continue;
            mv = m * slope * lg2e;
        }
        const char * krow = reinterpret_cast<const char *>(K) + static_cast<int64_t>(ic) * k_nb1 + kh * k_nb2 + k_s * k_nb3;
        float dot = 0.0f;
        for (int e = 0; e < nq2; ++e) {
            const int d = lane*2 + e*64;
            const uint32_t p = *reinterpret_cast<const uint32_t *>(krow + d*2);
            const __half2 kh2 = __halves2half2(__ushort_as_half((unsigned short)(p & 0xFFFFu)),
                                               __ushort_as_half((unsigned short)(p >> 16)));
            dot = __builtin_amdgcn_fdot2(kh2, qh[e], dot, false);
        }
        { dot += __shfl_xor(dot,16); dot += __shfl_xor(dot,8); dot += __shfl_xor(dot,4); dot += __shfl_xor(dot,2); dot += __shfl_xor(dot,1); }
        float sc = dot * scale * lg2e;
        if (logit_softcap != 0.0f) sc = logit_softcap * tanhf(dot * scale) * lg2e;
        sc += mv;
        const float Mold = M;
        float ms = 1.0f;
        float vs = 1.0f;
        if (sc > M) { M = sc; ms = exp2f(Mold - M); for (int e = 0; e < nv2*2; ++e) av[e] *= ms; }
        else { vs = exp2f(sc - M); }
        S = S * ms + vs;
        const char * vrow = reinterpret_cast<const char *>(V) + static_cast<int64_t>(ic) * v_nb1 + kh * v_nb2 + v_s * v_nb3;
        for (int e = 0; e < nv2; ++e) {
            const int d = lane*2 + e*64;
            const uint32_t p = *reinterpret_cast<const uint32_t *>(vrow + d*2);
            const float v0v = rllHalfToFloat((uint16_t)(p & 0xFFFFu));
            const float v1v = rllHalfToFloat((uint16_t)(p >> 16));
            av[e*2+0] = fmaf(v0v, vs, av[e*2+0]);
            av[e*2+1] = fmaf(v1v, vs, av[e*2+1]);
        }
    }

    __shared__ float sh_M[4];
    __shared__ float sh_S[4];
    __shared__ float sh_V[4 * 256];
    if (lane == 0) { sh_M[warp] = M; sh_S[warp] = S; }
    for (int e = 0; e < nv2; ++e) {
        const int d = lane*2 + e*64;
        sh_V[warp*DV + d]     = av[e*2+0];
        sh_V[warp*DV + d + 1] = av[e*2+1];
    }
    __syncthreads();
    float Mmax = sh_M[0];
    for (int w = 1; w < 4; ++w) if (sh_M[w] > Mmax) Mmax = sh_M[w];
    float wscale[4];
    float total_S = 0.0f;
    for (int w = 0; w < 4; ++w) {
        if (sh_M[w] == -INFINITY) { wscale[w] = 0.0f; }
        else { wscale[w] = exp2f(sh_M[w] - Mmax); total_S += wscale[w] * sh_S[w]; }
    }
    for (int d = threadIdx.x; d < DV; d += blockDim.x) {
        float acc = 0.0f;
        for (int w = 0; w < 4; ++w) acc += sh_V[w*DV + d] * wscale[w];
        const float out = total_S > 0.0f ? acc / total_S : 0.0f;
        *reinterpret_cast<float *>(reinterpret_cast<char *>(DST) + d * 4 + h * d_nb1 + b * d_nb2 + s * d_nb3) = out;
    }
}

// ---------------------------------------------------------------------------
// FLASH_ATTN_EXT: one block (4 warps) per (query head, batch token, stream).
// Each warp owns a strided subset of KV positions with an online softmax and
// a DV-wide accumulator; the 4 warps combine through shared memory at the end.
// ---------------------------------------------------------------------------
template <int KV_F16>
__global__ __launch_bounds__(128)
void rl_flash_attn_kernel(const float * __restrict__ Q,
                          const char * __restrict__ K,
                          const char * __restrict__ V,
                          const uint16_t * __restrict__ MASK,
                          float * __restrict__ DST,
                          int DK, int DV, int n_head, int n_head_kv, int n_batch, int n_kv,
                          int k_ne3, int v_ne3,
                          int64_t q_nb1, int64_t q_nb2, int64_t q_nb3,
                          int64_t k_nb1, int64_t k_nb2, int64_t k_nb3,
                          int64_t v_nb1, int64_t v_nb2, int64_t v_nb3,
                          int64_t m_nb1, int64_t m_nb2, int64_t m_nb3,
                          int m_ne1, int m_ne2, int m_ne3,
                          int64_t d_nb1, int64_t d_nb2, int64_t d_nb3,
                          float scale, float max_bias, float logit_softcap) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int h  = blockIdx.x;
    const int b  = blockIdx.y;
    const int s  = blockIdx.z;
    const int rk2 = n_head / n_head_kv;
    const int kh = h / rk2;

    const int nq = DK / 32;
    const int nv = DV / 32;

    float qv[8];
    const char * qrow = reinterpret_cast<const char *>(Q) + b * q_nb1 + h * q_nb2 + s * q_nb3;
    for (int e = 0; e < nq; ++e) {
        qv[e] = *reinterpret_cast<const float *>(qrow + (lane + e * 32) * 4);
    }
    float av[8];
    for (int e = 0; e < nv; ++e) {
        av[e] = 0.0f;
    }

    float slope = 1.0f;
    if (max_bias > 0.0f) {
        int n_head_log2 = 1;
        while ((n_head_log2 << 1) <= n_head) {
            n_head_log2 <<= 1;
        }
        const float m0 = powf(2.0f, -max_bias / static_cast<float>(n_head_log2));
        const float m1 = powf(2.0f, -(max_bias / 2.0f) / static_cast<float>(n_head_log2));
        slope = h < n_head_log2 ? powf(m0, static_cast<float>(h + 1))
                                : powf(m1, static_cast<float>(2 * (h - n_head_log2) + 1));
    }

    const int k_s = s % k_ne3;
    const int v_s = s % v_ne3;
    const int m_b = b % m_ne1;
    const int m_h = h % m_ne2;
    const int m_s = s % m_ne3;
    const char * mask_row = MASK ? (reinterpret_cast<const char *>(MASK) + m_b * m_nb1 + m_h * m_nb2 + m_s * m_nb3) : nullptr;

    float M = -INFINITY;
    float S = 0.0f;
    // Softmax runs in log2 domain: exp2f is a single hardware instruction.
    const float lg2e = 1.4426950408889634f;

    const int kv_limit = (mask_row && m_ne1 == n_batch) ? (n_kv - n_batch + b + 1) : n_kv;
    const int kv_lim = kv_limit > n_kv ? n_kv : (kv_limit < 0 ? 0 : kv_limit);

    for (int ic = warp; ic < kv_lim; ic += 4) {
        float mv = 0.0f;
        if (mask_row) {
            const float m = rllHalfToFloat(*reinterpret_cast<const uint16_t *>(mask_row + static_cast<int64_t>(ic) * 2));
            if (m == -INFINITY) continue;
            mv = m * slope * lg2e;
        }
        const char * krow = K + static_cast<int64_t>(ic) * k_nb1 + kh * k_nb2 + k_s * k_nb3;
        float dot = 0.0f;
        for (int e = 0; e < nq; ++e) {
            const float kv = KV_F16 ? rllHalfToFloat(*reinterpret_cast<const uint16_t *>(krow + (lane + e * 32) * 2))
                                    : *reinterpret_cast<const float *>(krow + (lane + e * 32) * 4);
            dot = fmaf(kv, qv[e], dot);
        }
        dot = rl_wave_sum(dot);
        float sc = dot * scale * lg2e;
        if (logit_softcap != 0.0f) sc = logit_softcap * tanhf(dot * scale) * lg2e;
        sc += mv;
        const float Mold = M;
        float ms = 1.0f;
        float vs = 1.0f;
        if (sc > M) { M = sc; ms = exp2f(Mold - M); for (int e = 0; e < nv; ++e) av[e] *= ms; }
        else { vs = exp2f(sc - M); }
        S = S * ms + vs;
        const char * vrow = V + static_cast<int64_t>(ic) * v_nb1 + kh * v_nb2 + v_s * v_nb3;
        for (int e = 0; e < nv; ++e) {
            const float vv = KV_F16 ? rllHalfToFloat(*reinterpret_cast<const uint16_t *>(vrow + (lane + e * 32) * 2))
                                    : *reinterpret_cast<const float *>(vrow + (lane + e * 32) * 4);
            av[e] = fmaf(vv, vs, av[e]);
        }
    }

    __shared__ float sh_M[4];
    __shared__ float sh_S[4];
    __shared__ float sh_V[4 * 256];
    if (lane == 0) {
        sh_M[warp] = M;
        sh_S[warp] = S;
    }
    for (int e = 0; e < nv; ++e) {
        sh_V[warp * DV + lane + e * 32] = av[e];
    }
    __syncthreads();

    float Mmax = -INFINITY;
    for (int w = 0; w < 4; ++w) {
        if (sh_M[w] > Mmax) {
            Mmax = sh_M[w];
        }
    }
    float wscale[4];
    float total_S = 0.0f;
    for (int w = 0; w < 4; ++w) {
        if (sh_M[w] == -INFINITY) {
            wscale[w] = 0.0f;
        } else {
            wscale[w] = exp2f(sh_M[w] - Mmax);
            total_S += wscale[w] * sh_S[w];
        }
    }
    for (int d = threadIdx.x; d < DV; d += blockDim.x) {
        float acc = 0.0f;
        for (int w = 0; w < 4; ++w) {
            acc += sh_V[w * DV + d] * wscale[w];
        }
        const float out = total_S > 0.0f ? acc / total_S : 0.0f;
        *reinterpret_cast<float *>(reinterpret_cast<char *>(DST) + d * 4 + h * d_nb1 + b * d_nb2 + s * d_nb3) = out;
    }
}

// ---------------------------------------------------------------------------
// Flash attention, 2 batch tokens per wave: the K and V row loads are shared
// by both tokens, each token keeps its own online softmax state. The 4 warps
// own strided KV subsets and combine through shared memory at the end.
// ---------------------------------------------------------------------------
// LDS-staged cooperative K/V tile: 4 warps load 4 KV rows cooperatively (coalesced),
// then each warp computes its assigned row from LDS. F16 KV path for gfx1031/wave32.
template <int KV_F16>
__global__ __launch_bounds__(128)
void rl_flash_attn2_lds_kernel(const float * __restrict__ Q,
                           const char * __restrict__ K,
                           const char * __restrict__ V,
                           const uint16_t * __restrict__ MASK,
                           float * __restrict__ DST,
                           int DK, int DV, int n_head, int n_head_kv, int n_batch, int n_kv,
                           int k_ne3, int v_ne3,
                           int64_t q_nb1, int64_t q_nb2, int64_t q_nb3,
                           int64_t k_nb1, int64_t k_nb2, int64_t k_nb3,
                           int64_t v_nb1, int64_t v_nb2, int64_t v_nb3,
                           int64_t m_nb1, int64_t m_nb2, int64_t m_nb3,
                           int m_ne1, int m_ne2, int m_ne3,
                           int64_t d_nb1, int64_t d_nb2, int64_t d_nb3,
                           float scale, float max_bias, float logit_softcap) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5; // 0..3
    const int tid  = threadIdx.x;      // 0..127
    const int h  = blockIdx.x;
    const int b0 = blockIdx.y * 2;
    const int b1 = b0 + 1;
    const int s  = blockIdx.z;
    const bool has1 = b1 < n_batch;
    const int rk2 = n_head / n_head_kv;
    const int kh = h / rk2;

    const int nq = DK / 32;
    const int nv = DV / 32;

    float qv0[8], qv1[8];
    const char * qrow0 = reinterpret_cast<const char *>(Q) + b0 * q_nb1 + h * q_nb2 + s * q_nb3;
    const char * qrow1 = qrow0 + (has1 ? q_nb1 : 0);
    for (int e = 0; e < nq; ++e) {
        qv0[e] = *reinterpret_cast<const float *>(qrow0 + (lane + e * 32) * 4);
        qv1[e] = has1 ? *reinterpret_cast<const float *>(qrow1 + (lane + e * 32) * 4) : 0.0f;
    }
    float av0[8], av1[8];
    for (int e = 0; e < nv; ++e) { av0[e] = 0.0f; av1[e] = 0.0f; }

    float slope = 1.0f;
    if (max_bias > 0.0f) {
        int n_head_log2 = 1;
        while ((n_head_log2 << 1) <= n_head) { n_head_log2 <<= 1; }
        const float m0 = powf(2.0f, -max_bias / static_cast<float>(n_head_log2));
        const float m1 = powf(2.0f, -(max_bias / 2.0f) / static_cast<float>(n_head_log2));
        slope = h < n_head_log2 ? powf(m0, static_cast<float>(h + 1))
                                : powf(m1, static_cast<float>(2 * (h - n_head_log2) + 1));
    }

    const int k_s = s % k_ne3;
    const int v_s = s % v_ne3;
    const int m_h = h % m_ne2;
    const int m_s = s % m_ne3;
    const char * mask0 = MASK ? (reinterpret_cast<const char *>(MASK) + (b0 % m_ne1) * m_nb1 + m_h * m_nb2 + m_s * m_nb3) : nullptr;
    const char * mask1 = MASK ? (reinterpret_cast<const char *>(MASK) + (b1 % m_ne1) * m_nb1 + m_h * m_nb2 + m_s * m_nb3) : nullptr;

    const int kv_limit0 = (mask0 && m_ne1 == n_batch) ? (n_kv - n_batch + b0 + 1) : n_kv;
    const int kv_limit1 = (mask1 && has1 && m_ne1 == n_batch) ? (n_kv - n_batch + b1 + 1) : n_kv;
    int kv_limit = kv_limit0 > kv_limit1 ? kv_limit0 : kv_limit1;
    if (kv_limit > n_kv) kv_limit = n_kv;
    if (kv_limit < 0) kv_limit = 0;

    float M0 = -INFINITY, S0 = 0.0f;
    float M1 = -INFINITY, S1 = 0.0f;
    const float lg2e = 1.4426950408889634f;

    // LDS tiles: 4 KV rows * max 256 dims (f16 stored as uint16_t)
    __shared__ uint16_t sK[4 * 256];
    __shared__ uint16_t sV[4 * 256];

    const int ntiles = (kv_limit + 3) / 4;
    for (int t = 0; t < ntiles; ++t) {
        const int base = t * 4;
        // Cooperative load of 4 K rows (coalesced across 128 threads)
        for (int idx = tid; idx < 4 * DK; idx += 128) {
            const int row = idx / DK;
            const int col = idx - row * DK;
            const int ic = base + row;
            uint16_t kv = 0;
            if (ic < kv_limit) {
                const char * krow = K + static_cast<int64_t>(ic) * k_nb1 + kh * k_nb2 + k_s * k_nb3;
                kv = *reinterpret_cast<const uint16_t *>(krow + col * 2);
            }
            sK[row * DK + col] = kv;
        }
        // Cooperative load of 4 V rows
        for (int idx = tid; idx < 4 * DV; idx += 128) {
            const int row = idx / DV;
            const int col = idx - row * DV;
            const int ic = base + row;
            uint16_t vv = 0;
            if (ic < kv_limit) {
                const char * vrow = V + static_cast<int64_t>(ic) * v_nb1 + kh * v_nb2 + v_s * v_nb3;
                vv = *reinterpret_cast<const uint16_t *>(vrow + col * 2);
            }
            sV[row * DV + col] = vv;
        }
        __syncthreads();

        // Each warp processes its KV row from LDS
        const int ic = base + warp;
        if (ic < kv_limit) {
            float mv0 = 0.0f, mv1 = 0.0f;
            bool ok0 = true, ok1 = has1;
            if (mask0) {
                const float m = rllHalfToFloat(*reinterpret_cast<const uint16_t *>(mask0 + static_cast<int64_t>(ic) * 2));
                if (m == -INFINITY) { ok0 = false; } else { mv0 = m * slope * lg2e; }
            }
            if (mask1 && has1) {
                const float m = rllHalfToFloat(*reinterpret_cast<const uint16_t *>(mask1 + static_cast<int64_t>(ic) * 2));
                if (m == -INFINITY) { ok1 = false; } else { mv1 = m * slope * lg2e; }
            }
            if (ok0 || ok1) {
                float dot0 = 0.0f, dot1 = 0.0f;
                for (int e = 0; e < nq; ++e) {
                    const float kv = rllHalfToFloat(sK[warp * DK + lane + e * 32]);
                    if (ok0) dot0 = fmaf(kv, qv0[e], dot0);
                    if (ok1) dot1 = fmaf(kv, qv1[e], dot1);
                }
                float vs0 = 1.0f, vs1 = 1.0f;
                if (ok0) {
                    { dot0 += __shfl_xor(dot0,16); dot0 += __shfl_xor(dot0,8); dot0 += __shfl_xor(dot0,4); dot0 += __shfl_xor(dot0,2); dot0 += __shfl_xor(dot0,1); }
                    float sc = dot0 * scale * lg2e;
                    if (logit_softcap != 0.0f) sc = logit_softcap * tanhf(dot0 * scale) * lg2e;
                    sc += mv0;
                    if (sc > M0) { const float ms = exp2f(M0 - sc); M0 = sc; for (int e = 0; e < nv; ++e) av0[e] *= ms; S0 *= ms; }
                    else { vs0 = exp2f(sc - M0); }
                    S0 += vs0;
                }
                if (ok1) {
                    dot1 += __shfl_xor(dot1, 16); dot1 += __shfl_xor(dot1, 8); dot1 += __shfl_xor(dot1, 4); dot1 += __shfl_xor(dot1, 2); dot1 += __shfl_xor(dot1, 1);
                    float sc = dot1 * scale * lg2e;
                    if (logit_softcap != 0.0f) sc = logit_softcap * tanhf(dot1 * scale) * lg2e;
                    sc += mv1;
                    if (sc > M1) { const float ms = exp2f(M1 - sc); M1 = sc; for (int e = 0; e < nv; ++e) av1[e] *= ms; S1 *= ms; }
                    else { vs1 = exp2f(sc - M1); }
                    S1 += vs1;
                }
                for (int e = 0; e < nv; ++e) {
                    const float vv = rllHalfToFloat(sV[warp * DV + lane + e * 32]);
                    if (ok0) av0[e] = fmaf(vv, vs0, av0[e]);
                    if (ok1) av1[e] = fmaf(vv, vs1, av1[e]);
                }
            }
        }
        __syncthreads();
    }

    __shared__ float sh_M[8];
    __shared__ float sh_S[8];
    __shared__ float sh_V[8 * 256];
    if (lane == 0) {
        sh_M[warp] = M0; sh_S[warp] = S0;
        if (has1) { sh_M[4 + warp] = M1; sh_S[4 + warp] = S1; }
    }
    for (int e = 0; e < nv; ++e) {
        sh_V[warp * DV + lane + e * 32] = av0[e];
        if (has1) sh_V[(4 + warp) * DV + lane + e * 32] = av1[e];
    }
    __syncthreads();

    for (int tok = 0; tok < 2; ++tok) {
        if (tok == 1 && !has1) break;
        const int tbase = tok * 4;
        float Mmax = -INFINITY;
        for (int w = 0; w < 4; ++w) { if (sh_M[tbase + w] > Mmax) Mmax = sh_M[tbase + w]; }
        float wscale[4];
        float total_S = 0.0f;
        for (int w = 0; w < 4; ++w) {
            if (sh_M[tbase + w] == -INFINITY) { wscale[w] = 0.0f; }
            else { wscale[w] = exp2f(sh_M[tbase + w] - Mmax); total_S += wscale[w] * sh_S[tbase + w]; }
        }
        const int bt = tok == 0 ? b0 : b1;
        for (int d = threadIdx.x; d < DV; d += blockDim.x) {
            float acc = 0.0f;
            for (int w = 0; w < 4; ++w) acc += sh_V[(tbase + w) * DV + d] * wscale[w];
            const float out = total_S > 0.0f ? acc / total_S : 0.0f;
            *reinterpret_cast<float *>(reinterpret_cast<char *>(DST) + d * 4 + h * d_nb1 + bt * d_nb2 + s * d_nb3) = out;
        }
    }
}

template <int KV_F16>
__global__ __launch_bounds__(256)
void rl_flash_attn2_kernel(const float * __restrict__ Q,
                           const char * __restrict__ K,
                           const char * __restrict__ V,
                           const uint16_t * __restrict__ MASK,
                           float * __restrict__ DST,
                           int DK, int DV, int n_head, int n_head_kv, int n_batch, int n_kv,
                           int k_ne3, int v_ne3,
                           int64_t q_nb1, int64_t q_nb2, int64_t q_nb3,
                           int64_t k_nb1, int64_t k_nb2, int64_t k_nb3,
                           int64_t v_nb1, int64_t v_nb2, int64_t v_nb3,
                           int64_t m_nb1, int64_t m_nb2, int64_t m_nb3,
                           int m_ne1, int m_ne2, int m_ne3,
                           int64_t d_nb1, int64_t d_nb2, int64_t d_nb3,
                           float scale, float max_bias, float logit_softcap,
                           int kv_start, int kv_end_limit, int split_kv, int split_idx, float * partial, int ns_dim) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int h  = blockIdx.x;
    const int b0 = blockIdx.y * 2;
    const int b1 = b0 + 1;
    const int s  = blockIdx.z;
    const bool has1 = b1 < n_batch;
    const int rk2 = n_head / n_head_kv;
    const int kh = h / rk2;

    const int nq = DK / 32;
    const int nv = DV / 32;

    float qv0[8], qv1[8];
    const char * qrow0 = reinterpret_cast<const char *>(Q) + b0 * q_nb1 + h * q_nb2 + s * q_nb3;
    const char * qrow1 = qrow0 + (has1 ? q_nb1 : 0);
    for (int e = 0; e < nq; ++e) {
        qv0[e] = *reinterpret_cast<const float *>(qrow0 + (lane + e * 32) * 4);
        qv1[e] = has1 ? *reinterpret_cast<const float *>(qrow1 + (lane + e * 32) * 4) : 0.0f;
    }
    float av0[8], av1[8];
    for (int e = 0; e < nv; ++e) { av0[e] = 0.0f; av1[e] = 0.0f; }

    float slope = 1.0f;
    if (max_bias > 0.0f) {
        int n_head_log2 = 1;
        while ((n_head_log2 << 1) <= n_head) { n_head_log2 <<= 1; }
        const float m0 = powf(2.0f, -max_bias / static_cast<float>(n_head_log2));
        const float m1 = powf(2.0f, -(max_bias / 2.0f) / static_cast<float>(n_head_log2));
        slope = h < n_head_log2 ? powf(m0, static_cast<float>(h + 1))
                                : powf(m1, static_cast<float>(2 * (h - n_head_log2) + 1));
    }

    const int k_s = s % k_ne3;
    const int v_s = s % v_ne3;
    const int m_h = h % m_ne2;
    const int m_s = s % m_ne3;
    const char * mask0 = MASK ? (reinterpret_cast<const char *>(MASK) + (b0 % m_ne1) * m_nb1 + m_h * m_nb2 + m_s * m_nb3) : nullptr;
    const char * mask1 = (MASK && has1) ? (reinterpret_cast<const char *>(MASK) + (b1 % m_ne1) * m_nb1 + m_h * m_nb2 + m_s * m_nb3) : nullptr;

    const int kv_limit0 = (mask0 && m_ne1 == n_batch) ? (n_kv - n_batch + b0 + 1) : n_kv;
    const int kv_limit1 = (mask1 && has1 && m_ne1 == n_batch) ? (n_kv - n_batch + b1 + 1) : n_kv;
    int kv_limit = kv_limit0 > kv_limit1 ? kv_limit0 : kv_limit1;
    if (kv_limit > n_kv) kv_limit = n_kv;
    if (kv_limit < 0) kv_limit = 0;
    int kv_lo = kv_start;
    int kv_hi = kv_limit;
    if (kv_end_limit >= 0 && kv_end_limit < kv_hi) kv_hi = kv_end_limit;
    if (kv_lo < 0) kv_lo = 0;
    if (kv_lo > kv_hi) kv_lo = kv_hi;

    float M0 = -INFINITY, S0 = 0.0f;
    float M1 = -INFINITY, S1 = 0.0f;
    const float lg2e = 1.4426950408889634f;

    for (int ic = kv_lo + warp; ic < kv_hi; ic += 8) {
        float mv0 = 0.0f, mv1 = 0.0f;
        bool ok0 = ic < kv_limit0;
        bool ok1 = has1 && (ic < kv_limit1);
        if (ok0 && mask0) {
            const float m = rllHalfToFloat(*reinterpret_cast<const uint16_t *>(mask0 + static_cast<int64_t>(ic) * 2));
            if (m == -INFINITY) { ok0 = false; } else { mv0 = m * slope * lg2e; }
        }
        if (ok1 && mask1) {
            const float m = rllHalfToFloat(*reinterpret_cast<const uint16_t *>(mask1 + static_cast<int64_t>(ic) * 2));
            if (m == -INFINITY) { ok1 = false; } else { mv1 = m * slope * lg2e; }
        }
        if (!ok0 && !ok1) continue;

        const char * krow = K + static_cast<int64_t>(ic) * k_nb1 + kh * k_nb2 + k_s * k_nb3;
        float dot0 = 0.0f, dot1 = 0.0f;
        const bool both = ok0 && ok1;
        if (both) {
            for (int e = 0; e < nq; ++e) {
                const float kv = KV_F16 ? rllHalfToFloat(*reinterpret_cast<const uint16_t *>(krow + (lane + e * 32) * 2))
                                        : *reinterpret_cast<const float *>(krow + (lane + e * 32) * 4);
                dot0 = fmaf(kv, qv0[e], dot0);
                dot1 = fmaf(kv, qv1[e], dot1);
            }
        } else {
            for (int e = 0; e < nq; ++e) {
                const float kv = KV_F16 ? rllHalfToFloat(*reinterpret_cast<const uint16_t *>(krow + (lane + e * 32) * 2))
                                        : *reinterpret_cast<const float *>(krow + (lane + e * 32) * 4);
                if (ok0) dot0 = fmaf(kv, qv0[e], dot0);
                if (ok1) dot1 = fmaf(kv, qv1[e], dot1);
            }
        }

        float vs0 = 1.0f, vs1 = 1.0f;
        if (ok0) {
            { dot0 += __shfl_xor(dot0,16); dot0 += __shfl_xor(dot0,8); dot0 += __shfl_xor(dot0,4); dot0 += __shfl_xor(dot0,2); dot0 += __shfl_xor(dot0,1); }
            float sc = dot0 * scale * lg2e;
            if (logit_softcap != 0.0f) sc = logit_softcap * tanhf(dot0 * scale) * lg2e;
            sc += mv0;
            const float Mold = M0;
            float ms = 1.0f;
            if (sc > M0) { M0 = sc; ms = exp2f(Mold - M0); for (int e = 0; e < nv; ++e) av0[e] *= ms; S0 *= ms; }
            else { vs0 = exp2f(sc - M0); }
            S0 += vs0;
        }
        if (ok1) {
            { dot1 += __shfl_xor(dot1,16); dot1 += __shfl_xor(dot1,8); dot1 += __shfl_xor(dot1,4); dot1 += __shfl_xor(dot1,2); dot1 += __shfl_xor(dot1,1); }
            float sc = dot1 * scale * lg2e;
            if (logit_softcap != 0.0f) sc = logit_softcap * tanhf(dot1 * scale) * lg2e;
            sc += mv1;
            const float Mold = M1;
            float ms = 1.0f;
            if (sc > M1) { M1 = sc; ms = exp2f(Mold - M1); for (int e = 0; e < nv; ++e) av1[e] *= ms; S1 *= ms; }
            else { vs1 = exp2f(sc - M1); }
            S1 += vs1;
        }

        const char * vrow = V + static_cast<int64_t>(ic) * v_nb1 + kh * v_nb2 + v_s * v_nb3;
        if (both) {
            for (int e = 0; e < nv; ++e) {
                const float vv = KV_F16 ? rllHalfToFloat(*reinterpret_cast<const uint16_t *>(vrow + (lane + e * 32) * 2))
                                        : *reinterpret_cast<const float *>(vrow + (lane + e * 32) * 4);
                av0[e] = fmaf(vv, vs0, av0[e]);
                av1[e] = fmaf(vv, vs1, av1[e]);
            }
        } else {
            for (int e = 0; e < nv; ++e) {
                const float vv = KV_F16 ? rllHalfToFloat(*reinterpret_cast<const uint16_t *>(vrow + (lane + e * 32) * 2))
                                        : *reinterpret_cast<const float *>(vrow + (lane + e * 32) * 4);
                if (ok0) av0[e] = fmaf(vv, vs0, av0[e]);
                if (ok1) av1[e] = fmaf(vv, vs1, av1[e]);
            }
        }
    }

    __shared__ float sh_M[16];
    __shared__ float sh_S[16];
    __shared__ float sh_V[16 * 256];
    if (lane == 0) { sh_M[warp] = M0; sh_S[warp] = S0; if (has1) { sh_M[8 + warp] = M1; sh_S[8 + warp] = S1; } }
    for (int e = 0; e < nv; ++e) { sh_V[warp * DV + lane + e * 32] = av0[e]; if (has1) sh_V[(8 + warp) * DV + lane + e * 32] = av1[e]; }
    __syncthreads();
    for (int tok = 0; tok < 2; ++tok) {
        if (tok == 1 && !has1) break;
        const int tbase = tok * 8;
        float Mmax = -INFINITY;
        for (int w = 0; w < 8; ++w) if (sh_M[tbase + w] > Mmax) Mmax = sh_M[tbase + w];
        float wscale[8]; float total_S = 0.0f;
        for (int w = 0; w < 8; ++w) { if (sh_M[tbase + w] == -INFINITY) { wscale[w] = 0.0f; } else { wscale[w] = exp2f(sh_M[tbase + w] - Mmax); total_S += wscale[w] * sh_S[tbase + w]; } }
        const int bt = tok == 0 ? b0 : b1;
        if (split_kv > 1 && partial != nullptr) {
            const int stride = (2 + DV);
            const int base = ((split_idx * ns_dim * n_batch + bt * ns_dim + s) * n_head + h) * stride;
            if (threadIdx.x == 0) { partial[base + 0] = Mmax; partial[base + 1] = total_S; }
            for (int d = threadIdx.x; d < DV; d += blockDim.x) {
                float acc = 0.0f;
                for (int w = 0; w < 8; ++w) acc += sh_V[(tbase + w) * DV + d] * wscale[w];
                partial[base + 2 + d] = acc; // unnormalized (scaled by wscale)
            }
        } else {
            for (int d = threadIdx.x; d < DV; d += blockDim.x) {
                float acc = 0.0f;
                for (int w = 0; w < 8; ++w) acc += sh_V[(tbase + w) * DV + d] * wscale[w];
                const float out = total_S > 0.0f ? acc / total_S : 0.0f;
                *reinterpret_cast<float *>(reinterpret_cast<char *>(DST) + d * 4 + h * d_nb1 + bt * d_nb2 + s * d_nb3) = out;
            }
        }
    }
}

// Decode split-KV FlashAttention (FlashDecoding-style): partials per
// (head, batch, split, warp) written to scratch; a combine kernel merges with
// logsum-exp weights. Removes the serial kv walk at long context.
// Gate: GGML_ROCMLITE_FA_DSPLIT (A/B; off unless '1').
// Partial layout: [((h * n_batch + b) * S + sp) * NW + w] * (2 + DV)
__global__ __launch_bounds__(128)
void rl_flash_attn_dsplit_kernel(const float * __restrict__ Q,
                                 const uint16_t * __restrict__ K,
                                 const uint16_t * __restrict__ V,
                                 const uint16_t * __restrict__ MASK,
                                 float * __restrict__ PART,      // (2+DV) floats per partial
                                 int DK, int DV, int n_head, int n_head_kv, int n_batch, int n_kv,
                                 int S, int NW,                                  // splits, warps/block
                                 int k_ne3, int v_ne3,
                                 int64_t q_nb1, int64_t q_nb2, int64_t q_nb3,
                                 int64_t k_nb1, int64_t k_nb2, int64_t k_nb3,
                                 int64_t v_nb1, int64_t v_nb2, int64_t v_nb3,
                                 int64_t m_nb1, int64_t m_nb2, int64_t m_nb3,
                                 int m_ne1, int m_ne2, int m_ne3,
                                 float scale, float max_bias, float logit_softcap) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int sp = blockIdx.z;
    if (h >= n_head || b >= n_batch || sp >= S) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (warp >= NW) return;
    const int rk2 = n_head / n_head_kv;
    const int kh = h / rk2;
    const int nq2 = DK / 64;
    const int nv2 = DV / 64;

    float qv[8];
    __half2 qh[8];
    const char * qrow = reinterpret_cast<const char *>(Q) + b * q_nb1 + h * q_nb2;
    for (int e = 0; e < nq2; ++e) {
        const int d = lane*2 + e*64;
        qv[e*2+0] = d < DK ? *reinterpret_cast<const float *>(qrow + d * 4) : 0.0f;
        qv[e*2+1] = (d+1) < DK ? *reinterpret_cast<const float *>(qrow + (d+1) * 4) : 0.0f;
        qh[e] = __halves2half2(__float2half_rn(qv[e*2+0]), __float2half_rn(qv[e*2+1]));
    }
    float av[8];
    for (int e = 0; e < nv2*2; ++e) av[e] = 0.0f;

    float slope = 1.0f;
    if (max_bias > 0.0f) {
        int n_head_log2 = 1;
        while ((n_head_log2 << 1) <= n_head) { n_head_log2 <<= 1; }
        const float m0 = powf(2.0f, -max_bias / static_cast<float>(n_head_log2));
        const float m1 = powf(2.0f, -(max_bias / 2.0f) / static_cast<float>(n_head_log2));
        slope = h < n_head_log2 ? powf(m0, static_cast<float>(h + 1))
                                : powf(m1, static_cast<float>(2 * (h - n_head_log2) + 1));
    }
    const int k_s = 0, v_s = 0;
    const int m_b = b % m_ne1;
    const int m_h = h % m_ne2;
    const int m_s = 0 % m_ne3;
    const char * mask_row = MASK ? (reinterpret_cast<const char *>(MASK) + m_b * m_nb1 + m_h * m_nb2 + m_s * m_nb3) : nullptr;
    const int kv_limit = (mask_row && m_ne1 == n_batch) ? (n_kv - n_batch + b + 1) : n_kv;
    const int kv_lim = kv_limit > n_kv ? n_kv : (kv_limit < 0 ? 0 : kv_limit);
    const int chunk = (kv_lim + S - 1) / S;
    const int lo = sp * chunk;
    const int hi = (lo + chunk) > kv_lim ? kv_lim : (lo + chunk);
    if (lo >= hi) { // empty split: write identity partial
        float * part = PART + (static_cast<int64_t>(((h * n_batch + b) * S + sp)) * NW + warp) * (2 + DV);
        part[0] = -INFINITY; part[1] = 0.0f;
        for (int d = 0; d < DV; ++d) part[2 + d] = 0.0f;
        return;
    }

    float M = -INFINITY, Ssum = 0.0f;
    const float lg2e = 1.4426950408889634f;
    for (int ic = lo + warp; ic < hi; ic += NW) {
        float mv = 0.0f;
        if (mask_row) {
            const float m = rllHalfToFloat(*reinterpret_cast<const uint16_t *>(mask_row + static_cast<int64_t>(ic) * 2));
            if (m == -INFINITY) continue;
            mv = m * slope * lg2e;
        }
        const char * krow = reinterpret_cast<const char *>(K) + static_cast<int64_t>(ic) * k_nb1 + kh * k_nb2 + k_s * k_nb3;
        float dot = 0.0f;
        for (int e = 0; e < nq2; ++e) {
            const int d = lane*2 + e*64;
            const uint32_t p = *reinterpret_cast<const uint32_t *>(krow + d*2);
            const __half2 kh2 = __halves2half2(__ushort_as_half((unsigned short)(p & 0xFFFFu)),
                                               __ushort_as_half((unsigned short)(p >> 16)));
            dot = __builtin_amdgcn_fdot2(kh2, qh[e], dot, false);
        }
        { dot += __shfl_xor(dot,16); dot += __shfl_xor(dot,8); dot += __shfl_xor(dot,4); dot += __shfl_xor(dot,2); dot += __shfl_xor(dot,1); }
        float sc = dot * scale * lg2e;
        if (logit_softcap != 0.0f) sc = logit_softcap * tanhf(dot * scale) * lg2e;
        sc += mv;
        float vs = 1.0f;
        const float Mold = M; float ms = 1.0f;
        if (sc > M) { M = sc; ms = exp2f(Mold - M); for (int e = 0; e < nv2*2; ++e) av[e] *= ms; }
        else { vs = exp2f(sc - M); }
        Ssum = Ssum * ms + vs;
        const char * vrow = reinterpret_cast<const char *>(V) + static_cast<int64_t>(ic) * v_nb1 + kh * v_nb2 + v_s * v_nb3;
        for (int e = 0; e < nv2; ++e) {
            const int d = lane*2 + e*64;
            const uint32_t p = *reinterpret_cast<const uint32_t *>(vrow + d*2);
            const float v0v = rllHalfToFloat((uint16_t)(p & 0xFFFFu));
            const float v1v = rllHalfToFloat((uint16_t)(p >> 16));
            av[e*2+0] = fmaf(v0v, vs, av[e*2+0]);
            av[e*2+1] = fmaf(v1v, vs, av[e*2+1]);
        }
    }
    float * part = PART + (static_cast<int64_t>(((h * n_batch + b) * S + sp)) * NW + warp) * (2 + DV);
    if (lane == 0) { part[0] = M; part[1] = Ssum; }
    for (int e = 0; e < nv2; ++e) {
        const int d = lane*2 + e*64;
        part[2 + d]     = av[e*2+0];
        part[2 + d + 1] = av[e*2+1];
    }
}

__global__ __launch_bounds__(256)
void rl_flash_attn_dsplit_combine_kernel(const float * __restrict__ PART,
                                         float * __restrict__ DST,
                                         int DV, int n_head, int n_batch, int S, int NW,
                                         int64_t d_nb1, int64_t d_nb2, int64_t d_nb3) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= n_head || b >= n_batch) return;
    const int n_part = S * NW;
    // per-thread logsumexp across partials for its d slice
    float Mmax = -INFINITY;
    for (int q = 0; q < n_part; ++q) {
        const float Mq = PART[(static_cast<int64_t>((h * n_batch + b) * n_part) + q) * (2 + DV)];
        if (Mq > Mmax) Mmax = Mq;
    }
    float Ssum = 0.0f;
    for (int q = 0; q < n_part; ++q) {
        const float * part = PART + (static_cast<int64_t>((h * n_batch + b) * n_part) + q) * (2 + DV);
        const float Mq = part[0];
        const float Sq = part[1];
        if (Sq > 0.0f && Mq > -INFINITY) Ssum += exp2f(Mq - Mmax) * Sq;
    }
    for (int d = threadIdx.x; d < DV; d += blockDim.x) {
        float acc = 0.0f;
        for (int q = 0; q < n_part; ++q) {
            const float * part = PART + (static_cast<int64_t>((h * n_batch + b) * n_part) + q) * (2 + DV);
            const float Mq = part[0];
            const float Sq = part[1];
            if (Sq > 0.0f && Mq > -INFINITY) acc += exp2f(Mq - Mmax) * part[2 + d];
        }
        const float out = Ssum > 0.0f ? acc / Ssum : 0.0f;
        *reinterpret_cast<float *>(reinterpret_cast<char *>(DST) + d * 4 + h * d_nb1 + b * d_nb2) = out;
    }
}

// Ref-inspired (llama.cpp fattn-vec): contiguous-dim half2 loads for F16 KV.
// A/B only (GGML_ROCMLITE_FA_VEC=1). ALiBi/mask/softcap safe. DK,DV multiple of 64, <=256.
__global__ __launch_bounds__(256)
void rl_flash_attn2_vec_f16_kernel(const float * __restrict__ Q,
                                   const uint16_t * __restrict__ K,
                                   const uint16_t * __restrict__ V,
                                   const uint16_t * __restrict__ MASK,
                                   float * __restrict__ DST,
                                   int DK, int DV, int n_head, int n_head_kv, int n_batch, int n_kv,
                                   int k_ne3, int v_ne3,
                                   int64_t q_nb1, int64_t q_nb2, int64_t q_nb3,
                                   int64_t k_nb1, int64_t k_nb2, int64_t k_nb3,
                                   int64_t v_nb1, int64_t v_nb2, int64_t v_nb3,
                                   int64_t m_nb1, int64_t m_nb2, int64_t m_nb3,
                                   int m_ne1, int m_ne2, int m_ne3,
                                   int64_t d_nb1, int64_t d_nb2, int64_t d_nb3,
                                   float scale, float max_bias, float logit_softcap) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int h  = blockIdx.x;
    const int b0 = blockIdx.y * 2;
    const int b1 = b0 + 1;
    const int s  = blockIdx.z;
    if (h >= n_head || b0 >= n_batch) return;
    const bool has1 = b1 < n_batch;
    const int rk2 = n_head / n_head_kv;
    const int kh = h / rk2;
    const int nq2 = DK / 64;
    const int nv2 = DV / 64;

    const float * q0 = reinterpret_cast<const float *>(reinterpret_cast<const char *>(Q) + b0 * q_nb1 + h * q_nb2 + s * q_nb3);
    const float * q1 = has1 ? reinterpret_cast<const float *>(reinterpret_cast<const char *>(Q) + b1 * q_nb1 + h * q_nb2 + s * q_nb3) : nullptr;
    float qv0[8]; float qv1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { qv0[i]=0.0f; qv1[i]=0.0f; }
    for (int e = 0; e < nq2; ++e) {
        const int d = lane*2 + e*64;
        qv0[e*2+0] = d < DK ? q0[d] : 0.0f;
        qv0[e*2+1] = (d+1) < DK ? q0[d+1] : 0.0f;
        if (has1) { qv1[e*2+0] = d < DK ? q1[d] : 0.0f; qv1[e*2+1] = (d+1) < DK ? q1[d+1] : 0.0f; }
    }

    const int k_s = s % k_ne3;
    const int v_s = s % v_ne3;
    const int m_h = h % m_ne2;
    const int m_s = s % m_ne3;
    const char * mask0 = MASK ? (reinterpret_cast<const char *>(MASK) + (b0 % m_ne1) * m_nb1 + m_h * m_nb2 + m_s * m_nb3) : nullptr;
    const char * mask1 = (MASK && has1) ? (reinterpret_cast<const char *>(MASK) + (b1 % m_ne1) * m_nb1 + m_h * m_nb2 + m_s * m_nb3) : nullptr;
    float slope = 1.0f;
    if (max_bias > 0.0f) {
        const int n_head_log2 = 1 << (int)floorf(log2f((float)n_head));
        const float m0 = powf(2.0f, -max_bias / n_head_log2);
        const float m1 = powf(2.0f, -max_bias / 2.0f / n_head_log2);
        slope = h < n_head_log2 ? powf(m0, (float)(h + 1)) : powf(m1, (float)(2*(h - n_head_log2) + 1));
    }

    const int kv_limit0 = (mask0 && m_ne1 == n_batch) ? (n_kv - n_batch + b0 + 1) : n_kv;
    const int kv_limit1 = (mask1 && has1 && m_ne1 == n_batch) ? (n_kv - n_batch + b1 + 1) : n_kv;
    int kv_limit = kv_limit0 > kv_limit1 ? kv_limit0 : kv_limit1;
    if (kv_limit > n_kv) kv_limit = n_kv;
    if (kv_limit < 0) kv_limit = 0;

    float M0 = -INFINITY, S0 = 0.0f;
    float M1 = -INFINITY, S1 = 0.0f;
    float av0[8] = {0}; float av1[8] = {0};
    const float lg2e = 1.4426950408889634f;

    for (int ic = warp; ic < kv_limit; ic += 8) {
        float mv0 = 0.0f, mv1 = 0.0f;
        bool ok0 = ic < kv_limit0;
        bool ok1 = has1 && (ic < kv_limit1);
        if (ok0 && mask0) { const float m = rllHalfToFloat(*reinterpret_cast<const uint16_t *>(mask0 + (int64_t)ic*2)); if (m == -INFINITY) ok0=false; else mv0 = m*slope*lg2e; }
        if (ok1 && mask1) { const float m = rllHalfToFloat(*reinterpret_cast<const uint16_t *>(mask1 + (int64_t)ic*2)); if (m == -INFINITY) ok1=false; else mv1 = m*slope*lg2e; }
        if (!ok0 && !ok1) continue;

        const char * krow = reinterpret_cast<const char *>(K) + (int64_t)ic * k_nb1 + kh * k_nb2 + k_s * k_nb3;
        float dot0 = 0.0f, dot1 = 0.0f;
        const bool both = ok0 && ok1;
        for (int e = 0; e < nq2; ++e) {
            const int d = lane*2 + e*64;
            const uint32_t p = *reinterpret_cast<const uint32_t *>(krow + d*2);
            const float k0v = rllHalfToFloat((uint16_t)(p & 0xFFFFu));
            const float k1v = rllHalfToFloat((uint16_t)(p >> 16));
            const int qi = e*2;
            if (both) {
                dot0 = fmaf(k0v, qv0[qi], dot0); dot0 = fmaf(k1v, qv0[qi+1], dot0);
                dot1 = fmaf(k0v, qv1[qi], dot1); dot1 = fmaf(k1v, qv1[qi+1], dot1);
            } else {
                if (ok0) { dot0 = fmaf(k0v, qv0[qi], dot0); dot0 = fmaf(k1v, qv0[qi+1], dot0); }
                if (ok1) { dot1 = fmaf(k0v, qv1[qi], dot1); dot1 = fmaf(k1v, qv1[qi+1], dot1); }
            }
        }
        float vs0 = 1.0f, vs1 = 1.0f;
        if (ok0) {
            { dot0 += __shfl_xor(dot0,16); dot0 += __shfl_xor(dot0,8); dot0 += __shfl_xor(dot0,4); dot0 += __shfl_xor(dot0,2); dot0 += __shfl_xor(dot0,1); }
            float sc = dot0 * scale * lg2e;
            if (logit_softcap != 0.0f) sc = logit_softcap * tanhf(dot0 * scale) * lg2e;
            sc += mv0;
            const float Mold = M0; float ms = 1.0f;
            if (sc > M0) { M0 = sc; ms = exp2f(Mold - M0); for (int e = 0; e < nv2*2; ++e) av0[e] *= ms; S0 *= ms; }
            else { vs0 = exp2f(sc - M0); }
            S0 += vs0;
        }
        if (ok1) {
            { dot1 += __shfl_xor(dot1,16); dot1 += __shfl_xor(dot1,8); dot1 += __shfl_xor(dot1,4); dot1 += __shfl_xor(dot1,2); dot1 += __shfl_xor(dot1,1); }
            float sc = dot1 * scale * lg2e;
            if (logit_softcap != 0.0f) sc = logit_softcap * tanhf(dot1 * scale) * lg2e;
            sc += mv1;
            const float Mold = M1; float ms = 1.0f;
            if (sc > M1) { M1 = sc; ms = exp2f(Mold - M1); for (int e = 0; e < nv2*2; ++e) av1[e] *= ms; S1 *= ms; }
            else { vs1 = exp2f(sc - M1); }
            S1 += vs1;
        }

        const char * vrow = reinterpret_cast<const char *>(V) + (int64_t)ic * v_nb1 + kh * v_nb2 + v_s * v_nb3;
        if (both) {
            for (int e = 0; e < nv2; ++e) {
                const int d = lane*2 + e*64;
                const uint32_t p = *reinterpret_cast<const uint32_t *>(vrow + d*2);
                const float v0v = rllHalfToFloat((uint16_t)(p & 0xFFFFu));
                const float v1v = rllHalfToFloat((uint16_t)(p >> 16));
                const int vi = e*2;
                av0[vi] = fmaf(v0v, vs0, av0[vi]); av0[vi+1] = fmaf(v1v, vs0, av0[vi+1]);
                av1[vi] = fmaf(v0v, vs1, av1[vi]); av1[vi+1] = fmaf(v1v, vs1, av1[vi+1]);
            }
        } else {
            for (int e = 0; e < nv2; ++e) {
                const int d = lane*2 + e*64;
                const uint32_t p = *reinterpret_cast<const uint32_t *>(vrow + d*2);
                const float v0v = rllHalfToFloat((uint16_t)(p & 0xFFFFu));
                const float v1v = rllHalfToFloat((uint16_t)(p >> 16));
                const int vi = e*2;
                if (ok0) { av0[vi] = fmaf(v0v, vs0, av0[vi]); av0[vi+1] = fmaf(v1v, vs0, av0[vi+1]); }
                if (ok1) { av1[vi] = fmaf(v0v, vs1, av1[vi]); av1[vi+1] = fmaf(v1v, vs1, av1[vi+1]); }
            }
        }
    }

    // reduce 8 warps
    __shared__ float sh_M[16];
    __shared__ float sh_S[16];
    __shared__ float sh_V[16 * 256];
    if (lane == 0) { sh_M[warp] = M0; sh_S[warp] = S0; if (has1) { sh_M[8 + warp] = M1; sh_S[8 + warp] = S1; } }
    for (int e = 0; e < nv2; ++e) {
        const int d = lane*2 + e*64;
        sh_V[warp * DV + d] = av0[e*2+0]; sh_V[warp * DV + d + 1] = av0[e*2+1];
        if (has1) { sh_V[(8 + warp) * DV + d] = av1[e*2+0]; sh_V[(8 + warp) * DV + d + 1] = av1[e*2+1]; }
    }
    __syncthreads();
    for (int tok = 0; tok < 2; ++tok) {
        if (tok == 1 && !has1) break;
        const int tbase = tok * 8;
        float Mmax = -INFINITY;
        for (int w = 0; w < 8; ++w) if (sh_M[tbase + w] > Mmax) Mmax = sh_M[tbase + w];
        float wscale[8]; float total_S = 0.0f;
        for (int w = 0; w < 8; ++w) { if (sh_M[tbase + w] == -INFINITY) { wscale[w] = 0.0f; } else { wscale[w] = exp2f(sh_M[tbase + w] - Mmax); total_S += wscale[w] * sh_S[tbase + w]; } }
        const int bt = tok == 0 ? b0 : b1;
        for (int d = threadIdx.x; d < DV; d += blockDim.x) {
            float acc = 0.0f;
            for (int w = 0; w < 8; ++w) acc += sh_V[(tbase + w) * DV + d] * wscale[w];
            const float out = total_S > 0.0f ? acc / total_S : 0.0f;
            *reinterpret_cast<float *>(reinterpret_cast<char *>(DST) + d * 4 + h * d_nb1 + bt * d_nb2 + s * d_nb3) = out;
        }
    }
}


// FlashAttention-V style inter-head packing (arXiv:2608.18656): G Q-heads per block
// share one KV head, so K/V rows are read once instead of rk2 times.
// A/B gate: GGML_ROCMLITE_FA_GHEAD=<G> (off when unset/0). Requires rk2 % G == 0.
__global__ __launch_bounds__(256)
void rl_flash_attn2_vec_ghead_kernel(int G,
                                     const float * __restrict__ Q,
                                     const uint16_t * __restrict__ K,
                                     const uint16_t * __restrict__ V,
                                     const uint16_t * __restrict__ MASK,
                                     float * __restrict__ DST,
                                     int DK, int DV, int n_head, int n_head_kv, int n_batch, int n_kv,
                                     int k_ne3, int v_ne3,
                                     int64_t q_nb1, int64_t q_nb2, int64_t q_nb3,
                                     int64_t k_nb1, int64_t k_nb2, int64_t k_nb3,
                                     int64_t v_nb1, int64_t v_nb2, int64_t v_nb3,
                                     int64_t m_nb1, int64_t m_nb2, int64_t m_nb3,
                                     int m_ne1, int m_ne2, int m_ne3,
                                     int64_t d_nb1, int64_t d_nb2, int64_t d_nb3,
                                     float scale, float max_bias, float logit_softcap) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int kh = blockIdx.x / (n_head / n_head_kv / G);
    const int gidx = blockIdx.x - kh * (n_head / n_head_kv / G);
    const int h0 = kh * (n_head / n_head_kv) + gidx * G;
    const int b0 = blockIdx.y * 2;
    const int b1 = b0 + 1;
    const int s  = blockIdx.z;
    if (h0 >= n_head || b0 >= n_batch || G <= 0 || G > 4) return;
    const int rk2 = n_head / n_head_kv;
    const bool has1 = b1 < n_batch;
    const int nq2 = DK / 64;
    const int nv2 = DV / 64;

    float qv0[4][8]; float qv1[4][8];
    float av0[4][8]; float av1[4][8];
    for (int g = 0; g < G; ++g) {
        const int h = h0 + g;
        const float * q0 = reinterpret_cast<const float *>(reinterpret_cast<const char *>(Q) + b0 * q_nb1 + h * q_nb2 + s * q_nb3);
        const float * q1 = has1 ? reinterpret_cast<const float *>(reinterpret_cast<const char *>(Q) + b1 * q_nb1 + h * q_nb2 + s * q_nb3) : nullptr;
        for (int e = 0; e < nq2; ++e) {
            const int d = lane*2 + e*64;
            qv0[g][e*2+0] = d < DK ? q0[d] : 0.0f;
            qv0[g][e*2+1] = (d+1) < DK ? q0[d+1] : 0.0f;
            if (has1) { qv1[g][e*2+0] = d < DK ? q1[d] : 0.0f; qv1[g][e*2+1] = (d+1) < DK ? q1[d+1] : 0.0f; }
        }
        for (int i = 0; i < nv2*2; ++i) { av0[g][i] = 0.0f; av1[g][i] = 0.0f; }
    }
    float M0[4], S0[4], M1[4], S1[4];
    for (int g = 0; g < G; ++g) { M0[g] = -INFINITY; S0[g] = 0.0f; M1[g] = -INFINITY; S1[g] = 0.0f; }

    const int k_s = s % k_ne3;
    const int v_s = s % v_ne3;
    float slope[4];
    for (int g = 0; g < G; ++g) {
        const int h = h0 + g;
        slope[g] = 1.0f;
        if (max_bias > 0.0f) {
            int n_head_log2 = 1;
            while ((n_head_log2 << 1) <= n_head) { n_head_log2 <<= 1; }
            const float m0 = powf(2.0f, -max_bias / static_cast<float>(n_head_log2));
            const float m1 = powf(2.0f, -(max_bias / 2.0f) / static_cast<float>(n_head_log2));
            slope[g] = h < n_head_log2 ? powf(m0, static_cast<float>(h + 1))
                                       : powf(m1, static_cast<float>(2 * (h - n_head_log2) + 1));
        }
    }
    const int m_h = h0 % m_ne2;
    const int m_s = s % m_ne3;
    const char * mask0 = MASK ? (reinterpret_cast<const char *>(MASK) + (b0 % m_ne1) * m_nb1 + m_h * m_nb2 + m_s * m_nb3) : nullptr;
    const char * mask1 = (MASK && has1) ? (reinterpret_cast<const char *>(MASK) + (b1 % m_ne1) * m_nb1 + m_h * m_nb2 + m_s * m_nb3) : nullptr;

    const int kv_limit0 = (mask0 && m_ne1 == n_batch) ? (n_kv - n_batch + b0 + 1) : n_kv;
    const int kv_limit1 = (mask1 && has1 && m_ne1 == n_batch) ? (n_kv - n_batch + b1 + 1) : n_kv;
    int kv_limit = kv_limit0 > kv_limit1 ? kv_limit0 : kv_limit1;
    if (kv_limit > n_kv) kv_limit = n_kv;
    if (kv_limit < 0) kv_limit = 0;

    const float lg2e = 1.4426950408889634f;

    for (int ic = warp; ic < kv_limit; ic += 8) {
        float mv0[4], mv1[4];
        bool ok0[4], ok1[4];
        bool any = false;
        for (int g = 0; g < G; ++g) {
            ok0[g] = ic < kv_limit0;
            ok1[g] = has1 && (ic < kv_limit1);
            mv0[g] = 0.0f; mv1[g] = 0.0f;
            if (ok0[g] && mask0) { const float m = rllHalfToFloat(*reinterpret_cast<const uint16_t *>(mask0 + (int64_t)ic * 2)); if (m == -INFINITY) ok0[g]=false; else mv0[g] = m*slope[g]*lg2e; }
            if (ok1[g] && mask1) { const float m = rllHalfToFloat(*reinterpret_cast<const uint16_t *>(mask1 + (int64_t)ic * 2)); if (m == -INFINITY) ok1[g]=false; else mv1[g] = m*slope[g]*lg2e; }
            if (ok0[g] || ok1[g]) any = true;
        }
        if (!any) continue;

        const char * krow = reinterpret_cast<const char *>(K) + (int64_t)ic * k_nb1 + kh * k_nb2 + k_s * k_nb3;
        float dot0[4], dot1[4];
        for (int g = 0; g < G; ++g) { dot0[g] = 0.0f; dot1[g] = 0.0f; }
        for (int e = 0; e < nq2; ++e) {
            const int d = lane*2 + e*64;
            const uint32_t p = *reinterpret_cast<const uint32_t *>(krow + d*2);
            const float k0v = rllHalfToFloat((uint16_t)(p & 0xFFFFu));
            const float k1v = rllHalfToFloat((uint16_t)(p >> 16));
            const int qi = e*2;
            for (int g = 0; g < G; ++g) {
                if (ok0[g]) { dot0[g] = fmaf(k0v, qv0[g][qi], dot0[g]); dot0[g] = fmaf(k1v, qv0[g][qi+1], dot0[g]); }
                if (ok1[g]) { dot1[g] = fmaf(k0v, qv1[g][qi], dot1[g]); dot1[g] = fmaf(k1v, qv1[g][qi+1], dot1[g]); }
            }
        }
        float vs0[4], vs1[4];
        for (int g = 0; g < G; ++g) { vs0[g] = 1.0f; vs1[g] = 1.0f; }
        for (int g = 0; g < G; ++g) {
            if (ok0[g]) {
                float d0 = dot0[g];
                d0 += __shfl_xor(d0,16); d0 += __shfl_xor(d0,8); d0 += __shfl_xor(d0,4); d0 += __shfl_xor(d0,2); d0 += __shfl_xor(d0,1);
                float sc = d0 * scale * lg2e;
                if (logit_softcap != 0.0f) sc = logit_softcap * tanhf(d0 * scale) * lg2e;
                sc += mv0[g];
                const float Mold = M0[g]; float ms = 1.0f;
                if (sc > M0[g]) { M0[g] = sc; ms = exp2f(Mold - M0[g]); for (int e = 0; e < nv2*2; ++e) av0[g][e] *= ms; S0[g] *= ms; }
                else { vs0[g] = exp2f(sc - M0[g]); }
                S0[g] += vs0[g];
            }
            if (ok1[g]) {
                float d1 = dot1[g];
                d1 += __shfl_xor(d1,16); d1 += __shfl_xor(d1,8); d1 += __shfl_xor(d1,4); d1 += __shfl_xor(d1,2); d1 += __shfl_xor(d1,1);
                float sc = d1 * scale * lg2e;
                if (logit_softcap != 0.0f) sc = logit_softcap * tanhf(d1 * scale) * lg2e;
                sc += mv1[g];
                const float Mold = M1[g]; float ms = 1.0f;
                if (sc > M1[g]) { M1[g] = sc; ms = exp2f(Mold - M1[g]); for (int e = 0; e < nv2*2; ++e) av1[g][e] *= ms; S1[g] *= ms; }
                else { vs1[g] = exp2f(sc - M1[g]); }
                S1[g] += vs1[g];
            }
        }

        const char * vrow = reinterpret_cast<const char *>(V) + (int64_t)ic * v_nb1 + kh * v_nb2 + v_s * v_nb3;
        for (int e = 0; e < nv2; ++e) {
            const int d = lane*2 + e*64;
            const uint32_t p = *reinterpret_cast<const uint32_t *>(vrow + d*2);
            const float v0v = rllHalfToFloat((uint16_t)(p & 0xFFFFu));
            const float v1v = rllHalfToFloat((uint16_t)(p >> 16));
            const int vi = e*2;
            for (int g = 0; g < G; ++g) {
                if (ok0[g]) { av0[g][vi] = fmaf(v0v, vs0[g], av0[g][vi]); av0[g][vi+1] = fmaf(v1v, vs0[g], av0[g][vi+1]); }
                if (ok1[g]) { av1[g][vi] = fmaf(v0v, vs1[g], av1[g][vi]); av1[g][vi+1] = fmaf(v1v, vs1[g], av1[g][vi+1]); }
            }
        }
    }

    __shared__ float sh_M[32];
    __shared__ float sh_S[32];
    __shared__ float sh_V[32 * 256];
    for (int g = 0; g < G; ++g) {
        if (lane == 0) {
            sh_M[(g*2+0)*8 + warp] = M0[g]; sh_S[(g*2+0)*8 + warp] = S0[g];
            if (has1) { sh_M[(g*2+1)*8 + warp] = M1[g]; sh_S[(g*2+1)*8 + warp] = S1[g]; }
        }
        const int rrow0 = g*2, rrow1 = g*2 + 1;
        for (int e = 0; e < nv2; ++e) {
            const int d = lane*2 + e*64;
            sh_V[rrow0 * 8 * DV + warp*DV + d]     = av0[g][e*2+0];
            sh_V[rrow0 * 8 * DV + warp*DV + d + 1] = av0[g][e*2+1];
            if (has1) {
                sh_V[rrow1 * 8 * DV + warp*DV + d]     = av1[g][e*2+0];
                sh_V[rrow1 * 8 * DV + warp*DV + d + 1] = av1[g][e*2+1];
            }
        }
    }
    __syncthreads();
    for (int g = 0; g < G; ++g) {
        const int h = h0 + g;
        for (int tok = 0; tok < 2; ++tok) {
            if (tok == 1 && !has1) break;
            const int tbase = (g*2+tok)*8;
            const int trow  = g*2+tok;
            float Mmax = -INFINITY;
            for (int w = 0; w < 8; ++w) if (sh_M[tbase + w] > Mmax) Mmax = sh_M[tbase + w];
            float wscale[8]; float total_S = 0.0f;
            for (int w = 0; w < 8; ++w) { if (sh_M[tbase + w] == -INFINITY) { wscale[w] = 0.0f; } else { wscale[w] = exp2f(sh_M[tbase + w] - Mmax); total_S += wscale[w] * sh_S[tbase + w]; } }
            const int bt = tok == 0 ? b0 : b1;
            for (int d = threadIdx.x; d < DV; d += blockDim.x) {
                float acc = 0.0f;
                for (int w = 0; w < 8; ++w) acc += sh_V[trow * 8 * DV + w*DV + d] * wscale[w];
                const float out = total_S > 0.0f ? acc / total_S : 0.0f;
                *reinterpret_cast<float *>(reinterpret_cast<char *>(DST) + d * 4 + h * d_nb1 + bt * d_nb2 + s * d_nb3) = out;
            }
        }
    }
}


// Inter-head packing, register-friendly variant (arXiv:2608.18656):
// one block per (KV-head, token-pair); one warp per (Q-head, token) row.
// K/V row staged to LDS once per ic and reused by all rk2 head warps
// (K/V global traffic / rk2). Gate: GGML_ROCMLITE_FA_GLDS=1.
// Barriers are unconditional in the ic loop (mask/maskless rows both sync).
template <int FDOT2>
__global__ __launch_bounds__(512)
void rl_flash_attn2_vec_glds_kernel(const float * __restrict__ Q,
                                    const uint16_t * __restrict__ K,
                                    const uint16_t * __restrict__ V,
                                    const uint16_t * __restrict__ MASK,
                                    float * __restrict__ DST,
                                    int DK, int DV, int n_head, int n_head_kv, int n_batch, int n_kv,
                                    int k_ne3, int v_ne3,
                                    int64_t q_nb1, int64_t q_nb2, int64_t q_nb3,
                                    int64_t k_nb1, int64_t k_nb2, int64_t k_nb3,
                                    int64_t v_nb1, int64_t v_nb2, int64_t v_nb3,
                                    int64_t m_nb1, int64_t m_nb2, int64_t m_nb3,
                                    int m_ne1, int m_ne2, int m_ne3,
                                    int64_t d_nb1, int64_t d_nb2, int64_t d_nb3,
                                    float scale, float max_bias, float logit_softcap) {
    const int nw = blockDim.x >> 5;           // warps per CTA = rk2*2 (<= 16)
    const int rk2 = n_head / n_head_kv;
    const int kh = blockIdx.x;
    const int b0 = blockIdx.y * 2;
    const int b1 = b0 + 1;
    const int s  = blockIdx.z;
    if (kh >= n_head_kv || b0 >= n_batch) return;
    const bool has1 = b1 < n_batch;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;        // row id: head-major (g*2+tok)
    const int gid = warp >> 1;
    const int tokw = warp & 1;
    if (warp >= nw) return;
    const int h = kh * rk2 + gid;
    const int bt = tokw == 0 ? b0 : b1;
    const bool row_active = (tokw == 0) || has1;
    const int nq2 = DK / 64;
    const int nv2 = DV / 64;

    __shared__ float sKf[256];  // DK <= 256 (FDOT2=0 path)
    __shared__ uint32_t sKp[128]; // DK/2 <= 128 (FDOT2=1 path)
    __shared__ float sV[256];   // DV <= 256
    __shared__ float sh_M[16];
    __shared__ float sh_S[16];
    __shared__ float sh_V[16 * 256];
    for (int i = threadIdx.x; i < nw; i += blockDim.x) { sh_M[i] = -INFINITY; sh_S[i] = 0.0f; }
    __syncthreads();

    const float * qrow = reinterpret_cast<const float *>(reinterpret_cast<const char *>(Q) + bt * q_nb1 + h * q_nb2 + s * q_nb3);
    float qv[8];
    __half2 qh[8];
    for (int e = 0; e < nq2; ++e) {
        const int d = lane*2 + e*64;
        qv[e*2+0] = d < DK ? qrow[d] : 0.0f;
        qv[e*2+1] = (d+1) < DK ? qrow[d+1] : 0.0f;
        if (FDOT2) qh[e] = __halves2half2(__float2half_rn(qv[e*2+0]), __float2half_rn(qv[e*2+1]));
    }
    float av[8] = {0,0,0,0,0,0,0,0};

    float slope = 1.0f;
    if (max_bias > 0.0f) {
        int n_head_log2 = 1;
        while ((n_head_log2 << 1) <= n_head) { n_head_log2 <<= 1; }
        const float m0 = powf(2.0f, -max_bias / static_cast<float>(n_head_log2));
        const float m1 = powf(2.0f, -(max_bias / 2.0f) / static_cast<float>(n_head_log2));
        slope = h < n_head_log2 ? powf(m0, static_cast<float>(h + 1))
                                : powf(m1, static_cast<float>(2 * (h - n_head_log2) + 1));
    }
    const int m_h = h % m_ne2;
    const int m_s = s % m_ne3;
    const int m_b = bt % m_ne1;
    const char * maskp = MASK ? (reinterpret_cast<const char *>(MASK) + m_b * m_nb1 + m_h * m_nb2 + m_s * m_nb3) : nullptr;
    const int row_limit = (maskp && m_ne1 == n_batch) ? (n_kv - n_batch + bt + 1) : n_kv;
    // Block-wide uniform loop bound (barriers require equal trip counts):
    const int blk_limit_b = has1 ? b1 : b0;
    int kv_limit = (MASK != nullptr && m_ne1 == n_batch) ? (n_kv - n_batch + blk_limit_b + 1) : n_kv;
    if (kv_limit > n_kv) kv_limit = n_kv;
    if (kv_limit < 0) kv_limit = 0;

    const int k_s = s % k_ne3;
    const int v_s = s % v_ne3;
    const char * kbase = reinterpret_cast<const char *>(K) + kh * k_nb2 + k_s * k_nb3;
    const char * vbase = reinterpret_cast<const char *>(V) + kh * v_nb2 + v_s * v_nb3;
    const int half = (rk2 + 1) / 2;
    const bool k_loader = warp < half;
    const bool v_loader = warp >= rk2 && warp < rk2 + half;
    const float lg2e = 1.4426950408889634f;
    float M = -INFINITY, S = 0.0f;

    for (int ic = 0; ic < kv_limit; ++ic) {
        if (k_loader) {
            for (int e = warp; e < nq2; e += half) {
                const int d = lane*2 + e*64;
                const uint32_t p = *reinterpret_cast<const uint32_t *>(kbase + (int64_t)ic * k_nb1 + d*2);
                if (FDOT2) sKp[e*32 + lane] = p;
                else { sKf[d] = rllHalfToFloat((uint16_t)(p & 0xFFFFu)); sKf[d + 1] = rllHalfToFloat((uint16_t)(p >> 16)); }
            }
        }
        if (v_loader) {
            for (int e = warp - rk2; e < nv2; e += half) {
                const int d = lane*2 + e*64;
                const uint32_t p = *reinterpret_cast<const uint32_t *>(vbase + (int64_t)ic * v_nb1 + d*2);
                sV[d]     = rllHalfToFloat((uint16_t)(p & 0xFFFFu));
                sV[d + 1] = rllHalfToFloat((uint16_t)(p >> 16));
            }
        }
        __syncthreads();
        float mv = 0.0f;
        bool ok = row_active && (ic < row_limit);
        if (ok && maskp) { const float m = rllHalfToFloat(*reinterpret_cast<const uint16_t *>(maskp + (int64_t)ic * 2)); if (m == -INFINITY) ok = false; else mv = m * slope * lg2e; }
        if (ok) {
            float dot = 0.0f;
            for (int e = 0; e < nq2; ++e) {
                const int d = lane*2 + e*64;
                if (FDOT2) {
                    const __half2 kh2 = __halves2half2(__ushort_as_half((unsigned short)(sKp[e*32 + lane] & 0xFFFFu)),
                                                       __ushort_as_half((unsigned short)(sKp[e*32 + lane] >> 16)));
                    dot = __builtin_amdgcn_fdot2(kh2, qh[e], dot, false);
                } else {
                    dot = fmaf(sKf[d], qv[e*2+0], dot);
                    dot = fmaf(sKf[d+1], qv[e*2+1], dot);
                }
            }
            dot += __shfl_xor(dot,16); dot += __shfl_xor(dot,8); dot += __shfl_xor(dot,4); dot += __shfl_xor(dot,2); dot += __shfl_xor(dot,1);
            float sc = dot * scale * lg2e;
            if (logit_softcap != 0.0f) sc = logit_softcap * tanhf(dot * scale) * lg2e;
            sc += mv;
            float vs = 1.0f;
            const float Mold = M; float ms = 1.0f;
            if (sc > M) { M = sc; ms = exp2f(Mold - M); for (int e = 0; e < nv2*2; ++e) av[e] *= ms; S *= ms; }
            else { vs = exp2f(sc - M); }
            S += vs;
            for (int e = 0; e < nv2; ++e) {
                const int d = lane*2 + e*64;
                av[e*2+0] = fmaf(sV[d],   vs, av[e*2+0]);
                av[e*2+1] = fmaf(sV[d+1], vs, av[e*2+1]);
            }
        }
        __syncthreads();
    }

    if (lane == 0) { sh_M[warp] = M; sh_S[warp] = S; }
    for (int e = 0; e < nv2; ++e) {
        const int d = lane*2 + e*64;
        sh_V[warp*DV + d]     = av[e*2+0];
        sh_V[warp*DV + d + 1] = av[e*2+1];
    }
    __syncthreads();
    for (int w = 0; w < nw; ++w) {
        if ((w & 1) && !has1) continue;
        const int wh = kh * rk2 + (w >> 1);
        const int wbt = (w & 1) ? b1 : b0;
        const float Sw = sh_S[w];
        for (int d = threadIdx.x; d < DV; d += blockDim.x) {
            const float out = Sw > 0.0f ? sh_V[w*DV + d] / Sw : 0.0f;
            *reinterpret_cast<float *>(reinterpret_cast<char *>(DST) + d * 4 + wh * d_nb1 + wbt * d_nb2 + s * d_nb3) = out;
        }
    }
}

__global__ void rl_flash_attn_split_combine_kernel(const float * __restrict__ partial,
                                                   float * __restrict__ DST,
                                                   int DK, int DV, int n_head, int n_batch, int ns,
                                                   int64_t d_nb1, int64_t d_nb2, int64_t d_nb3,
                                                   int split_kv) {
    const int h = blockIdx.x;
    const int bt = blockIdx.y;
    const int s = blockIdx.z;
    if (h >= n_head || bt >= n_batch || s >= ns) return;
    const int stride = 2 + DV;
    // find max M across splits
    float Mmax = -INFINITY;
    for (int sp = 0; sp < split_kv; ++sp) {
        const int base = ((sp * ns * n_batch + bt * ns + s) * n_head + h) * stride;
        const float Mv = partial[base + 0];
        const float Sv = partial[base + 1];
        if (Sv > 0.0f && Mv > Mmax) Mmax = Mv;
    }
    float total_S = 0.0f;
    for (int sp = 0; sp < split_kv; ++sp) {
        const int base = ((sp * ns * n_batch + bt * ns + s) * n_head + h) * stride;
        const float Mv = partial[base + 0];
        const float Sv = partial[base + 1];
        if (Sv > 0.0f) total_S += exp2f(Mv - Mmax) * Sv;
    }
    for (int d = threadIdx.x; d < DV; d += blockDim.x) {
        float acc = 0.0f;
        for (int sp = 0; sp < split_kv; ++sp) {
            const int base = ((sp * ns * n_batch + bt * ns + s) * n_head + h) * stride;
            const float Mv = partial[base + 0];
            const float Sv = partial[base + 1];
            if (Sv > 0.0f) acc += exp2f(Mv - Mmax) * partial[base + 2 + d];
        }
        const float out = total_S > 0.0f ? acc / total_S : 0.0f;
        *reinterpret_cast<float *>(reinterpret_cast<char *>(DST) + d * 4 + h * d_nb1 + bt * d_nb2 + s * d_nb3) = out;
    }
}

// Fast path: per-32-block int8 activation quantisation + v_dot4_i32_i8.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int rl_sdot4(uint32_t a, uint32_t b, int c) {
#if RLL_GGUF_HAVE_SDOT4
    return __builtin_amdgcn_sdot4(static_cast<int>(a), static_cast<int>(b), c, false);
#else
    int r = c;
    const int32_t as = static_cast<int32_t>(a);
    const int32_t bs = static_cast<int32_t>(b);
    for (int i = 0; i < 4; ++i) {
        const int8_t av = static_cast<int8_t>((as >> (8 * i)) & 0xFF);
        const int8_t bv = static_cast<int8_t>((bs >> (8 * i)) & 0xFF);
        r += static_cast<int>(av) * static_cast<int>(bv);
    }
    return r;
#endif
}

__device__ __forceinline__ float rl_wave_sum(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v,  8);
    v += __shfl_xor(v,  4);
    v += __shfl_xor(v,  2);
    v += __shfl_xor(v,  1);
    return v;
}

// One warp (32 lanes) quantises one 32-element block; 4 warps per CTA.
__global__ __launch_bounds__(128)
void rl_quantize_q8_kernel(const float * __restrict__ x, int8_t * __restrict__ qx,
                           float * __restrict__ sx, float * __restrict__ sxs, int rows, int K) {
    const int64_t nb32 = K / 32;
    const int64_t total = static_cast<int64_t>(rows) * nb32;
    const int lane = threadIdx.x & 31;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 4;
    for (int64_t blk = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5); blk < total; blk += stride) {
        const int64_t m = blk / nb32;
        const int64_t b = blk - m * nb32;
        const int64_t off = m * K + b * 32 + lane;
        const float v = x[off];
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, o));
        }
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * inv);
        q = max(-127, min(127, q));
        qx[off] = static_cast<int8_t>(q);
        int qsum = q;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            qsum += __shfl_xor(qsum, o);
        }
        if (lane == 0) {
            const float sc = amax / 127.0f;
            sx[blk] = sc;
            sxs[blk] = sc * static_cast<float>(qsum);
        }
    }
}


// Packed int8 quantizer: 4 blocks per warp, float4 loads, one packed uint32
// store per lane (4 int8). Gate: GGML_ROCMLITE_Q8_PACK (default on, '0' off).
__global__ __launch_bounds__(128)
void rl_quantize_q8_pack_kernel(const float * __restrict__ x, int8_t * __restrict__ qx,
                                float * __restrict__ sx, float * __restrict__ sxs, int rows, int K) {
    // Shuffle-free intra-warp LDS exchange (the 8-lane __shfl_xor butterfly
    // mis-reduced on gfx1031 in this kernel; LDS write/read within one wave
    // is program-ordered and dependency-safe here).
    const int nb32 = K / 32;
    const int64_t total = static_cast<int64_t>(rows) * nb32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int j = lane >> 3;      // block within warp group of 4
    const int p = lane & 7;       // position: elements p*4..p*4+3
    const int wbase = warp * 32;
    __shared__ float lmax[128];
    __shared__ float linv[128];
    __shared__ int   lsum[128];
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 4;
    for (int64_t blk = static_cast<int64_t>(blockIdx.x) * 4 + j; blk < total; blk += stride) {
        const int64_t m = blk / nb32;
        const int64_t b = blk - m * nb32;
        const int64_t xoff = m * K + b * 32 + p * 4;
        const float4 v4 = *reinterpret_cast<const float4 *>(x + xoff);
        float m4 = fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w)));
        lmax[wbase + lane] = m4;
        float amax = 0.0f;
        if (p == 0) {
            amax = lmax[wbase + j*8 + 0];
            for (int q8 = 1; q8 < 8; ++q8) amax = fmaxf(amax, lmax[wbase + j*8 + q8]);
            lmax[wbase + j*8] = amax;                       // keep for sx
            linv[wbase + j*8] = amax > 0.0f ? (127.0f / amax) : 0.0f;
        }
        const float inv = linv[wbase + j*8];
        int qv[4]; int qs4 = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float vv = (q == 0) ? v4.x : (q == 1) ? v4.y : (q == 2) ? v4.z : v4.w;
            int qq = __float2int_rn(vv * inv);
            qq = max(-127, min(127, qq));
            qv[q] = qq;
            qs4 += qq;
        }
        lsum[wbase + lane] = qs4;
        const uint32_t pk = (static_cast<uint32_t>(static_cast<uint8_t>(qv[0])))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(qv[1])) << 8)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(qv[2])) << 16)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(qv[3])) << 24);
        *reinterpret_cast<uint32_t *>(qx + xoff) = pk;
        if (p == 0) {
            int qs = lsum[wbase + j*8 + 0];
            for (int q8 = 1; q8 < 8; ++q8) qs += lsum[wbase + j*8 + q8];
            const float sc = lmax[wbase + j*8] / 127.0f;
            sx[blk] = sc;
            sxs[blk] = sc * static_cast<float>(qs);
        }
    }
}

template <int BT>
__global__ __launch_bounds__(32)
void rl_mul_mat_q4k_q8_kernel(const uint8_t * __restrict__ W,
                              const int8_t * __restrict__ QX,
                              const float * __restrict__ SX,
                              const float * __restrict__ SXS,
                              float * __restrict__ Y,
                              int N, int K, int M, int64_t w_row_stride) {
    const int row  = blockIdx.x;
    const int m0   = blockIdx.y * BT;
    const int lane = threadIdx.x;
    if (row >= N) {
        return;
    }
    // (see rl_mul_mat_q4k_q8_mw_kernel for the multi-wave-per-CTA variant)
    const int nblocks = K / 256;
    const int nb32 = K / 32;
    const int c  = lane >> 3;
    const int t0 = (lane & 7) * 4;
    const bool min_lane = (t0 == 0);
    float acc[BT];
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        acc[t] = 0.0f;
    }
    const uint8_t * wrow = W + static_cast<int64_t>(row) * w_row_stride;
    for (int b = 0; b < nblocks; ++b) {
        const rllBlockQ4_K * blk = reinterpret_cast<const rllBlockQ4_K *>(wrow + static_cast<int64_t>(b) * 144);
        const float d    = rllHalfToFloat(blk->d);
        const float dmin = rllHalfToFloat(blk->dmin);
        uint8_t sc0, mn0, sc1, mn1;
        rllGgufScaleMinK4(blk->scales, 2 * c + 0, &sc0, &mn0);
        rllGgufScaleMinK4(blk->scales, 2 * c + 1, &sc1, &mn1);
        const float dl0 = d * static_cast<float>(sc0);
        const float ml0 = min_lane ? (-dmin * static_cast<float>(mn0)) : 0.0f;
        const float dl1 = d * static_cast<float>(sc1);
        const float ml1 = min_lane ? (-dmin * static_cast<float>(mn1)) : 0.0f;
        const uint32_t w4 = *reinterpret_cast<const uint32_t *>(blk->qs + c * 32 + t0);
        const uint32_t wlo = w4 & 0x0F0F0F0Fu;
        const uint32_t whi = (w4 >> 4) & 0x0F0F0F0Fu;
        const int base = b * 256 + c * 64 + t0;
        const int sb = b * 8 + 2 * c;
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                const int64_t xo = static_cast<int64_t>(tok) * K + base;
                const uint32_t xlo = *reinterpret_cast<const uint32_t *>(QX + xo);
                const uint32_t xhi = *reinterpret_cast<const uint32_t *>(QX + xo + 32);
                const int dlo = rl_sdot4(wlo, xlo, 0);
                const int dhi = rl_sdot4(whi, xhi, 0);
                const int64_t sbase = static_cast<int64_t>(tok) * nb32 + sb;
                const float * sxp = SX + sbase;
                const float * ssp = SXS + sbase;
                float v = fmaf(sxp[0] * dl0, static_cast<float>(dlo), acc[t]);
                v = fmaf(sxp[1] * dl1, static_cast<float>(dhi), v);
                v = fmaf(ml0, ssp[0], v);
                v = fmaf(ml1, ssp[1], v);
                acc[t] = v;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        acc[t] = rl_wave_sum(acc[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                Y[static_cast<int64_t>(tok) * N + row] = acc[t];
            }
        }
    }
}

// MMQ-style Q4_K: one wave per row x BT tokens, but each lane owns a WHOLE
// 32-value subblock (8 sdot4) so one scale application covers 8 dots instead
// of 2. Lane l -> block l/8 of a 4-block group, subblock l%8.
template <int BT>
__global__ __launch_bounds__(256)
void rl_mul_mat_q4k_q8_mmq_kernel(const uint8_t * __restrict__ W,
                                  const int8_t * __restrict__ QX,
                                  const float * __restrict__ SX,
                                  const float * __restrict__ SXS,
                                  float * __restrict__ Y,
                                  int N, int K, int M, int64_t w_row_stride) {
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int m0   = blockIdx.y * BT;
    if (row >= N) {
        return;
    }
    const int nblocks = K / 256;
    const int nb32 = K / 32;
    const int bq = lane >> 3;   // block within the 4-block group
    const int sb = lane & 7;    // subblock / scale index
    const int c  = sb >> 1;
    const bool hi = (sb & 1) != 0;
    float acc[BT];
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        acc[t] = 0.0f;
    }
    const uint8_t * wrow = W + static_cast<int64_t>(row) * w_row_stride;
    for (int g = 0; g < nblocks; g += 4) {
        const int b = g + bq;
        if (b >= nblocks) {
            continue;
        }
        const rllBlockQ4_K * blk = reinterpret_cast<const rllBlockQ4_K *>(wrow + static_cast<int64_t>(b) * 144);
        const float d    = rllHalfToFloat(blk->d);
        const float dmin = rllHalfToFloat(blk->dmin);
        uint8_t scv, mnv;
        rllGgufScaleMinK4(blk->scales, sb, &scv, &mnv);
        const float dl = d * static_cast<float>(scv);
        const float ml = -dmin * static_cast<float>(mnv);
        const uint32_t * qp = reinterpret_cast<const uint32_t *>(blk->qs + c * 32);
        uint32_t ww[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            ww[i] = hi ? ((qp[i] >> 4) & 0x0F0F0F0Fu) : (qp[i] & 0x0F0F0F0Fu);
        }
        const int xbase = b * 256 + sb * 32;
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                const int8_t * xp = QX + tok * K + xbase;
                const uint4 xa = *reinterpret_cast<const uint4 *>(xp);
                const uint4 xb = *reinterpret_cast<const uint4 *>(xp + 16);
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                d0 = rl_sdot4(ww[0], xa.x, d0);
                d1 = rl_sdot4(ww[1], xa.y, d1);
                d2 = rl_sdot4(ww[2], xa.z, d2);
                d3 = rl_sdot4(ww[3], xa.w, d3);
                d0 = rl_sdot4(ww[4], xb.x, d0);
                d1 = rl_sdot4(ww[5], xb.y, d1);
                d2 = rl_sdot4(ww[6], xb.z, d2);
                d3 = rl_sdot4(ww[7], xb.w, d3);
                const int dot = (d0 + d1) + (d2 + d3);
                const int sbase = tok * nb32 + b * 8 + sb;
                float v = fmaf(SX[sbase] * dl, static_cast<float>(dot), acc[t]);
                v = fmaf(ml, SXS[sbase], v);
                acc[t] = v;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        acc[t] = rl_wave_sum(acc[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                Y[static_cast<int64_t>(tok) * N + row] = acc[t];
            }
        }
    }
}

// Register-blocked MMQ tile: one wave covers RT output rows x BT tokens and
// reuses the activation block (uint4 xa/xb) across all RT rows -> activation
// traffic / RT. Weights still streamed once per (row, block).
template <int BT, int RT>
__global__ __launch_bounds__(256)
void rl_mul_mat_q4k_q8_mmq_rt_kernel(const uint8_t * __restrict__ W,
                                     const int8_t * __restrict__ QX,
                                     const float * __restrict__ SX,
                                     const float * __restrict__ SXS,
                                     float * __restrict__ Y,
                                     int N, int K, int M, int64_t w_row_stride) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp) * RT;
    const int m0   = blockIdx.y * BT;
    if (row0 >= N) {
        return;
    }
    const int nblocks = K / 256;
    const int nb32 = K / 32;
    const int bq = lane >> 3;
    const int sb = lane & 7;
    const int c  = sb >> 1;
    const bool hi = (sb & 1) != 0;
    const uint8_t * wrowp[RT];
    bool rowok[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
        const int row = row0 + r;
        rowok[r] = row < N;
        wrowp[r] = W + static_cast<int64_t>(row) * w_row_stride;
    }
    float acc[RT][BT];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int t = 0; t < BT; ++t)
            acc[r][t] = 0.0f;
    for (int g = 0; g < nblocks; g += 4) {
        const int b = g + bq;
        if (b >= nblocks) {
            continue;
        }
        uint32_t ww[RT][8];
        float dl[RT], ml[RT];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            if (rowok[r]) {
                const rllBlockQ4_K * blk = reinterpret_cast<const rllBlockQ4_K *>(wrowp[r] + static_cast<int64_t>(b) * 144);
                const float d    = rllHalfToFloat(blk->d);
                const float dmin = rllHalfToFloat(blk->dmin);
                uint8_t scv, mnv;
                rllGgufScaleMinK4(blk->scales, sb, &scv, &mnv);
                dl[r] = d * static_cast<float>(scv);
                ml[r] = -dmin * static_cast<float>(mnv);
                const uint32_t * qp = reinterpret_cast<const uint32_t *>(blk->qs + c * 32);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ww[r][i] = hi ? ((qp[i] >> 4) & 0x0F0F0F0Fu) : (qp[i] & 0x0F0F0F0Fu);
                }
            }
        }
        const int xbase = b * 256 + sb * 32;
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok >= M) {
                continue;
            }
            const int8_t * xp = QX + static_cast<int64_t>(tok) * K + xbase;
            const uint4 xa = *reinterpret_cast<const uint4 *>(xp);
            const uint4 xb = *reinterpret_cast<const uint4 *>(xp + 16);
            const int sbase = tok * nb32 + b * 8 + sb;
            const float sxv = SX[sbase];
            const float sxsv = SXS[sbase];
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                if (!rowok[r]) {
                    continue;
                }
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                d0 = rl_sdot4(ww[r][0], xa.x, d0);
                d1 = rl_sdot4(ww[r][1], xa.y, d1);
                d2 = rl_sdot4(ww[r][2], xa.z, d2);
                d3 = rl_sdot4(ww[r][3], xa.w, d3);
                d0 = rl_sdot4(ww[r][4], xb.x, d0);
                d1 = rl_sdot4(ww[r][5], xb.y, d1);
                d2 = rl_sdot4(ww[r][6], xb.z, d2);
                d3 = rl_sdot4(ww[r][7], xb.w, d3);
                const int dot = (d0 + d1) + (d2 + d3);
                acc[r][t] = fmaf(sxv * dl[r], static_cast<float>(dot), acc[r][t]);
                acc[r][t] = fmaf(ml[r], sxsv, acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RT; ++r) {
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            acc[r][t] = rl_wave_sum(acc[r][t]);
        }
        if (lane == 0 && rowok[r]) {
#pragma unroll
            for (int t = 0; t < BT; ++t) {
                const int tok = m0 + t;
                if (tok < M) {
                    Y[static_cast<int64_t>(tok) * N + (row0 + r)] = acc[r][t];
                }
            }
        }
    }
}

template <int BT>
void rl_launch_mul_mat_q4k_q8_mmq_rt(const uint8_t * w, const int8_t * qx, const float * sx, const float * sxs,
                                     float * y, int N, int K, int M, int64_t w_row_stride, int wpc, int rt) {
    const dim3 grid((N + rt * wpc - 1) / (rt * wpc), (M + BT - 1) / BT);
    if (rt == 2) rl_mul_mat_q4k_q8_mmq_rt_kernel<BT, 2><<<grid, wpc * 32>>>(w, qx, sx, sxs, y, N, K, M, w_row_stride);
    else         rl_mul_mat_q4k_q8_mmq_rt_kernel<BT, 4><<<grid, wpc * 32>>>(w, qx, sx, sxs, y, N, K, M, w_row_stride);
}

// Decode GEMV (M <= 4): lane-parallel Q4_K blocks. Lane owns whole blocks
// (b = lane, +32), so 32 independent load streams per row instead of the
// serial subblock walk; activations read once per token across the wave.
template <int MT>
__global__ __launch_bounds__(32)
void rl_mul_mat_q4k_q8_gemv_kernel(const uint8_t * __restrict__ W,
                                   const int8_t * __restrict__ QX,
                                   const float * __restrict__ SX,
                                   const float * __restrict__ SXS,
                                   float * __restrict__ Y,
                                   int N, int K, int M, int64_t w_row_stride) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x;
    if (row >= N) return;
    const int nblocks = K / 256;
    const int nb32 = K / 32;
    float acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = 0.0f;
    const uint8_t * wrow = W + static_cast<int64_t>(row) * w_row_stride;
    for (int b = lane; b < nblocks; b += 32) {
        const rllBlockQ4_K * blk = reinterpret_cast<const rllBlockQ4_K *>(wrow + static_cast<int64_t>(b) * 144);
        const float d    = rllHalfToFloat(blk->d);
        const float dmin = rllHalfToFloat(blk->dmin);
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            uint8_t scv, mnv;
            rllGgufScaleMinK4(blk->scales, sb, &scv, &mnv);
            const float dl = d * static_cast<float>(scv);
            const float ml = -dmin * static_cast<float>(mnv);
            const int c  = sb >> 1;
            const bool hi = (sb & 1) != 0;
            const uint32_t * qp = reinterpret_cast<const uint32_t *>(blk->qs + c * 32);
            uint32_t ww[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ww[i] = hi ? ((qp[i] >> 4) & 0x0F0F0F0Fu) : (qp[i] & 0x0F0F0F0Fu);
            }
            const int xbase = b * 256 + sb * 32;
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t >= M) continue;
                const int8_t * xp = QX + static_cast<int64_t>(t) * K + xbase;
                const uint4 xa = *reinterpret_cast<const uint4 *>(xp);
                const uint4 xb = *reinterpret_cast<const uint4 *>(xp + 16);
                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                d0 = rl_sdot4(ww[0], xa.x, d0);
                d1 = rl_sdot4(ww[1], xa.y, d1);
                d2 = rl_sdot4(ww[2], xa.z, d2);
                d3 = rl_sdot4(ww[3], xa.w, d3);
                d0 = rl_sdot4(ww[4], xb.x, d0);
                d1 = rl_sdot4(ww[5], xb.y, d1);
                d2 = rl_sdot4(ww[6], xb.z, d2);
                d3 = rl_sdot4(ww[7], xb.w, d3);
                const int dot = (d0 + d1) + (d2 + d3);
                const int sbase = static_cast<int>(t) * nb32 + b * 8 + sb;
                acc[t] = fmaf(SX[sbase] * dl, static_cast<float>(dot), acc[t]);
                acc[t] = fmaf(ml, SXS[sbase], acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = rl_wave_sum(acc[t]);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < M) Y[static_cast<int64_t>(t) * N + row] = acc[t];
        }
    }
}

// Multi-wave CTA Q4_K: WPC independent waves per CTA, each wave one row x BT
// tokens. Only occupancy changes (more waves resident per CTA slot).
template <int BT>
__global__ __launch_bounds__(256)
void rl_mul_mat_q4k_q8_mw_kernel(const uint8_t * __restrict__ W,
                                 const int8_t * __restrict__ QX,
                                 const float * __restrict__ SX,
                                 const float * __restrict__ SXS,
                                 float * __restrict__ Y,
                                 int N, int K, int M, int64_t w_row_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + warp;
    const int m0   = blockIdx.y * BT;
    if (row >= N) {
        return;
    }
    const int nblocks = K / 256;
    const int nb32 = K / 32;
    const int c  = lane >> 3;
    const int t0 = (lane & 7) * 4;
    const bool min_lane = (t0 == 0);
    float acc[BT];
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        acc[t] = 0.0f;
    }
    const uint8_t * wrow = W + static_cast<int64_t>(row) * w_row_stride;
    for (int b = 0; b < nblocks; ++b) {
        const rllBlockQ4_K * blk = reinterpret_cast<const rllBlockQ4_K *>(wrow + static_cast<int64_t>(b) * 144);
        const float d    = rllHalfToFloat(blk->d);
        const float dmin = rllHalfToFloat(blk->dmin);
        uint8_t sc0, mn0, sc1, mn1;
        rllGgufScaleMinK4(blk->scales, 2 * c + 0, &sc0, &mn0);
        rllGgufScaleMinK4(blk->scales, 2 * c + 1, &sc1, &mn1);
        const float dl0 = d * static_cast<float>(sc0);
        const float ml0 = min_lane ? (-dmin * static_cast<float>(mn0)) : 0.0f;
        const float dl1 = d * static_cast<float>(sc1);
        const float ml1 = min_lane ? (-dmin * static_cast<float>(mn1)) : 0.0f;
        const uint32_t w4 = *reinterpret_cast<const uint32_t *>(blk->qs + c * 32 + t0);
        const uint32_t wlo = w4 & 0x0F0F0F0Fu;
        const uint32_t whi = (w4 >> 4) & 0x0F0F0F0Fu;
        const int base = b * 256 + c * 64 + t0;
        const int sb = b * 8 + 2 * c;
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                const int64_t xo = static_cast<int64_t>(tok) * K + base;
                const uint32_t xlo = *reinterpret_cast<const uint32_t *>(QX + xo);
                const uint32_t xhi = *reinterpret_cast<const uint32_t *>(QX + xo + 32);
                const int dlo = rl_sdot4(wlo, xlo, 0);
                const int dhi = rl_sdot4(whi, xhi, 0);
                const int64_t sbase = static_cast<int64_t>(tok) * nb32 + sb;
                const float * sxp = SX + sbase;
                const float * ssp = SXS + sbase;
                float v = fmaf(sxp[0] * dl0, static_cast<float>(dlo), acc[t]);
                v = fmaf(sxp[1] * dl1, static_cast<float>(dhi), v);
                v = fmaf(ml0, ssp[0], v);
                v = fmaf(ml1, ssp[1], v);
                acc[t] = v;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        acc[t] = rl_wave_sum(acc[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                Y[static_cast<int64_t>(tok) * N + row] = acc[t];
            }
        }
    }
}

// Register-tiled Q4_K: one wave computes RN rows x BT tokens, loading each
// activation word once per token tile and reusing it across RN rows.
template <int RN, int BT>
__global__ __launch_bounds__(32)
void rl_mul_mat_q4k_q8_tiled_kernel(const uint8_t * __restrict__ W,
                                    const int8_t * __restrict__ QX,
                                    const float * __restrict__ SX,
                                    const float * __restrict__ SXS,
                                    float * __restrict__ Y,
                                    int N, int K, int M, int64_t w_row_stride) {
    const int row0 = blockIdx.x * RN;
    const int m0   = blockIdx.y * BT;
    const int lane = threadIdx.x;
    if (row0 >= N) {
        return;
    }
    const int nblocks = K / 256;
    const int nb32 = K / 32;
    const int c  = lane >> 3;
    const int t0 = (lane & 7) * 4;
    const bool min_lane = (t0 == 0);
    float acc[RN][BT];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            acc[r][t] = 0.0f;
        }
    }
    for (int b = 0; b < nblocks; ++b) {
        uint32_t xlo[BT], xhi[BT];
        float sx0[BT], sx1[BT];
        float ss0[BT], ss1[BT];
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                const int64_t base = static_cast<int64_t>(tok) * K + b * 256 + c * 64 + t0;
                xlo[t] = *reinterpret_cast<const uint32_t *>(QX + base);
                xhi[t] = *reinterpret_cast<const uint32_t *>(QX + base + 32);
                const int64_t sbase = static_cast<int64_t>(tok) * nb32 + b * 8 + 2 * c;
                const float * sxp = SX + sbase;
                sx0[t] = sxp[0];
                sx1[t] = sxp[1];
                if (min_lane) {
                    const float * ssp = SXS + sbase;
                    ss0[t] = ssp[0];
                    ss1[t] = ssp[1];
                } else {
                    ss0[t] = ss1[t] = 0.0f;
                }
            } else {
                xlo[t] = xhi[t] = 0u;
                sx0[t] = sx1[t] = ss0[t] = ss1[t] = 0.0f;
            }
        }
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            const int row = row0 + r;
            if (row >= N) {
                continue;
            }
            const uint8_t * wrow = W + static_cast<int64_t>(row) * w_row_stride;
            const rllBlockQ4_K * blk = reinterpret_cast<const rllBlockQ4_K *>(wrow + static_cast<int64_t>(b) * 144);
            const float d    = rllHalfToFloat(blk->d);
            const float dmin = rllHalfToFloat(blk->dmin);
            uint8_t sc0, mn0, sc1, mn1;
            rllGgufScaleMinK4(blk->scales, 2 * c + 0, &sc0, &mn0);
            rllGgufScaleMinK4(blk->scales, 2 * c + 1, &sc1, &mn1);
            const float dl0 = d * static_cast<float>(sc0);
            const float ml0 = min_lane ? (-dmin * static_cast<float>(mn0)) : 0.0f;
            const float dl1 = d * static_cast<float>(sc1);
            const float ml1 = min_lane ? (-dmin * static_cast<float>(mn1)) : 0.0f;
            const uint32_t w4 = *reinterpret_cast<const uint32_t *>(blk->qs + c * 32 + t0);
            const uint32_t wlo = w4 & 0x0F0F0F0Fu;
            const uint32_t whi = (w4 >> 4) & 0x0F0F0F0Fu;
#pragma unroll
            for (int t = 0; t < BT; ++t) {
                const int tok = m0 + t;
                if (tok < M) {
                    const int dlo = rl_sdot4(wlo, xlo[t], 0);
                    const int dhi = rl_sdot4(whi, xhi[t], 0);
                    float v = fmaf(sx0[t] * dl0, static_cast<float>(dlo), acc[r][t]);
                    v = fmaf(sx1[t] * dl1, static_cast<float>(dhi), v);
                    v = fmaf(ml0, ss0[t], v);
                    v = fmaf(ml1, ss1[t], v);
                    acc[r][t] = v;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RN; ++r) {
        const int row = row0 + r;
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            acc[r][t] = rl_wave_sum(acc[r][t]);
        }
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < BT; ++t) {
                const int tok = m0 + t;
                if (row < N && tok < M) {
                    Y[static_cast<int64_t>(tok) * N + row] = acc[r][t];
                }
            }
        }
    }
}

template <int BT>
__global__ __launch_bounds__(32)
void rl_mul_mat_q6k_q8_kernel(const uint8_t * __restrict__ W,
                              const int8_t * __restrict__ QX,
                              const float * __restrict__ SX,
                              float * __restrict__ Y,
                              int N, int K, int M, int64_t w_row_stride) {
    const int row  = blockIdx.x;
    const int m0   = blockIdx.y * BT;
    const int lane = threadIdx.x;
    if (row >= N) {
        return;
    }
    const int nblocks = K / 256;
    const int nb32 = K / 32;
    const int quarter = lane >> 3;
    const int l0 = (lane & 7) * 4;
    float acc[BT];
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        acc[t] = 0.0f;
    }
    const uint8_t * wrow = W + static_cast<int64_t>(row) * w_row_stride;
    for (int b = 0; b < nblocks; ++b) {
        const rlBlockQ6_K * blk = reinterpret_cast<const rlBlockQ6_K *>(wrow + static_cast<int64_t>(b) * 210);
        const float d = rllHalfToFloat(blk->d);
        uint32_t ws[2];
        float sl[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t * ql_h = blk->ql + h * 64;
            const uint8_t * qh_h = blk->qh + h * 32;
            const int8_t  * sc_h = blk->scales + h * 8;
            const uint32_t ql_w = *reinterpret_cast<const uint32_t *>(ql_h + (quarter & 1) * 32 + l0);
            const uint32_t qh_w = *reinterpret_cast<const uint32_t *>(qh_h + l0);
            const uint32_t nib = (quarter >= 2) ? ((ql_w >> 4) & 0x0F0F0F0Fu) : (ql_w & 0x0F0F0F0Fu);
            const uint32_t hi  = ((qh_w >> (2 * quarter)) & 0x03030303u) << 4;
            const uint32_t q6  = nib | hi;
            const uint32_t sign = ((((q6 >> 5) & 0x01010101u) ^ 0x01010101u) * 0xE0u);
            ws[h] = (q6 & 0x1F1F1F1Fu) | sign;
            sl[h] = d * static_cast<float>(sc_h[quarter * 2 + (l0 >> 4)]);
        }
        const int kbase = b * 256 + quarter * 32 + l0;
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                const int64_t xo = static_cast<int64_t>(tok) * K + kbase;
                const uint32_t xw0 = *reinterpret_cast<const uint32_t *>(QX + xo);
                const uint32_t xw1 = *reinterpret_cast<const uint32_t *>(QX + xo + 128);
                const float * sxp = SX + static_cast<int64_t>(tok) * nb32 + b * 8 + quarter;
                const int dot0 = rl_sdot4(ws[0], xw0, 0);
                const int dot1 = rl_sdot4(ws[1], xw1, 0);
                acc[t] = fmaf(sxp[0] * sl[0], static_cast<float>(dot0),
                              fmaf(sxp[4] * sl[1], static_cast<float>(dot1), acc[t]));
            }
        }
    }
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        acc[t] = rl_wave_sum(acc[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                Y[static_cast<int64_t>(tok) * N + row] = acc[t];
            }
        }
    }
}

// MMQ-style Q6_K: lane owns one 16-value scale group (4 sdot4 per scale apply).
// Lane l -> half h=l/16, scale sub=l%16 (part=sub/2, is=sub%2).
template <int BT>
__global__ __launch_bounds__(32)
void rl_mul_mat_q6k_q8_mmq_kernel(const uint8_t * __restrict__ W,
                                  const int8_t * __restrict__ QX,
                                  const float * __restrict__ SX,
                                  float * __restrict__ Y,
                                  int N, int K, int M, int64_t w_row_stride) {
    const int row  = blockIdx.x;
    const int m0   = blockIdx.y * BT;
    const int lane = threadIdx.x;
    if (row >= N) {
        return;
    }
    const int nblocks = K / 256;
    const int nb32 = K / 32;
    // 8 lanes per half (8 scale groups of 16 values), 32 lanes = 2 blocks.
    const int h   = (lane >> 3) & 1;
    const int sub = lane & 7;
    const int part = sub >> 1;
    const int is   = sub & 1;
    const int blk_off = h * 128 + part * 32 + is * 16;
    const int s32 = h * 4 + part; // 32-value block containing this scale group
    float acc[BT];
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        acc[t] = 0.0f;
    }
    const uint8_t * wrow = W + static_cast<int64_t>(row) * w_row_stride;
    for (int b0 = 0; b0 < nblocks; b0 += 2) {
        const int b = b0 + (lane >> 4);
        if (b >= nblocks) {
            continue;
        }
        const rlBlockQ6_K * blk = reinterpret_cast<const rlBlockQ6_K *>(wrow + static_cast<int64_t>(b) * 210);
        const float d = rllHalfToFloat(blk->d) * static_cast<float>(blk->scales[h * 8 + sub]);
        const uint8_t * qlp = blk->ql + h * 64 + (part & 1) * 32 + is * 16;
        const uint8_t * qhp = blk->qh + h * 32 + is * 16;
        uint32_t ww[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t ql4 = *reinterpret_cast<const uint32_t *>(qlp + 4 * i);
            const uint32_t qh4 = *reinterpret_cast<const uint32_t *>(qhp + 4 * i);
            const uint32_t nib = (part >= 2) ? (ql4 >> 4) : ql4;
            const uint32_t hi = ((qh4 >> (2 * part)) & 0x03030303u) << 4;
            const uint32_t q6 = (nib & 0x0F0F0F0Fu) | hi;
            const uint32_t sign = ((((q6 >> 5) & 0x01010101u) ^ 0x01010101u) * 0xE0u);
            ww[i] = (q6 & 0x1F1F1F1Fu) | sign;
        }
        const int xbase = b * 256 + blk_off;
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                const uint4 xa = *reinterpret_cast<const uint4 *>(QX + tok * K + xbase);
                int d0 = 0, d1 = 0;
                d0 = rl_sdot4(ww[0], xa.x, d0);
                d1 = rl_sdot4(ww[1], xa.y, d1);
                d0 = rl_sdot4(ww[2], xa.z, d0);
                d1 = rl_sdot4(ww[3], xa.w, d1);
                const int dot = d0 + d1;
                acc[t] = fmaf(SX[tok * nb32 + b * 8 + s32] * d, static_cast<float>(dot), acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        acc[t] = rl_wave_sum(acc[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                Y[static_cast<int64_t>(tok) * N + row] = acc[t];
            }
        }
    }
}

template <int QT, int BT>
__global__ __launch_bounds__(32)
void rl_mul_mat_qsmall_q8_kernel(const uint8_t * __restrict__ W,
                                 const int8_t * __restrict__ QX,
                                 const float * __restrict__ SX,
                                 float * __restrict__ Y,
                                 int N, int K, int M, int64_t w_row_stride) {
    const int row  = blockIdx.x;
    const int m0   = blockIdx.y * BT;
    const int lane = threadIdx.x;
    if (row >= N) {
        return;
    }
    const int nblocks = K / 32;
    const int bg = lane >> 3;
    const int g  = lane & 7;
    float acc[BT];
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        acc[t] = 0.0f;
    }
    const uint8_t * wrow = W + static_cast<int64_t>(row) * w_row_stride;
    for (int blk0 = 0; blk0 < nblocks; blk0 += 4) {
        const int bi = blk0 + bg;
        if (bi >= nblocks) {
            continue;
        }
        uint32_t wq;
        float dw;
        if (QT == 2) {
            const rlBlockQ8_0 * blk = reinterpret_cast<const rlBlockQ8_0 *>(wrow + static_cast<int64_t>(bi) * 34);
            dw = rllHalfToFloat(blk->d);
            wq = *reinterpret_cast<const uint32_t *>(blk->qs + g * 4);
        } else {
            const rlBlockQ5_0 * blk = reinterpret_cast<const rlBlockQ5_0 *>(wrow + static_cast<int64_t>(bi) * 22);
            dw = rllHalfToFloat(blk->d);
            const uint32_t qh = static_cast<uint32_t>(blk->qh[0]) | (static_cast<uint32_t>(blk->qh[1]) << 8)
                              | (static_cast<uint32_t>(blk->qh[2]) << 16) | (static_cast<uint32_t>(blk->qh[3]) << 24);
            uint32_t nib, highbits;
            if (g < 4) {
                const int j0 = g * 4;
                nib = (*reinterpret_cast<const uint32_t *>(blk->qs + j0)) & 0x0F0F0F0Fu;
                const uint32_t n4 = (qh >> j0) & 0xFu;
                highbits = (n4 * 0x02040810u) & 0x10101010u;
            } else {
                const int j0 = (g - 4) * 4;
                nib = (*reinterpret_cast<const uint32_t *>(blk->qs + j0) >> 4) & 0x0F0F0F0Fu;
                const uint32_t n4 = (qh >> (j0 + 16)) & 0xFu;
                highbits = (n4 * 0x02040810u) & 0x10101010u;
            }
            const uint32_t q = nib | highbits;
            const uint32_t sign = (((highbits >> 4) & 0x01010101u) ^ 0x01010101u) * 0xF0u;
            wq = (q & 0x0F0F0F0Fu) | sign;
        }
        const int koff = bi * 32 + g * 4;
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                const uint32_t xw = *reinterpret_cast<const uint32_t *>(QX + static_cast<int64_t>(tok) * K + koff);
                const float sx = SX[static_cast<int64_t>(tok) * nblocks + bi];
                const int dot = rl_sdot4(wq, xw, 0);
                acc[t] = fmaf(sx * dw, static_cast<float>(dot), acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < BT; ++t) {
        acc[t] = rl_wave_sum(acc[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int tok = m0 + t;
            if (tok < M) {
                Y[static_cast<int64_t>(tok) * N + row] = acc[t];
            }
        }
    }
}

// Fast MUL_MAT_ID (one wave per row/slot/token), int8 activations.
// MoE grouped MUL_MAT_ID: positions (token, slot) pre-sorted by expert so a
// wave covers BT positions of the same expert and streams each weight row once
// per wave instead of once per position (prefill weight traffic / BT).
// Sort pre-pass: single block, atomic counters, expert-major ordering; invalid
// (expert<0) positions appended at the end and zero-filled by the main kernel.
__global__ __launch_bounds__(1024)
void rl_mul_mat_id_sort_kernel(const int32_t * __restrict__ ids,
                               int n_tokens, int n_expert_used, int n_expert,
                               int64_t ids_row_stride,
                               int32_t * __restrict__ pos_tok,
                               int32_t * __restrict__ pos_slot,
                               int32_t * __restrict__ pos_expert) {
    extern __shared__ int smem[];            // [0..n_expert): counts, [n_expert..2n_expert): running, [2n_expert]: invalid
    int * cnt = smem;
    int * run = smem + n_expert;
    int * inv = smem + 2 * n_expert;
    const int P = n_tokens * n_expert_used;
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) { cnt[e] = 0; run[e] = 0; }
    if (threadIdx.x == 0) *inv = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < P; i += blockDim.x) {
        const int tok = i / n_expert_used;
        const int slot = i - tok * n_expert_used;
        const int e = *reinterpret_cast<const int32_t *>(reinterpret_cast<const char *>(ids) + static_cast<int64_t>(tok) * ids_row_stride + slot * 4);
        if (e >= 0 && e < n_expert) {
            atomicAdd(&cnt[e], 1);
        } else {
            atomicAdd(inv, 1);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < n_expert; ++e) { run[e] = acc; acc += cnt[e]; }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < P; i += blockDim.x) {
        const int tok = i / n_expert_used;
        const int slot = i - tok * n_expert_used;
        const int e = *reinterpret_cast<const int32_t *>(reinterpret_cast<const char *>(ids) + static_cast<int64_t>(tok) * ids_row_stride + slot * 4);
        if (e >= 0 && e < n_expert) {
            const int dst = atomicAdd(&run[e], 1);
            pos_tok[dst] = tok;
            pos_slot[dst] = slot;
            pos_expert[dst] = e;
        } else {
            const int dst = n_tokens * n_expert_used - 1 - atomicAdd(inv, 1);
            pos_tok[dst] = tok;
            pos_slot[dst] = slot;
            pos_expert[dst] = -1;
        }
    }
}

// Grouped main kernel (Q4_K int8-activations): one wave per (row, BT-position run).
// Weights read once per block and reused across the wave's BT positions.
template <int BT>
__global__ __launch_bounds__(32)
void rl_mul_mat_id_q8_grouped_kernel(const uint8_t * __restrict__ W,
                                     const int8_t * __restrict__ QX,
                                     const float * __restrict__ SX,
                                     const float * __restrict__ SXS,
                                     const int32_t * __restrict__ pos_tok,
                                     const int32_t * __restrict__ pos_slot,
                                     const int32_t * __restrict__ pos_expert,
                                     float * __restrict__ Y,
                                     int N, int K, int n_expert_used, int ne11,
                                     int64_t w_row_stride, int64_t w_expert_stride) {
    const int row = blockIdx.x;
    const int p0 = blockIdx.y * BT;
    const int lane = threadIdx.x;
    if (row >= N) return;
    const int P = static_cast<int>(gridDim.y) * BT;
    (void) P;
    const int c = lane >> 3;
    const int t0 = (lane & 7) * 4;
    const int nblocks = K / 256;
    const int nb32 = K / 32;
    float acc[BT];
#pragma unroll
    for (int t = 0; t < BT; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const int wbase = static_cast<int64_t>(row) * w_row_stride + static_cast<int64_t>(b) * 144;
        const float d    = rllHalfToFloat(*reinterpret_cast<const uint16_t *>(W + wbase));
        const float dmin = rllHalfToFloat(*reinterpret_cast<const uint16_t *>(W + wbase + 2));
        uint8_t sc0, mn0, sc1, mn1;
        const uint8_t * scales = W + wbase + 4;
        rllGgufScaleMinK4(scales, 2 * c + 0, &sc0, &mn0);
        rllGgufScaleMinK4(scales, 2 * c + 1, &sc1, &mn1);
        const float dl0 = d * static_cast<float>(sc0);
        const float ml0 = dmin * static_cast<float>(mn0);
        const float dl1 = d * static_cast<float>(sc1);
        const float ml1 = dmin * static_cast<float>(mn1);
        const uint8_t * wp = W + wbase + 16 + c * 32 + t0;
        const uint32_t w4 = *reinterpret_cast<const uint32_t *>(wp);
        const uint32_t wlo = w4 & 0x0F0F0F0Fu;
        const uint32_t whi = (w4 >> 4) & 0x0F0F0F0Fu;
        const int base = b * 256 + c * 64 + t0;
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int pos = p0 + t;
            const int expert = pos_expert[pos];
            if (expert < 0) continue;
            const int tok = pos_tok[pos];
            const int slot = pos_slot[pos];
            const int i11 = slot % ne11;
            const int64_t xrow = static_cast<int64_t>(tok) * ne11 + i11;
            const int8_t * qxrow = QX + xrow * K;
            const uint32_t xlo = *reinterpret_cast<const uint32_t *>(qxrow + base);
            const uint32_t xhi = *reinterpret_cast<const uint32_t *>(qxrow + base + 32);
            const int dlo = rl_sdot4(wlo, xlo, 0);
            const int dhi = rl_sdot4(whi, xhi, 0);
            const float * sxp = SX + xrow * nb32 + b * 8 + 2 * c;
            const float * ssp = SXS + xrow * nb32 + b * 8 + 2 * c;
            // min-correction applied once per subblock (t0==0 lane), as in the
            // existing id kernel; other lanes contribute 0.
            const bool min_lane = (t0 == 0);
            const float mm0 = min_lane ? -ml0 : 0.0f;
            const float mm1 = min_lane ? -ml1 : 0.0f;
            float v = fmaf(sxp[0] * dl0, static_cast<float>(dlo), acc[t]);
            v = fmaf(sxp[1] * dl1, static_cast<float>(dhi), v);
            v = fmaf(mm0, ssp[0], v);
            v = fmaf(mm1, ssp[1], v);
            acc[t] = v;
        }
    }
#pragma unroll
    for (int t = 0; t < BT; ++t) acc[t] = rl_wave_sum(acc[t]);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const int pos = p0 + t;
            if (pos >= P) break;
            const int tok = pos_tok[pos];
            const int slot = pos_slot[pos];
            Y[(static_cast<int64_t>(tok) * n_expert_used + slot) * N + row] = acc[t];
        }
    }
}

template <int QT>
__global__ __launch_bounds__(32)
void rl_mul_mat_id_q8_kernel(const uint8_t * __restrict__ W,
                             const int8_t * __restrict__ QX,
                             const float * __restrict__ SX,
                             const float * __restrict__ SXS,
                             const int32_t * __restrict__ ids,
                             float * __restrict__ Y,
                             int N, int K, int n_expert_used, int n_tokens, int ne11,
                             int64_t w_row_stride, int64_t w_expert_stride, int64_t ids_row_stride) {
    const int row  = blockIdx.x;
    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    const int lane = threadIdx.x;
    if (row >= N) {
        return;
    }
    const int expert = *reinterpret_cast<const int32_t *>(
        reinterpret_cast<const char *>(ids) + static_cast<int64_t>(tok) * ids_row_stride + slot * 4);
    const int64_t out_off = (static_cast<int64_t>(tok) * n_expert_used + slot) * N + row;
    if (expert < 0) {
        if (lane == 0) {
            Y[out_off] = 0.0f;
        }
        return;
    }
    const int i11 = slot % ne11;
    const int64_t xrow = static_cast<int64_t>(tok) * ne11 + i11;
    const int8_t * qxrow = QX + xrow * K;
    const float  * sxrow = SX + xrow * (K / 32);
    const float  * sxsrow = SXS + xrow * (K / 32);
    const uint8_t * wrow = W + static_cast<int64_t>(expert) * w_expert_stride
                             + static_cast<int64_t>(row) * w_row_stride;
    const int nblocks = K / 256;
    float acc = 0.0f;
    if (QT == 0) {
        const int c  = lane >> 3;
        const int t0 = (lane & 7) * 4;
        const bool min_lane = (t0 == 0);
        for (int b = 0; b < nblocks; ++b) {
            const rllBlockQ4_K * blk = reinterpret_cast<const rllBlockQ4_K *>(wrow + static_cast<int64_t>(b) * 144);
            const float d    = rllHalfToFloat(blk->d);
            const float dmin = rllHalfToFloat(blk->dmin);
            uint8_t sc0, mn0, sc1, mn1;
            rllGgufScaleMinK4(blk->scales, 2 * c + 0, &sc0, &mn0);
            rllGgufScaleMinK4(blk->scales, 2 * c + 1, &sc1, &mn1);
            const float dl0 = d * static_cast<float>(sc0);
            const float ml0 = dmin * static_cast<float>(mn0);
            const float dl1 = d * static_cast<float>(sc1);
            const float ml1 = dmin * static_cast<float>(mn1);
            const uint32_t w4 = *reinterpret_cast<const uint32_t *>(blk->qs + c * 32 + t0);
            const uint32_t wlo = w4 & 0x0F0F0F0Fu;
            const uint32_t whi = (w4 >> 4) & 0x0F0F0F0Fu;
            const int base = b * 256 + c * 64 + t0;
            const uint32_t xlo = *reinterpret_cast<const uint32_t *>(qxrow + base);
            const uint32_t xhi = *reinterpret_cast<const uint32_t *>(qxrow + base + 32);
            const int dlo = rl_sdot4(wlo, xlo, 0);
            const int dhi = rl_sdot4(whi, xhi, 0);
            const int sb = b * 8 + 2 * c;
            const float * sxp = sxrow + sb;
            const float * ssp = sxsrow + sb;
            const float mm0 = min_lane ? -ml0 : 0.0f;
            const float mm1 = min_lane ? -ml1 : 0.0f;
            float v = fmaf(sxp[0] * dl0, static_cast<float>(dlo), acc);
            v = fmaf(sxp[1] * dl1, static_cast<float>(dhi), v);
            v = fmaf(mm0, ssp[0], v);
            v = fmaf(mm1, ssp[1], v);
            acc = v;
        }
    } else if (QT == 1) {
        const int quarter = lane >> 3;
        const int l0 = (lane & 7) * 4;
        for (int b = 0; b < nblocks; ++b) {
            const rlBlockQ6_K * blk = reinterpret_cast<const rlBlockQ6_K *>(wrow + static_cast<int64_t>(b) * 210);
            const float d = rllHalfToFloat(blk->d);
            uint32_t ws[2];
            float sl[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t * ql_h = blk->ql + h * 64;
                const uint8_t * qh_h = blk->qh + h * 32;
                const int8_t  * sc_h = blk->scales + h * 8;
                const uint32_t ql_w = *reinterpret_cast<const uint32_t *>(ql_h + (quarter & 1) * 32 + l0);
                const uint32_t qh_w = *reinterpret_cast<const uint32_t *>(qh_h + l0);
                const uint32_t nib = (quarter >= 2) ? ((ql_w >> 4) & 0x0F0F0F0Fu) : (ql_w & 0x0F0F0F0Fu);
                const uint32_t hi  = ((qh_w >> (2 * quarter)) & 0x03030303u) << 4;
                const uint32_t q6  = nib | hi;
                const uint32_t sign = ((((q6 >> 5) & 0x01010101u) ^ 0x01010101u) * 0xE0u);
                ws[h] = (q6 & 0x1F1F1F1Fu) | sign;
                sl[h] = d * static_cast<float>(sc_h[quarter * 2 + (l0 >> 4)]);
            }
            const int kbase = b * 256 + quarter * 32 + l0;
            const uint32_t xw0 = *reinterpret_cast<const uint32_t *>(qxrow + kbase);
            const uint32_t xw1 = *reinterpret_cast<const uint32_t *>(qxrow + kbase + 128);
            const int dot0 = rl_sdot4(ws[0], xw0, 0);
            const int dot1 = rl_sdot4(ws[1], xw1, 0);
            const float * sxp = sxrow + b * 8 + quarter;
            acc = fmaf(sxp[0] * sl[0], static_cast<float>(dot0),
                       fmaf(sxp[4] * sl[1], static_cast<float>(dot1), acc));
        }
    } else {
        const int nblk32 = K / 32;
        const int bg = lane >> 3;
        const int g  = lane & 7;
        for (int blk0 = 0; blk0 < nblk32; blk0 += 4) {
            const int bi = blk0 + bg;
            if (bi >= nblk32) {
                continue;
            }
            uint32_t wq;
            float dw;
            if (QT == 2) {
                const rlBlockQ8_0 * blk = reinterpret_cast<const rlBlockQ8_0 *>(wrow + static_cast<int64_t>(bi) * 34);
                dw = rllHalfToFloat(blk->d);
                wq = *reinterpret_cast<const uint32_t *>(blk->qs + g * 4);
            } else {
                const rlBlockQ5_0 * blk = reinterpret_cast<const rlBlockQ5_0 *>(wrow + static_cast<int64_t>(bi) * 22);
                dw = rllHalfToFloat(blk->d);
                const uint32_t qh = static_cast<uint32_t>(blk->qh[0]) | (static_cast<uint32_t>(blk->qh[1]) << 8)
                                  | (static_cast<uint32_t>(blk->qh[2]) << 16) | (static_cast<uint32_t>(blk->qh[3]) << 24);
                uint32_t nib, highbits;
                if (g < 4) {
                    const int j0 = g * 4;
                    nib = (*reinterpret_cast<const uint32_t *>(blk->qs + j0)) & 0x0F0F0F0Fu;
                    const uint32_t n4 = (qh >> j0) & 0xFu;
                    highbits = (n4 * 0x02040810u) & 0x10101010u;
                } else {
                    const int j0 = (g - 4) * 4;
                    nib = (*reinterpret_cast<const uint32_t *>(blk->qs + j0) >> 4) & 0x0F0F0F0Fu;
                    const uint32_t n4 = (qh >> (j0 + 16)) & 0xFu;
                    highbits = (n4 * 0x02040810u) & 0x10101010u;
                }
                const uint32_t q = nib | highbits;
                const uint32_t sign = (((highbits >> 4) & 0x01010101u) ^ 0x01010101u) * 0xF0u;
                wq = (q & 0x0F0F0F0Fu) | sign;
            }
            const uint32_t xw = *reinterpret_cast<const uint32_t *>(qxrow + bi * 32 + g * 4);
            const int dot = rl_sdot4(wq, xw, 0);
            acc = fmaf(sxrow[bi] * dw, static_cast<float>(dot), acc);
        }
    }
    acc = rl_wave_sum(acc);
    if (lane == 0) {
        Y[out_off] = acc;
    }
}

// ---------------------------------------------------------------------------
// Hardware probe kernels: measure achievable ISA issue rates and memory BW.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void rl_probe_fma_kernel(float * __restrict__ out, int iters) {
    float a0 = threadIdx.x * 0.001f + 0.1f;
    float a1 = a0 + 0.01f, a2 = a0 + 0.02f, a3 = a0 + 0.03f;
    float a4 = a0 + 0.04f, a5 = a0 + 0.05f, a6 = a0 + 0.06f, a7 = a0 + 0.07f;
    const float m = (threadIdx.x & 1) ? 1.0000001f : 0.9999999f;
    const float c = 0.0000001f;
    for (int i = 0; i < iters; ++i) {
        a0 = fmaf(a0, m, c); a1 = fmaf(a1, m, c);
        a2 = fmaf(a2, m, c); a3 = fmaf(a3, m, c);
        a4 = fmaf(a4, m, c); a5 = fmaf(a5, m, c);
        a6 = fmaf(a6, m, c); a7 = fmaf(a7, m, c);
    }
    const float s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    if (s == 123456.0f) {
        out[blockIdx.x * blockDim.x + threadIdx.x] = s;
    }
}

__global__ __launch_bounds__(256)
void rl_probe_sdot4_kernel(float * __restrict__ out, int iters) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    int a = 0x01020304 + (t & 7);
    int b = 0x05060708 + (t & 3);
    int s0 = t, s1 = t + 1, s2 = t + 2, s3 = t + 3;
    int s4 = t + 4, s5 = t + 5, s6 = t + 6, s7 = t + 7;
    for (int i = 0; i < iters; ++i) {
#if RLL_GGUF_HAVE_SDOT4
        s0 = __builtin_amdgcn_sdot4(a, b, s0, false);
        s1 = __builtin_amdgcn_sdot4(a, b, s1, false);
        s2 = __builtin_amdgcn_sdot4(a, b, s2, false);
        s3 = __builtin_amdgcn_sdot4(a, b, s3, false);
        s4 = __builtin_amdgcn_sdot4(a, b, s4, false);
        s5 = __builtin_amdgcn_sdot4(a, b, s5, false);
        s6 = __builtin_amdgcn_sdot4(a, b, s6, false);
        s7 = __builtin_amdgcn_sdot4(a, b, s7, false);
#else
        s0 += a + b; s1 += a + b; s2 += a + b; s3 += a + b;
        s4 += a + b; s5 += a + b; s6 += a + b; s7 += a + b;
#endif
    }
    const int s = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7;
    if (s == 0x7fffffff) {
        out[t] = static_cast<float>(s);
    }
}

__global__ __launch_bounds__(256)
void rl_probe_dot2_kernel(float * __restrict__ out, int iters) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
#if RLL_GGUF_HAVE_FDOT2
    const uint32_t pa = 0x3c003c00u + (t & 3);
    const uint32_t pb = 0x3c003c00u + (t & 1);
    __half2 a, b;
    __builtin_memcpy(&a, &pa, sizeof(a));
    __builtin_memcpy(&b, &pb, sizeof(b));
    __half2 a0 = a, a1 = a, a2 = a, a3 = a, a4 = a, a5 = a, a6 = a, a7 = a;
    (void) b;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    for (int i = 0; i < iters; ++i) {
        acc0 = __builtin_amdgcn_fdot2(a0, b, acc0, false);
        acc1 = __builtin_amdgcn_fdot2(a1, b, acc1, false);
        acc2 = __builtin_amdgcn_fdot2(a2, b, acc2, false);
        acc3 = __builtin_amdgcn_fdot2(a3, b, acc3, false);
        acc4 = __builtin_amdgcn_fdot2(a4, b, acc4, false);
        acc5 = __builtin_amdgcn_fdot2(a5, b, acc5, false);
        acc6 = __builtin_amdgcn_fdot2(a6, b, acc6, false);
        acc7 = __builtin_amdgcn_fdot2(a7, b, acc7, false);
    }
    const float s = acc0 + acc1 + acc2 + acc3 + acc4 + acc5 + acc6 + acc7;
    if (s == 123456.0f) {
        out[t] = s;
    }
#else
    (void) t;
    if (iters == -12345) {
        out[0] = 0.0f;
    }
#endif
}

// Uniform scalar ALU probe: 8 independent 32-bit integer adds on block-uniform
// values (safe C, no inline asm).
__global__ __launch_bounds__(256)
void rl_probe_salu_kernel(float * __restrict__ out, int iters) {
    unsigned s0 = blockIdx.x & 0xFF, s1 = s0 + 1, s2 = s0 + 2, s3 = s0 + 3;
    unsigned s4 = s0 + 4, s5 = s0 + 5, s6 = s0 + 6, s7 = s0 + 7;
    for (int i = 0; i < iters; ++i) {
        s0 = s0 * 1664525u + 1013904223u;
        s1 = s1 * 1664525u + 1013904223u;
        s2 = s2 * 1664525u + 1013904223u;
        s3 = s3 * 1664525u + 1013904223u;
        s4 = s4 * 1664525u + 1013904223u;
        s5 = s5 * 1664525u + 1013904223u;
        s6 = s6 * 1664525u + 1013904223u;
        s7 = s7 * 1664525u + 1013904223u;
    }
    const unsigned s = s0 ^ s1 ^ s2 ^ s3 ^ s4 ^ s5 ^ s6 ^ s7;
    if (s == 0x7fffffff) {
        out[blockIdx.x * blockDim.x + threadIdx.x] = static_cast<float>(s);
    }
}

// Dual-issue probe: 8 VALU sdot4 interleaved with 8 independent uniform LCG chains.
__global__ __launch_bounds__(256)
void rl_probe_salu_valu_kernel(float * __restrict__ out, int iters) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    int a = 0x01020304 + (t & 7);
    int b = 0x05060708 + (t & 3);
    int s0 = t, s1 = t + 1, s2 = t + 2, s3 = t + 3;
    int s4 = t + 4, s5 = t + 5, s6 = t + 6, s7 = t + 7;
    unsigned q0 = blockIdx.x & 0xFF, q1 = q0 + 1, q2 = q0 + 2, q3 = q0 + 3;
    unsigned q4 = q0 + 4, q5 = q0 + 5, q6 = q0 + 6, q7 = q0 + 7;
    for (int i = 0; i < iters; ++i) {
#if RLL_GGUF_HAVE_SDOT4
        s0 = __builtin_amdgcn_sdot4(a, b, s0, false);
        s1 = __builtin_amdgcn_sdot4(a, b, s1, false);
        s2 = __builtin_amdgcn_sdot4(a, b, s2, false);
        s3 = __builtin_amdgcn_sdot4(a, b, s3, false);
        s4 = __builtin_amdgcn_sdot4(a, b, s4, false);
        s5 = __builtin_amdgcn_sdot4(a, b, s5, false);
        s6 = __builtin_amdgcn_sdot4(a, b, s6, false);
        s7 = __builtin_amdgcn_sdot4(a, b, s7, false);
#endif
        q0 = q0 * 1664525u + 1013904223u;
        q1 = q1 * 1664525u + 1013904223u;
        q2 = q2 * 1664525u + 1013904223u;
        q3 = q3 * 1664525u + 1013904223u;
        q4 = q4 * 1664525u + 1013904223u;
        q5 = q5 * 1664525u + 1013904223u;
        q6 = q6 * 1664525u + 1013904223u;
        q7 = q7 * 1664525u + 1013904223u;
    }
    const int s = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7
                + static_cast<int>(q0 ^ q1 ^ q2 ^ q3 ^ q4 ^ q5 ^ q6 ^ q7);
    if (s == 0x7fffffff) {
        out[t] = static_cast<float>(s);
    }
}

// Int4 probe: V_DOT8_I32_I4 (8 signed 4-bit MACs per instruction).
__global__ __launch_bounds__(256)
void rl_probe_sdot8_kernel(float * __restrict__ out, int iters) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    int a = 0x12345678 + (t & 7);
    int b = 0x01234567 + (t & 3);
    int s0 = t, s1 = t + 1, s2 = t + 2, s3 = t + 3;
    int s4 = t + 4, s5 = t + 5, s6 = t + 6, s7 = t + 7;
    for (int i = 0; i < iters; ++i) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || defined(__gfx1034__)
        s0 = __builtin_amdgcn_sdot8(a, b, s0, false);
        s1 = __builtin_amdgcn_sdot8(a, b, s1, false);
        s2 = __builtin_amdgcn_sdot8(a, b, s2, false);
        s3 = __builtin_amdgcn_sdot8(a, b, s3, false);
        s4 = __builtin_amdgcn_sdot8(a, b, s4, false);
        s5 = __builtin_amdgcn_sdot8(a, b, s5, false);
        s6 = __builtin_amdgcn_sdot8(a, b, s6, false);
        s7 = __builtin_amdgcn_sdot8(a, b, s7, false);
#else
        s0 += a + b; s1 += a + b; s2 += a + b; s3 += a + b;
        s4 += a + b; s5 += a + b; s6 += a + b; s7 += a + b;
#endif
    }
    const int s = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7;
    if (s == 0x7fffffff) {
        out[t] = static_cast<float>(s);
    }
}

// Int2 worst case: unpack 8 2-bit weights to int8 words + 2 sdot4 per iteration.
__global__ __launch_bounds__(256)
void rl_probe_int2_kernel(float * __restrict__ out, int iters) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t pack = 0xE4E4E4E4u ^ static_cast<uint32_t>(t);
    const uint32_t xa = 0x01020304u, xb = 0x05060708u;
    int acc0 = t, acc1 = t + 1;
    for (int i = 0; i < iters; ++i) {
        const uint32_t w = pack + static_cast<uint32_t>(i);
        const int v0 = static_cast<int>((w >>  0) & 3u) - 2;
        const int v1 = static_cast<int>((w >>  2) & 3u) - 2;
        const int v2 = static_cast<int>((w >>  4) & 3u) - 2;
        const int v3 = static_cast<int>((w >>  6) & 3u) - 2;
        const int v4 = static_cast<int>((w >>  8) & 3u) - 2;
        const int v5 = static_cast<int>((w >> 10) & 3u) - 2;
        const int v6 = static_cast<int>((w >> 12) & 3u) - 2;
        const int v7 = static_cast<int>((w >> 14) & 3u) - 2;
        const uint32_t a0 = (static_cast<uint32_t>(v0) & 0xFFu)
                          | ((static_cast<uint32_t>(v1) & 0xFFu) << 8)
                          | ((static_cast<uint32_t>(v2) & 0xFFu) << 16)
                          | ((static_cast<uint32_t>(v3) & 0xFFu) << 24);
        const uint32_t a1 = (static_cast<uint32_t>(v4) & 0xFFu)
                          | ((static_cast<uint32_t>(v5) & 0xFFu) << 8)
                          | ((static_cast<uint32_t>(v6) & 0xFFu) << 16)
                          | ((static_cast<uint32_t>(v7) & 0xFFu) << 24);
#if RLL_GGUF_HAVE_SDOT4
        acc0 = __builtin_amdgcn_sdot4(static_cast<int>(a0), static_cast<int>(xa), acc0, false);
        acc1 = __builtin_amdgcn_sdot4(static_cast<int>(a1), static_cast<int>(xb), acc1, false);
#else
        acc0 += static_cast<int>(a0) + static_cast<int>(xa);
        acc1 += static_cast<int>(a1) + static_cast<int>(xb);
#endif
    }
    const int s = acc0 + acc1;
    if (s == 0x7fffffff) {
        out[t] = static_cast<float>(s);
    }
}

// PCIe read probe: the GPU reads host-mapped (zero-copy) memory.
__global__ __launch_bounds__(256)
void rl_probe_pcie_read_kernel(const float4 * __restrict__ buf, int64_t n4, int stride4, float * __restrict__ out, int iters) {
    const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int it = 0; it < iters; ++it) {
        for (int64_t i = t; i < n4; i += step) {
            const float4 v = buf[i * stride4];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
    }
    const float s = acc.x + acc.y + acc.z + acc.w;
    if (s == 123456.0f) {
        out[t] = s;
    }
}

__global__ __launch_bounds__(256)
void rl_probe_read_kernel(const float4 * __restrict__ buf, int64_t n4, float * __restrict__ out, int iters) {
    const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int it = 0; it < iters; ++it) {
        for (int64_t i = t; i < n4; i += stride) {
            const float4 v = buf[i];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
    }
    const float s = acc.x + acc.y + acc.z + acc.w;
    if (s == 123456.0f) {
        out[t] = s;
    }
}

} // namespace

__global__ __launch_bounds__(256)
void rl_cast_f32_to_f16_kernel(const float * __restrict__ x, __half * __restrict__ y, int64_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        y[i] = __float2half_rn(x[i]);
    }
}

extern "C" int rl_launch_cast_f32_to_f16(const float * x, void * dst_f16, int64_t n) {
    if (n <= 0) {
        return 0;
    }
    int64_t blocks = (n + 255) / 256;
    if (blocks > 65535) {
        blocks = 65535;
    }
    rl_cast_f32_to_f16_kernel<<<static_cast<unsigned int>(blocks), 256>>>(
        x, reinterpret_cast<__half *>(dst_f16), n);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_probe(int which, float * out, int n_blocks, int iters, const void * buf, int64_t n_bytes) {
    if (which == 0) {
        rl_probe_fma_kernel<<<n_blocks, 256>>>(out, iters);
    } else if (which == 1) {
        rl_probe_sdot4_kernel<<<n_blocks, 256>>>(out, iters);
    } else if (which == 2) {
        rl_probe_dot2_kernel<<<n_blocks, 256>>>(out, iters);
    } else if (which == 3) {
        rl_probe_read_kernel<<<n_blocks, 256>>>(reinterpret_cast<const float4 *>(buf), n_bytes / 16, out, iters);
    } else if (which == 4) {
        rl_probe_salu_kernel<<<n_blocks, 256>>>(out, iters);
    } else if (which == 5) {
        rl_probe_salu_valu_kernel<<<n_blocks, 256>>>(out, iters);
    } else if (which == 6) {
        rl_probe_sdot8_kernel<<<n_blocks, 256>>>(out, iters);
    } else if (which == 7) {
        rl_probe_int2_kernel<<<n_blocks, 256>>>(out, iters);
    } else {
        return -1;
    }
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_pcie_read(int which, const void * host_mapped, int64_t n_bytes, float * out, int n_blocks, int iters) {
    const int stride4 = which == 0 ? 1 : 4; // 64B stride: one 16B load per cache line
    const int64_t n4 = n_bytes / (16 * stride4);
    rl_probe_pcie_read_kernel<<<n_blocks, 256>>>(reinterpret_cast<const float4 *>(host_mapped), n4, stride4, out, iters);
    return static_cast<int>(hipGetLastError());
}

extern "C" void rl_print_kernel_resources(void) {
    auto show = [](const char * name, const void * fn) {
        hipFuncAttributes a{};
        if (hipFuncGetAttributes(&a, fn) == hipSuccess) {
            std::printf("  %-32s regs=%3d  local=%zu B  shared=%zu B\n", name, a.numRegs, a.localSizeBytes, a.sharedSizeBytes);
        } else {
            std::printf("  %-32s (attr failed)\n", name);
        }
    };
    show("q4k q8 BT=1", (const void *) rl_mul_mat_q4k_q8_kernel<1>);
    show("q4k q8 BT=8", (const void *) rl_mul_mat_q4k_q8_kernel<8>);
    show("q4k q8 BT=16", (const void *) rl_mul_mat_q4k_q8_kernel<16>);
    show("q4k q8 tiled RN=1 BT=8", (const void *) rl_mul_mat_q4k_q8_tiled_kernel<1, 8>);
    show("q4k q8 tiled RN=4 BT=8", (const void *) rl_mul_mat_q4k_q8_tiled_kernel<4, 8>);
    show("q4k q8 tiled RN=8 BT=4", (const void *) rl_mul_mat_q4k_q8_tiled_kernel<8, 4>);
    show("q4k scalar BT=16", (const void *) rl_mul_mat_q4k_kernel<16>);
    show("q6k q8 BT=16", (const void *) rl_mul_mat_q6k_q8_kernel<16>);
    show("qsmall q8 Q8_0 BT=16", (const void *) rl_mul_mat_qsmall_q8_kernel<2, 16>);
}

extern "C" int rl_launch_mul_mat_q(int qtype,
                                   const void * w, const float * x, float * y,
                                   int N, int K, int M, int64_t w_row_stride) {
    if (N <= 0 || K <= 0 || M <= 0) {
        return 0;
    }
    const uint8_t * wp = reinterpret_cast<const uint8_t *>(w);
#define RL_DISPATCH_MM(QT)                                                              \
    do {                                                                                \
        if (M <= 1)      dispatch_mul_mat<QT, 1> (wp, x, y, N, K, M, w_row_stride);     \
        else if (M <= 4) dispatch_mul_mat<QT, 4> (wp, x, y, N, K, M, w_row_stride);     \
        else if (M <= 8) dispatch_mul_mat<QT, 8> (wp, x, y, N, K, M, w_row_stride);     \
        else             dispatch_mul_mat<QT, 16>(wp, x, y, N, K, M, w_row_stride);     \
    } while (0)
    switch (qtype) {
        case 0: RL_DISPATCH_MM(0); break;
        case 1: RL_DISPATCH_MM(1); break;
        case 2: RL_DISPATCH_MM(2); break;
        case 3: RL_DISPATCH_MM(3); break;
        default: return -1;
    }
#undef RL_DISPATCH_MM
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_quantize_q8(const float * x, int8_t * qx, float * sx, float * sxs, int rows, int K) {
    {
        const char * pk_env = std::getenv("GGML_ROCMLITE_Q8_PACK");
        const bool use_pack = (pk_env != nullptr && pk_env[0] == '1') && (K % 32 == 0) &&
                              ((reinterpret_cast<uintptr_t>(x) % 16) == 0) &&
                              ((reinterpret_cast<uintptr_t>(qx) % 4) == 0) &&
                              ((reinterpret_cast<uintptr_t>(sx) % 4) == 0) &&
                              ((reinterpret_cast<uintptr_t>(sxs) % 4) == 0);
        if (use_pack) {
            const int64_t total = static_cast<int64_t>(rows) * (K / 32);
            const unsigned blocks = static_cast<unsigned>((total + 3) / 4);
            rl_quantize_q8_pack_kernel<<<blocks > 4096u ? 4096u : blocks, 128>>>(x, qx, sx, sxs, rows, K);
            return static_cast<int>(hipGetLastError());
        }
    }
    if (rows <= 0 || K <= 0 || K % 32 != 0) {
        return 0;
    }
    const int64_t total = static_cast<int64_t>(rows) * (K / 32);
    int64_t blocks = (total + 3) / 4;
    if (blocks > 65535) {
        blocks = 65535;
    }
    rl_quantize_q8_kernel<<<static_cast<unsigned int>(blocks), 128>>>(x, qx, sx, sxs, rows, K);
    return static_cast<int>(hipGetLastError());
}

// Fused RMS_NORM + Q8 quantize: reads x once, normalizes, writes q8 directly (no f32 intermediate).
__global__ __launch_bounds__(256)
void rl_rms_norm_quant_q8_kernel(const float * __restrict__ x,
                                 int8_t * __restrict__ qx,
                                 float * __restrict__ sx,
                                 float * __restrict__ sxs,
                                 int K, int rows, float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float * xr = x + static_cast<size_t>(row) * K;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        const float v = xr[i];
        sum = fmaf(v, v, sum);
    }
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    sum = rl_wave_sum(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    sum = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (warp == 0) {
        sum = rl_wave_sum(sum);
        if (lane == 0) smem[0] = rsqrtf(sum / static_cast<float>(K) + eps);
    }
    __syncthreads();
    const float rrms = smem[0];

    const int nb32 = K / 32;
    for (int b = threadIdx.x; b < nb32; b += blockDim.x) {
        const int base = b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = fmaxf(amax, fabsf(xr[base + j] * rrms));
        }
        float scale = 0.0f;
        float iscale = 0.0f;
        if (amax > 0.0f) {
            scale = amax / 127.0f;
            iscale = 127.0f / amax;
        }
        int sxi = 0;
        for (int j = 0; j < 32; ++j) {
            const float v = xr[base + j] * rrms;
            int q = __float2int_rn(v * iscale);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            qx[static_cast<size_t>(row) * K + base + j] = static_cast<int8_t>(q);
            sxi += q;
        }
        sx[static_cast<size_t>(row) * nb32 + b] = scale;
        sxs[static_cast<size_t>(row) * nb32 + b] = scale * static_cast<float>(sxi);
    }
}

extern "C" int rl_launch_rms_norm_quant_q8(const float * x, int8_t * qx, float * sx, float * sxs,
                                           int n_embd, int rows, float eps) {
    if (rows <= 0 || n_embd <= 0 || n_embd % 32 != 0) {
        return 0;
    }
    rl_rms_norm_quant_q8_kernel<<<static_cast<unsigned int>(rows), 256>>>(x, qx, sx, sxs, n_embd, rows, eps);
    return static_cast<int>(hipGetLastError());
}

// Fused RMS_NORM * weight + Q8 quantize (gemma-style): reads x and weight once.
__global__ __launch_bounds__(256)
void rl_rms_norm_w_quant_q8_kernel(const float * __restrict__ x,
                                   const float * __restrict__ w,
                                   int8_t * __restrict__ qx,
                                   float * __restrict__ sx,
                                   float * __restrict__ sxs,
                                   int K, int rows, float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float * xr = x + static_cast<size_t>(row) * K;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        const float v = xr[i];
        sum = fmaf(v, v, sum);
    }
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    sum = rl_wave_sum(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    sum = (threadIdx.x < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
    if (warp == 0) {
        sum = rl_wave_sum(sum);
        if (lane == 0) smem[0] = rsqrtf(sum / static_cast<float>(K) + eps);
    }
    __syncthreads();
    const float rrms = smem[0];

    const int nb32 = K / 32;
    for (int b = threadIdx.x; b < nb32; b += blockDim.x) {
        const int base = b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = fmaxf(amax, fabsf(xr[base + j] * rrms * w[base + j]));
        }
        float scale = 0.0f;
        float iscale = 0.0f;
        if (amax > 0.0f) { scale = amax / 127.0f; iscale = 127.0f / amax; }
        int sxi = 0;
        for (int j = 0; j < 32; ++j) {
            const float v = xr[base + j] * rrms * w[base + j];
            int q = __float2int_rn(v * iscale);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            qx[static_cast<size_t>(row) * K + base + j] = static_cast<int8_t>(q);
            sxi += q;
        }
        sx[static_cast<size_t>(row) * nb32 + b] = scale;
        sxs[static_cast<size_t>(row) * nb32 + b] = scale * static_cast<float>(sxi);
    }
}

extern "C" int rl_launch_rms_norm_w_quant_q8(const float * x, const float * w,
                                              int8_t * qx, float * sx, float * sxs,
                                              int n_embd, int rows, float eps) {
    if (rows <= 0 || n_embd <= 0 || n_embd % 32 != 0) return 0;
    rl_rms_norm_w_quant_q8_kernel<<<static_cast<unsigned int>(rows), 256>>>(x, w, qx, sx, sxs, n_embd, rows, eps);
    return static_cast<int>(hipGetLastError());
}

template <int QT, int BT>
void rl_launch_mul_mat_q8_t(const uint8_t * w, const int8_t * qx, const float * sx, const float * sxs, float * y,
                            int N, int K, int M, int64_t w_row_stride) {
    const dim3 grid(N, (M + BT - 1) / BT);
    if (QT == 0) {
        rl_mul_mat_q4k_q8_kernel<BT><<<grid, 32>>>(w, qx, sx, sxs, y, N, K, M, w_row_stride);
    } else if (QT == 1) {
        rl_mul_mat_q6k_q8_kernel<BT><<<grid, 32>>>(w, qx, sx, y, N, K, M, w_row_stride);
    } else {
        rl_mul_mat_qsmall_q8_kernel<QT, BT><<<grid, 32>>>(w, qx, sx, y, N, K, M, w_row_stride);
    }
}

template <int BT>
void rl_launch_mul_mat_q6k_q8_mmq(const uint8_t * w, const int8_t * qx, const float * sx,
                                  float * y, int N, int K, int M, int64_t w_row_stride) {
    const dim3 grid(N, (M + BT - 1) / BT);
    rl_mul_mat_q6k_q8_mmq_kernel<BT><<<grid, 32>>>(w, qx, sx, y, N, K, M, w_row_stride);
}

template <int RN, int BT>
void rl_launch_mul_mat_q4k_q8_tiled_t(const uint8_t * w, const int8_t * qx, const float * sx, const float * sxs,
                                      float * y, int N, int K, int M, int64_t w_row_stride) {
    const dim3 grid((N + RN - 1) / RN, (M + BT - 1) / BT);
    rl_mul_mat_q4k_q8_tiled_kernel<RN, BT><<<grid, 32>>>(w, qx, sx, sxs, y, N, K, M, w_row_stride);
}

template <int BT>
void rl_launch_mul_mat_q4k_q8_mw(const uint8_t * w, const int8_t * qx, const float * sx, const float * sxs,
                                 float * y, int N, int K, int M, int64_t w_row_stride, int wpc) {
    const dim3 grid((N + wpc - 1) / wpc, (M + BT - 1) / BT);
    rl_mul_mat_q4k_q8_mw_kernel<BT><<<grid, wpc * 32>>>(w, qx, sx, sxs, y, N, K, M, w_row_stride);
}

template <int BT>
void rl_launch_mul_mat_q4k_q8_mmq(const uint8_t * w, const int8_t * qx, const float * sx, const float * sxs,
                                  float * y, int N, int K, int M, int64_t w_row_stride, int wpc) {
    const dim3 grid((N + wpc - 1) / wpc, (M + BT - 1) / BT);
    rl_mul_mat_q4k_q8_mmq_kernel<BT><<<grid, wpc * 32>>>(w, qx, sx, sxs, y, N, K, M, w_row_stride);
}

struct rl_q4k_tile_cfg {
    int rn = 0; // 0 = non-tiled row-per-wave kernel (fastest measured default)
    int bt = 16;
    int wpc = 8; // waves per CTA; measured pp512 +1.8% vs wpc=1 on gfx1031 (wpc>1 was broken by old 32-thread launch bound)
    int mmq = 1; // subblock-per-lane layout (8 sdot4 per scale application)
};

const rl_q4k_tile_cfg & rl_q4k_tile() {
    static const rl_q4k_tile_cfg cfg = []() {
        rl_q4k_tile_cfg c;
        const char * v = std::getenv("GGML_ROCMLITE_Q4K_TILE");
        if (v != nullptr) {
            int rn = 0, bt = 0;
            if (std::sscanf(v, "%d,%d", &rn, &bt) == 2 && rn >= 0 && bt > 0) {
                c.rn = rn;
                c.bt = bt;
            }
        }
        const char * wv = std::getenv("GGML_ROCMLITE_Q4K_WPC");
        if (wv != nullptr) {
            const int wpc = std::atoi(wv);
            if (wpc > 0) {
                c.wpc = wpc;
            }
        }
        const char * mv = std::getenv("GGML_ROCMLITE_Q4K_MMQ");
        if (mv != nullptr) {
            c.mmq = std::atoi(mv) != 0 ? 1 : 0;
        }
        return c;
    }();
    return cfg;
}

template <int BT>
void rl_launch_mul_mat_q4k_q8_rn(const uint8_t * w, const int8_t * qx, const float * sx, const float * sxs,
                                 float * y, int N, int K, int M, int64_t w_row_stride, int rn) {
    switch (rn) {
        case 1: rl_launch_mul_mat_q4k_q8_tiled_t<1, BT>(w, qx, sx, sxs, y, N, K, M, w_row_stride); break;
        case 2: rl_launch_mul_mat_q4k_q8_tiled_t<2, BT>(w, qx, sx, sxs, y, N, K, M, w_row_stride); break;
        case 4: rl_launch_mul_mat_q4k_q8_tiled_t<4, BT>(w, qx, sx, sxs, y, N, K, M, w_row_stride); break;
        default: rl_launch_mul_mat_q4k_q8_tiled_t<8, BT>(w, qx, sx, sxs, y, N, K, M, w_row_stride); break;
    }
}

template <int QT>
void rl_dispatch_mul_mat_q8(const uint8_t * w, const int8_t * qx, const float * sx, const float * sxs, float * y,
                            int N, int K, int M, int64_t w_row_stride) {
    if (QT == 0) {
        const rl_q4k_tile_cfg & cfg = rl_q4k_tile();
        const char * gemv_env = std::getenv("GGML_ROCMLITE_Q4K_GEMV");
        if (M >= 1 && M <= 4 && (gemv_env == nullptr || gemv_env[0] != '0')) {
            rl_mul_mat_q4k_q8_gemv_kernel<4><<<N, 32>>>(w, qx, sx, sxs, y, N, K, M, w_row_stride);
            return;
        }
        if (cfg.mmq && M > 1 && std::getenv("GGML_ROCMLITE_Q4K_FORCE_MW") == nullptr) {
            const int wpc = cfg.wpc > 1 ? (cfg.wpc <= 2 ? 2 : (cfg.wpc <= 4 ? 4 : 8)) : 1;
            const int bt = (cfg.bt == 8) ? 8 : (cfg.bt == 32 ? 32 : 16);
            const char * rt_env = std::getenv("GGML_ROCMLITE_Q4K_MMQ_TILE");
            int rt = rt_env ? std::atoi(rt_env) : 2;
            if (rt_env != nullptr && (rt != 2 && rt != 4)) rt = 0;
            if (M > 16 && (rt == 2 || rt == 4)) {
                rl_launch_mul_mat_q4k_q8_mmq_rt<16>(w, qx, sx, sxs, y, N, K, M, w_row_stride, wpc, rt);
                return;
            }
            if (M <= 4)       rl_launch_mul_mat_q4k_q8_mmq<4> (w, qx, sx, sxs, y, N, K, M, w_row_stride, wpc);
            else if (M <= 8)  rl_launch_mul_mat_q4k_q8_mmq<8> (w, qx, sx, sxs, y, N, K, M, w_row_stride, wpc);
            else if (bt == 8) rl_launch_mul_mat_q4k_q8_mmq<8> (w, qx, sx, sxs, y, N, K, M, w_row_stride, wpc);
            else if (bt == 32) rl_launch_mul_mat_q4k_q8_mmq<32>(w, qx, sx, sxs, y, N, K, M, w_row_stride, wpc);
            else              rl_launch_mul_mat_q4k_q8_mmq<16>(w, qx, sx, sxs, y, N, K, M, w_row_stride, wpc);
            return;
        }
        if (cfg.wpc > 1 && M > 1) {
            const int wpc = cfg.wpc <= 2 ? 2 : (cfg.wpc <= 4 ? 4 : 8);
            if (cfg.bt >= 8) {
                rl_launch_mul_mat_q4k_q8_mw<8>(w, qx, sx, sxs, y, N, K, M, w_row_stride, wpc);
            } else {
                rl_launch_mul_mat_q4k_q8_mw<4>(w, qx, sx, sxs, y, N, K, M, w_row_stride, wpc);
            }
            return;
        }
        if (cfg.rn == 0) {
            if (M <= 1)      rl_launch_mul_mat_q8_t<0, 1> (w, qx, sx, sxs, y, N, K, M, w_row_stride);
            else if (M <= 4) rl_launch_mul_mat_q8_t<0, 4> (w, qx, sx, sxs, y, N, K, M, w_row_stride);
            else if (M <= 8) rl_launch_mul_mat_q8_t<0, 8> (w, qx, sx, sxs, y, N, K, M, w_row_stride);
            else             rl_launch_mul_mat_q8_t<0, 16>(w, qx, sx, sxs, y, N, K, M, w_row_stride);
        } else if (cfg.bt >= 8) {
            rl_launch_mul_mat_q4k_q8_rn<8>(w, qx, sx, sxs, y, N, K, M, w_row_stride, cfg.rn);
        } else {
            rl_launch_mul_mat_q4k_q8_rn<4>(w, qx, sx, sxs, y, N, K, M, w_row_stride, cfg.rn);
        }
        return;
    }
    if (QT == 1 && M > 1) {
        if (M <= 4)       rl_launch_mul_mat_q6k_q8_mmq<4> (w, qx, sx, y, N, K, M, w_row_stride);
        else if (M <= 8)  rl_launch_mul_mat_q6k_q8_mmq<8> (w, qx, sx, y, N, K, M, w_row_stride);
        else              rl_launch_mul_mat_q6k_q8_mmq<16>(w, qx, sx, y, N, K, M, w_row_stride);
        return;
    }
    if (M <= 1)      rl_launch_mul_mat_q8_t<QT, 1> (w, qx, sx, sxs, y, N, K, M, w_row_stride);
    else if (M <= 4) rl_launch_mul_mat_q8_t<QT, 4> (w, qx, sx, sxs, y, N, K, M, w_row_stride);
    else if (M <= 8) rl_launch_mul_mat_q8_t<QT, 8> (w, qx, sx, sxs, y, N, K, M, w_row_stride);
    else             rl_launch_mul_mat_q8_t<QT, 16>(w, qx, sx, sxs, y, N, K, M, w_row_stride);
}

extern "C" int rl_launch_mul_mat_q8a(int qtype, const void * w, const int8_t * qx, const float * sx, const float * sxs,
                                     float * y, int N, int K, int M, int64_t w_row_stride) {
    if (N <= 0 || K <= 0 || M <= 0) {
        return 0;
    }
    const uint8_t * wp = reinterpret_cast<const uint8_t *>(w);
    switch (qtype) {
        case 0: rl_dispatch_mul_mat_q8<0>(wp, qx, sx, sxs, y, N, K, M, w_row_stride); break;
        case 1: rl_dispatch_mul_mat_q8<1>(wp, qx, sx, sxs, y, N, K, M, w_row_stride); break;
        case 2: rl_dispatch_mul_mat_q8<2>(wp, qx, sx, sxs, y, N, K, M, w_row_stride); break;
        case 3: rl_dispatch_mul_mat_q8<3>(wp, qx, sx, sxs, y, N, K, M, w_row_stride); break;
        default: return -1;
    }
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_mul_mat_id_q8a(int qtype, const void * w, const int8_t * qx, const float * sx, const float * sxs,
                                        const int32_t * ids, float * y,
                                        int N, int K, int n_tokens, int n_expert_used, int ne11,
                                        int64_t w_row_stride, int64_t w_expert_stride, int64_t ids_row_stride) {
    if (N <= 0 || K <= 0 || n_tokens <= 0 || n_expert_used <= 0) {
        return 0;
    }
    const dim3 grid(N, n_expert_used, n_tokens);
    const uint8_t * wp = reinterpret_cast<const uint8_t *>(w);
    switch (qtype) {
        case 0: rl_mul_mat_id_q8_kernel<0><<<grid, 32>>>(wp, qx, sx, sxs, ids, y, N, K, n_expert_used, n_tokens, ne11, w_row_stride, w_expert_stride, ids_row_stride); break;
        case 1: rl_mul_mat_id_q8_kernel<1><<<grid, 32>>>(wp, qx, sx, sxs, ids, y, N, K, n_expert_used, n_tokens, ne11, w_row_stride, w_expert_stride, ids_row_stride); break;
        case 2: rl_mul_mat_id_q8_kernel<2><<<grid, 32>>>(wp, qx, sx, sxs, ids, y, N, K, n_expert_used, n_tokens, ne11, w_row_stride, w_expert_stride, ids_row_stride); break;
        case 3: rl_mul_mat_id_q8_kernel<3><<<grid, 32>>>(wp, qx, sx, sxs, ids, y, N, K, n_expert_used, n_tokens, ne11, w_row_stride, w_expert_stride, ids_row_stride); break;
        default: return -1;
    }
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_mul_mat_id_q8a_grouped(int qtype, const void * w, const int8_t * qx, const float * sx, const float * sxs,
                                                const int32_t * ids, float * y,
                                                int N, int K, int n_tokens, int n_expert_used, int ne11, int n_expert,
                                                int64_t w_row_stride, int64_t w_expert_stride, int64_t ids_row_stride,
                                                int32_t * pos_tok, int32_t * pos_slot, int32_t * pos_expert, int bt) {
    if (qtype != 0 || n_expert <= 0 || n_expert > 1024) return -1;
    const int P = n_tokens * n_expert_used;
    const unsigned sbytes = static_cast<unsigned>(3 * n_expert * sizeof(int));
    rl_mul_mat_id_sort_kernel<<<1, 1024, sbytes>>>(ids, n_tokens, n_expert_used, n_expert,
                                                   ids_row_stride, pos_tok, pos_slot, pos_expert);
    int rc = static_cast<int>(hipGetLastError());
    if (rc != 0) return rc;
    const dim3 grid(N, (P + bt - 1) / bt);
    const uint8_t * wp = reinterpret_cast<const uint8_t *>(w);
    if (bt == 16)      rl_mul_mat_id_q8_grouped_kernel<16><<<grid, 32>>>(wp, qx, sx, sxs, pos_tok, pos_slot, pos_expert, y, N, K, n_expert_used, ne11, w_row_stride, w_expert_stride);
    else if (bt == 32) rl_mul_mat_id_q8_grouped_kernel<32><<<grid, 32>>>(wp, qx, sx, sxs, pos_tok, pos_slot, pos_expert, y, N, K, n_expert_used, ne11, w_row_stride, w_expert_stride);
    else               rl_mul_mat_id_q8_grouped_kernel<8><<<grid, 32>>>(wp, qx, sx, sxs, pos_tok, pos_slot, pos_expert, y, N, K, n_expert_used, ne11, w_row_stride, w_expert_stride);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_mul_mat_id_q(int qtype, const void * w, const float * x, const int32_t * ids, float * y,
                                      int N, int K, int n_tokens, int n_expert_used, int ne11,
                                      int64_t w_row_stride, int64_t w_expert_stride, int64_t ids_row_stride) {
    if (N <= 0 || K <= 0 || n_tokens <= 0 || n_expert_used <= 0) {
        return 0;
    }
    const dim3 grid(N, n_expert_used, n_tokens);
    const uint8_t * wp = reinterpret_cast<const uint8_t *>(w);
    switch (qtype) {
        case 0: rl_mul_mat_id_kernel<0><<<grid, 32>>>(wp, x, ids, y, N, K, n_expert_used, n_tokens, ne11, w_row_stride, w_expert_stride, ids_row_stride); break;
        case 1: rl_mul_mat_id_kernel<1><<<grid, 32>>>(wp, x, ids, y, N, K, n_expert_used, n_tokens, ne11, w_row_stride, w_expert_stride, ids_row_stride); break;
        case 2: rl_mul_mat_id_kernel<2><<<grid, 32>>>(wp, x, ids, y, N, K, n_expert_used, n_tokens, ne11, w_row_stride, w_expert_stride, ids_row_stride); break;
        case 3: rl_mul_mat_id_kernel<3><<<grid, 32>>>(wp, x, ids, y, N, K, n_expert_used, n_tokens, ne11, w_row_stride, w_expert_stride, ids_row_stride); break;
        default: return -1;
    }
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_soft_max(const float * x, float * y, int64_t ne0, int64_t rows, float scale) {
    if (ne0 <= 0 || rows <= 0) {
        return 0;
    }
    rl_soft_max_kernel<<<static_cast<unsigned int>(rows), 256>>>(x, y, ne0, rows, scale);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_argsort(const float * x, int32_t * y, int64_t ne0, int64_t rows, int desc) {
    if (ne0 <= 0 || rows <= 0) {
        return 0;
    }
    const int64_t blocks = (rows + 127) / 128;
    rl_argsort_kernel<<<static_cast<unsigned int>(blocks), 128>>>(x, y, ne0, rows, desc);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_repeat(const void * src, void * dst, int elem_bytes,
                                const int64_t * dst_ne, const int64_t * src_ne, int64_t total) {
    if (total <= 0) {
        return 0;
    }
    int64_t blocks = (total + 255) / 256;
    if (blocks > 65535) {
        blocks = 65535;
    }
    rl_repeat_kernel<<<static_cast<unsigned int>(blocks), 256>>>(
        reinterpret_cast<const char *>(src), reinterpret_cast<char *>(dst), elem_bytes,
        dst_ne[0], dst_ne[1], dst_ne[2], dst_ne[3],
        src_ne[0], src_ne[1], src_ne[2], src_ne[3], total);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_concat(const void * a, const void * b, void * dst, int elem_bytes,
                                const int64_t * a_ne, const int64_t * b_ne, const int64_t * dst_ne,
                                const int64_t * a_nb, const int64_t * b_nb, int dim, int64_t total) {
    if (total <= 0) {
        return 0;
    }
    int64_t blocks = (total + 255) / 256;
    if (blocks > 65535) {
        blocks = 65535;
    }
    rl_concat_kernel<<<static_cast<unsigned int>(blocks), 256>>>(
        reinterpret_cast<const char *>(a), reinterpret_cast<const char *>(b), reinterpret_cast<char *>(dst),
        elem_bytes, dst_ne[0], dst_ne[1], dst_ne[2], dst_ne[3],
        a_ne[0], a_ne[1], a_ne[2], a_ne[3], b_ne[0], b_ne[1], b_ne[2], b_ne[3],
        a_nb[0], a_nb[1], a_nb[2], a_nb[3], b_nb[0], b_nb[1], b_nb[2], b_nb[3], dim, total);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_get_rows_q(int qtype,
                                    const void * w, const int32_t * idx, float * dst,
                                    int n_embd, int n_rows, int n_tokens, int64_t w_row_stride) {
    if (n_tokens <= 0 || n_embd <= 0) {
        return 0;
    }
    const uint8_t * wp = reinterpret_cast<const uint8_t *>(w);
    const dim3 grid(n_tokens);
    switch (qtype) {
        case 0: rl_get_rows_kernel<0><<<grid, 256>>>(wp, idx, dst, n_embd, n_rows, w_row_stride); break;
        case 1: rl_get_rows_kernel<1><<<grid, 256>>>(wp, idx, dst, n_embd, n_rows, w_row_stride); break;
        case 2: rl_get_rows_kernel<2><<<grid, 256>>>(wp, idx, dst, n_embd, n_rows, w_row_stride); break;
        case 3: rl_get_rows_kernel<3><<<grid, 256>>>(wp, idx, dst, n_embd, n_rows, w_row_stride); break;
        default: return -1;
    }
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_get_rows_general(int table_type, const void * table, const void * idx, float * dst,
                                          int64_t nc, int64_t n_rows,
                                          int64_t ne10, int64_t ne11, int64_t ne12,
                                          const int64_t * s0_nb, const int64_t * s1_nb) {
    const int64_t total = nc * ne10 * ne11 * ne12;
    if (total <= 0) {
        return 0;
    }
    int64_t blocks = (total + 255) / 256;
    if (blocks > 65535) {
        blocks = 65535;
    }
    const unsigned int g = static_cast<unsigned int>(blocks);
    const char * s0 = reinterpret_cast<const char *>(table);
    const char * s1 = reinterpret_cast<const char *>(idx);
#define RL_GR_CALL(QT)                                                                                  \
    rl_get_rows_gen_kernel<QT><<<g, 256>>>(s0, s1, dst, nc, n_rows, ne10, ne11, ne12,                   \
                                          s0_nb[1], s0_nb[2], s0_nb[3],                                 \
                                          s1_nb[0], s1_nb[1], s1_nb[2], total)
    switch (table_type) {
        case 0: RL_GR_CALL(0); break;
        case 1: RL_GR_CALL(1); break;
        case 2: RL_GR_CALL(2); break;
        case 3: RL_GR_CALL(3); break;
        case 4: RL_GR_CALL(4); break;
        case 5: RL_GR_CALL(5); break;
        default: return -1;
    }
#undef RL_GR_CALL
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_get_rows_t(int src_is_f16, const void * table, const void * idx, int idx_is_i64,
                                    float * dst, int n_embd, int n_rows, int n_tokens) {
    if (n_tokens <= 0 || n_embd <= 0) {
        return 0;
    }
    const dim3 grid(n_tokens);
    const char * tp = reinterpret_cast<const char *>(table);
    const char * ip = reinterpret_cast<const char *>(idx);
    if (src_is_f16) {
        if (idx_is_i64) rl_get_rows_t_kernel<1, 1><<<grid, 256>>>(tp, ip, dst, n_embd, n_rows);
        else            rl_get_rows_t_kernel<1, 0><<<grid, 256>>>(tp, ip, dst, n_embd, n_rows);
    } else {
        if (idx_is_i64) rl_get_rows_t_kernel<0, 1><<<grid, 256>>>(tp, ip, dst, n_embd, n_rows);
        else            rl_get_rows_t_kernel<0, 0><<<grid, 256>>>(tp, ip, dst, n_embd, n_rows);
    }
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_rms_norm(const float * x, float * y, int n_embd, int n_rows,
                                  int ne1, int ne2, int ne3,
                                  int64_t snb1, int64_t snb2, int64_t snb3, float eps) {
    if (n_rows <= 0 || n_embd <= 0) {
        return 0;
    }
    const dim3 grid(n_rows);
    rl_rms_norm_kernel<<<grid, 256>>>(reinterpret_cast<const char *>(x), y, n_embd, ne1, ne2, ne3,
                                      snb1, snb2, snb3, eps);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_unary(int op, const float * x, float * y, int64_t n) {
    if (n <= 0) {
        return 0;
    }
    int64_t blocks = (n + 255) / 256;
    if (blocks > 65535) {
        blocks = 65535;
    }
    rl_unary_kernel<<<static_cast<unsigned int>(blocks), 256>>>(x, y, n, op);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_silu(const float * x, float * y, int64_t n) {
    return rl_launch_unary(0, x, y, n);
}

extern "C" int rl_launch_scale(const float * x, float * y, int64_t n, float scale, float bias) {
    if (n <= 0) {
        return 0;
    }
    int64_t blocks = (n + 255) / 256;
    if (blocks > 65535) {
        blocks = 65535;
    }
    rl_scale_kernel<<<static_cast<unsigned int>(blocks), 256>>>(x, y, n, scale, bias);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_glu(int glu_op, int swapped, const float * a, const float * b,
                             float * dst, int64_t nc, int64_t nr) {
    if (nc <= 0 || nr <= 0) {
        return 0;
    }
    const int64_t total = nc * nr;
    int64_t blocks = (total + 255) / 256;
    if (blocks > 65535) {
        blocks = 65535;
    }
    const unsigned int g = static_cast<unsigned int>(blocks);
    switch (glu_op) {
        case 0: rl_glu_kernel<0><<<g, 256>>>(a, b, dst, nc, nr, swapped); break;
        case 1: rl_glu_kernel<1><<<g, 256>>>(a, b, dst, nc, nr, swapped); break;
        case 2: rl_glu_kernel<2><<<g, 256>>>(a, b, dst, nc, nr, swapped); break;
        case 4: rl_glu_kernel<4><<<g, 256>>>(a, b, dst, nc, nr, swapped); break;
        case 5: rl_glu_kernel<5><<<g, 256>>>(a, b, dst, nc, nr, swapped); break;
        default: return 1;
    }
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_binary_f32(int op,
                                    const float * a, const float * b, float * dst,
                                    int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
                                    int64_t anb0, int64_t anb1, int64_t anb2, int64_t anb3,
                                    int64_t bnb0, int64_t bnb1, int64_t bnb2, int64_t bnb3) {
    const int64_t total = ne0 * ne1 * ne2 * ne3;
    if (total <= 0) {
        return 0;
    }
    const bool contig = (anb0 == 4 && bnb0 == 4 &&
                         anb1 == ne0*4 && bnb1 == ne0*4 &&
                         anb2 == ne0*ne1*4 && bnb2 == ne0*ne1*4 &&
                         anb3 == ne0*ne1*ne2*4 && bnb3 == ne0*ne1*ne2*4);
    const int64_t blocks = (total + 255) / 256;
    const unsigned int g = static_cast<unsigned int>(blocks > 4096 ? 4096 : blocks);
    if (contig) {
        if (op == 0) {
            rl_binary_f32_flat_kernel<0><<<g, 256>>>(a, b, dst, total);
        } else {
            rl_binary_f32_flat_kernel<1><<<g, 256>>>(a, b, dst, total);
        }
        return static_cast<int>(hipGetLastError());
    }
    const char * ap = reinterpret_cast<const char *>(a);
    const char * bp = reinterpret_cast<const char *>(b);
    const unsigned int gfull = static_cast<unsigned int>(blocks);
    if (op == 0) {
        rl_binary_f32_kernel<0><<<gfull, 256>>>(ap, bp, dst, ne0, ne1, ne2, ne3, anb0, anb1, anb2, anb3, bnb0, bnb1, bnb2, bnb3, total);
    } else {
        rl_binary_f32_kernel<1><<<gfull, 256>>>(ap, bp, dst, ne0, ne1, ne2, ne3, anb0, anb1, anb2, anb3, bnb0, bnb1, bnb2, bnb3, total);
    }
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_rope(const float * a, const int32_t * pos, const float * freq_factors, float * dst,
                              int ne0, int ne1, int ne2,
                              int n_dims, int n_offs, int mode,
                              float freq_base, float freq_scale, float ext_factor, float attn_factor,
                              float corr0, float corr1,
                              int64_t snb1, int64_t snb2, int64_t snb3) {
    const float theta_scale = powf(freq_base, -2.0f / static_cast<float>(n_dims));
    const dim3 grid(ne1 * ne2);
    rl_rope_kernel<<<grid, 128>>>(reinterpret_cast<const char *>(a), pos, freq_factors, dst,
                                  ne0, ne1, ne2, n_dims, n_offs, mode,
                                  freq_scale, ext_factor, attn_factor, corr0, corr1, theta_scale,
                                  snb1, snb2, snb3);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_copy_t(const void * src, int src_is_f16, const int64_t * ne, const int64_t * src_nb,
                                void * dst, int dst_is_f16, const int64_t * dst_nb, int64_t n_elements) {
    const int64_t blocks = (n_elements + 255) / 256;
    rl_copy_kernel<<<static_cast<unsigned int>(blocks), 256>>>(
        reinterpret_cast<const char *>(src), src_is_f16,
        reinterpret_cast<char *>(dst), dst_is_f16,
        ne[0], ne[1], ne[2], src_nb[1], src_nb[2], src_nb[3], dst_nb[1], dst_nb[2], dst_nb[3], n_elements);
    return static_cast<int>(hipGetLastError());
}

extern "C" int rl_launch_set_rows(void * dst, int dst_is_f16, const int64_t * dst_nb,
                                  const void * src, int src_is_f16, const int64_t * src_nb,
                                  const void * idx, int idx_is_i64, const int64_t * idx_nb,
                                  int nc, int nr, int ne02, int ne03, int ne11, int ne12) {
    const dim3 grid(nr, ne02, ne03);
    char * dp = reinterpret_cast<char *>(dst);
    const char * sp = reinterpret_cast<const char *>(src);
    const char * ip = reinterpret_cast<const char *>(idx);
#define RL_SR_CALL(D, S, I) \
    rl_set_rows_kernel<D, S, I><<<grid, 128>>>(dp, sp, ip, nc, ne02, ne03, ne11, ne12, \
        dst_nb[1], dst_nb[2], dst_nb[3], src_nb[1], src_nb[2], src_nb[3], idx_nb[1], idx_nb[2])
    if (dst_is_f16) {
        if (src_is_f16) {
            if (idx_is_i64) RL_SR_CALL(1, 1, 1); else RL_SR_CALL(1, 1, 0);
        } else {
            if (idx_is_i64) RL_SR_CALL(1, 0, 1); else RL_SR_CALL(1, 0, 0);
        }
    } else {
        if (src_is_f16) {
            if (idx_is_i64) RL_SR_CALL(0, 1, 1); else RL_SR_CALL(0, 1, 0);
        } else {
            if (idx_is_i64) RL_SR_CALL(0, 0, 1); else RL_SR_CALL(0, 0, 0);
        }
    }
#undef RL_SR_CALL
    return static_cast<int>(hipGetLastError());
}


extern "C" int rl_launch_flash_attn_split(int kv_is_f16,
                                          const float * q, const int64_t * q_nb,
                                          const void * k, const int64_t * k_nb,
                                          const void * v, const int64_t * v_nb,
                                          const uint16_t * mask, const int64_t * m_nb,
                                          int m_ne1, int m_ne2, int m_ne3,
                                          float * dst, const int64_t * d_nb,
                                          int DK, int DV, int n_head, int n_head_kv, int n_batch, int n_kv, int ns,
                                          int k_ne3, int v_ne3,
                                          float scale, float max_bias, float logit_softcap,
                                          int split_kv, void * partial_buf) {
    if (split_kv <= 1 || partial_buf == nullptr) {
        return rl_launch_flash_attn(kv_is_f16, q, q_nb, k, k_nb, v, v_nb, mask, m_nb, m_ne1, m_ne2, m_ne3,
                                    dst, d_nb, DK, DV, n_head, n_head_kv, n_batch, n_kv, ns, k_ne3, v_ne3,
                                    scale, max_bias, logit_softcap, nullptr, 1);
    }
    const bool pair = n_batch >= 2;
    if (!pair || !kv_is_f16) {
        return rl_launch_flash_attn(kv_is_f16, q, q_nb, k, k_nb, v, v_nb, mask, m_nb, m_ne1, m_ne2, m_ne3,
                                    dst, d_nb, DK, DV, n_head, n_head_kv, n_batch, n_kv, ns, k_ne3, v_ne3,
                                    scale, max_bias, logit_softcap, nullptr, 1);
    }
    const dim3 grid2(n_head, (n_batch + 1) / 2, ns);
    const char * kp = reinterpret_cast<const char *>(k);
    const char * vp = reinterpret_cast<const char *>(v);
    const int64_t zero_nb[4] = { 0, 0, 0, 0 };
    const int64_t * mp = mask ? m_nb : zero_nb;
    float * partial = static_cast<float *>(partial_buf);
    for (int sp = 0; sp < split_kv; ++sp) {
        const int kv_start = (n_kv * sp) / split_kv;
        const int kv_end = (n_kv * (sp + 1)) / split_kv;
        rl_flash_attn2_kernel<1><<<grid2, 256>>>(q, kp, vp, mask, dst, DK, DV, n_head, n_head_kv, n_batch, n_kv,
            k_ne3, v_ne3, q_nb[1], q_nb[2], q_nb[3], k_nb[1], k_nb[2], k_nb[3], v_nb[1], v_nb[2], v_nb[3],
            mp[1], mp[2], mp[3], m_ne1, m_ne2, m_ne3,
            d_nb[1], d_nb[2], d_nb[3], scale, max_bias, logit_softcap,
            kv_start, kv_end, split_kv, sp, partial, ns);
    }
    // combine
    const dim3 cgrid(n_head, n_batch, ns);
    rl_flash_attn_split_combine_kernel<<<cgrid, 128>>>(partial, dst, DK, DV, n_head, n_batch, ns,
                                                       d_nb[1], d_nb[2], d_nb[3], split_kv);
    return static_cast<int>(hipGetLastError());
}
extern "C" int rl_launch_flash_attn(int kv_is_f16,
                                    const float * q, const int64_t * q_nb,
                                    const void * k, const int64_t * k_nb,
                                    const void * v, const int64_t * v_nb,
                                    const uint16_t * mask, const int64_t * m_nb,
                                    int m_ne1, int m_ne2, int m_ne3,
                                    float * dst, const int64_t * d_nb,
                                    int DK, int DV, int n_head, int n_head_kv, int n_batch, int n_kv, int ns,
                                    int k_ne3, int v_ne3,
                                    float scale, float max_bias, float logit_softcap,
                                    void * partial_buf, int split_kv) {
    // Decode split-KV (FlashDecoding): gate = env '1', f16 KV, single seq,
    // eligible shapes, long context, partials provided by caller.
    if (kv_is_f16 && partial_buf != nullptr && split_kv > 1 && ns == 1 &&
        DK % 64 == 0 && DV % 64 == 0 && DK <= 256 && DV <= 256 && n_kv >= 1024) {
        const char * dsplit_env = std::getenv("GGML_ROCMLITE_FA_DSPLIT");
        if (dsplit_env != nullptr && dsplit_env[0] == '1') {
            const int S = split_kv;
            const int NW = 4;
            const dim3 gridD(n_head, n_batch, S);
            rl_flash_attn_dsplit_kernel<<<gridD, 128>>>(q,
                reinterpret_cast<const uint16_t *>(k), reinterpret_cast<const uint16_t *>(v), mask,
                static_cast<float *>(partial_buf), DK, DV, n_head, n_head_kv, n_batch, n_kv, S, NW,
                k_ne3, v_ne3, q_nb[1], q_nb[2], q_nb[3], k_nb[1], k_nb[2], k_nb[3],
                v_nb[1], v_nb[2], v_nb[3], m_nb[1], m_nb[2], m_nb[3], m_ne1, m_ne2, m_ne3,
                scale, max_bias, logit_softcap);
            int rc = static_cast<int>(hipGetLastError());
            if (rc != 0) return rc;
            const dim3 gridC(n_head, n_batch);
            rl_flash_attn_dsplit_combine_kernel<<<gridC, 256>>>(static_cast<const float *>(partial_buf),
                dst, DV, n_head, n_batch, S, NW, d_nb[1], d_nb[2], d_nb[3]);
            return static_cast<int>(hipGetLastError());
        }
    }
    const dim3 grid(n_head, n_batch, ns);
    const dim3 grid2(n_head, (n_batch + 1) / 2, ns);
    const char * kp = reinterpret_cast<const char *>(k);
    const char * vp = reinterpret_cast<const char *>(v);
    const int64_t zero_nb[4] = { 0, 0, 0, 0 };
    const int64_t * mp = mask ? m_nb : zero_nb;
    const bool force_fa1 = std::getenv("GGML_ROCMLITE_FA1") != nullptr;
    const bool pair = !force_fa1 && n_batch >= 2;
    const bool use_lds = false && (kv_is_f16 && pair && DK <= 256 && DV <= 256 && DK % 32 == 0 && DV % 32 == 0); // LDS path regressed on gfx1031 (coalescing overhead > benefit); kept for future tuning
    const char * vec_env = std::getenv("GGML_ROCMLITE_FA_VEC");
    const bool use_vec = ((vec_env == nullptr) || vec_env[0] != '0') && kv_is_f16 && pair && DK % 64 == 0 && DV % 64 == 0 && DK <= 256 && DV <= 256;
    int ghead = 0;
    const char * ghead_env = std::getenv("GGML_ROCMLITE_FA_GHEAD");
    if (ghead_env != nullptr) { ghead = std::atoi(ghead_env); }
    const bool use_ghead = ghead > 0 && ghead <= 4 && kv_is_f16 && pair && (n_head / n_head_kv) % ghead == 0 &&
                           DK % 64 == 0 && DV % 64 == 0 && DK <= 256 && DV <= 256;
    const char * glds_env = std::getenv("GGML_ROCMLITE_FA_GLDS");
    const bool use_glds = (glds_env == nullptr || glds_env[0] != '0') && kv_is_f16 && pair &&
                          (n_head / n_head_kv) >= 2 && (n_head / n_head_kv) <= 8 &&
                          DK % 64 == 0 && DV % 64 == 0 && DK <= 256 && DV <= 256 &&
                          (n_head / n_head_kv) * 2 * 32 <= 512;
    if (use_lds) {
        rl_flash_attn2_lds_kernel<1><<<grid2, 128>>>(q, kp, vp, mask, dst, DK, DV, n_head, n_head_kv, n_batch, n_kv,
            k_ne3, v_ne3, q_nb[1], q_nb[2], q_nb[3], k_nb[1], k_nb[2], k_nb[3], v_nb[1], v_nb[2], v_nb[3],
            mp[1], mp[2], mp[3], m_ne1, m_ne2, m_ne3,
            d_nb[1], d_nb[2], d_nb[3], scale, max_bias, logit_softcap);
    } else if (use_glds) {
        const uint16_t * kpp = reinterpret_cast<const uint16_t *>(kp);
        const uint16_t * vpp = reinterpret_cast<const uint16_t *>(vp);
        const dim3 gridGLDS(n_head_kv, (n_batch + 1) / 2, ns);
        const char * fdot2_env = std::getenv("GGML_ROCMLITE_FA_FDOT2");
        const bool use_fdot2 = (fdot2_env == nullptr || fdot2_env[0] != '0');
        if (use_fdot2) {
        rl_flash_attn2_vec_glds_kernel<1><<<gridGLDS, (n_head / n_head_kv) * 64>>>(q, kpp, vpp, mask, dst, DK, DV, n_head, n_head_kv, n_batch, n_kv,
            k_ne3, v_ne3, q_nb[1], q_nb[2], q_nb[3], k_nb[1], k_nb[2], k_nb[3], v_nb[1], v_nb[2], v_nb[3],
            mp[1], mp[2], mp[3], m_ne1, m_ne2, m_ne3,
            d_nb[1], d_nb[2], d_nb[3], scale, max_bias, logit_softcap);
        } else
        rl_flash_attn2_vec_glds_kernel<0><<<gridGLDS, (n_head / n_head_kv) * 64>>>(q, kpp, vpp, mask, dst, DK, DV, n_head, n_head_kv, n_batch, n_kv,
            k_ne3, v_ne3, q_nb[1], q_nb[2], q_nb[3], k_nb[1], k_nb[2], k_nb[3], v_nb[1], v_nb[2], v_nb[3],
            mp[1], mp[2], mp[3], m_ne1, m_ne2, m_ne3,
            d_nb[1], d_nb[2], d_nb[3], scale, max_bias, logit_softcap);
    } else if (use_ghead) {
        const dim3 gridG(n_head_kv * ((n_head / n_head_kv) / ghead), (n_batch + 1) / 2, ns);
        rl_flash_attn2_vec_ghead_kernel<<<gridG, 256>>>(ghead, q, reinterpret_cast<const uint16_t *>(kp), reinterpret_cast<const uint16_t *>(vp), mask, dst, DK, DV, n_head, n_head_kv, n_batch, n_kv,
            k_ne3, v_ne3, q_nb[1], q_nb[2], q_nb[3], k_nb[1], k_nb[2], k_nb[3], v_nb[1], v_nb[2], v_nb[3],
            mp[1], mp[2], mp[3], m_ne1, m_ne2, m_ne3,
            d_nb[1], d_nb[2], d_nb[3], scale, max_bias, logit_softcap);
    } else if (use_vec) {
        rl_flash_attn2_vec_f16_kernel<<<grid2, 256>>>(q, reinterpret_cast<const uint16_t *>(kp), reinterpret_cast<const uint16_t *>(vp), mask, dst, DK, DV, n_head, n_head_kv, n_batch, n_kv,
            k_ne3, v_ne3, q_nb[1], q_nb[2], q_nb[3], k_nb[1], k_nb[2], k_nb[3], v_nb[1], v_nb[2], v_nb[3],
            mp[1], mp[2], mp[3], m_ne1, m_ne2, m_ne3,
            d_nb[1], d_nb[2], d_nb[3], scale, max_bias, logit_softcap);
    } else if (kv_is_f16 && pair) {
        rl_flash_attn2_kernel<1><<<grid2, 256>>>(q, kp, vp, mask, dst, DK, DV, n_head, n_head_kv, n_batch, n_kv,
            k_ne3, v_ne3, q_nb[1], q_nb[2], q_nb[3], k_nb[1], k_nb[2], k_nb[3], v_nb[1], v_nb[2], v_nb[3],
            mp[1], mp[2], mp[3], m_ne1, m_ne2, m_ne3,
            d_nb[1], d_nb[2], d_nb[3], scale, max_bias, logit_softcap,
            0, n_kv, 1, 0, nullptr, ns);
    } else if (pair) {
        rl_flash_attn2_kernel<0><<<grid2, 256>>>(q, kp, vp, mask, dst, DK, DV, n_head, n_head_kv, n_batch, n_kv,
            k_ne3, v_ne3, q_nb[1], q_nb[2], q_nb[3], k_nb[1], k_nb[2], k_nb[3], v_nb[1], v_nb[2], v_nb[3],
            mp[1], mp[2], mp[3], m_ne1, m_ne2, m_ne3,
            d_nb[1], d_nb[2], d_nb[3], scale, max_bias, logit_softcap,
            0, n_kv, 1, 0, nullptr, ns);
    } else if (kv_is_f16) {
        const char * dvec_env = std::getenv("GGML_ROCMLITE_FA_DVEC");
        const bool use_dvec = (dvec_env == nullptr || dvec_env[0] != '0') &&
                              DK % 64 == 0 && DV % 64 == 0 && DK <= 256 && DV <= 256;
        if (use_dvec) {
            rl_flash_attn_dvec_kernel<<<grid, 128>>>(q, reinterpret_cast<const uint16_t *>(kp), reinterpret_cast<const uint16_t *>(vp), mask, dst, DK, DV, n_head, n_head_kv, n_batch, n_kv,
                k_ne3, v_ne3, q_nb[1], q_nb[2], q_nb[3], k_nb[1], k_nb[2], k_nb[3], v_nb[1], v_nb[2], v_nb[3],
                mp[1], mp[2], mp[3], m_ne1, m_ne2, m_ne3,
                d_nb[1], d_nb[2], d_nb[3], scale, max_bias, logit_softcap);
        } else {
            rl_flash_attn_kernel<1><<<grid, 128>>>(q, kp, vp, mask, dst, DK, DV, n_head, n_head_kv, n_batch, n_kv,
                k_ne3, v_ne3, q_nb[1], q_nb[2], q_nb[3], k_nb[1], k_nb[2], k_nb[3], v_nb[1], v_nb[2], v_nb[3],
                mp[1], mp[2], mp[3], m_ne1, m_ne2, m_ne3,
                d_nb[1], d_nb[2], d_nb[3], scale, max_bias, logit_softcap);
        }
    } else {
        rl_flash_attn_kernel<0><<<grid, 128>>>(q, kp, vp, mask, dst, DK, DV, n_head, n_head_kv, n_batch, n_kv,
            k_ne3, v_ne3, q_nb[1], q_nb[2], q_nb[3], k_nb[1], k_nb[2], k_nb[3], v_nb[1], v_nb[2], v_nb[3],
            mp[1], mp[2], mp[3], m_ne1, m_ne2, m_ne3,
            d_nb[1], d_nb[2], d_nb[3], scale, max_bias, logit_softcap);
    }
    return static_cast<int>(hipGetLastError());
}
