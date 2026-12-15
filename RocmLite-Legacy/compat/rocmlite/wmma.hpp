// rocWMMA on a card that has no WMMA instructions.
//
// `rocwmma` is excluded from TheRock's gfx1031 build because the API is defined in terms of
// wave-matrix instructions that RDNA2 does not have. Code that uses it is not wrong - it just
// has nowhere to run. This header provides the same programming model implemented with
// ordinary VALU maths, which is the "execute differently" route: same semantics, different
// instructions, slower.
//
// The template signature deliberately mirrors rocWMMA's, because a shim whose signature differs
// is not a shim at all - existing kernels would have to be rewritten to use it, which defeats
// the point:
//
//   rocwmma::fragment<matrix_a, 16, 16, 16, half, row_major>   (real)
//   rocmlite::wmma::fragment<matrix_a, 16, 16, 16, half, row_major>   (this header)
//
// Known limits, stated rather than hidden:
//   * only M=N=K=16 is implemented; anything else is a static_assert, not silent nonsense;
//   * a fragment holds the whole 64-lane tile in ordinary registers instead of rocWMMA's
//     per-lane register slice, so it is register-hungry and will spill on a real kernel. The
//     optimisation pass slices it; correctness first;
//   * no cooperative store, no tf32/fp8/bf16 fragments, no layout conversion helpers;
//   * host mode (ROCMLITE_WMMA_HOST_MODE) exists so the tile maths can be verified with g++.
//     Device builds need a HIP compiler and are not verified in this repository.

#ifndef ROCMLITE_WMMA_HPP
#define ROCMLITE_WMMA_HPP

#include <cstdint>
#include <type_traits>

#include "rocmlite/limits.hpp"

#if defined(ROCMLITE_WMMA_HOST_MODE)
// Minimal host stand-ins: one "wave" of one lane, no runtime.
#define ROCMLITE_WMMA_WAVE 1
namespace rocmlite_stub {
struct dim3 {
    unsigned x, y, z;
};
constexpr dim3 threadIdx{0, 0, 0};
constexpr dim3 blockIdx{0, 0, 0};
}  // namespace rocmlite_stub
#else
#include <hip/hip_runtime.h>
#define ROCMLITE_WMMA_WAVE ROCMLITE_WAVE
#endif

namespace rocmlite {
namespace wmma {

// rocWMMA spells these as unscoped enumerators so they can be used as template arguments.
enum fragment_type { accumulator = 0, matrix_a = 1, matrix_b = 2 };
enum layout_t { row_major = 0, col_major = 1 };

//: The one tile shape this shim implements (rocWMMA's most common flow).
constexpr int FRAG_M = 16;
constexpr int FRAG_N = 16;
constexpr int FRAG_K = 16;

namespace detail {
inline unsigned lane() {
#if defined(ROCMLITE_WMMA_HOST_MODE)
    return 0;
#else
    return threadIdx.x % ROCMLITE_WMMA_WAVE;
#endif
}
}  // namespace detail

#if defined(ROCMLITE_WMMA_HOST_MODE)
using elem_t = float;
#else
using elem_t = __half;
#endif

template <fragment_type FragT, int M, int N, int K>
struct tile_shape {
    static_assert(M == 16 && N == 16 && K == 16,
                  "RocmLite's WMMA shim implements the 16x16x16 flow only; "
                  "other shapes need a tiled decomposition that is not written yet");
    static constexpr int rows = (FragT == matrix_b) ? K : M;
    static constexpr int cols = (FragT == matrix_a) ? K : N;
    static constexpr int count = rows * cols;
    static constexpr int acc_count = M * N;
};

template <fragment_type FragT, int M, int N, int K, typename T = elem_t, layout_t LayoutT = row_major>
struct fragment {
    static_assert(FragT == accumulator || FragT == matrix_a || FragT == matrix_b,
                  "unknown fragment kind");
    using value_type = typename std::conditional<FragT == accumulator, float, T>::type;
    //: A fragment is always stored in logical row-major order; load/store convert.
    value_type x[tile_shape<FragT, M, N, K>::count];
};

template <fragment_type FragT, int M, int N, int K, typename T, layout_t LayoutT>
inline void fill_fragment(fragment<FragT, M, N, K, T, LayoutT>& frag,
                          typename fragment<FragT, M, N, K, T, LayoutT>::value_type v) {
    for (int i = 0; i < tile_shape<FragT, M, N, K>::count; ++i) frag.x[i] = v;
}

//: Cooperative load of a tile. `ldm` is the leading dimension of the source; a column-major
//: source is transposed here so every fragment is internally row-major (that removes a whole
//: class of layout bugs from mma_sync).
template <fragment_type FragT, int M, int N, int K, typename T, layout_t LayoutT>
inline void load_matrix_sync(fragment<FragT, M, N, K, T, LayoutT>& frag, const T* mptr, unsigned ldm,
                             layout_t src_layout = row_major) {
    constexpr int rows = tile_shape<FragT, M, N, K>::rows;
    constexpr int cols = tile_shape<FragT, M, N, K>::cols;
    const unsigned lane = detail::lane();
    for (int idx = static_cast<int>(lane); idx < rows * cols; idx += ROCMLITE_WMMA_WAVE) {
        const int r = idx / cols;
        const int c = idx % cols;
        const T* src = (src_layout == row_major) ? (mptr + r * static_cast<int>(ldm) + c)
                                                 : (mptr + c * static_cast<int>(ldm) + r);
        frag.x[idx] = *src;
    }
}

template <fragment_type FragT, int M, int N, int K, typename T, layout_t LayoutT>
inline void store_matrix_sync(T* mptr, const fragment<FragT, M, N, K, T, LayoutT>& frag, unsigned ldm,
                              layout_t dst_layout = row_major) {
    constexpr int rows = tile_shape<FragT, M, N, K>::rows;
    constexpr int cols = tile_shape<FragT, M, N, K>::cols;
    const unsigned lane = detail::lane();
    for (int idx = static_cast<int>(lane); idx < rows * cols; idx += ROCMLITE_WMMA_WAVE) {
        const int r = idx / cols;
        const int c = idx % cols;
        T* dst = (dst_layout == row_major) ? (mptr + r * static_cast<int>(ldm) + c)
                                           : (mptr + c * static_cast<int>(ldm) + r);
        *dst = static_cast<T>(frag.x[idx]);
    }
}

//: d = a*b + c for one 16x16x16 tile. Each lane owns a contiguous strip of the accumulator;
//: the inner loop is a plain fp32 FMA over 16-bit operands, which the compiler contracts into
//: v_pk_fma_f16 pairs on targets with packed fp16 (gfx900 and newer) and scalar fp32 on gfx803.
//: Hand-written packed intrinsics and double buffering belong to the optimisation pass.
template <int M, int N, int K, typename T, layout_t LayoutT>
inline void mma_sync(fragment<accumulator, M, N, K, T, LayoutT>& d,
                     const fragment<matrix_a, M, N, K, T, LayoutT>& a,
                     const fragment<matrix_b, M, N, K, T, LayoutT>& b,
                     const fragment<accumulator, M, N, K, T, LayoutT>& c) {
    constexpr int count = tile_shape<accumulator, M, N, K>::acc_count;
    constexpr int per_lane = count / ROCMLITE_WMMA_WAVE;
    const unsigned lane = detail::lane();

    for (int t = 0; t < per_lane; ++t) {
        const int out = static_cast<int>(lane) * per_lane + t;
        const int r = out / N;
        const int col = out % N;
        float acc = c.x[out];
        for (int k = 0; k < K; ++k) {
            const float av = static_cast<float>(a.x[r * K + k]);
            const float bv = static_cast<float>(b.x[k * N + col]);
            acc = av * bv + acc;   // contracted to an fma by the compiler
        }
        d.x[out] = acc;
    }
}

}  // namespace wmma
}  // namespace rocmlite

#endif  // ROCMLITE_WMMA_HPP
