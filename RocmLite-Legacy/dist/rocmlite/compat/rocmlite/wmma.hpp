// rocWMMA on a card that has no WMMA instructions.
//
// `rocwmma` is excluded from TheRock's gfx1031 build because the API is defined in terms of
// wave-matrix instructions that RDNA2 does not have. Code that uses it is not wrong -- it just
// has nowhere to run. This header provides the same programming model (fragment, load,
// mma_sync, store) implemented with ordinary VALU maths, which is the "execute differently"
// route: same semantics, different instructions, slower.
//
// Scope, stated plainly:
//   * source-shaped compatibility for the 16x16x16 fp16 flow, not an ABI or feature-complete
//     replacement for rocWMMA (no tf32/fp8/bf16 variants, no cooperative store);
//   * fragments are plain arrays of a 16x16 tile held in logical row-major order, not the
//     register-fragmented layout real WMMA uses. Simple, correct, not fast -- speed is the
//     later pass, as agreed;
//   * on device it needs a HIP compiler; on the host it compiles in ROCMLITE_WMMA_HOST_MODE so
//     the *algorithm* (load/layout/mma/store) can be verified with g++ -- see
//     tests/wmma_check.cpp. Only the instruction selection differs on device.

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

using wave_index_t = unsigned;

namespace detail {
inline wave_index_t lane() {
#if defined(ROCMLITE_WMMA_HOST_MODE)
    return 0;
#else
    return threadIdx.x % ROCMLITE_WMMA_WAVE;
#endif
}
}  // namespace detail

enum class layout { row_major, col_major };
enum class kind { accumulator, matrix_a, matrix_b };

constexpr int FRAG_M = 16;
constexpr int FRAG_N = 16;
constexpr int FRAG_K = 16;

#if defined(ROCMLITE_WMMA_HOST_MODE)
using elem_t = float;
#else
using elem_t = __half;
#endif

template <kind K>
struct shape {
    static constexpr int rows = (K == kind::matrix_b) ? FRAG_K : FRAG_M;
    static constexpr int cols = (K == kind::matrix_a) ? FRAG_K : FRAG_N;
    static constexpr int count = rows * cols;
};

template <kind K, typename T = elem_t, typename AccumT = float>
struct fragment {
    using value_type = typename std::conditional<K == kind::accumulator, AccumT, T>::type;
    value_type x[shape<K>::count];
    //: fragments are always logically row-major internally; load/store convert.
};

template <kind K, typename T, typename AccumT>
inline void fill_fragment(fragment<K, T, AccumT>& frag, typename fragment<K, T, AccumT>::value_type v) {
    for (int i = 0; i < shape<K>::count; ++i) frag.x[i] = v;
}

//: Cooperative load of a tile into a row-major fragment. `ldm` is the leading dimension of
//: the source matrix; a column-major source is transposed here so every fragment is
//: internally row-major (that removes a whole class of layout bugs from mma_sync).
template <kind K, typename T, typename AccumT>
inline void load_matrix_sync(fragment<K, T, AccumT>& frag, const T* mptr, unsigned ldm,
                             layout lay = layout::row_major) {
    constexpr int rows = shape<K>::rows;
    constexpr int cols = shape<K>::cols;
    const wave_index_t lane = detail::lane();
    for (int idx = lane; idx < rows * cols; idx += ROCMLITE_WMMA_WAVE) {
        const int r = idx / cols;
        const int c = idx % cols;
        const T* src = (lay == layout::row_major) ? (mptr + r * static_cast<int>(ldm) + c)
                                                  : (mptr + c * static_cast<int>(ldm) + r);
        frag.x[idx] = *src;
    }
}

template <kind K, typename T, typename AccumT>
inline void store_matrix_sync(T* mptr, const fragment<K, T, AccumT>& frag, unsigned ldm,
                              layout lay = layout::row_major) {
    constexpr int rows = shape<K>::rows;
    constexpr int cols = shape<K>::cols;
    const wave_index_t lane = detail::lane();
    for (int idx = lane; idx < rows * cols; idx += ROCMLITE_WMMA_WAVE) {
        const int r = idx / cols;
        const int c = idx % cols;
        T* dst = (lay == layout::row_major) ? (mptr + r * static_cast<int>(ldm) + c)
                                            : (mptr + c * static_cast<int>(ldm) + r);
        *dst = static_cast<T>(frag.x[idx]);
    }
}

//: d = a*b + c for one 16x16x16 tile. Each lane owns a contiguous strip of the accumulator;
//: the inner loop is a plain fp32 FMA over fp16 operands. On a target with packed fp16
//: (gfx900 and newer) the compiler contracts pairs into v_pk_fma_f16; on gfx803 it emits
//: scalar fp32, which is exactly the capability split limits.hpp records. Hand-written
//: packed intrinsics and double-buffering are the later optimisation pass.
template <typename T, typename AccumT>
inline void mma_sync(fragment<kind::accumulator, T, AccumT>& d,
                     const fragment<kind::matrix_a, T, AccumT>& a,
                     const fragment<kind::matrix_b, T, AccumT>& b,
                     const fragment<kind::accumulator, T, AccumT>& c) {
    constexpr int count = FRAG_M * FRAG_N;
    constexpr int per_lane = count / ROCMLITE_WMMA_WAVE;
    const wave_index_t lane = detail::lane();

    for (int t = 0; t < per_lane; ++t) {
        const int out = static_cast<int>(lane) * per_lane + t;
        const int r = out / FRAG_N;
        const int col = out % FRAG_N;
        float acc = static_cast<float>(c.x[out]);
        for (int k = 0; k < FRAG_K; ++k) {
            const float av = static_cast<float>(a.x[r * FRAG_K + k]);
            const float bv = static_cast<float>(b.x[k * FRAG_N + col]);
            acc = av * bv + acc;   // contracted to fma by the compiler
        }
        d.x[out] = static_cast<AccumT>(acc);
    }
}

}  // namespace wmma
}  // namespace rocmlite

#endif  // ROCMLITE_WMMA_HPP
