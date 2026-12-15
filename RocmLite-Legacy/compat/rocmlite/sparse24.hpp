// 2:4 structured sparsity without sparse tensor cores.
//
// hipSPARSELt exists because CDNA3+ has hardware for 2:4 structured sparsity. gfx1031 has
// none, so the library is excluded from the build for it. The interesting property of a 2:4
// tensor, though, is not the hardware: it is that half the values are zero by construction.
// The route here is the one GPUs used before sparse tensor cores existed -- keep the tensor
// compressed in memory (halving bandwidth), expand it into registers/shared memory, and run a
// dense VALU GEMM. Bandwidth is what a GEMM on this card is limited by, so the compression is
// worth real time even though the maths is dense.
//
// Layout contract (ours, not hipSPARSELt's):
//   every group of 4 consecutive K elements holds exactly 2 non-zeros;
//   metadata: one byte per group, a bitmask of the 2 occupied positions (bits 0..3);
//   packed  : the non-zero values in position order, 2 per group.
// hipSPARSELt's on-disk metadata uses a different packing; an importer for its artifacts is a
// separate job. This header is about the compute route, and the format is chosen so that it
// can be validated on the CPU (tests/test_numeric.py does exactly that: compress ->
// decompress -> compare with the pruned dense tensor, and check the zero pattern is exact).
//
// Plain C++, no HIP, device-compatible (no allocation, no libraries).

#ifndef ROCMLITE_SPARSE24_HPP
#define ROCMLITE_SPARSE24_HPP

#include <cmath>
#include <cstdint>

namespace rocmlite {

inline int sparse24_count_bits(uint8_t mask) noexcept {
    int n = 0;
    for (int b = 0; b < 4; ++b) n += (mask >> b) & 1;
    return n;
}

// Compress a pruned dense vector of length K (K % 4 == 0) into 2:4 form.
// Returns false if any group does not hold exactly two non-zeros -- the tensor is not 2:4
// sparse and must not be treated as if it were.
inline bool sparse24_compress(const float* dense, int k, float* packed, uint8_t* meta) noexcept {
    if (k % 4 != 0) return false;
    int out = 0;
    for (int g = 0; g < k / 4; ++g) {
        uint8_t mask = 0;
        for (int j = 0; j < 4; ++j) {
            if (dense[g * 4 + j] != 0.0f) mask = static_cast<uint8_t>(mask | (1u << j));
        }
        if (sparse24_count_bits(mask) != 2) return false;
        meta[g] = mask;
        for (int j = 0; j < 4; ++j) {
            if (mask & (1u << j)) packed[out++] = dense[g * 4 + j];
        }
    }
    return true;
}

// Expand back to dense. Returns false if the metadata is malformed: a group whose mask does
// not have exactly two bits set would otherwise make us consume more packed values than exist
// and read past the end of the buffer. Validation is not optional here - metadata arrives from
// a file or another library, not from this function.
inline bool sparse24_decompress(const float* packed, const uint8_t* meta, int k, float* dense) noexcept {
    if (k % 4 != 0) return false;
    for (int g = 0; g < k / 4; ++g) {
        if (sparse24_count_bits(static_cast<uint8_t>(meta[g] & 0x0F)) != 2) return false;
    }
    int in = 0;
    for (int g = 0; g < k / 4; ++g) {
        const uint8_t mask = meta[g];
        for (int j = 0; j < 4; ++j) {
            dense[g * 4 + j] = (mask & (1u << j)) ? packed[in++] : 0.0f;
        }
    }
    return true;
}

// Reference kernel: out = sum_k dense[k] * x[k], i.e. the math a sparse GEMM must reproduce
// once the tile has been expanded. Kept here so the device path and the CPU check share one
// definition of "correct". Returns false on malformed metadata rather than reading past the
// packed buffer.
inline bool sparse24_dot(const float* packed, const uint8_t* meta, const float* x, int k, float* out) noexcept {
    if (k % 4 != 0 || out == nullptr) return false;
    for (int g = 0; g < k / 4; ++g) {
        if (sparse24_count_bits(static_cast<uint8_t>(meta[g] & 0x0F)) != 2) return false;
    }
    float acc = 0.0f;
    int in = 0;
    for (int g = 0; g < k / 4; ++g) {
        const uint8_t mask = meta[g];
        for (int j = 0; j < 4; ++j) {
            if (mask & (1u << j)) acc = std::fmaf(packed[in++], x[g * 4 + j], acc);
        }
    }
    *out = acc;
    return true;
}

}  // namespace rocmlite

#endif  // ROCMLITE_SPARSE24_HPP
