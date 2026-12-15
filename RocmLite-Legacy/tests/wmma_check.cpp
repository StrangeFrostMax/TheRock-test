// CPU verification of the WMMA-over-VALU shim's *algorithm*.
//
// Compiling compat/rocmlite/wmma.hpp in ROCMLITE_WMMA_HOST_MODE replaces the HIP runtime with
// a one-lane stand-in, so the tile maths (layout conversion, cooperative load, mma, store) can
// be executed and compared against a reference triple loop. What this proves: the shim's
// semantics are right. What it does not prove: anything about instruction selection, register
// pressure or speed on a 6700 XT -- that is gate 1.
//
//   g++ -std=c++17 -O2 -DROCMLITE_WMMA_HOST_MODE -I compat tests/wmma_check.cpp -o /tmp/wmma_check

#include <cmath>
#include <cstdio>
#include <random>

#include "rocmlite/wmma.hpp"

namespace {

int failures = 0;
int checks = 0;

void check(bool ok, const char* what, double detail = 0.0) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s (%.9g)\n", what, detail);
    }
}

using namespace rocmlite::wmma;

// The signature under test is rocWMMA's, so a real kernel can be pointed at this header.
using fragA = fragment<matrix_a, 16, 16, 16, float, row_major>;
using fragB = fragment<matrix_b, 16, 16, 16, float, row_major>;
using fragC = fragment<accumulator, 16, 16, 16, float, row_major>;

void reference_gemm(const float* a, const float* b, const float* c, float* d) {
    for (int r = 0; r < FRAG_M; ++r) {
        for (int col = 0; col < FRAG_N; ++col) {
            float acc = c[r * FRAG_N + col];
            for (int k = 0; k < FRAG_K; ++k) acc += a[r * FRAG_K + k] * b[k * FRAG_N + col];
            d[r * FRAG_N + col] = acc;
        }
    }
}

void test_tile_gemm() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    float a[FRAG_M * FRAG_K], b[FRAG_K * FRAG_N], c[FRAG_M * FRAG_N], want[FRAG_M * FRAG_N];
    for (int i = 0; i < FRAG_M * FRAG_K; ++i) a[i] = dist(rng);
    for (int i = 0; i < FRAG_K * FRAG_N; ++i) b[i] = dist(rng);
    for (int i = 0; i < FRAG_M * FRAG_N; ++i) c[i] = dist(rng);
    reference_gemm(a, b, c, want);

    fragA fa;
    fragB fb;
    fragC fc, fd;
    load_matrix_sync(fa, a, FRAG_K, row_major);
    load_matrix_sync(fb, b, FRAG_N, row_major);
    load_matrix_sync(fc, c, FRAG_N, row_major);
    mma_sync(fd, fa, fb, fc);

    float got[FRAG_M * FRAG_N];
    store_matrix_sync(got, fd, FRAG_N, row_major);

    double worst = 0.0;
    for (int i = 0; i < FRAG_M * FRAG_N; ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
    }
    check(worst < 1e-4, "16x16x16 tile mma matches the reference GEMM", worst);

    // The fragment itself must be the logical tile, in row-major order.
    bool frag_matches = true;
    for (int i = 0; i < FRAG_M * FRAG_K; ++i) frag_matches = frag_matches && (fa.x[i] == a[i]);
    check(frag_matches, "load_matrix_sync places A in row-major logical order");
}

void test_column_major() {
    // Store B transposed (column-major) and load it with layout::col_major: the logical tile
    // must be identical to the row-major original, which is what makes the shim layout-safe.
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    float logical[FRAG_K * FRAG_N], stored[FRAG_K * FRAG_N];
    for (int i = 0; i < FRAG_K * FRAG_N; ++i) logical[i] = dist(rng);
    for (int r = 0; r < FRAG_K; ++r)
        for (int col = 0; col < FRAG_N; ++col) stored[col * FRAG_K + r] = logical[r * FRAG_N + col];

    fragB from_row, from_col;
    load_matrix_sync(from_row, logical, FRAG_N, row_major);
    load_matrix_sync(from_col, stored, FRAG_K, col_major);

    bool same = true;
    for (int i = 0; i < FRAG_K * FRAG_N; ++i) same = same && (from_row.x[i] == from_col.x[i]);
    check(same, "column-major load yields the same logical fragment");
}

void test_fill_and_accumulate() {
    fragC fc, fd;
    fill_fragment(fc, 1.0f);
    fragA fa;
    fragB fb;
    fill_fragment(fa, 1.0f);
    fill_fragment(fb, 1.0f);
    mma_sync(fd, fa, fb, fc);   // 1 + sum of 16 products of 1*1

    float got[FRAG_M * FRAG_N];
    store_matrix_sync(got, fd, FRAG_N, row_major);
    check(got[0] == 17.0f, "fill + mma gives 1 + K products", got[0]);
    check(got[FRAG_M * FRAG_N - 1] == 17.0f, "every accumulator cell is computed", got[FRAG_M * FRAG_N - 1]);
}

void test_capability_report() {
    using rocmlite::feature;
    using rocmlite::route;
    // On the host build the arch comes from the compiler; the routes must still be coherent.
    check(rocmlite::route_of(feature::sparse24) == route::emulated, "sparse 2:4 is always emulated");
    check(rocmlite::route_of(feature::fp8) != route::unavailable, "fp8 has a software route");
    check(rocmlite::has(feature::mfma) == false || rocmlite::route_of(feature::mfma) == route::native,
          "mfma route agrees with its native flag");
}

}  // namespace

int main() {
    test_tile_gemm();
    test_column_major();
    test_fill_and_accumulate();
    test_capability_report();
    std::printf("%s: %d checks, %d failures\n", failures ? "FAILED" : "PASSED", checks, failures);
    return failures ? 1 : 0;
}
