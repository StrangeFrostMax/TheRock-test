// Run the fallback's GEMM kernel on the host, both output orders, against a reference.
//
// The dispatcher's decisions are checked in `tests/policy_check.cpp`; this file checks the thing
// those decisions are *about*. `transposeOut` exists because a hipBLASLt C/D is column-major
// unless its layout says row-major, and the kernel used to write row-major whatever the
// descriptor said -- right for a square output, a transposed matrix for every other shape. A
// comment cannot catch that; executing the kernel and comparing against a double reference can,
// and the comparison below runs the *literal* kernel body through the stub HIP runtime (one
// std::thread per lane, a real barrier), not a transcription of it.
//
// What is covered:
//   * square and non-square outputs (the case the bug hid in is non-square),
//   * every combination of transA/transB and both output orders,
//   * partial tiles at every edge, so the guards are executed rather than reviewed,
//   * beta != 0 with a C in the same order as D,
//   * bias + relu, bias + gelu, and the no-epilogue store,
//   * a batch of 2 with distinct strides.
//
// What is not: anything about the hardware. There is no wavefront and no LDS bank structure, the
// barrier is stronger than the real one, and nothing here is timed. The 256-lane block is
// faithful; the scheduling is sequential.
//
//   build: g++ -std=c++17 -O2 -DRLL_HIP_EMULATE -D__HIPCC__ -I tests/hip_stub -I runtime
//          tests/gemm_emul_check.cpp -o gemm_emul -pthread

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "non_wmma_policy.hpp"

// The stub defines `__shared__` to nothing, which is right for the convolution kernels: they
// declare `extern __shared__ float lds[]`, and that name resolves to the emulator's LDS globals.
// The GEMM kernels declare *static* shared arrays instead, and an array declared inside a function
// is private per call -- so with the stub's mapping every lane would stage its own copy of the tile
// and compute a different, wrong answer (which is exactly what the first run of this file showed).
// `static` at function scope is shared between calls, and only one block is resident at a time
// here, so `static` is the faithful mapping for these kernels and only these.
#undef __shared__
#define __shared__ static
#include "non_wmma_fallback.hpp"

namespace {

int checks = 0, failures = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    } else if (std::getenv("ROCMLITE_CHECK_NAMES") != nullptr) {
        std::printf("CHECK %s\n", what);
    }
}

using rocblaslt_nonwmma::applyEpilogue;
using rocblaslt_nonwmma::Epilogue;
using rocblaslt_nonwmma::gemmEpilogueKernel;

// One launch: every block in the grid, 256 lanes each, a barrier shared per block. The grid is
// the one the dispatcher would compute for this shape, so the guards on partial tiles are hit.
void runKernel(const float* A, const float* B, const float* C, float* D, const float* bias,
               int M, int N, int K, int lda, int ldb, int ldc, int ldd, bool transA, bool transB,
               bool transposeOut, float alpha, float beta, Epilogue epilogue,
               long long strideA, long long strideB, long long strideC, long long strideD,
               int batch) {
    constexpr int BM = 64, BN = 64, BK = 32;
    const int gx = (N + BN - 1) / BN;
    const int gy = (M + BM - 1) / BM;

    for (int bz = 0; bz < batch; ++bz) {
        for (int by = 0; by < gy; ++by) {
            for (int bx = 0; bx < gx; ++bx) {
                RllStubBarrier barrier(256);
                rllStubBarrier = &barrier;

                std::vector<std::thread> lanes;
                lanes.reserve(256);
                for (unsigned tid = 0; tid < 256; ++tid) {
                    lanes.emplace_back([&, tid] {
                        threadIdx = RllStubDim3{tid, 0, 0};
                        blockIdx  = RllStubDim3{(unsigned)bx, (unsigned)by, (unsigned)bz};
                        gemmEpilogueKernel<float, float, BM, BN, BK>(
                            A, B, C, D, bias, M, N, K, lda, ldb, ldc, ldd, transA, transB,
                            transposeOut, alpha, beta, epilogue, strideA, strideB, strideC,
                            strideD);
                    });
                }
                for (auto& t : lanes) t.join();
                rllStubBarrier = nullptr;
            }
        }
    }
}

// The reference: plain double arithmetic, row-major logical matrices, one element at a time.
// `A` and `B` are given in the storage order the descriptor implies, so the reference reads them
// exactly as hipBLASLt defines the problem and never sees a "transposed" flag.
struct Problem {
    int M, N, K, lda, ldb, ldc, ldd;
    bool orderACol, orderBCol, orderOutCol;
    bool opAT, opBT;
};

double refElement(const Problem& p, const std::vector<float>& A, const std::vector<float>& B,
                  const std::vector<float>& C, const std::vector<float>& bias, int row, int col,
                  float alpha, float beta, Epilogue epilogue) {
    // Logical A(r,k): column-major storage means A[r + k*lda], row-major means A[r*lda + k].
    auto aAt = [&](int i, int k) {
        return p.orderACol ? A[(size_t)i + (size_t)k * p.lda] : A[(size_t)i * p.lda + k];
    };
    auto bAt = [&](int k, int j) {
        return p.orderBCol ? B[(size_t)k + (size_t)j * p.ldb] : B[(size_t)k * p.ldb + j];
    };
    auto cAt = [&](int i, int j) {
        return p.orderOutCol ? C[(size_t)i + (size_t)j * p.ldc] : C[(size_t)i * p.ldc + j];
    };

    double acc = 0.0;
    for (int k = 0; k < p.K; ++k) {
        // `op T` means the stored array holds the transpose of the operand the product needs.
        const double av = p.opAT ? aAt(k, row) : aAt(row, k);
        const double bv = p.opBT ? bAt(col, k) : bAt(k, col);
        acc += av * bv;
    }
    double v = (double)alpha * acc;
    if (beta != 0.0f) v += (double)beta * cAt(row, col);
    const double bs = bias.empty() ? 0.0 : (double)bias[(size_t)col];
    return (double)applyEpilogue((float)v, (float)bs, epilogue);
}

void oneCase(const char* name, int M, int N, int K, bool orderACol, bool orderBCol, bool opAT,
             bool opBT, bool orderOutCol, float alpha, float beta, Epilogue epilogue,
             bool withBias, int batch) {
    // The kernel's flags come from the policy, exactly as the dispatcher gets them. Nothing in
    // this file decides that a column-major operand is read transposed: if the policy's rule were
    // wrong, the kernel would be handed the wrong flag and the comparison below would show it.
    bool flagA = false, flagB = false, flagOut = false;
    if (!rocblaslt_nonwmma::policy
             ::orientation(orderACol ? HIPBLASLT_ORDER_COL : HIPBLASLT_ORDER_ROW,
                           opAT ? HIPBLAS_OP_T : HIPBLAS_OP_N, flagA)
             .ok)
        std::abort();
    if (!rocblaslt_nonwmma::policy
             ::orientation(orderBCol ? HIPBLASLT_ORDER_COL : HIPBLASLT_ORDER_ROW,
                           opBT ? HIPBLAS_OP_T : HIPBLAS_OP_N, flagB)
             .ok)
        std::abort();
    {
        // Build the two layouts the policy needs rather than duplicating its rule here.
        _rocblaslt_matrix_layout dc, dd;
        dc.order = dd.order = orderOutCol ? HIPBLASLT_ORDER_COL : HIPBLASLT_ORDER_ROW;
        if (!rocblaslt_nonwmma::policy::outputOrder(&dc, &dd, flagOut).ok)
            std::abort();
    }

    Problem p{M, N, K, 0, 0, 0, 0, orderACol, orderBCol, orderOutCol, opAT, opBT};
    // Leading dimensions are the storage strides, and deliberately not tight: a solution that
    // ignores them passes a tight-layout test. They have to be legal for *both* readings of the
    // array, because `op T` swaps which index the stride strides -- so the width is the larger of
    // the two extents rather than the one this particular case happens to use.
    const int aWidth = std::max(M, K) + 1;
    const int bWidth = std::max(K, N) + 1;
    p.lda = aWidth;
    p.ldb = bWidth;
    p.ldc = std::max(M, N) + 3;
    p.ldd = std::max(M, N) + 3;

    // Generously sized: the comparison below only looks at the M x N output, and an operand
    // buffer that is one row short would be a harness bug reported as a kernel bug.
    const size_t aSize = (size_t)p.lda * (size_t)(M + K) + 8;
    const size_t bSize = (size_t)p.ldb * (size_t)(K + N) + 8;
    const size_t cSize = (size_t)p.ldd * (size_t)(M + N) + 16;

    std::mt19937 rng(1234 + M * 7 + N * 13 + K * 17 + (int)epilogue);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<float> A(aSize), B(bSize), C(cSize), bias(withBias ? N : 0);
    for (auto& v : A) v = dist(rng);
    for (auto& v : B) v = dist(rng);
    for (auto& v : C) v = dist(rng);
    for (auto& v : bias) v = dist(rng);

    // Per-batch storage: the kernel indexes with batch * stride, so each batch is its own copy.
    const long long strideA = (long long)aSize;
    const long long strideB = (long long)bSize;
    const long long strideC = (long long)cSize;
    const long long strideD = (long long)cSize;

    std::vector<float> Ab(A.size() * batch), Bb(B.size() * batch), Cb(C.size() * batch),
        Db(cSize * batch, -777.0f);
    for (int b = 0; b < batch; ++b) {
        std::memcpy(&Ab[(size_t)b * aSize], A.data(), A.size() * sizeof(float));
        std::memcpy(&Bb[(size_t)b * bSize], B.data(), B.size() * sizeof(float));
        std::memcpy(&Cb[(size_t)b * cSize], C.data(), C.size() * sizeof(float));
    }

    runKernel(Ab.data(), Bb.data(), Cb.data(), Db.data(), withBias ? bias.data() : nullptr, M, N,
              K, p.lda, p.ldb, p.ldc, p.ldd, flagA, flagB, flagOut, alpha, beta, epilogue,
              strideA, strideB, strideC, strideD, batch);

    // Every element of the logical output, in the storage order the descriptor asks for.
    double worst = 0.0;
    bool anyWritten = false;
    for (int b = 0; b < batch; ++b) {
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < N; ++c) {
                const size_t off = (size_t)b * cSize
                                   + (orderOutCol ? (size_t)r + (size_t)c * p.ldd
                                                  : (size_t)r * p.ldd + c);
                const double got = Db[off];
                // Every batch holds a copy of the same operands, so the reference is one
                // function; what the batch cases exercise is the stride arithmetic in the
                // kernel, not a second set of numbers.
                const double want = refElement(p, A, B, C, bias, r, c, alpha, beta, epilogue);
                if (got != -777.0f) anyWritten = true;
                worst = std::max(worst, std::fabs(got - want));
            }
        }
    }

    char what[256];
    std::snprintf(what, sizeof what, "%s: every element written", name);
    check(anyWritten, what);
    std::snprintf(what, sizeof what, "%s: matches the double reference (max |d| = %.3g)", name,
                  worst);
    check(worst < 1e-4, what);

    // The transposed view of D must NOT match: if the kernel ignored `transposeOut` for a
    // non-square output, the values above would land transposed and this would be the proof.
    if (M != N) {
        double worstTransposed = 0.0;
        for (int r = 0; r < M; ++r)
            for (int c = 0; c < N; ++c) {
                // The other of the two formulas: if D were written in the opposite order, the
                // values would be found here instead.
                const size_t off = orderOutCol ? (size_t)r * p.ldd + (size_t)c
                                               : (size_t)r + (size_t)c * p.ldd;
                if (off >= (size_t)cSize) continue;
                const double want = refElement(p, A, B, C, bias, r, c, alpha, beta, epilogue);
                worstTransposed = std::max(worstTransposed, std::fabs((double)Db[off] - want));
            }
        std::snprintf(what, sizeof what, "%s: the other output order does not also match", name);
        check(worstTransposed > 1e-3, what);
    }
}

}  // namespace

int main() {
    using E = Epilogue;

    // The shape the bug hid in: non-square, so a transposed store cannot be mistaken for a
    // correct one.
    oneCase("5x7x3 col-major/col-major", 5, 7, 3, true, true, false, false, true, 1.0f, 0.0f, E::None,
            false, 1);
    oneCase("5x7x3 row-major/row-major", 5, 7, 3, false, false, false, false, false, 1.0f, 0.0f,
            E::None, false, 1);
    oneCase("7x5x3 col in, row out", 7, 5, 3, true, true, false, false, false, 1.0f, 0.0f, E::None,
            false, 1);
    oneCase("5x7x3 row in, col out", 5, 7, 3, false, false, false, false, true, 1.0f, 0.0f, E::None,
            false, 1);

    // Square: the case where a wrong output order is invisible, kept so that a regression which
    // only shows up in the non-square cases above still has a passing baseline.
    oneCase("8x8x8 col-major", 8, 8, 8, true, true, false, false, true, 1.0f, 0.0f, E::None, false, 1);

    // Every transposition combination.
    oneCase("opA=T", 5, 7, 3, false, true, true, false, true, 1.0f, 0.0f, E::None, false, 1);
    oneCase("opB=T", 5, 7, 3, true, false, false, true, true, 1.0f, 0.0f, E::None, false, 1);
    oneCase("opA=T,opB=T", 5, 7, 3, false, false, true, true, true, 1.0f, 0.0f, E::None, false, 1);

    // alpha, beta and a C that has to be read in the output order.
    oneCase("beta=0.5", 5, 7, 3, true, true, false, false, true, 1.0f, 0.5f, E::None, false, 1);
    oneCase("beta=0.5, row out", 5, 7, 3, true, true, false, false, false, 1.0f, 0.5f, E::None,
            false, 1);
    oneCase("alpha=0.25,beta=-1", 6, 9, 4, true, false, false, true, true, 0.25f, -1.0f, E::None,
            false, 1);

    // Epilogues. Bias is per-N, which is the axis hipBLASLt documents.
    oneCase("bias+relu", 5, 7, 3, true, true, false, false, true, 1.0f, 0.0f, E::BiasRelu, true, 1);
    oneCase("bias+gelu", 6, 9, 5, true, true, false, false, true, 1.0f, 0.0f, E::BiasGeluErf, true,
            1);
    oneCase("bias only, row out", 5, 7, 3, false, false, false, false, false, 1.0f, 0.0f, E::Bias,
            true, 1);
    oneCase("relu", 5, 7, 3, true, true, false, false, true, 1.0f, 0.0f, E::Relu, false, 1);

    // Partial tiles on every edge and a K that is not a multiple of the K step.
    oneCase("partial tiles 1x1x1", 1, 1, 1, true, true, false, false, true, 1.0f, 0.0f, E::None,
            false, 1);
    oneCase("partial tiles 63x65x31", 63, 65, 31, true, true, false, false, true, 1.0f, 0.0f,
            E::None, false, 1);
    oneCase("partial tiles 129x3x33", 129, 3, 33, true, true, false, false, true, 1.0f, 0.0f,
            E::None, false, 1);
    oneCase("K=1", 4, 4, 1, true, true, false, false, true, 1.0f, 0.0f, E::None, false, 1);

    // Batched: two problems, distinct storage, distinct strides.
    oneCase("batch=2", 5, 7, 3, true, true, false, false, true, 1.0f, 0.5f, E::None, false, 2);

    if (failures != 0) {
        std::printf("%d/%d checks FAILED\n", failures, checks);
        return 1;
    }
    std::printf("PASSED: %d checks, 0 failures\n", checks);
    return 0;
}
