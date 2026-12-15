// Build and run the dispatcher itself -- the translation unit that could not be compiled at all.
//
// `runtime/non_wmma_dispatch.cpp` needs the library's own headers and the HIP runtime, so in every
// earlier round it was reviewed by eye and marked `[needs-runtime]`. It now compiles here against
// two stand-ins -- `tests/rocblaslt_stub` for the descriptor ABI (generated from the pinned
// sources) and `tests/hip_stub` for the runtime -- with `RLL_NONWMMA_LAUNCH_HOST_CHECK`, which
// turns the launch into a plain call so the argument list is checked against each kernel's own
// signature.
//
// It also *runs*: the dispatcher's reject paths, its counters, and -- with the stub told to report
// a gfx1031 -- one real problem end to end, small enough that a single lane is the whole tile.
// That is what makes "the fallback launches the right kernel with the right flags and produces the
// right number" a checked claim rather than a described one.
//
// What this still does not prove: that hipcc accepts these files, and that a GPU computes what the
// host run computes. Gate 0 is the step that closes the first; nothing here closes the second.
//
//   build: g++ -std=c++17 -O2 -D__HIPCC__ -DRLL_NONWMMA_LAUNCH_HOST_CHECK
//          -I tests/hip_stub -I tests/rocblaslt_stub -I runtime
//          tests/dispatch_check.cpp runtime/non_wmma_dispatch.cpp -o dispatch_check -pthread

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "non_wmma_dispatch.hpp"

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

using rocblaslt_nonwmma::stats;
using rocblaslt_nonwmma::tryDispatch;

// One descriptor set for a small problem, with every knob the dispatcher reads.
struct Case {
    hipblasLtOrder_t orderA = HIPBLASLT_ORDER_COL;
    hipblasLtOrder_t orderB = HIPBLASLT_ORDER_COL;
    hipblasLtOrder_t orderC = HIPBLASLT_ORDER_COL;
    hipblasLtOrder_t orderD = HIPBLASLT_ORDER_COL;
    hipblasOperation_t opA = HIPBLAS_OP_N;
    hipblasOperation_t opB = HIPBLAS_OP_N;
    rocblaslt_epilogue epilogue = ROCBLASLT_EPILOGUE_DEFAULT;
    hipblasLtBatchMode_t batchMode = HIPBLASLT_BATCH_MODE_STRIDED;
    int32_t batchCount = 1;
    int64_t batchOffset = 0;
};

struct Buffers {
    // The handle is opaque and never dereferenced, but the dispatcher refuses a null one on
    // principle (a null handle is a caller bug), so the test points at a real object.
    _rocblaslt_handle_stub handleStorage;
    rocblaslt_handle       handle = &handleStorage;
    _rocblaslt_matrix_layout matA, matB, matC, matD;
    _rocblaslt_matmul_desc desc;

    // Row and column stored operands: index(i, k) is up to the caller.
    std::vector<float> A, B, C, D;
    std::vector<int8_t> A8, B8;
    std::vector<int> C32, D32;
    float   alpha = 1.0f, beta = 0.0f;
    int32_t alphaI = 1, betaI = 0;   // int8 problems scale by int32, not float
    bool    nullC = false;
};

bool run(const Case& c, Buffers& b, int64_t m, int64_t n, int64_t k, int64_t lda, int64_t ldb,
         int64_t ldc, int64_t ldd, hipDataType ta, hipDataType tb, hipDataType tc, hipDataType td) {
    b.matA.order = c.orderA;
    b.matB.order = c.orderB;
    b.matC.order = c.orderC;
    b.matD.order = c.orderD;
    b.matD.batch_mode = c.batchMode;
    b.matD.batch_count = c.batchCount;
    b.matD.batch_offset = c.batchOffset;
    b.desc.op_A = c.opA;
    b.desc.op_B = c.opB;
    b.desc.epilogue = c.epilogue;

    const void* A = ta == HIP_R_8I ? (const void*)b.A8.data() : (const void*)b.A.data();
    const void* B = tb == HIP_R_8I ? (const void*)b.B8.data() : (const void*)b.B.data();
    const void* C = b.nullC ? nullptr
                            : (tc == HIP_R_32I ? (const void*)b.C32.data() : (const void*)b.C.data());
    const void* alpha = ta == HIP_R_8I ? (const void*)&b.alphaI : (const void*)&b.alpha;
    const void* beta = ta == HIP_R_8I ? (const void*)&b.betaI : (const void*)&b.beta;
    void* D = td == HIP_R_32I ? (void*)b.D32.data() : (void*)b.D.data();

    return tryDispatch(b.handle, &b.desc, A, B, C, D, &b.matA, &b.matB, &b.matC, &b.matD,
                       alpha, beta, m, n, k, lda, ldb, ldc, ldd, 0, 0, 0, 0, ta, tb, tc, td,
                       HIP_R_32F, c.epilogue, nullptr);
}

double ref1x1(const std::vector<float>& A, const std::vector<float>& B, int K, int lda, int ldb,
              bool colA, bool colB, float alpha, float beta, float c0) {
    // The two storage formulas hipBLASLt defines, written out: A(i,k) is i + k*lda in
    // column-major and i*lda + k in row-major, and B(k,j) likewise with ldb.
    auto aAt = [&](int i, int k) {
        return colA ? A[(size_t)i + (size_t)k * lda] : A[(size_t)i * lda + k];
    };
    auto bAt = [&](int k, int j) {
        return colB ? B[(size_t)k + (size_t)j * ldb] : B[(size_t)k * ldb + j];
    };
    double acc = 0.0;
    for (int k = 0; k < K; ++k) acc += aAt(0, k) * bAt(k, 0);
    return alpha * acc + beta * c0;
}

// --------------------------------------------------------------------------------- the checks

void check_no_device_is_refused() {
    // With no device reported, every runtime query fails and the dispatcher must decline rather
    // than launch into nothing. This is the state of the machine the tests run on.
    rllStubGcnArchName() = "";
    rocblaslt_nonwmma::forgetArchCache();
    Buffers b;
    b.A.assign(8, 1.0f);
    b.B.assign(8, 1.0f);
    b.C.assign(8, 0.0f);
    b.D.assign(8, -1.0f);
    Case c;
    const unsigned long long before = stats().rejected;
    check(!run(c, b, 1, 1, 3, 1, 1, 1, 1, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F),
          "no device: the fallback declines");
    check(stats().rejected == before + 1, "no device: the rejection is counted");
    check(b.D[0] == -1.0f, "no device: nothing was written");
}

void check_one_problem_end_to_end(bool colA, bool colB, bool colOut) {
    rllStubGcnArchName() = "gfx1031";
    rocblaslt_nonwmma::forgetArchCache();
    rocblaslt_nonwmma::resetStats();

    const int K = 3;
    // Tight, legal strides for a 1xK-by-Kx1 product: the leading dimension only has to be at least
    // the extent it strides. A row-major A has one row of K, so lda >= K; a row-major B has one
    // column, so ldb >= 1. Getting these wrong moves the element the kernel reads, which is why
    // every operand sets its own.
    const int lda = colA ? 1 : K;
    const int ldb = colB ? K : 1;
    const int ldc = colOut ? 1 : 1;
    const size_t nA = (size_t)lda * (size_t)(colA ? K : 1) + 8;
    const size_t nB = (size_t)ldb * (size_t)(colB ? 1 : K) + 8;

    Buffers b;
    b.A.assign(nA, 0.0f);
    b.B.assign(nB, 0.0f);
    b.C.assign(2, 0.0f);
    b.D.assign(2, -1.0f);
    // A(0,k) and B(k,0): the only elements a 1x1 problem touches.
    for (int k = 0; k < K; ++k) {
        const float av = 0.5f + (float)k, bv = 1.0f - 0.25f * (float)k;
        // With these strides the element at the origin of either order is at index k: a
        // column-major A(0,k) is 0 + k*1, a row-major one is 0*K + k; a column-major B(k,0) is
        // k + 0*K, a row-major one is k*1 + 0.
        b.A[(size_t)k] = av;
        b.B[(size_t)k] = bv;
    }
    b.C[0] = 2.0f;
    b.alpha = 1.0f;
    b.beta = 0.0f;

    Case c;
    c.orderA = colA ? HIPBLASLT_ORDER_COL : HIPBLASLT_ORDER_ROW;
    c.orderB = colB ? HIPBLASLT_ORDER_COL : HIPBLASLT_ORDER_ROW;
    c.orderC = c.orderD = colOut ? HIPBLASLT_ORDER_COL : HIPBLASLT_ORDER_ROW;

    const bool launched = run(c, b, 1, 1, K, lda, ldb, ldc, ldc, HIP_R_32F, HIP_R_32F, HIP_R_32F,
                              HIP_R_32F);
    char what[160];
    std::snprintf(what, sizeof what, "1x1x%d (A %s, B %s, out %s): dispatched", K,
                  colA ? "col" : "row", colB ? "col" : "row", colOut ? "col" : "row");
    check(launched, what);
    check(stats().dispatched == 1, "the launch is counted");

    const double want = ref1x1(b.A, b.B, K, lda, ldb, colA, colB, 1.0f, 0.0f, b.C[0]);
    std::snprintf(what, sizeof what, "1x1x%d (%s/%s/%s): the number is right (got %.9g, want %.9g)",
                  K, colA ? "col" : "row", colB ? "col" : "row", colOut ? "col" : "row", b.D[0],
                  want);
    check(std::fabs((double)b.D[0] - want) < 1e-6, what);
}

void check_epilogue_is_honoured() {
    rllStubGcnArchName() = "gfx1031";
    rocblaslt_nonwmma::forgetArchCache();
    rocblaslt_nonwmma::resetStats();
    Buffers b;
    b.A.assign(4, 1.0f);
    b.B.assign(4, 1.0f);
    b.C.assign(4, 0.0f);
    b.D.assign(4, -1.0f);
    std::vector<float> bias{3.0f, 0.0f, 0.0f, 0.0f};
    b.desc.bias = bias.data();

    Case c;
    c.epilogue = ROCBLASLT_EPILOGUE_BIAS;
    check(run(c, b, 1, 1, 3, 1, 1, 1, 1, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F),
          "bias epilogue: dispatched");
    // A(0,k)=1 * B(k,0)=1 summed over 3 -> 3, plus bias[0]=3.
    check(std::fabs(b.D[0] - 6.0f) < 1e-6, "bias epilogue: bias is added on the N axis");

    rocblaslt_nonwmma::resetStats();
    b.D.assign(4, -1.0f);
    c.epilogue = ROCBLASLT_EPILOGUE_CLAMP_EXT;
    check(!run(c, b, 1, 1, 3, 1, 1, 1, 1, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F),
          "clamp epilogue: declined");
    check(b.D[0] == -1.0f, "clamp epilogue: nothing written");

    rocblaslt_nonwmma::resetStats();
    c.epilogue = ROCBLASLT_EPILOGUE_RELU;
    b.D.assign(4, -1.0f);
    b.A.assign(4, -1.0f);  // negative product -> relu clamps to zero
    b.B.assign(4, 1.0f);
    check(run(c, b, 1, 1, 3, 1, 1, 1, 1, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F),
          "relu epilogue: dispatched");
    check(b.D[0] == 0.0f, "relu epilogue: a negative result is clamped");
}

void check_layout_refusals() {
    rllStubGcnArchName() = "gfx1031";
    rocblaslt_nonwmma::forgetArchCache();
    Buffers b;
    b.A.assign(8, 1.0f);
    b.B.assign(8, 1.0f);
    b.C.assign(8, 0.0f);
    b.D.assign(8, -1.0f);

    Case c;
    c.orderA = HIPBLASLT_ORDER_COL16_4R32;
    check(!run(c, b, 1, 1, 3, 1, 1, 1, 1, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F),
          "a tiled A order is declined");

    c = Case{};
    c.orderD = HIPBLASLT_ORDER_COL16_4R8;
    check(!run(c, b, 1, 1, 3, 1, 1, 1, 1, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F),
          "a tiled D order is declined");

    c = Case{};
    c.orderC = HIPBLASLT_ORDER_ROW;
    check(!run(c, b, 1, 1, 3, 1, 1, 1, 1, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F),
          "C and D in different orders is declined");

    c = Case{};
    c.opA = HIPBLAS_OP_C;
    check(!run(c, b, 1, 1, 3, 1, 1, 1, 1, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F),
          "conjugate transpose is declined");

    c = Case{};
    c.batchMode = HIPBLASLT_BATCH_MODE_GROUPED;
    check(!run(c, b, 1, 1, 3, 1, 1, 1, 1, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F),
          "grouped batching is declined");

    c = Case{};
    c.batchOffset = 16;
    check(!run(c, b, 1, 1, 3, 1, 1, 1, 1, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F),
          "a batch offset is declined");
}

void check_int8_end_to_end() {
    rllStubGcnArchName() = "gfx1031";
    rocblaslt_nonwmma::forgetArchCache();
    rocblaslt_nonwmma::resetStats();

    // K must be a multiple of 4 for the dot4 path; 1x1x4 with A(0,k) = 1 and B(k,0) = k+1.
    const int K = 4;
    Buffers b;
    b.A8.assign(K + 2, 0);
    b.B8.assign(K + 2, 0);
    b.C32.assign(2, 0);
    b.D32.assign(2, -1);
    for (int k = 0; k < K; ++k) {
        b.A8[(size_t)k] = 1;
        b.B8[(size_t)k] = (int8_t)(k + 1);
    }

    Case c;
    check(run(c, b, 1, 1, K, 1, 1, 1, 1, HIP_R_8I, HIP_R_8I, HIP_R_32I, HIP_R_32I),
          "int8 1x1x4: dispatched");
    check(b.D32[0] == 10, "int8 1x1x4: 1+2+3+4");

    rocblaslt_nonwmma::resetStats();
    b.D32.assign(2, -1);
    check(!run(c, b, 1, 1, 6, 1, 1, 1, 1, HIP_R_8I, HIP_R_8I, HIP_R_32I, HIP_R_32I),
          "int8 with K not a multiple of 4 is declined");
    check(b.D32[0] == -1, "and nothing is written");
}

void check_scalar_rules() {
    rllStubGcnArchName() = "gfx1031";
    rocblaslt_nonwmma::forgetArchCache();
    Buffers b;
    b.A.assign(8, 1.0f);
    b.B.assign(8, 1.0f);
    b.C.assign(8, 0.0f);
    b.D.assign(8, -1.0f);

    Case c;
    b.beta = 0.5f;  // beta != 0 with a C present is fine; with a null C it is a caller error
    check(run(c, b, 1, 1, 3, 1, 1, 1, 1, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F),
          "beta with a C is dispatched");

    b.nullC = true;
    check(!run(c, b, 1, 1, 3, 1, 1, 1, 1, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F),
          "beta != 0 with no C (a null pointer) is declined");

    b.beta = 0.0f;
    check(run(c, b, 1, 1, 3, 1, 1, 1, 1, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F),
          "beta == 0 with a null C is dispatched");
    b.nullC = false;
    check(std::fabs(b.D[0] - 3.0f) < 1e-6, "and alpha * A.B is the whole answer");

    // Mixed dtypes are declined rather than promoted.
    check(!run(c, b, 1, 1, 3, 1, 1, 1, 1, HIP_R_32F, HIP_R_16F, HIP_R_32F, HIP_R_32F),
          "mixed A/B dtypes are declined");
}

void check_arch_classification() {
    // The dispatcher classifies by `gcnArchName`. Both of our cards must be admitted, and a target
    // with matrix cores must not be (it gets Tensile's own path, and the fallback is not a
    // replacement for it).
    for (const char* arch : {"gfx1031", "gfx1030", "gfx803", "gfx900", "gfx906"}) {
        rllStubGcnArchName() = arch;
        rocblaslt_nonwmma::forgetArchCache();
        Buffers b;
        b.A.assign(8, 1.0f);
        b.B.assign(8, 1.0f);
        b.C.assign(8, 0.0f);
        b.D.assign(8, -1.0f);
        Case c;
        char what[128];
        std::snprintf(what, sizeof what, "%s is a legacy VALU target", arch);
        check(run(c, b, 1, 1, 3, 1, 1, 1, 1, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F), what);
    }
    for (const char* arch : {"gfx1100", "gfx942", "gfx90a"}) {
        rllStubGcnArchName() = arch;
        rocblaslt_nonwmma::forgetArchCache();
        Buffers b;
        b.A.assign(8, 1.0f);
        b.B.assign(8, 1.0f);
        b.C.assign(8, 0.0f);
        b.D.assign(8, -1.0f);
        Case c;
        char what[128];
        std::snprintf(what, sizeof what, "%s is not served by the fallback", arch);
        check(!run(c, b, 1, 1, 3, 1, 1, 1, 1, HIP_R_32F, HIP_R_32F, HIP_R_32F, HIP_R_32F), what);
    }
    rllStubGcnArchName() = "";
    rocblaslt_nonwmma::forgetArchCache();
}

}  // namespace

int main() {
    check_no_device_is_refused();
    for (bool colA : {false, true})
        for (bool colB : {false, true})
            for (bool colOut : {false, true})
                check_one_problem_end_to_end(colA, colB, colOut);
    check_epilogue_is_honoured();
    check_layout_refusals();
    check_int8_end_to_end();
    check_scalar_rules();
    check_arch_classification();

    if (failures != 0) {
        std::printf("%d/%d checks FAILED\n", failures, checks);
        return 1;
    }
    std::printf("PASSED: %d checks, 0 failures\n", checks);
    return 0;
}
