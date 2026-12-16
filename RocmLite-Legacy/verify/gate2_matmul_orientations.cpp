// Gate 2 numeric hipBLASLt matmul check across all four orientations and the
// four gfx1031 VALU types (HHS, HSS, SSS, BBS), with an independent double
// reference on column-major layouts.
//
// Build (ROCm 10.4 SDK + patched hipBLASLt, gfx1031):
//   clang++.exe -x hip --offload-arch=gfx1031 -O2 --rocm-path=C:/Rocm10 \
//     --rocm-device-lib-path=C:/Rocm10/lib/llvm/amdgcn/bitcode \
//     -I <hipblaslt>/library/include -I <build>/library/include \
//     -o gate2_matmul_orientations.exe gate2_matmul_orientations.cpp \
//     -L <build> -lhipblaslt -L C:/Rocm10/lib -lamdhip64
// Run with HIPBLASLT_TENSILE_LIBPATH=<devlib>/library/gfx1031 and ROCm DLLs
// next to the exe. Expected: 80 numeric tests PASS, "OVERALL: PASS".

#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK_HIP(expr) do { hipError_t _e = (expr); if(_e != hipSuccess) { std::fprintf(stderr,"HIP err %s line %d\n", hipGetErrorString(_e), __LINE__); std::exit(1); } } while(0)
#define CHECK_LT(expr) do { hipblasStatus_t _e = (expr); if(_e != HIPBLAS_STATUS_SUCCESS) { std::fprintf(stderr,"LT err %d line %d\n", int(_e), __LINE__); std::exit(1); } } while(0)

template <typename T> float toF(T v);
template <> float toF<__half>(__half v) { return __half2float(v); }
template <> float toF<float>(float v) { return v; }
template <> float toF<hip_bfloat16>(hip_bfloat16 v) { return float(v); }
template <typename T> T fromF(float v);
template <> __half fromF<__half>(float v) { return __float2half_rn(v); }
template <> float fromF<float>(float v) { return v; }
template <> hip_bfloat16 fromF<hip_bfloat16>(float v) { return hip_bfloat16(v); }

template <typename In, typename Out>
int run(const char* name, hipblasLtHandle_t h, int M, int N, int K,
        hipblasOperation_t ta, hipblasOperation_t tb)
{
    // Column-major storage.
    // op(A) is MxK: layout rows/cols = (M,K) if N else (K,M); ld = rows.
    int rowsA = (ta == HIPBLAS_OP_N) ? M : K;
    int colsA = (ta == HIPBLAS_OP_N) ? K : M;
    int rowsB = (tb == HIPBLAS_OP_N) ? K : N;
    int colsB = (tb == HIPBLAS_OP_N) ? N : K;
    int ldA = rowsA, ldB = rowsB, ldC = M;

    std::mt19937 rng(7919u + M*31 + N*17 + K*7 + int(ta)*3 + int(tb)*5);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<In> hA(size_t(ldA)*colsA), hB(size_t(ldB)*colsB);
    std::vector<Out> hC(size_t(M)*N), hD(size_t(M)*N);
    std::vector<float> A(size_t(M)*K), B(size_t(K)*N), ref(size_t(M)*N);
    for (int k = 0; k < K; ++k)
        for (int m = 0; m < M; ++m) {
            int r = (ta == HIPBLAS_OP_N) ? m : k;
            int c = (ta == HIPBLAS_OP_N) ? k : m;
            hA[size_t(c)*ldA + r] = fromF<In>(dist(rng));
            A[size_t(m)*K + k] = toF(hA[size_t(c)*ldA + r]);
        }
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) {
            int r = (tb == HIPBLAS_OP_N) ? k : n;
            int c = (tb == HIPBLAS_OP_N) ? n : k;
            hB[size_t(c)*ldB + r] = fromF<In>(dist(rng));
            B[size_t(k)*N + n] = toF(hB[size_t(c)*ldB + r]);
        }
    for (auto& x : hC) x = fromF<Out>(0.f);
    for (int n = 0; n < N; ++n)
        for (int m = 0; m < M; ++m) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += double(A[size_t(m)*K + k]) * double(B[size_t(k)*N + n]);
            ref[size_t(n)*M + m] = float(acc);
        }

    hipDataType tIn = std::is_same<In,__half>::value ? HIP_R_16F : std::is_same<In,hip_bfloat16>::value ? HIP_R_16BF : HIP_R_32F;
    hipDataType tOut = std::is_same<Out,__half>::value ? HIP_R_16F : std::is_same<Out,hip_bfloat16>::value ? HIP_R_16BF : HIP_R_32F;
    In *dA, *dB; Out *dC, *dD;
    CHECK_HIP(hipMalloc(&dA, hA.size()*sizeof(In)));
    CHECK_HIP(hipMalloc(&dB, hB.size()*sizeof(In)));
    CHECK_HIP(hipMalloc(&dC, hC.size()*sizeof(Out)));
    CHECK_HIP(hipMalloc(&dD, hD.size()*sizeof(Out)));
    CHECK_HIP(hipMemcpy(dA, hA.data(), hA.size()*sizeof(In), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dB, hB.data(), hB.size()*sizeof(In), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dC, hC.data(), hC.size()*sizeof(Out), hipMemcpyHostToDevice));

    hipblasLtMatmulDesc_t op;
    CHECK_LT(hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    CHECK_LT(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    CHECK_LT(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    hipblasLtEpilogue_t epi = HIPBLASLT_EPILOGUE_DEFAULT;
    CHECK_LT(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
    hipblasLtMatrixLayout_t la, lb, lc, ld;
    CHECK_LT(hipblasLtMatrixLayoutCreate(&la, tIn, rowsA, colsA, ldA));
    CHECK_LT(hipblasLtMatrixLayoutCreate(&lb, tIn, rowsB, colsB, ldB));
    CHECK_LT(hipblasLtMatrixLayoutCreate(&lc, tOut, M, N, ldC));
    CHECK_LT(hipblasLtMatrixLayoutCreate(&ld, tOut, M, N, ldC));
    hipblasLtMatmulPreference_t pref;
    CHECK_LT(hipblasLtMatmulPreferenceCreate(&pref));
    size_t ws = 64ull<<20; void* w = nullptr;
    CHECK_HIP(hipMalloc(&w, ws));
    CHECK_LT(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
    hipblasLtMatmulHeuristicResult_t hr{};
    int ret = 0;
    CHECK_LT(hipblasLtMatmulAlgoGetHeuristic(h, op, la, lb, lc, ld, pref, 1, &hr, &ret));
    if (!ret) {
        std::printf("%-28s %dx%dx%d %c%c: NO HEURISTIC\n", name, M, N, K,
                    ta == HIPBLAS_OP_N ? 'N' : 'T', tb == HIPBLAS_OP_N ? 'N' : 'T');
        return 2;
    }
    float alpha = 1.f, beta = 0.f;
    CHECK_LT(hipblasLtMatmul(h, op, &alpha, dA, la, dB, lb, &beta, dC, lc, dD, ld,
                             &hr.algo, w, ws, nullptr));
    CHECK_HIP(hipMemcpy(hD.data(), dD, hD.size()*sizeof(Out), hipMemcpyDeviceToHost));

    double maxAbs = 0.0, sumAbs = 0.0;
    size_t worst = 0;
    for (size_t i = 0; i < hD.size(); ++i) {
        double got = toF(hD[i]);
        double err = std::fabs(got - double(ref[i]));
        sumAbs += err;
        if (err > maxAbs) { maxAbs = err; worst = i; }
    }
    // Tolerance by output storage type.
    double tol = std::is_same<Out,__half>::value ? 1.0e-2 :
                 std::is_same<Out,hip_bfloat16>::value ? 2.0e-2 : 5.0e-4;
    bool pass = maxAbs <= tol;
    std::printf("%-28s %dx%dx%d %c%c: maxAbs=%.6g meanAbs=%.6g ref[%zu]=%.6g %s\n",
                name, M, N, K, ta == HIPBLAS_OP_N ? 'N' : 'T', tb == HIPBLAS_OP_N ? 'N' : 'T',
                maxAbs, sumAbs / double(hD.size()), worst, double(ref[worst]), pass ? "PASS" : "FAIL");

    hipblasLtMatmulPreferenceDestroy(pref);
    hipblasLtMatrixLayoutDestroy(la); hipblasLtMatrixLayoutDestroy(lb);
    hipblasLtMatrixLayoutDestroy(lc); hipblasLtMatrixLayoutDestroy(ld);
    hipblasLtMatmulDescDestroy(op);
    hipFree(dA); hipFree(dB); hipFree(dC); hipFree(dD); hipFree(w);
    return pass ? 0 : 1;
}

int main(int argc, char** argv)
{
    hipblasLtHandle_t h;
    CHECK_LT(hipblasLtCreate(&h));
    int rc = 0;
    struct Shape { int M, N, K; };
    const Shape shapes[] = { {64,64,64}, {128,128,128}, {96,160,72}, {256,64,96}, {33,47,80} };
    const char* typeNames[4] = { "HHS (f16->f16 f32acc)", "HSS (f16->f32)", "SSS (f32->f32)", "BBS (bf16->bf16)" };
    for (const auto& s : shapes) {
        for (int ta = 0; ta < 2; ++ta) {
            for (int tb = 0; tb < 2; ++tb) {
                hipblasOperation_t oa = ta ? HIPBLAS_OP_T : HIPBLAS_OP_N;
                hipblasOperation_t ob = tb ? HIPBLAS_OP_T : HIPBLAS_OP_N;
                rc |= run<__half,__half>(typeNames[0], h, s.M, s.N, s.K, oa, ob);
                rc |= run<__half,float>(typeNames[1], h, s.M, s.N, s.K, oa, ob);
                rc |= run<float,float>(typeNames[2], h, s.M, s.N, s.K, oa, ob);
                rc |= run<hip_bfloat16,hip_bfloat16>(typeNames[3], h, s.M, s.N, s.K, oa, ob);
            }
        }
    }
    hipblasLtDestroy(h);
    std::printf("OVERALL: %s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
}
