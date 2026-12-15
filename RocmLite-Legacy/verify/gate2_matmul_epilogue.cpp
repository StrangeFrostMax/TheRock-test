// Gate 2: standalone hipBLASLt matmul + fused epilogue against a CPU reference.
//
// This is the gate that catches the failure mode a build cannot: a library that loads,
// launches, and returns the wrong numbers. It uses only the public hipBLASLt API, so it
// exercises the same path a framework does — epilogue selection through the matmul
// descriptor, not through our fallback's internals.
//
// Build:  hipcc -O2 -o gate2 gate2_matmul_epilogue.cpp -lhipblaslt -lhipblas
// Run:    ./gate2 [M N K]
//
// Tolerances: fp16 output compared against an fp64 CPU reference. hipBLASLt's epilogue
// GELU is the exact erf form, so the check is tight enough to fail if a tanh
// approximation is substituted (the defect the fallback kernel had before review).

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK_HIP(expr)                                                                       \
    do                                                                                        \
    {                                                                                         \
        hipError_t _e = (expr);                                                               \
        if(_e != hipSuccess)                                                                  \
        {                                                                                     \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__,   \
                         __LINE__);                                                            \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while(0)

#define CHECK_LT(expr)                                                                        \
    do                                                                                        \
    {                                                                                         \
        hipblasLtStatus_t _e = (expr);                                                         \
        if(_e != HIPBLASLT_STATUS_SUCCESS)                                                    \
        {                                                                                     \
            std::fprintf(stderr, "hipBLASLt error %d at %s:%d\n", int(_e), __FILE__, __LINE__); \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while(0)

static double gelu_exact(double x)
{
    return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0)));
}

int main(int argc, char** argv)
{
    const int M = (argc > 1) ? std::atoi(argv[1]) : 1024;
    const int N = (argc > 2) ? std::atoi(argv[2]) : 4096;
    const int K = (argc > 3) ? std::atoi(argv[3]) : 4096;
    const float alpha = 1.0f, beta = 0.0f;

    std::printf("gate2: M=%d N=%d K=%d fp16 in/out, f32 compute, EPILOGUE=GELU+BIAS\n", M, N, K);

    hipDeviceProp_t props{};
    CHECK_HIP(hipGetDeviceProperties(&props, 0));
    std::printf("gate2: device %s (%s), wavefront %d\n", props.name, props.gcnArchName,
                props.warpSize);

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<__half> hA(size_t(M) * K), hB(size_t(K) * N), hBias(N), hD(size_t(M) * N);
    std::vector<float>  fA(size_t(M) * K), fB(size_t(K) * N), fBias(N), fRef(size_t(M) * N);

    for(size_t i = 0; i < fA.size(); ++i)
    {
        fA[i] = dist(rng);
        hA[i] = __float2half_rn(fA[i]);
        fA[i] = __half2float(hA[i]);  // reference must see the values the GPU sees
    }
    for(size_t i = 0; i < fB.size(); ++i)
    {
        fB[i] = dist(rng);
        hB[i] = __float2half_rn(fB[i]);
        fB[i] = __half2float(hB[i]);
    }
    for(int i = 0; i < N; ++i)
    {
        fBias[i] = dist(rng) * 2.0f;
        hBias[i] = __float2half_rn(fBias[i]);
        fBias[i] = __half2float(hBias[i]);
    }

    // ---- CPU reference: D = gelu(alpha*A*B + beta*C + bias), fp64 accumulate
    for(int m = 0; m < M; ++m)
    {
        for(int n = 0; n < N; ++n)
        {
            double acc = 0.0;
            for(int k = 0; k < K; ++k)
                acc += double(fA[size_t(m) * K + k]) * double(fB[size_t(k) * N + n]);
            double v = double(alpha) * acc + double(fBias[n]);
            fRef[size_t(m) * N + n] = float(gelu_exact(v));
        }
    }

    __half *dA, *dB, *dBias, *dD;
    CHECK_HIP(hipMalloc(&dA, hA.size() * sizeof(__half)));
    CHECK_HIP(hipMalloc(&dB, hB.size() * sizeof(__half)));
    CHECK_HIP(hipMalloc(&dBias, hBias.size() * sizeof(__half)));
    CHECK_HIP(hipMalloc(&dD, hD.size() * sizeof(__half)));
    CHECK_HIP(hipMemcpy(dA, hA.data(), hA.size() * sizeof(__half), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dB, hB.data(), hB.size() * sizeof(__half), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dBias, hBias.data(), hBias.size() * sizeof(__half), hipMemcpyHostToDevice));

    hipblasLtHandle_t handle;
    CHECK_LT(hipblasLtCreate(&handle));

    hipblasLtMatmulDesc_t op;
    CHECK_LT(hipblasLtMatmulDescCreate(&op, HIPBLASLT_COMPUTE_F32, HIP_R_32F));
    hipblasOperation_t opN = HIPBLAS_OP_N, opT = HIPBLAS_OP_T;
    CHECK_LT(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
    CHECK_LT(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &opT, sizeof(opT)));
    hipblasLtEpilogue_t epi = HIPBLASLT_EPILOGUE_GELU_BIAS;
    CHECK_LT(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
    CHECK_LT(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &dBias,
                                             sizeof(dBias)));

    // A: MxK row-major. B is given transposed: NxK, so that op(B) is KxN.
    hipblasLtMatrixLayout_t la, lb, ld;
    CHECK_LT(hipblasLtMatrixLayoutCreate(&la, HIP_R_16F, M, K, K));
    CHECK_LT(hipblasLtMatrixLayoutCreate(&lb, HIP_R_16F, N, K, K));
    CHECK_LT(hipblasLtMatrixLayoutCreate(&ld, HIP_R_16F, M, N, N));

    std::vector<__half> hBt(size_t(K) * N);
    for(int k = 0; k < K; ++k)
        for(int n = 0; n < N; ++n)
            hBt[size_t(n) * K + k] = hB[size_t(k) * N + n];
    CHECK_HIP(hipMemcpy(dB, hBt.data(), hBt.size() * sizeof(__half), hipMemcpyHostToDevice));

    hipblasLtMatmulPreference_t pref;
    CHECK_LT(hipblasLtMatmulPreferenceCreate(&pref));
    size_t wsSize = 256ull << 20;
    void*  ws     = nullptr;
    CHECK_HIP(hipMalloc(&ws, wsSize));
    CHECK_LT(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                   &wsSize, sizeof(wsSize)));

    hipblasLtMatmulHeuristicResult_t heur{};
    int                              returned = 0;
    CHECK_LT(hipblasLtMatmulAlgoGetHeuristic(handle, op, la, lb, ld, ld, pref, 1, &heur,
                                             &returned));
    if(returned == 0)
    {
        std::fprintf(stderr,
                     "gate2: FAIL — no algorithm/heuristic for this problem on %s. That is the "
                     "condition the RocmLite-Legacy fallback exists to remove.\n",
                     props.gcnArchName);
        return 2;
    }

    CHECK_LT(hipblasLtMatmul(handle, op, &alpha, dA, la, dB, lb, &beta, nullptr, ld, dD, ld,
                             &heur.algo, ws, wsSize, nullptr));

    CHECK_HIP(hipMemcpy(hD.data(), dD, hD.size() * sizeof(__half), hipMemcpyDeviceToHost));

    double maxAbs = 0.0, sumAbs = 0.0;
    size_t worst = 0;
    for(size_t i = 0; i < fRef.size(); ++i)
    {
        const double got = double(__half2float(hD[i]));
        const double err = std::fabs(got - double(fRef[i]));
        sumAbs += err;
        if(err > maxAbs)
        {
            maxAbs = err;
            worst  = i;
        }
    }
    const double meanAbs = sumAbs / double(fRef.size());
    std::printf("gate2: max abs error %.6g (at %zu: ref %.6g), mean abs error %.6g\n", maxAbs,
                worst, double(fRef[worst]), meanAbs);

    // fp16 has ~1e-3 relative resolution; with K=4096 and |values| ~1, 1e-2 absolute is the
    // documented bar for this gate. A tanh-GELU substitution shows up well past it.
    const bool pass = maxAbs < 1e-2;

    hipFree(ws);
    hipblasLtMatmulPreferenceDestroy(pref);
    hipblasLtMatrixLayoutDestroy(la);
    hipblasLtMatrixLayoutDestroy(lb);
    hipblasLtMatrixLayoutDestroy(ld);
    hipblasLtMatmulDescDestroy(op);
    hipblasLtDestroy(handle);
    hipFree(dA);
    hipFree(dB);
    hipFree(dBias);
    hipFree(dD);

    std::printf("gate2: %s (threshold 1e-2)\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
