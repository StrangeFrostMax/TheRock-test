#include "rocmlite-hipblaslt.hpp"
#include "rocmlite-kernels.h"

#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

#ifndef RL_HIPBLASLT_TENSILE_LIBPATH
#define RL_HIPBLASLT_TENSILE_LIBPATH "C:/Users/rr/Desktop/hipblaslt-rocmlite-devlib/gfx1031/library/gfx1031"
#endif

namespace {

// Function pointers into the patched hipblaslt.dll we built (TensileLite
// gfx1031 host + generated device library). It is loaded dynamically so
// HIPBLASLT_TENSILE_LIBPATH is set before the DLL's static initializers read
// it, and so only our patched DLLs are used (never the system hipBLASLt).
typedef hipblasStatus_t (*PFN_hipblasLtCreate)(hipblasLtHandle_t *);
typedef hipblasStatus_t (*PFN_hipblasLtDestroy)(const hipblasLtHandle_t);
typedef hipblasStatus_t (*PFN_hipblasLtMatmulDescCreate)(hipblasLtMatmulDesc_t *, hipblasComputeType_t, hipDataType);
typedef hipblasStatus_t (*PFN_hipblasLtMatmulDescDestroy)(hipblasLtMatmulDesc_t);
typedef hipblasStatus_t (*PFN_hipblasLtMatmulDescSetAttribute)(hipblasLtMatmulDesc_t, hipblasLtMatmulDescAttributes_t, const void *, size_t);
typedef hipblasStatus_t (*PFN_hipblasLtMatrixLayoutCreate)(hipblasLtMatrixLayout_t *, hipDataType, uint64_t, uint64_t, int64_t);
typedef hipblasStatus_t (*PFN_hipblasLtMatrixLayoutDestroy)(hipblasLtMatrixLayout_t);
typedef hipblasStatus_t (*PFN_hipblasLtMatmulPreferenceCreate)(hipblasLtMatmulPreference_t *);
typedef hipblasStatus_t (*PFN_hipblasLtMatmulPreferenceDestroy)(hipblasLtMatmulPreference_t);
typedef hipblasStatus_t (*PFN_hipblasLtMatmulPreferenceSetAttribute)(hipblasLtMatmulPreference_t, hipblasLtMatmulPreferenceAttributes_t, const void *, size_t);
typedef hipblasStatus_t (*PFN_hipblasLtMatmulAlgoGetHeuristic)(hipblasLtHandle_t, hipblasLtMatmulDesc_t, hipblasLtMatrixLayout_t, hipblasLtMatrixLayout_t, hipblasLtMatrixLayout_t, hipblasLtMatrixLayout_t, hipblasLtMatmulPreference_t, int, hipblasLtMatmulHeuristicResult_t *, int *);
typedef hipblasStatus_t (*PFN_hipblasLtMatmul)(hipblasLtHandle_t, hipblasLtMatmulDesc_t, const void *, const void *, hipblasLtMatrixLayout_t, const void *, hipblasLtMatrixLayout_t, const void *, const void *, hipblasLtMatrixLayout_t, void *, hipblasLtMatrixLayout_t, const hipblasLtMatmulAlgo_t *, void *, size_t, hipStream_t);

struct rl_lt_entry {
    int in_type;   // 0 = F16, 1 = F32
    int out_f16;   // 0 = F32, 1 = F16
    int M, N, K;
    hipblasLtMatmulDesc_t op;
    hipblasLtMatrixLayout_t la, lb, lc, ld;
    hipblasLtMatmulPreference_t pref;
    hipblasLtMatmulHeuristicResult_t hr;
    size_t ws_bytes;
    bool valid;
};

std::string rl_lt_module_dir() {
#if defined(_WIN32)
    HMODULE hm = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                           GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&rl_lt_module_dir), &hm) == 0) {
        return std::string();
    }
    wchar_t buf[MAX_PATH];
    const DWORD n = GetModuleFileNameW(hm, buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) {
        return std::string();
    }
    std::wstring w(buf, n);
    const size_t slash = w.find_last_of(L"\\/");
    if (slash == std::wstring::npos) {
        return std::string();
    }
    w.resize(slash);
    char out[MAX_PATH * 2];
    const int len = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int) w.size(), out, sizeof(out), nullptr, nullptr);
    return len > 0 ? std::string(out, len) : std::string();
#else
    Dl_info info;
    if (dladdr(reinterpret_cast<void *>(&rl_lt_module_dir), &info) == 0 || info.dli_fname == nullptr) {
        return std::string();
    }
    std::string p(info.dli_fname);
    const size_t slash = p.find_last_of('/');
    return slash == std::string::npos ? std::string() : p.substr(0, slash);
#endif
}

void * rl_lt_load_library(const std::string & dir) {
#if defined(_WIN32)
    // Preload tensilelite-host.dll from our directory so the hipblaslt.dll
    // dependency resolves to our patched copy, never a system one.
    const char * env_host = std::getenv("GGML_ROCMLITE_TENSILELITE_HOST_DLL");
    std::string host_path = env_host ? std::string(env_host) : (dir + "/tensilelite-host.dll");
    if (dir.empty()) {
        host_path = env_host ? std::string(env_host) : std::string("tensilelite-host.dll");
    }
    std::wstring whost(host_path.begin(), host_path.end());
    HMODULE hhost = LoadLibraryExW(whost.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!hhost) {
        std::fprintf(stderr, "ggml-rocmlite: failed to load patched tensilelite-host.dll (%s, error %lu)\n",
                     host_path.c_str(), (unsigned long) GetLastError());
    }
    const char * env_dll = std::getenv("GGML_ROCMLITE_HIPBLASLT_DLL");
    std::string dll_path = env_dll ? std::string(env_dll) : (dir.empty() ? std::string("hipblaslt.dll") : dir + "/hipblaslt.dll");
    std::wstring wdll(dll_path.begin(), dll_path.end());
    HMODULE hm = LoadLibraryExW(wdll.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!hm) {
        std::fprintf(stderr, "ggml-rocmlite: failed to load patched hipblaslt.dll (%s, error %lu)\n",
                     dll_path.c_str(), (unsigned long) GetLastError());
        return nullptr;
    }
    std::fprintf(stderr, "ggml-rocmlite: loaded hipBLASLt from %s\n", dll_path.c_str());
    return reinterpret_cast<void *>(hm);
#else
    const char * env_dll = std::getenv("GGML_ROCMLITE_HIPBLASLT_DLL");
    std::string dll_path = env_dll ? std::string(env_dll) : (dir.empty() ? std::string("libhipblaslt.so") : dir + "/libhipblaslt.so");
    void * hm = dlopen(dll_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!hm) {
        std::fprintf(stderr, "ggml-rocmlite: failed to load patched hipblaslt (%s): %s\n", dll_path.c_str(), dlerror());
        return nullptr;
    }
    std::fprintf(stderr, "ggml-rocmlite: loaded hipBLASLt from %s\n", dll_path.c_str());
    return hm;
#endif
}

template <typename T>
bool rl_lt_sym(void * lib, const char * name, T & fn) {
#if defined(_WIN32)
    fn = reinterpret_cast<T>(reinterpret_cast<void *>(GetProcAddress(reinterpret_cast<HMODULE>(lib), name)));
#else
    fn = reinterpret_cast<T>(dlsym(lib, name));
#endif
    return fn != nullptr;
}

} // namespace

struct rl_lt_ctx {
    void * lib = nullptr;
    hipblasLtHandle_t handle = nullptr;
    void * scratch = nullptr;
    size_t scratch_bytes = 0;
    void * zero_c = nullptr;
    size_t zero_c_bytes = 0;
    std::vector<rl_lt_entry> cache;

    PFN_hipblasLtCreate create = nullptr;
    PFN_hipblasLtDestroy destroy = nullptr;
    PFN_hipblasLtMatmulDescCreate desc_create = nullptr;
    PFN_hipblasLtMatmulDescDestroy desc_destroy = nullptr;
    PFN_hipblasLtMatmulDescSetAttribute desc_set_attr = nullptr;
    PFN_hipblasLtMatrixLayoutCreate layout_create = nullptr;
    PFN_hipblasLtMatrixLayoutDestroy layout_destroy = nullptr;
    PFN_hipblasLtMatmulPreferenceCreate pref_create = nullptr;
    PFN_hipblasLtMatmulPreferenceDestroy pref_destroy = nullptr;
    PFN_hipblasLtMatmulPreferenceSetAttribute pref_set_attr = nullptr;
    PFN_hipblasLtMatmulAlgoGetHeuristic algo_get = nullptr;
    PFN_hipblasLtMatmul matmul = nullptr;
};

static void rl_lt_free_entry(rl_lt_ctx * ctx, rl_lt_entry & e) {
    if (e.pref && ctx->pref_destroy) ctx->pref_destroy(e.pref);
    if (e.la && ctx->layout_destroy)   ctx->layout_destroy(e.la);
    if (e.lb && ctx->layout_destroy)   ctx->layout_destroy(e.lb);
    if (e.lc && ctx->layout_destroy)   ctx->layout_destroy(e.lc);
    if (e.ld && ctx->layout_destroy)   ctx->layout_destroy(e.ld);
    if (e.op && ctx->desc_destroy)     ctx->desc_destroy(e.op);
}

static bool rl_lt_lookup(rl_lt_ctx * ctx, int in_type, int out_f16, int M, int N, int K, rl_lt_entry ** out) {
    for (auto & e : ctx->cache) {
        if (e.in_type == in_type && e.out_f16 == out_f16 &&
            e.M == M && e.N == N && e.K == K) {
            *out = &e;
            return true;
        }
    }

    rl_lt_entry e{};
    e.in_type = in_type;
    e.out_f16 = out_f16;
    e.M = M; e.N = N; e.K = K;
    e.valid = false;

    const hipDataType t_in  = in_type ? HIP_R_32F : HIP_R_16F;
    const hipDataType t_out = out_f16 ? HIP_R_16F : HIP_R_32F;

    hipblasStatus_t st = HIPBLAS_STATUS_SUCCESS;
    st = ctx->desc_create(&e.op, HIPBLAS_COMPUTE_32F, HIP_R_32F);
    if (st != HIPBLAS_STATUS_SUCCESS) goto fail;

    {
        // ggml src0 [K, N] contiguous is column-major (rows=K, cols=N);
        // op(A) = A^T gives N x K. src1 [K, M] is column-major K x M (op N).
        // D is column-major N x M. This is the TN orientation.
        hipblasOperation_t ta = HIPBLAS_OP_T;
        hipblasOperation_t tb = HIPBLAS_OP_N;
        st = ctx->desc_set_attr(e.op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
        if (st != HIPBLAS_STATUS_SUCCESS) goto fail;
        st = ctx->desc_set_attr(e.op, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
        if (st != HIPBLAS_STATUS_SUCCESS) goto fail;
        hipblasLtEpilogue_t epi = HIPBLASLT_EPILOGUE_DEFAULT;
        st = ctx->desc_set_attr(e.op, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
        if (st != HIPBLAS_STATUS_SUCCESS) goto fail;
    }

    st = ctx->layout_create(&e.la, t_in,  K, N, K);
    if (st != HIPBLAS_STATUS_SUCCESS) goto fail;
    st = ctx->layout_create(&e.lb, t_in,  K, M, K);
    if (st != HIPBLAS_STATUS_SUCCESS) goto fail;
    st = ctx->layout_create(&e.lc, t_out, N, M, N);
    if (st != HIPBLAS_STATUS_SUCCESS) goto fail;
    st = ctx->layout_create(&e.ld, t_out, N, M, N);
    if (st != HIPBLAS_STATUS_SUCCESS) goto fail;

    st = ctx->pref_create(&e.pref);
    if (st != HIPBLAS_STATUS_SUCCESS) goto fail;
    {
        size_t ws = 0;
        st = ctx->pref_set_attr(e.pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
        if (st != HIPBLAS_STATUS_SUCCESS) goto fail;
    }

    {
        int returned = 0;
        st = ctx->algo_get(ctx->handle, e.op, e.la, e.lb, e.lc, e.ld,
                           e.pref, 1, &e.hr, &returned);
        if (st != HIPBLAS_STATUS_SUCCESS || returned < 1) {
            std::fprintf(stderr, "ggml-rocmlite: hipBLASLt heuristic returned %d (status %d) for %s M=%d N=%d K=%d\n",
                         returned, (int) st, in_type ? "F32" : "F16", M, N, K);
            goto fail;
        }
        e.ws_bytes = e.hr.workspaceSize;
    }
    e.valid = true;
    ctx->cache.push_back(e);
    *out = &ctx->cache.back();
    return true;

fail:
    rl_lt_free_entry(ctx, e);
    return false;
}

rl_lt_ctx * rl_lt_create() {
    rl_lt_ctx * ctx = new rl_lt_ctx();

    // Point TensileLite at the generated gfx1031 library before loading our
    // patched hipblaslt.dll, unless the caller already supplied a path.
    // On Windows the TensileLite path joiner requires backslashes: a forward-
    // slash path makes hipBLASLt look in the wrong place and the heuristic
    // returns 0 (INTERNAL_ERROR-like status 6). Normalize it.
    const char * env = std::getenv("HIPBLASLT_TENSILE_LIBPATH");
    std::string libpath = (env && env[0] != '\0') ? std::string(env) : std::string(RL_HIPBLASLT_TENSILE_LIBPATH);
#if defined(_WIN32)
    for (char & c : libpath) {
        if (c == '/') {
            c = '\\';
        }
    }
    _putenv_s("HIPBLASLT_TENSILE_LIBPATH", libpath.c_str());
#else
    setenv("HIPBLASLT_TENSILE_LIBPATH", libpath.c_str(), 1);
#endif

    std::string dir = rl_lt_module_dir();
    ctx->lib = rl_lt_load_library(dir);
    if (!ctx->lib) {
        delete ctx;
        return nullptr;
    }

    bool ok = true;
    ok &= rl_lt_sym(ctx->lib, "hipblasLtCreate", ctx->create);
    ok &= rl_lt_sym(ctx->lib, "hipblasLtDestroy", ctx->destroy);
    ok &= rl_lt_sym(ctx->lib, "hipblasLtMatmulDescCreate", ctx->desc_create);
    ok &= rl_lt_sym(ctx->lib, "hipblasLtMatmulDescDestroy", ctx->desc_destroy);
    ok &= rl_lt_sym(ctx->lib, "hipblasLtMatmulDescSetAttribute", ctx->desc_set_attr);
    ok &= rl_lt_sym(ctx->lib, "hipblasLtMatrixLayoutCreate", ctx->layout_create);
    ok &= rl_lt_sym(ctx->lib, "hipblasLtMatrixLayoutDestroy", ctx->layout_destroy);
    ok &= rl_lt_sym(ctx->lib, "hipblasLtMatmulPreferenceCreate", ctx->pref_create);
    ok &= rl_lt_sym(ctx->lib, "hipblasLtMatmulPreferenceDestroy", ctx->pref_destroy);
    ok &= rl_lt_sym(ctx->lib, "hipblasLtMatmulPreferenceSetAttribute", ctx->pref_set_attr);
    ok &= rl_lt_sym(ctx->lib, "hipblasLtMatmulAlgoGetHeuristic", ctx->algo_get);
    ok &= rl_lt_sym(ctx->lib, "hipblasLtMatmul", ctx->matmul);
    if (!ok) {
        std::fprintf(stderr, "ggml-rocmlite: patched hipblaslt.dll is missing required exports\n");
        rl_lt_destroy(ctx);
        return nullptr;
    }

    hipblasStatus_t st = ctx->create(&ctx->handle);
    if (st != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "ggml-rocmlite: hipblasLtCreate failed: %d\n", (int) st);
        rl_lt_destroy(ctx);
        return nullptr;
    }
    return ctx;
}

void rl_lt_destroy(rl_lt_ctx * ctx) {
    if (!ctx) {
        return;
    }
    for (auto & e : ctx->cache) {
        rl_lt_free_entry(ctx, e);
    }
    if (ctx->handle && ctx->destroy) {
        ctx->destroy(ctx->handle);
    }
    if (ctx->scratch) {
        hipDeviceSynchronize();
        hipFree(ctx->scratch);
    }
    if (ctx->zero_c) {
        hipDeviceSynchronize();
        hipFree(ctx->zero_c);
    }
    delete ctx;
}

int rl_lt_mul_mat(rl_lt_ctx * ctx,
                  int src0_is_f16,
                  const void * src0,
                  const float * src1,
                  void * dst,
                  int dst_is_f16,
                  int N, int K, int M) {
    if (!ctx || !src0 || !src1 || !dst || M <= 0 || N <= 0 || K <= 0) {
        return 1;
    }

    const void * b_ptr = src1;
    if (src0_is_f16) {
        // HSS/HHS kernels take F16 for both A and B: cast F32 activations.
        const size_t need = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(uint16_t);
        if (need > ctx->scratch_bytes) {
            if (ctx->scratch) {
                hipDeviceSynchronize();
                hipFree(ctx->scratch);
                ctx->scratch = nullptr;
                ctx->scratch_bytes = 0;
            }
            if (hipMalloc(&ctx->scratch, need) != hipSuccess) {
                return 3;
            }
            ctx->scratch_bytes = need;
        }
        const int rc = rl_launch_cast_f32_to_f16(src1, ctx->scratch, static_cast<int64_t>(M) * K);
        if (rc != 0) {
            return rc;
        }
        b_ptr = ctx->scratch;
    }

    rl_lt_entry * e = nullptr;
    if (!rl_lt_lookup(ctx, src0_is_f16 ? 0 : 1, dst_is_f16 ? 1 : 0, M, N, K, &e)) {
        return 4;
    }

    // The generated TensileLite kernels with UseBeta=True load C. Pass a
    // persistent zero buffer as C (D is the real output) so the beta=0 input is
    // deterministic without a per-call memset or its launch latency.
    const size_t dst_bytes = static_cast<size_t>(M) * static_cast<size_t>(N) * (dst_is_f16 ? 2u : 4u);
    if (dst_bytes > ctx->zero_c_bytes) {
        if (ctx->zero_c) {
            hipDeviceSynchronize();
            hipFree(ctx->zero_c);
            ctx->zero_c = nullptr;
            ctx->zero_c_bytes = 0;
        }
        if (hipMalloc(&ctx->zero_c, dst_bytes) != hipSuccess) {
            return 5;
        }
        if (hipMemset(ctx->zero_c, 0, dst_bytes) != hipSuccess) {
            return 5;
        }
        ctx->zero_c_bytes = dst_bytes;
    }

    float alpha = 1.0f;
    float beta  = 0.0f;
    hipblasStatus_t st = ctx->matmul(ctx->handle, e->op,
                                     &alpha, src0, e->la,
                                     b_ptr, e->lb,
                                     &beta, ctx->zero_c, e->lc,
                                     dst, e->ld,
                                     &e->hr.algo,
                                     nullptr, 0, nullptr);
    return st == HIPBLAS_STATUS_SUCCESS ? 0 : static_cast<int>(st);
}
