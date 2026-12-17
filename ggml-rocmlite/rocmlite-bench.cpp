// Standalone microbenchmark + accuracy check for the RocmLite backend kernels.
// Build: part of build-rocmlite (target rocmlite-bench).

#include <hip/hip_runtime_api.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "rocmlite-kernels.h"

#define RLL_GGUF_EXPERIMENTAL_Q4K 1
#include "rocmlite/gguf_gemm.hpp"

using namespace rocblaslt_nonwmma;

namespace {

struct rlBlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    uint16_t d;
};

static uint16_t f32_to_f16(float f) {
    // portable IEEE half conversion
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

static void host_get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static void host_dequant_q4k(const uint8_t * blk, float * out) {
    const rllBlockQ4_K * b = reinterpret_cast<const rllBlockQ4_K *>(blk);
    const float d    = f16_to_f32(b->d);
    const float dmin = f16_to_f32(b->dmin);
    const uint8_t * q = b->qs;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        host_get_scale_min_k4(is + 0, b->scales, &sc, &m);
        const float d1 = d * sc, m1 = dmin * m;
        host_get_scale_min_k4(is + 1, b->scales, &sc, &m);
        const float d2 = d * sc, m2 = dmin * m;
        for (int l = 0; l < 32; ++l) out[j + l]      = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) out[j + 32 + l] = d2 * (q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

static void host_dequant_q6k(const uint8_t * blkp, float * out) {
    const rlBlockQ6_K * b = reinterpret_cast<const rlBlockQ6_K *>(blkp);
    const float d = f16_to_f32(b->d);
    for (int n = 0; n < 256; n += 128) {
        const uint8_t * ql = b->ql + (n / 128) * 64;
        const uint8_t * qh = b->qh + (n / 128) * 32;
        const int8_t  * sc = b->scales + (n / 128) * 8;
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int8_t>((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = static_cast<int8_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            out[n + l + 0]  = d * sc[is + 0] * q1;
            out[n + l + 32] = d * sc[is + 2] * q2;
            out[n + l + 64] = d * sc[is + 4] * q3;
            out[n + l + 96] = d * sc[is + 6] * q4;
        }
    }
}

static size_t q_block_bytes(int qtype) { return qtype == 0 ? 144 : 210; }
static size_t q_row_bytes(int qtype, int K) { return static_cast<size_t>(K / 256) * q_block_bytes(qtype); }

static void fill_random_weights(std::vector<uint8_t> & w, int qtype, int N, int K, std::mt19937 & rng) {
    const size_t row_bytes = q_row_bytes(qtype, K);
    w.assign(static_cast<size_t>(N) * row_bytes, 0);
    std::uniform_int_distribution<int> byte(0, 255);
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < K / 256; ++b) {
            uint8_t * p = w.data() + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b) * q_block_bytes(qtype);
            if (qtype == 0) {
                const float d = 0.002f, dmin = 0.001f;
                const uint16_t dh = f32_to_f16(d), dmh = f32_to_f16(dmin);
                std::memcpy(p + 0, &dh, 2);
                std::memcpy(p + 2, &dmh, 2);
                for (int i = 4; i < 144; ++i) p[i] = static_cast<uint8_t>(byte(rng));
            } else {
                const float d = 0.003f;
                const uint16_t dh = f32_to_f16(d);
                for (int i = 0; i < 128; ++i) p[i] = static_cast<uint8_t>(byte(rng));
                for (int i = 128; i < 192; ++i) p[i] = static_cast<uint8_t>(byte(rng));
                for (int i = 192; i < 208; ++i) p[i] = static_cast<uint8_t>(byte(rng));
                std::memcpy(p + 208, &dh, 2);
            }
        }
    }
}

static void fill_random_x(std::vector<float> & x, std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float & v : x) v = dist(rng);
}

static bool check_accuracy(int qtype, int N, int K, int M) {
    std::mt19937 rng(1234);
    std::vector<uint8_t> w;
    fill_random_weights(w, qtype, N, K, rng);
    std::vector<float> x(static_cast<size_t>(M) * K);
    fill_random_x(x, rng);

    // CPU reference
    const size_t row_bytes = q_row_bytes(qtype, K);
    std::vector<float> ref(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> deq(static_cast<size_t>(N) * K);
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < K / 256; ++b) {
            const uint8_t * p = w.data() + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b) * q_block_bytes(qtype);
            if (qtype == 0) host_dequant_q4k(p, deq.data() + static_cast<size_t>(r) * K + b * 256);
            else            host_dequant_q6k(p, deq.data() + static_cast<size_t>(r) * K + b * 256);
        }
    }
    for (int t = 0; t < M; ++t) {
        for (int r = 0; r < N; ++r) {
            double acc = 0.0;
            const float * wr = deq.data() + static_cast<size_t>(r) * K;
            const float * xr = x.data() + static_cast<size_t>(t) * K;
            for (int k = 0; k < K; ++k) acc += static_cast<double>(wr[k]) * xr[k];
            ref[static_cast<size_t>(t) * N + r] = static_cast<float>(acc);
        }
    }

    void * dw = nullptr; void * dx = nullptr; void * dy = nullptr;
    if (hipMalloc(&dw, w.size()) != hipSuccess) { std::printf("  accuracy: hipMalloc w failed\n"); return false; }
    if (hipMalloc(&dx, x.size() * sizeof(float)) != hipSuccess) { std::printf("  accuracy: hipMalloc x failed\n"); return false; }
    if (hipMalloc(&dy, ref.size() * sizeof(float)) != hipSuccess) { std::printf("  accuracy: hipMalloc y failed\n"); return false; }
    hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice);
    hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice);
    const int rc = rl_launch_mul_mat_q(qtype, dw, static_cast<const float *>(dx), static_cast<float *>(dy), N, K, M, static_cast<int64_t>(row_bytes));
    std::vector<float> out(ref.size());
    hipMemcpy(out.data(), dy, out.size() * sizeof(float), hipMemcpyDeviceToHost);
    if (rc != 0) { std::printf("  accuracy: launch failed %d\n", rc); return false; }

    double max_abs = 0.0, max_ref = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = static_cast<double>(out[i]) - ref[i];
        max_abs = std::max(max_abs, std::fabs(e));
        max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref[i])));
        sum_sq_err += e * e;
        sum_sq_ref += static_cast<double>(ref[i]) * ref[i];
    }
    const double rel = max_abs / (max_ref > 1e-12 ? max_ref : 1.0);
    const double rel_l2 = std::sqrt(sum_sq_err / (sum_sq_ref > 1e-12 ? sum_sq_ref : 1.0));
    const bool ok = rel < 1e-3 && rel_l2 < 1e-4;
    std::printf("  accuracy %s N=%d K=%d M=%d: max_abs=%.3e rel_max=%.3e rel_L2=%.3e %s\n",
                qtype == 0 ? "Q4_K" : "Q6_K", N, K, M, max_abs, rel, rel_l2, ok ? "PASS" : "FAIL");

    // int8-activation fast path (quantize_q8 + sdot4 kernel) against the same ref.
    bool ok8 = false;
    for (int fast = 0; fast < 2; ++fast) {
        int8_t * dqx = nullptr; float * dsx = nullptr; float * dsxs = nullptr; void * dy2 = nullptr;
        if (hipMalloc(&dqx, x.size()) != hipSuccess) break;
        if (hipMalloc(&dsx, (x.size() / 32) * sizeof(float)) != hipSuccess) break;
        if (hipMalloc(&dsxs, (x.size() / 32) * sizeof(float)) != hipSuccess) break;
        if (hipMalloc(&dy2, ref.size() * sizeof(float)) != hipSuccess) break;
        hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice);
        const int rcq = rl_launch_quantize_q8(static_cast<const float *>(dx), dqx, dsx, dsxs, M, K);
        const int rc = rl_launch_mul_mat_q8a(qtype, dw, dqx, dsx, dsxs, static_cast<float *>(dy2), N, K, M, static_cast<int64_t>(row_bytes));
        std::vector<float> out8(ref.size());
        hipMemcpy(out8.data(), dy2, out8.size() * sizeof(float), hipMemcpyDeviceToHost);
        hipFree(dqx); hipFree(dsx); hipFree(dsxs); hipFree(dy2);
        if (rcq != 0 || rc != 0) { std::printf("  accuracy8: launch failed %d/%d\n", rcq, rc); break; }
        double e2 = 0.0, r2 = 0.0, mx = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double e = static_cast<double>(out8[i]) - ref[i];
            e2 += e * e; r2 += static_cast<double>(ref[i]) * ref[i];
            mx = std::max(mx, std::fabs(e));
        }
        const double rel8 = std::sqrt(e2 / (r2 > 1e-12 ? r2 : 1.0));
        ok8 = rel8 < 2e-2;
        if (std::getenv("GGML_BENCH_ACC_BIG") != nullptr) {
            const char * bigv = std::getenv("GGML_BENCH_ACC_BIG");
            const int Kbig = (bigv[0] == '3' || bigv[0] == '4' || bigv[0] == '5') ? 512 : 1536;
            const int Mbig = (bigv[0] == '2' || bigv[0] == '4') ? 128 : (bigv[0] == '5') ? 64 : 1024;
            std::vector<float> xbig((size_t)Mbig * Kbig);
            for (size_t i = 0; i < xbig.size(); ++i) xbig[i] = ((int)(i * 1103515245u) % 2001 - 1000) / 1000.0f;
            float * dx2 = nullptr; int8_t * qa = nullptr; int8_t * qb = nullptr;
            float * sa = nullptr; float * sb2 = nullptr; float * sxa = nullptr; float * sxb = nullptr;
            if (hipMalloc(&dx2, xbig.size() * sizeof(float)) == hipSuccess &&
                hipMalloc(&qa, xbig.size()) == hipSuccess && hipMalloc(&qb, xbig.size()) == hipSuccess &&
                hipMalloc(&sa, (xbig.size()/32) * sizeof(float)) == hipSuccess &&
                hipMalloc(&sb2, (xbig.size()/32) * sizeof(float)) == hipSuccess &&
                hipMalloc(&sxa, (xbig.size()/32) * sizeof(float)) == hipSuccess &&
                hipMalloc(&sxb, (xbig.size()/32) * sizeof(float)) == hipSuccess) {
                hipMemcpy(dx2, xbig.data(), xbig.size() * sizeof(float), hipMemcpyHostToDevice);
                float hostamax0 = 0.0f;
                for (int i = 0; i < 32; ++i) hostamax0 = std::max(hostamax0, std::fabs(xbig[i]));
                std::printf("  q8pack dbg host amax(block0)=%.6g expected sx=%.6g\n", hostamax0, hostamax0 / 127.0f);
                _putenv("GGML_ROCMLITE_Q8_PACK=1");
                int rcb = rl_launch_quantize_q8(dx2, qb, sb2, sxb, Mbig, Kbig);
                _putenv("GGML_ROCMLITE_Q8_PACK=0");
                int rca = rl_launch_quantize_q8(dx2, qa, sa, sxa, Mbig, Kbig);
                std::vector<int8_t> ha(xbig.size()), hb(xbig.size());
                std::vector<float> hsa(xbig.size()/32), hsb(xbig.size()/32), hxsa(xbig.size()/32), hxsb(xbig.size()/32);
                hipMemcpy(ha.data(), qa, ha.size(), hipMemcpyDeviceToHost);
                hipMemcpy(hb.data(), qb, hb.size(), hipMemcpyDeviceToHost);
                hipMemcpy(hsa.data(), sa, hsa.size()*4, hipMemcpyDeviceToHost);
                hipMemcpy(hsb.data(), sb2, hsb.size()*4, hipMemcpyDeviceToHost);
                hipMemcpy(hxsa.data(), sxa, hxsa.size()*4, hipMemcpyDeviceToHost);
                hipMemcpy(hxsb.data(), sxb, hxsb.size()*4, hipMemcpyDeviceToHost);
                hipDeviceSynchronize();
                if (rca == 0 && rcb == 0) {
                    size_t mismatch = 0; int maxdiff = 0;
                    for (size_t i = 0; i < ha.size(); ++i) if (ha[i] != hb[i]) { ++mismatch; maxdiff = std::max(maxdiff, std::abs((int)ha[i] - (int)hb[i])); }
                    size_t smismatch = 0;
                    for (size_t i = 0; i < hsa.size(); ++i) if (hsa[i] != hsb[i] || hxsa[i] != hxsb[i]) ++smismatch;
                    std::printf("  q8pack dbg old[0..11]=%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d new=%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d sx old=%.6g new=%.6g sxs old=%.6g new=%.6g\n",
                                (int)ha[0],(int)ha[1],(int)ha[2],(int)ha[3],(int)ha[4],(int)ha[5],(int)ha[6],(int)ha[7],(int)ha[8],(int)ha[9],(int)ha[10],(int)ha[11],
                                (int)hb[0],(int)hb[1],(int)hb[2],(int)hb[3],(int)hb[4],(int)hb[5],(int)hb[6],(int)hb[7],(int)hb[8],(int)hb[9],(int)hb[10],(int)hb[11],
                                hsa[0], hsb[0], hxsa[0], hxsb[0]);
                    std::printf("  q8pack big K=%d rows=%d: q mismatch=%zu/%zu (maxdiff %d) sx mismatch=%zu/%zu %s\n",
                                Kbig, Mbig, mismatch, ha.size(), maxdiff, smismatch, hsa.size(),
                                (mismatch == 0 && smismatch == 0) ? "MATCH" : "MISMATCH");
                } else {
                    std::printf("  q8pack big: launch failed %d/%d\n", rca, rcb);
                }
            }
            if (dx2) hipFree(dx2);
            if (qa) hipFree(qa); if (qb) hipFree(qb);
            if (sa) hipFree(sa); if (sb2) hipFree(sb2);
            if (sxa) hipFree(sxa); if (sxb) hipFree(sxb);
            _putenv("GGML_ROCMLITE_Q8_PACK=");
        }
        std::printf("  accuracy8 %s N=%d K=%d M=%d (int8 act + sdot4): max_abs=%.3e rel_L2=%.3e %s\n",
                    qtype == 0 ? "Q4_K" : "Q6_K", N, K, M, mx, rel8, ok8 ? "PASS" : "FAIL");
        break;
    }
    hipFree(dw); hipFree(dx); hipFree(dy);
    return ok && ok8;
}

static void bench_shape(int qtype, int N, int K, int M, int iters) {
    std::mt19937 rng(42 + N + K + M);
    std::vector<uint8_t> w;
    fill_random_weights(w, qtype, N, K, rng);
    std::vector<float> x(static_cast<size_t>(M) * K);
    fill_random_x(x, rng);
    const size_t row_bytes = q_row_bytes(qtype, K);

    void * dw = nullptr; void * dx = nullptr; void * dy = nullptr;
    if (hipMalloc(&dw, w.size()) != hipSuccess || hipMalloc(&dx, x.size() * sizeof(float)) != hipSuccess ||
        hipMalloc(&dy, static_cast<size_t>(N) * M * sizeof(float)) != hipSuccess) {
        std::printf("  bench: hipMalloc failed\n");
        return;
    }
    hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice);
    hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice);

    // warmup
    for (int i = 0; i < 3; ++i) {
        rl_launch_mul_mat_q(qtype, dw, static_cast<const float *>(dx), static_cast<float *>(dy), N, K, M, static_cast<int64_t>(row_bytes));
    }
    hipDeviceSynchronize();

    hipEvent_t e0, e1;
    hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0, nullptr);
    for (int i = 0; i < iters; ++i) {
        rl_launch_mul_mat_q(qtype, dw, static_cast<const float *>(dx), static_cast<float *>(dy), N, K, M, static_cast<int64_t>(row_bytes));
    }
    hipEventRecord(e1, nullptr);
    hipEventSynchronize(e1);
    float ms_total = 0.0f;
    hipEventElapsedTime(&ms_total, e0, e1);
    const double ms = ms_total / iters;
    const double macs = static_cast<double>(N) * K * M;
    const double gmac_s = macs / (ms * 1.0e6);
    const double weight_bytes = static_cast<double>(w.size());
    // Effective weight traffic: each token tile re-reads the weights (BT = 1/4/8/16 per dispatch).
    const double effective_gb_s = (weight_bytes * ((M <= 1) ? 1.0 : std::ceil(M / 16.0))) / (ms * 1.0e6) + (static_cast<double>(x.size() + static_cast<size_t>(N) * M) * sizeof(float)) / (ms * 1.0e6);
    std::printf("  %-4s N=%5d K=%5d M=%4d: %8.3f ms  %8.1f GMAC/s  ~%6.1f GB/s  (weight %.1f MB)\n",
                qtype == 0 ? "Q4_K" : "Q6_K", N, K, M, ms, gmac_s, effective_gb_s, weight_bytes / 1.0e6);
    hipEventDestroy(e0); hipEventDestroy(e1);
    hipFree(dw); hipFree(dx); hipFree(dy);
}

// PCIe link measurement: pinned DMA both directions plus GPU reads of
// host-mapped memory (zero-copy), on 1 GB / 64 MB buffers.
static void run_pcie_probe() {
    hipDeviceProp_t prop{};
    hipGetDeviceProperties(&prop, 0);
    int is_large_bar = -1;
    hipDeviceGetAttribute(&is_large_bar, hipDeviceAttributeIsLargeBar, 0);
    int pci_bus = -1, pci_dev = -1;
    hipDeviceGetAttribute(&pci_bus, hipDeviceAttributePciBusId, 0);
    hipDeviceGetAttribute(&pci_dev, hipDeviceAttributePciDeviceId, 0);
    std::printf("  device: %s  isLargeBar=%d  pci=%02x:%02x  totalMem=%.2f GB\n",
                prop.name, is_large_bar, pci_bus, pci_dev, prop.totalGlobalMem / 1e9);

    const size_t bytes = size_t(1) << 30; // 1 GiB
    void * d = nullptr;
    void * h = nullptr;
    if (hipMalloc(&d, bytes) != hipSuccess) { std::printf("  pcie: hipMalloc failed\n"); return; }
    if (hipHostMalloc(&h, bytes, hipHostMallocDefault) != hipSuccess) {
        std::printf("  pcie: hipHostMalloc failed, using pageable memory\n");
        h = std::malloc(bytes);
    }
    std::memset(h, 1, bytes);
    hipStream_t stream;
    hipStreamCreate(&stream);

    hipEvent_t e0, e1;
    hipEventCreate(&e0);
    hipEventCreate(&e1);
    auto wall_ms = [&](auto && fn) {
        fn(); // warmup
        hipStreamSynchronize(stream);
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        hipStreamSynchronize(stream);
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    const double ms_h2d = wall_ms([&]() { hipMemcpyAsync(d, h, bytes, hipMemcpyHostToDevice, stream); });
    // verify the copy actually moved data
    unsigned char sentinel = 0;
    hipMemcpy(&sentinel, static_cast<unsigned char *>(d) + bytes - 1, 1, hipMemcpyDeviceToHost);
    const double ms_d2h = wall_ms([&]() { hipMemcpyAsync(h, d, bytes, hipMemcpyDeviceToHost, stream); });
    std::printf("  H2D pinned : %8.2f MB  %7.1f ms  -> %6.1f GB/s  (sentinel=%u)\n",
                bytes / 1e6, ms_h2d, bytes / (ms_h2d * 1e6), sentinel);
    std::printf("  D2H DMA    : %8.2f MB  %7.1f ms  -> %6.1f GB/s\n", bytes / 1e6, ms_d2h, bytes / (ms_d2h * 1e6));
    // Pageable source, plain blocking copy: the driver stages it itself.
    // Kraken's rule (vram_guard.hpp): best pageable arm >= pinned/2 means a
    // wide aperture, where the driver staging is free and a caller memcpy is not.
    {
        void * hp = std::malloc(bytes);
        if (hp) {
            std::memset(hp, 2, bytes);
            const double ms_page = wall_ms([&]() { hipMemcpy(d, hp, bytes, hipMemcpyHostToDevice); });
            const double pin_gbs  = bytes / (ms_h2d * 1e6);
            const double page_gbs = bytes / (ms_page * 1e6);
            std::printf("  H2D pageable (blocking): %7.1f ms  -> %6.1f GB/s  (ratio to pinned %.2f -> %s)\n",
                        ms_page, page_gbs, page_gbs / pin_gbs,
                        page_gbs >= pin_gbs * 0.5 ? "WIDE aperture" : "narrow aperture (ring stays)");
            std::free(hp);
        }
    }

    // GPU-side read of host-mapped memory over the BAR aperture.
    const size_t mbytes = size_t(64) << 20;
    void * hm = nullptr;
    if (hipHostMalloc(&hm, mbytes, hipHostMallocMapped) == hipSuccess) {
        void * dm = nullptr;
        if (hipHostGetDevicePointer(&dm, hm, 0) == hipSuccess) {
            std::memset(hm, 1, mbytes);
            float * out = nullptr;
            hipMalloc(&out, 320 * 256 * sizeof(float));
            auto time_read = [&](int which) {
                rl_launch_pcie_read(which, dm, mbytes, out, 320, 1);
                hipDeviceSynchronize();
                hipEventRecord(e0, nullptr);
                rl_launch_pcie_read(which, dm, mbytes, out, 320, 8);
                hipEventRecord(e1, nullptr);
                hipEventSynchronize(e1);
                float ms = 0.0f;
                hipEventElapsedTime(&ms, e0, e1);
                return double(ms);
            };
            const double ms_c = time_read(0);
            const double ms_s = time_read(1);
            // which=0: 16B loads cover every byte. which=1: one 16B load per 64B line.
            const double gbs_c = (mbytes * 8.0) / (ms_c * 1e6);
            const double gbs_s = (mbytes * 8.0) / (ms_s * 1e6);
            std::printf("  GPU read mapped host (16B/16B): %7.1f ms -> %6.1f GB/s\n", ms_c, gbs_c);
            std::printf("  GPU read mapped host (16B/64B): %7.1f ms -> %6.1f GB/s (line traffic)\n", ms_s, gbs_s);
            hipFree(out);
        } else {
            std::printf("  mapped host memory: hipHostGetDevicePointer failed\n");
        }
        hipHostFree(hm);
    } else {
        std::printf("  mapped host memory: hipHostMallocMapped unsupported\n");
    }

    // NOTE: no CPU-write test on fine-grained/managed allocations here. On this
    // box such an allocation is not CPU-mappable and the CPU store faults the
    // process (measured), which is itself why the aperture classification above
    // is done with copy bandwidth instead.

    hipEventDestroy(e0);
    hipEventDestroy(e1);
    hipStreamDestroy(stream);
    hipFree(d);
    if (h) { hipHostFree(h); }
}

static void run_probes() {
    const int n_blocks = 320;
    const int threads = n_blocks * 256;
    float * out = nullptr;
    if (hipMalloc(&out, static_cast<size_t>(threads) * sizeof(float)) != hipSuccess) {
        std::printf("  probe: hipMalloc failed\n");
        return;
    }
    hipEvent_t e0, e1;
    hipEventCreate(&e0); hipEventCreate(&e1);
    auto time_probe = [&](int which, int iters, const void * buf, int64_t n_bytes, double ops_per_thread_iter) {
        rl_launch_probe(which, out, n_blocks, 1, buf, n_bytes);
        hipDeviceSynchronize();
        hipEventRecord(e0, nullptr);
        rl_launch_probe(which, out, n_blocks, iters, buf, n_bytes);
        hipEventRecord(e1, nullptr);
        hipEventSynchronize(e1);
        float ms = 0.0f;
        hipEventElapsedTime(&ms, e0, e1);
        const double total = static_cast<double>(threads) * iters * ops_per_thread_iter;
        return std::pair<double, double>(ms, total / (ms * 1.0e6)); // ms, G-unit/s
    };
    {
        const int iters = 20000;
        auto r = time_probe(0, iters, nullptr, 0, 8.0);
        std::printf("  fp32 FMA  : %.3f ms  %.1f GFMA/s (%.2f TFLOPS)\n", r.first, r.second, r.second * 2.0 / 1000.0);
    }
    {
        const int iters = 20000;
        auto r = time_probe(1, iters, nullptr, 0, 8.0);
        std::printf("  sdot4     : %.3f ms  %.1f G inst/s  %.1f GMAC/s (int8)\n", r.first, r.second, r.second * 4.0);
    }
    {
        const int iters = 20000;
        auto r = time_probe(2, iters, nullptr, 0, 8.0);
        std::printf("  fdot2     : %.3f ms  %.1f G inst/s  %.1f GMAC/s (fp16)\n", r.first, r.second, r.second * 2.0);
    }
    {
        const int iters = 20000;
        auto r = time_probe(4, iters, nullptr, 0, 16.0);
        std::printf("  uniformALU: %.3f ms  %.1f G scalar-inst/s (8 LCG chains = 16 ops/iter)\n", r.first, r.second);
    }
    {
        const int iters = 20000;
        auto r = time_probe(5, iters, nullptr, 0, 8.0);
        const auto r0 = time_probe(1, iters, nullptr, 0, 8.0);
        std::printf("  mix V+S   : %.3f ms  %.1f G sdot4-inst/s (vs sdot4-only %.1f; ratio %.2f, +16 scalar ops/iter -> %s)\n",
                    r.first, r.second, r0.second, r.second / r0.second,
                    (r.second / r0.second) > 0.8 ? "dual-issue free/scalar not on critical path" : "shared issue");
    }
    {
        const int iters = 20000;
        auto r = time_probe(6, iters, nullptr, 0, 8.0);
        std::printf("  sdot8     : %.3f ms  %.1f G inst/s  %.1f GMAC/s (int4)\n", r.first, r.second, r.second * 8.0);
    }
    {
        const int iters = 20000;
        auto r = time_probe(7, iters, nullptr, 0, 1.0);
        std::printf("  int2 wc   : %.3f ms  %.1f G iter/s  %.1f GMAC/s (8 int2 unpack+2 sdot4/iter)\n",
                    r.first, r.second, r.second * 8.0);
    }
    {
        const int64_t bytes = 256LL * 1024 * 1024;
        void * buf = nullptr;
        if (hipMalloc(&buf, bytes) == hipSuccess) {
            hipMemset(buf, 1, bytes);
            const int iters = 4;
            rl_launch_probe(3, out, n_blocks, 1, buf, bytes);
            hipDeviceSynchronize();
            hipEventRecord(e0, nullptr);
            rl_launch_probe(3, out, n_blocks, iters, buf, bytes);
            hipEventRecord(e1, nullptr);
            hipEventSynchronize(e1);
            float ms = 0.0f;
            hipEventElapsedTime(&ms, e0, e1);
            std::printf("  read BW   : %.3f ms  %.1f GB/s (%lld MB x%d)\n", ms,
                        static_cast<double>(bytes) * iters / (ms * 1.0e6),
                        static_cast<long long>(bytes >> 20), iters);
            hipFree(buf);
        }
    }
    hipEventDestroy(e0); hipEventDestroy(e1);
    hipFree(out);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev <= 0) {
        std::printf("no HIP devices\n");
        return 1;
    }
    hipSetDevice(0);
    hipDeviceProp_t prop;
    hipGetDeviceProperties(&prop, 0);
    std::printf("device: %s\n", prop.name);

    std::printf("hardware probes:\n");
    run_probes();
    std::printf("\nPCIe link:\n");
    run_pcie_probe();
    std::printf("\n");
    if (const char * ki = std::getenv("GGML_ROCMLITE_KERNEL_INFO"); ki != nullptr && ki[0] == '1') {
        std::printf("kernel resources:\n");
        rl_print_kernel_resources();
        std::printf("\n");
    }
    if (const char * po = std::getenv("GGML_ROCMLITE_PROBES_ONLY"); po != nullptr && po[0] == '1') {
        return 0;
    }

    std::printf("accuracy checks:\n");
    bool ok = true;
    ok &= check_accuracy(0, 8, 512, 1);
    ok &= check_accuracy(0, 8, 512, 4);
    ok &= check_accuracy(0, 8, 512, 16);
    ok &= check_accuracy(0, 8, 512, 33);
    ok &= check_accuracy(1, 8, 512, 1);
    ok &= check_accuracy(1, 8, 512, 4);
    ok &= check_accuracy(1, 8, 512, 16);
    ok &= check_accuracy(1, 8, 512, 33);
    std::printf("accuracy: %s\n\n", ok ? "PASS" : "FAIL");
    if (!ok) return 2;

    std::printf("kernel timings (1.5B layer shapes):\n");
    // decode (M=1)
    bench_shape(0, 1536, 1536, 1, 50);
    bench_shape(0, 8960, 1536, 1, 30);
    bench_shape(1, 1536, 8960, 1, 50);
    // prefill (M=512)
    bench_shape(0, 1536, 1536, 512, 10);
    bench_shape(0, 8960, 1536, 512, 5);
    bench_shape(1, 1536, 8960, 512, 10);
    return 0;
}
