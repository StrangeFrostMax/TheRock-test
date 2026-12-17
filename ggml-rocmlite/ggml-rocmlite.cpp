// RocmLite backend for ggml / llama.cpp.
//
// A separate backend (device "ROCMLITE0") built on the RocmLite-Legacy kernels
// vendored in ggml/src/ggml-rocmlite/rocmlite/. It is intentionally independent
// of the stock ggml-hip backend so both can be benchmarked side by side.

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-rocmlite.h"

#include "rocmlite-kernels.h"
#ifdef RL_HAVE_HIPBLASLT
#include "rocmlite-hipblaslt.hpp"
#endif

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#define RL_MAX_DEVICES 16

namespace {

const char * rl_hip_errstr(hipError_t e) {
    return hipGetErrorString(e);
}

float rl_param_f32(const struct ggml_tensor * t, int i) {
    float v;
    std::memcpy(&v, reinterpret_cast<const char *>(t->op_params) + i * 4, 4);
    return v;
}

int32_t rl_param_i32(const struct ggml_tensor * t, int i) {
    int32_t v;
    std::memcpy(&v, reinterpret_cast<const char *>(t->op_params) + i * 4, 4);
    return v;
}

// Quantised weight type id shared with rocmlite-kernels.cpp.
int rl_qtype(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_K: return 0;
        case GGML_TYPE_Q6_K: return 1;
        case GGML_TYPE_Q8_0: return 2;
        case GGML_TYPE_Q5_0: return 3;
        default:             return -1;
    }
}

// ---------------------------------------------------------------------------
// Optional trace: GGML_ROCMLITE_TRACE=1 prints a per-op breakdown (device time,
// host/launch time, copies) at process exit. The instrumentation floor is low
// because events are only created in trace mode.
// ---------------------------------------------------------------------------
enum rl_trace_cat {
    RL_CAT_MUL_MAT_Q4K = 0,
    RL_CAT_MUL_MAT_Q6K,
    RL_CAT_MUL_MAT_Q8_0,
    RL_CAT_MUL_MAT_Q5_0,
    RL_CAT_MUL_MAT_LT,
    RL_CAT_MUL_MAT_ID,
    RL_CAT_SOFT_MAX,
    RL_CAT_ARGSORT,
    RL_CAT_REPEAT,
    RL_CAT_CONCAT,
    RL_CAT_GET_ROWS,
    RL_CAT_SET_ROWS,
    RL_CAT_FLASH_ATTN,
    RL_CAT_RMS_NORM,
    RL_CAT_ROPE,
    RL_CAT_GLU,
    RL_CAT_UNARY,
    RL_CAT_ADD_MUL,
    RL_CAT_SCALE,
    RL_CAT_QUANT_Q8,
    RL_CAT_COPY,
    RL_CAT_H2D,
    RL_CAT_D2H,
    RL_CAT_COUNT
};

struct rl_trace_stats {
    std::atomic<uint64_t> calls[RL_CAT_COUNT] = {};
    std::atomic<uint64_t> bytes[RL_CAT_COUNT] = {};
    std::atomic<uint64_t> dev_ns[RL_CAT_COUNT] = {};
    std::atomic<uint64_t> host_ns[RL_CAT_COUNT] = {};
    std::atomic<uint64_t> graph_calls = 0;
    std::atomic<uint64_t> graph_nodes = 0;
    std::atomic<uint64_t> graph_ns = 0;
};

rl_trace_stats g_trace_stats;

bool rl_trace_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("GGML_ROCMLITE_TRACE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return enabled;
}

// Int8 activation quantisation + sdot4 fast path (default on; set
// GGML_ROCMLITE_NO_INT8_ACT=1 to force the scalar F32-activation kernels for
// A/B comparison and debugging).
bool rl_int8_act_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("GGML_ROCMLITE_NO_INT8_ACT");
        return v == nullptr || v[0] == '\0' || v[0] == '0';
    }();
    return enabled;
}

uint64_t rl_now_ns() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

const char * rl_cat_name(int c) {
    switch (c) {
        case RL_CAT_MUL_MAT_Q4K: return "mul_mat_q4k";
        case RL_CAT_MUL_MAT_Q6K: return "mul_mat_q6k";
        case RL_CAT_MUL_MAT_Q8_0:return "mul_mat_q8_0";
        case RL_CAT_MUL_MAT_Q5_0:return "mul_mat_q5_0";
        case RL_CAT_MUL_MAT_LT:  return "mul_mat_tl";
        case RL_CAT_MUL_MAT_ID:  return "mul_mat_id";
        case RL_CAT_SOFT_MAX:    return "soft_max";
        case RL_CAT_ARGSORT:     return "argsort";
        case RL_CAT_REPEAT:      return "repeat";
        case RL_CAT_CONCAT:      return "concat";
        case RL_CAT_GET_ROWS:    return "get_rows";
        case RL_CAT_SET_ROWS:    return "set_rows";
        case RL_CAT_FLASH_ATTN:  return "flash_attn";
        case RL_CAT_RMS_NORM:    return "rms_norm";
        case RL_CAT_ROPE:        return "rope";
        case RL_CAT_GLU:         return "glu";
        case RL_CAT_UNARY:       return "unary";
        case RL_CAT_ADD_MUL:     return "add_mul";
        case RL_CAT_SCALE:       return "scale";
        case RL_CAT_QUANT_Q8:    return "quant_q8";
        case RL_CAT_COPY:        return "copy";
        case RL_CAT_H2D:         return "copy_h2d";
        case RL_CAT_D2H:         return "copy_d2h";
        default:                 return "?";
    }
}

struct rl_tensor_copy_stat {
    uint64_t count;
    uint64_t bytes;
    bool is_d2h;
};

std::mutex g_copy_mtx;
std::vector<std::pair<std::string, rl_tensor_copy_stat>> g_copy_stats;

void rl_trace_record_copy(const char * name, size_t size, bool is_d2h) {
    if (!rl_trace_enabled()) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_copy_mtx);
    for (auto & kv : g_copy_stats) {
        if (kv.first == name) {
            kv.second.count += 1;
            kv.second.bytes += size;
            return;
        }
    }
    g_copy_stats.emplace_back(name ? name : "?", rl_tensor_copy_stat{ 1, size, is_d2h });
}

void rl_trace_report() {
    if (!rl_trace_enabled()) {
        return;
    }
    const double graph_ms = static_cast<double>(g_trace_stats.graph_ns.load()) / 1.0e6;
    double dev_sum_ms = 0.0;
    std::fprintf(stderr, "\nROCMLite trace (%s)\n", "GGML_ROCMLITE_TRACE=1");
    std::fprintf(stderr, "%-14s %8s %12s %12s %12s %14s\n",
                 "component", "ops", "dev ms", "host ms", "idle ms", "bytes");
    for (int c = 0; c < RL_CAT_COUNT; ++c) {
        const uint64_t ops = g_trace_stats.calls[c].load();
        if (ops == 0) {
            continue;
        }
        const double dev_ms  = static_cast<double>(g_trace_stats.dev_ns[c].load()) / 1.0e6;
        const double host_ms = static_cast<double>(g_trace_stats.host_ns[c].load()) / 1.0e6;
        dev_sum_ms += dev_ms;
        const double idle_ms = host_ms > dev_ms ? host_ms - dev_ms : 0.0;
        std::fprintf(stderr, "%-14s %8" PRIu64 " %12.3f %12.3f %12.3f %14" PRIu64 "\n",
                     rl_cat_name(c), ops, dev_ms, host_ms, idle_ms, g_trace_stats.bytes[c].load());
    }
    std::fprintf(stderr, "%-14s %8" PRIu64 " %12.3f %12.3f %12.3f\n",
                 "graph_compute", g_trace_stats.graph_calls.load(), dev_sum_ms, graph_ms,
                 graph_ms > dev_sum_ms ? graph_ms - dev_sum_ms : 0.0);
    std::fprintf(stderr, "graph nodes: %" PRIu64 ", wall: %.3f ms\n",
                 g_trace_stats.graph_nodes.load(), graph_ms);

    // Top copied tensors by bytes
    std::vector<std::pair<std::string, rl_tensor_copy_stat>> sorted;
    {
        std::lock_guard<std::mutex> lock(g_copy_mtx);
        sorted = g_copy_stats;
    }
    std::sort(sorted.begin(), sorted.end(), [](const auto & a, const auto & b) {
        return a.second.bytes > b.second.bytes;
    });
    std::fprintf(stderr, "top copied tensors (bytes, ops, dir):\n");
    const size_t n = sorted.size() < 12 ? sorted.size() : 12;
    for (size_t i = 0; i < n; ++i) {
        std::fprintf(stderr, "  %14" PRIu64 " %6" PRIu64 " %s %s\n",
                     sorted[i].second.bytes, sorted[i].second.count,
                     sorted[i].second.is_d2h ? "D2H" : "H2D", sorted[i].first.c_str());
    }
    std::fprintf(stderr, "\n");
}

struct rl_trace_init {
    rl_trace_init() {
        if (rl_trace_enabled()) {
            std::atexit(rl_trace_report);
        }
    }
};
rl_trace_init g_trace_init;

int rl_device_index(ggml_backend_dev_t dev) {
    return static_cast<int>(reinterpret_cast<intptr_t>(dev->context));
}

int rl_device_count_cached() {
    static int cached = -1;
    if (cached < 0) {
        int n = 0;
        if (hipGetDeviceCount(&n) != hipSuccess) {
            n = 0;
        }
        if (n > RL_MAX_DEVICES) {
            n = RL_MAX_DEVICES;
        }
        cached = n;
    }
    return cached;
}

const char * rl_device_name(ggml_backend_dev_t dev) {
    static char names[RL_MAX_DEVICES][32] = {};
    const int i = rl_device_index(dev);
    if (i < 0 || i >= RL_MAX_DEVICES) {
        return "ROCMLITE";
    }
    if (names[i][0] == '\0') {
        std::snprintf(names[i], sizeof(names[i]), "ROCMLITE%d", i);
    }
    return names[i];
}

const char * rl_device_description(ggml_backend_dev_t dev) {
    static char descs[RL_MAX_DEVICES][256] = {};
    const int i = rl_device_index(dev);
    if (i < 0 || i >= RL_MAX_DEVICES) {
        return "RocmLite";
    }
    if (descs[i][0] == '\0') {
        hipDeviceProp_t prop;
        std::memset(&prop, 0, sizeof(prop));
        if (hipGetDeviceProperties(&prop, i) == hipSuccess) {
            std::snprintf(descs[i], sizeof(descs[i]), "%s (RocmLite VALU backend)", prop.name);
        } else {
            std::snprintf(descs[i], sizeof(descs[i]), "RocmLite device %d", i);
        }
    }
    return descs[i];
}

// ---------------------------------------------------------------------------
// Buffer (device memory via hipMalloc)
// ---------------------------------------------------------------------------

struct rl_buffer_ctx {
    void * ptr;
    size_t size;
};

void rl_buffer_free(ggml_backend_buffer_t buffer) {
    rl_buffer_ctx * ctx = static_cast<rl_buffer_ctx *>(buffer->context);
    if (ctx->ptr) {
        hipError_t err = hipFree(ctx->ptr);
        if (err != hipSuccess) {
            GGML_LOG_ERROR("%s: hipFree failed: %s\n", __func__, rl_hip_errstr(err));
        }
    }
    delete ctx;
}

void * rl_buffer_get_base(ggml_backend_buffer_t buffer) {
    rl_buffer_ctx * ctx = static_cast<rl_buffer_ctx *>(buffer->context);
    return ctx->ptr;
}

void rl_h2d_flush();

void rl_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
                             uint8_t value, size_t offset, size_t size) {
    (void) buffer;
    if (size == 0) {
        return;
    }
    rl_h2d_flush();
    hipError_t err = hipMemset(static_cast<char *>(tensor->data) + offset, value, size);
    if (err != hipSuccess) {
        GGML_LOG_ERROR("%s: hipMemset failed: %s\n", __func__, rl_hip_errstr(err));
    }
}

// Pinned double-buffered uploader: overlaps CPU->pinned staging with
// pinned->device DMA so model load is not limited by pageable hipMemcpy.
struct rl_h2d_stage {
    static constexpr size_t CHUNK = 4u << 20;
    char * buf[2] = { nullptr, nullptr };
    hipEvent_t done[2] = { nullptr, nullptr };
    hipStream_t stream = nullptr;
    bool used[2] = { false, false };
    bool pending = false;
    int slot = 0;
    std::mutex mtx;

    bool init() {
        if (stream) {
            return true;
        }
        if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess) {
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            if (hipHostMalloc(reinterpret_cast<void **>(&buf[i]), CHUNK, hipHostMallocDefault) != hipSuccess) {
                return false;
            }
            if (hipEventCreateWithFlags(&done[i], hipEventDisableTiming) != hipSuccess) {
                return false;
            }
        }
        return true;
    }

    hipError_t upload(void * dst, const void * src, size_t size) {
        const char * s = static_cast<const char *>(src);
        char * d = static_cast<char *>(dst);
        size_t off = 0;
        while (off < size) {
            const size_t n = (size - off < CHUNK) ? (size - off) : CHUNK;
            if (used[slot]) {
                const hipError_t ew = hipEventSynchronize(done[slot]);
                if (ew != hipSuccess) {
                    return ew;
                }
            }
            std::memcpy(buf[slot], s + off, n);
            const hipError_t ec = hipMemcpyAsync(d + off, buf[slot], n, hipMemcpyHostToDevice, stream);
            if (ec != hipSuccess) {
                return ec;
            }
            const hipError_t er = hipEventRecord(done[slot], stream);
            if (er != hipSuccess) {
                return er;
            }
            used[slot] = true;
            pending = true;
            slot ^= 1;
            off += n;
        }
        return hipSuccess;
    }

    void flush() {
        if (!pending) {
            return;
        }
        hipStreamSynchronize(stream);
        pending = false;
        used[0] = used[1] = false;
        slot = 0;
    }
};

rl_h2d_stage & rl_h2d_stage_get() {
    static rl_h2d_stage * stage = new rl_h2d_stage();
    return *stage;
}

// H2D mode: 0 = measured choice (default), 1 = pinned staging ring,
// 2 = queued async pageable copies (parallel tensor reads), 3 = blocking copy.
int rl_h2d_mode() {
    static const int mode = []() {
        const char * v = std::getenv("GGML_ROCMLITE_H2D_MODE");
        const int m = v ? std::atoi(v) : 0;
        return (m >= 1 && m <= 3) ? m : 0;
    }();
    return mode;
}

// Which pageable path is faster, measured once (Kraken's aperture rule,
// vram_guard.hpp): the pinned DMA rate against the driver-staged blocking copy
// at the same size. A wide aperture (Resizable BAR / SAM on) lets the driver
// stage the pageable source itself, so the blocking copy lands near the pinned
// rate and the ring's host memcpy is pure overhead. A narrow aperture keeps the
// ring. `hipDeviceAttributeIsLargeBar` is NOT used: WDDM reports 0 with ReBAR on.
bool rl_h2d_use_blocking() {
    static const bool use = []() {
        const size_t bytes = size_t(16) << 20;
        void * d = nullptr;
        void * hp = nullptr;
        void * hpin = nullptr;
        if (hipMalloc(&d, bytes) != hipSuccess) {
            return false;
        }
        hp = std::malloc(bytes);
        if (hp == nullptr || hipHostMalloc(&hpin, bytes, hipHostMallocDefault) != hipSuccess) {
            if (hp) std::free(hp);
            hipFree(d);
            return false;
        }
        std::memset(hp, 1, bytes);
        std::memset(hpin, 1, bytes);
        auto ms = [&](auto && fn) {
            fn();
            hipDeviceSynchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 3; ++i) {
                fn();
            }
            hipDeviceSynchronize();
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / 3.0;
        };
        const double ms_block = ms([&]() { hipMemcpy(d, hp, bytes, hipMemcpyHostToDevice); });
        hipStream_t s = nullptr;
        hipStreamCreateWithFlags(&s, hipStreamNonBlocking);
        const double ms_pin = ms([&]() { hipMemcpyAsync(d, hpin, bytes, hipMemcpyHostToDevice, s); });
        hipStreamDestroy(s);
        const bool wide = ms_block <= ms_pin * 2.0; // blocking >= pinned/2
        GGML_LOG_INFO("%s: 16 MiB pageable %.1f GB/s vs pinned %.1f GB/s -> %s aperture, using %s\n",
                      __func__,
                      bytes / (ms_block * 1.0e6), bytes / (ms_pin * 1.0e6),
                      wide ? "wide" : "narrow", wide ? "driver-staged blocking copy" : "pinned staging ring");
        std::free(hp);
        hipHostFree(hpin);
        hipFree(d);
        return wide;
    }();
    return use;
}

void rl_h2d_flush() {
    rl_h2d_stage & st = rl_h2d_stage_get();
    std::lock_guard<std::mutex> lock(st.mtx);
    st.flush();
}

// Queued async copy directly from a pageable source on the upload stream.
// The copies pipeline (parallel tensor reads); one fence per graph compute.
hipError_t rl_h2d_async(void * dst, const void * src, size_t size) {
    rl_h2d_stage & st = rl_h2d_stage_get();
    std::lock_guard<std::mutex> lock(st.mtx);
    if (!st.init()) {
        return hipMemcpy(dst, src, size, hipMemcpyHostToDevice);
    }
    const hipError_t e = hipMemcpyAsync(dst, src, size, hipMemcpyHostToDevice, st.stream);
    if (e == hipSuccess) {
        st.pending = true;
    }
    return e;
}

void rl_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
                          const void * data, size_t offset, size_t size) {
    (void) buffer;
    if (size == 0) {
        return;
    }
    const bool trace = rl_trace_enabled();
    const uint64_t t0 = trace ? rl_now_ns() : 0;
    void * dst = static_cast<char *>(tensor->data) + offset;
    hipError_t err;
    const int mode = rl_h2d_mode();
    // Queued async copies read the source later, so they are only safe while
    // the source outlives the queue: model weights come from the mmap'd GGUF,
    // which lives as long as the model. Everything else copies synchronously.
    const bool can_queue = size >= (2u << 20) &&
        buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    if (can_queue && (mode == 2 || (mode == 0 && rl_h2d_use_blocking()))) {
        err = rl_h2d_async(dst, data, size);
    } else if (can_queue && (mode == 1 || mode == 0)) {
        rl_h2d_stage & st = rl_h2d_stage_get();
        std::lock_guard<std::mutex> lock(st.mtx);
        if (st.init()) {
            err = st.upload(dst, data, size);
        } else {
            err = hipMemcpy(dst, data, size, hipMemcpyHostToDevice);
        }
    } else {
        err = hipMemcpy(dst, data, size, hipMemcpyHostToDevice);
    }
    if (err != hipSuccess) {
        GGML_LOG_ERROR("%s: hipMemcpy H2D failed (%zu bytes): %s\n", __func__, size, rl_hip_errstr(err));
    }
    if (trace) {
        g_trace_stats.calls[RL_CAT_H2D].fetch_add(1);
        g_trace_stats.bytes[RL_CAT_H2D].fetch_add(size);
        g_trace_stats.host_ns[RL_CAT_H2D].fetch_add(rl_now_ns() - t0);
        rl_trace_record_copy(tensor->name, size, false);
    }
}

void rl_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor,
                          void * data, size_t offset, size_t size) {
    (void) buffer;
    if (size == 0) {
        return;
    }
    rl_h2d_flush();
    const bool trace = rl_trace_enabled();
    const uint64_t t0 = trace ? rl_now_ns() : 0;
    hipError_t err = hipMemcpy(data, static_cast<const char *>(tensor->data) + offset, size, hipMemcpyDeviceToHost);
    if (err != hipSuccess) {
        GGML_LOG_ERROR("%s: hipMemcpy D2H failed (%zu bytes): %s\n", __func__, size, rl_hip_errstr(err));
    }
    if (trace) {
        g_trace_stats.calls[RL_CAT_D2H].fetch_add(1);
        g_trace_stats.bytes[RL_CAT_D2H].fetch_add(size);
        g_trace_stats.host_ns[RL_CAT_D2H].fetch_add(rl_now_ns() - t0);
        rl_trace_record_copy(tensor->name, size, true);
    }
}

void rl_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    rl_buffer_ctx * ctx = static_cast<rl_buffer_ctx *>(buffer->context);
    if (ctx->size == 0) {
        return;
    }
    // Weight buffers are fully written by the loader; clearing them would just
    // burn VRAM bandwidth (and force a full-model memset on every load). KV and
    // compute buffers still need zero-init semantics.
    if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return;
    }
    rl_h2d_flush();
    hipError_t err = hipMemset(ctx->ptr, value, ctx->size);
    if (err != hipSuccess) {
        GGML_LOG_ERROR("%s: hipMemset failed: %s\n", __func__, rl_hip_errstr(err));
    }
}

const ggml_backend_buffer_i rl_buffer_iface = {
    /* .free_buffer   = */ rl_buffer_free,
    /* .get_base      = */ rl_buffer_get_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ rl_buffer_memset_tensor,
    /* .set_tensor    = */ rl_buffer_set_tensor,
    /* .get_tensor    = */ rl_buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ rl_buffer_clear,
    /* .reset         = */ nullptr,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

ggml_backend_buffer_t rl_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    (void) buft;
    void * ptr = nullptr;
    const size_t alloc_size = size > 0 ? size : 1;
    hipError_t err = hipMalloc(&ptr, alloc_size);
    if (err != hipSuccess) {
        GGML_LOG_ERROR("%s: hipMalloc(%zu) failed: %s\n", __func__, alloc_size, rl_hip_errstr(err));
        return nullptr;
    }
    rl_buffer_ctx * ctx = new rl_buffer_ctx{ ptr, size };
    return ggml_backend_buffer_init(buft, rl_buffer_iface, ctx, size);
}

size_t rl_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return 256;
}

bool rl_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return false;
}

const char * rl_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return "ROCMLite";
}

ggml_backend_buffer_type_t rl_buffer_type() {
    static ggml_backend_buffer_type buft = {};
    static bool inited = false;
    if (!inited) {
        buft.iface.get_name       = rl_buffer_type_get_name;
        buft.iface.alloc_buffer   = rl_buffer_type_alloc_buffer;
        buft.iface.alloc_buffer_n = nullptr;
        buft.iface.get_alignment  = rl_buffer_type_get_alignment;
        buft.iface.get_max_size   = nullptr;
        buft.iface.get_alloc_size = nullptr;
        buft.iface.get_alloc_size_n = nullptr;
        buft.iface.is_host        = rl_buffer_type_is_host;
        buft.device = nullptr;
        buft.context = nullptr;
        inited = true;
    }
    return &buft;
}

// ---------------------------------------------------------------------------
// Backend
// ---------------------------------------------------------------------------

struct rl_backend_ctx {
    int device;
    void * scratch = nullptr;
    size_t scratch_bytes = 0;
    void * cap_exec = nullptr;      // hipGraphExec_t for stable-shape graphs
    unsigned long long cap_key = 0; // structure+pointer key of the captured graph
    bool cap_attempt = true;        // capture allowed (disabled after a failed capture)
    int cap_count = 0;              // bounded recaptures
    unsigned long long seen_key = 0;
    bool have_seen = false;         // capture only on repeated (stable) shapes
    bool scratch_grew = false;      // set when ensure_scratch allocates
#ifdef RL_HAVE_HIPBLASLT
    rl_lt_ctx * lt = nullptr;
#endif
};

static const char * rl_backend_get_name(ggml_backend_t backend) {
    (void) backend;
    return "ROCMLite";
}

static void rl_backend_free(ggml_backend_t backend) {
    rl_backend_ctx * ctx = static_cast<rl_backend_ctx *>(backend->context);
    rl_h2d_flush();
    if (ctx && ctx->cap_exec) {
        hipGraphExecDestroy((hipGraphExec_t) ctx->cap_exec);
        ctx->cap_exec = nullptr;
    }
    if (ctx && ctx->scratch) {
        hipDeviceSynchronize();
        hipFree(ctx->scratch);
        ctx->scratch = nullptr;
        ctx->scratch_bytes = 0;
    }
#ifdef RL_HAVE_HIPBLASLT
    if (ctx && ctx->lt) {
        rl_lt_destroy(ctx->lt);
    }
#endif
    delete ctx;
    delete backend;
}

struct rl_pending_ev {
    int cat;
    hipEvent_t e0;
    hipEvent_t e1;
    uint64_t host_ns;
};

// FNV-1a over graph structure + tensor pointers: identical sequence => replay.
static unsigned long long rl_graph_key(const struct ggml_cgraph * cgraph) {
    unsigned long long h = 1469598103934665603ULL;
    auto mix = [&](unsigned long long v) {
        for (int i = 0; i < 8; ++i) { h ^= (v & 0xFFULL); h *= 1099511628211ULL; v >>= 8; }
    };
    mix((unsigned long long) cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const struct ggml_tensor * n = cgraph->nodes[i];
        if (n == nullptr) { mix(0xDEAD); continue; }
        mix((unsigned long long) n->op);
        mix((unsigned long long) n->type);
        mix((unsigned long long) (uintptr_t) n->data);
        mix((unsigned long long) n->ne[0]); mix((unsigned long long) n->ne[1]);
        mix((unsigned long long) n->ne[2]); mix((unsigned long long) n->ne[3]);
        for (int k = 0; k < 4; ++k) mix((unsigned long long) (uintptr_t) n->src[k]);
    }
    return h;
}

static enum ggml_status rl_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    rl_backend_ctx * ctx = static_cast<rl_backend_ctx *>(backend->context);
    hipError_t err = hipSetDevice(ctx->device);
    if (err != hipSuccess) {
        GGML_LOG_ERROR("%s: hipSetDevice failed: %s\n", __func__, rl_hip_errstr(err));
        return GGML_STATUS_FAILED;
    }

    rl_h2d_flush();
    ctx->scratch_grew = false;
    bool trace = rl_trace_enabled();
    const uint64_t t_start = trace ? rl_now_ns() : 0;
    std::vector<rl_pending_ev> pending;

    // Per-step graph capture/replay (A/B: GGML_ROCMLITE_GRAPH_CAP=1).
    // Replay only when the structure AND all tensor pointers are identical;
    // capture is attempted after warm-up (scratch stable, no allocs mid-loop).
    bool capturing = false;
    if (std::getenv("GGML_ROCMLITE_GRAPH_CAP") != nullptr) {
        const unsigned long long gkey = rl_graph_key(cgraph);
        if (ctx->cap_exec != nullptr && gkey == ctx->cap_key) {
            hipError_t rerr = hipGraphLaunch((hipGraphExec_t) ctx->cap_exec, hipStreamPerThread);
            if (rerr == hipSuccess) {
                trace = false;
                return GGML_STATUS_SUCCESS;
            }
            GGML_LOG_ERROR("%s: hipGraphLaunch failed: %s\n", __func__, rl_hip_errstr(rerr));
            return GGML_STATUS_FAILED;
        }
        if (ctx->cap_attempt && ctx->cap_count < 4 && ctx->scratch != nullptr &&
            ctx->have_seen && gkey == ctx->seen_key && !ctx->scratch_grew) {
            if (hipStreamBeginCapture(hipStreamPerThread, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                capturing = true;
                trace = false; // event timing would distort capture
            } else {
                ctx->cap_attempt = false;
            }
        }
        ctx->seen_key = gkey;
        ctx->have_seen = true;
    }

    auto run = [&](int cat, auto && fn) -> bool {
        rl_pending_ev ev{ cat, nullptr, nullptr, 0 };
        if (trace) {
            hipEventCreate(&ev.e0);
            hipEventCreate(&ev.e1);
            hipEventRecord(ev.e0, nullptr);
            ev.host_ns = rl_now_ns();
        }
        const int rc = fn();
        if (trace) {
            hipEventRecord(ev.e1, nullptr);
            ev.host_ns = rl_now_ns() - ev.host_ns;
            pending.push_back(ev);
        }
        if (rc != 0) {
            GGML_LOG_ERROR("%s: %s launch failed: %s\n", __func__, rl_cat_name(cat),
                           rl_hip_errstr(static_cast<hipError_t>(rc)));
            return false;
        }
        return true;
    };

    auto ensure_scratch = [&](size_t need) -> bool {
        if (need <= ctx->scratch_bytes) {
            return true;
        }
        if (ctx->scratch) {
            hipDeviceSynchronize();
            hipFree(ctx->scratch);
            ctx->scratch = nullptr;
            ctx->scratch_bytes = 0;
        }
        const size_t cap = need + need / 4;
        if (hipMalloc(&ctx->scratch, cap) != hipSuccess) {
            ctx->scratch = nullptr;
            ctx->scratch_bytes = 0;
            return false;
        }
        ctx->scratch_bytes = cap;
        ctx->scratch_grew = true;
        return true;
    };

    // Pre-scan: skip standalone RMS_NORM (and its weight MUL) when all consumers
    // are fast-path MUL_MAT(_ID) that will fuse rms_norm(+weight)+quant_q8.
    // Gated by GGML_ROCMLITE_FUSE_RMS to allow A/B and safe rollback.
    std::vector<uint8_t> skip_node(cgraph->n_nodes, 0);
    const bool fuse_rms_scan = std::getenv("GGML_ROCMLITE_NO_FUSE_RMS") == nullptr;
    auto is_fast_mm = [&](const ggml_tensor *u, int s) -> bool {
        const bool is_mm = (u->op == GGML_OP_MUL_MAT || u->op == GGML_OP_MUL_MAT_ID);
        const struct ggml_tensor * mm_src0 = u->src[0];
        const int mm_k = (mm_src0 != nullptr) ? static_cast<int>(mm_src0->ne[0]) : 0;
        const int mm_qtype = (mm_src0 != nullptr) ? rl_qtype(mm_src0->type) : -1;
        return is_mm && (s == 1) && rl_int8_act_enabled() && (mm_k % 32 == 0) && (mm_qtype >= 0);
    };
    if (fuse_rms_scan) {
        for (int i = 0; i < cgraph->n_nodes; i++) {
            struct ggml_tensor * n = cgraph->nodes[i];
            if (n == nullptr || n->op != GGML_OP_RMS_NORM) continue;
            if (n->type != GGML_TYPE_F32 || n->src[0] == nullptr || n->src[0]->type != GGML_TYPE_F32) continue;
            if (!ggml_is_contiguous(n->src[0]) || n->src[0]->ne[0] != n->ne[0]) continue;
            bool has_use = false;
            bool all_fusable = true;
            std::vector<int> muls_to_skip;
            for (int j = 0; j < cgraph->n_nodes; j++) {
                const struct ggml_tensor * u = cgraph->nodes[j];
                if (u == nullptr) continue;
                for (int s = 0; s < GGML_MAX_SRC; s++) {
                    if (u->src[s] != n) continue;
                    has_use = true;
                    if (is_fast_mm(u, s)) {
                        continue;
                    }
                    // Allow RMS_NORM -> MUL(weight) -> fast MUL_MAT
                    if (u->op == GGML_OP_MUL && u->type == GGML_TYPE_F32) {
                        const ggml_tensor * w = (u->src[0] == n) ? u->src[1] : u->src[0];
                        const bool w_ok = (w != nullptr && w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && w->ne[0] == n->ne[0]);
                        bool mul_ok = w_ok;
                        bool mul_used = false;
                        for (int j2 = 0; j2 < cgraph->n_nodes; j2++) {
                            const struct ggml_tensor * u2 = cgraph->nodes[j2];
                            if (u2 == nullptr) continue;
                            for (int s2 = 0; s2 < GGML_MAX_SRC; s2++) {
                                if (u2->src[s2] != u) continue;
                                mul_used = true;
                                if (!is_fast_mm(u2, s2)) mul_ok = false;
                            }
                        }
                        if (mul_used && mul_ok) {
                            muls_to_skip.push_back(j);
                            continue;
                        }
                    }
                    all_fusable = false;
                }
            }
            if (has_use && all_fusable) {
                skip_node[i] = 1;
                for (int mj : muls_to_skip) skip_node[mj] = 1;
            }
        }
        if (std::getenv("GGML_ROCMLITE_DEBUG_SKIP")) {
            int skipped=0; for(int k=0;k<cgraph->n_nodes;k++) skipped+=skip_node[k];
            fprintf(stderr, "[rocmlite-skip] total skipped=%d/%d\n", skipped, cgraph->n_nodes);
        }
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (ggml_nelements(node) == 0) {
            continue;
        }
        if (skip_node[i]) {
            continue;
        }
        if (trace) {
            g_trace_stats.graph_nodes.fetch_add(1);
        }
        switch (node->op) {
            case GGML_OP_MUL_MAT: {
                const struct ggml_tensor * src0 = node->src[0];
                const struct ggml_tensor * src1 = node->src[1];
                const int N = static_cast<int>(src0->ne[1]);
                const int K = static_cast<int>(src0->ne[0]);
                const int M = static_cast<int>(src1->ne[1]);
                const int64_t row_stride = src0->nb[1];
                const int qtype = rl_qtype(src0->type);
                if (qtype >= 0) {
                    const int cat = RL_CAT_MUL_MAT_Q4K + qtype;
                    int8_t * qx = nullptr;
                    float * sx = nullptr;
                    float * sxs = nullptr;
                    bool use_fast = false;
                    if (rl_int8_act_enabled() && K % 32 == 0) {
                        const int64_t nb32 = K / 32;
                        const size_t qx_bytes = (static_cast<size_t>(M) * K + 63u) & ~size_t(63u);
                        const size_t s_bytes = (static_cast<size_t>(M) * nb32 * 4u + 63u) & ~size_t(63u);
                        if (ensure_scratch(qx_bytes + 2 * s_bytes)) {
                            qx = static_cast<int8_t *>(ctx->scratch);
                            sx = reinterpret_cast<float *>(static_cast<char *>(ctx->scratch) + qx_bytes);
                            sxs = reinterpret_cast<float *>(static_cast<char *>(ctx->scratch) + qx_bytes + s_bytes);
                            // Fuse RMS_NORM(+weight)*Q8 when src1 is RMS_NORM or MUL(RMS_NORM,weight).
                            const ggml_tensor * rms_node = nullptr;
                            const ggml_tensor * rms_w = nullptr;
                            if (src1->op == GGML_OP_RMS_NORM) {
                                rms_node = src1;
                            } else if (src1->op == GGML_OP_MUL) {
                                if (src1->src[0] && src1->src[0]->op == GGML_OP_RMS_NORM) { rms_node = src1->src[0]; rms_w = src1->src[1]; }
                                else if (src1->src[1] && src1->src[1]->op == GGML_OP_RMS_NORM) { rms_node = src1->src[1]; rms_w = src1->src[0]; }
                            }
                            const bool fuse_rms_base = (std::getenv("GGML_ROCMLITE_NO_FUSE_RMS") == nullptr) &&
                                                        (rms_node != nullptr) &&
                                                        rms_node->src[0] != nullptr &&
                                                        rms_node->src[0]->type == GGML_TYPE_F32 &&
                                                        ggml_is_contiguous(rms_node->src[0]) &&
                                                        rms_node->src[0]->ne[0] == (int64_t)K;
                            const bool fuse_rms_w = fuse_rms_base && rms_w != nullptr && rms_w->type == GGML_TYPE_F32 &&
                                                    ggml_is_contiguous(rms_w) && rms_w->ne[0] == (int64_t)K;
                            // Only fuse plain RMS_NORM when there is no weight MUL; MUL case requires weight fuse.
                            const bool fuse_rms_plain = fuse_rms_base && (rms_w == nullptr) && (src1->op == GGML_OP_RMS_NORM);
                            if (fuse_rms_w) {
                                const float eps = rl_param_f32(rms_node, 0);
                                if (!run(RL_CAT_QUANT_Q8, [&]() {
                                        return rl_launch_rms_norm_w_quant_q8(
                                            static_cast<const float *>(rms_node->src[0]->data),
                                            static_cast<const float *>(rms_w->data),
                                            qx, sx, sxs, K, M, eps);
                                    })) {
                                    return GGML_STATUS_FAILED;
                                }
                            } else if (fuse_rms_plain) {
                                const float eps = rl_param_f32(rms_node, 0);
                                if (!run(RL_CAT_QUANT_Q8, [&]() {
                                        return rl_launch_rms_norm_quant_q8(
                                            static_cast<const float *>(rms_node->src[0]->data),
                                            qx, sx, sxs, K, M, eps);
                                    })) {
                                    return GGML_STATUS_FAILED;
                                }
                            } else {
                                if (!run(RL_CAT_QUANT_Q8, [&]() {
                                        return rl_launch_quantize_q8(static_cast<const float *>(src1->data),
                                                                     qx, sx, sxs, M, K);
                                    })) {
                                    return GGML_STATUS_FAILED;
                                }
                            }
                            use_fast = true;
                        }
                    }
                    if (!run(cat, [&]() {
                            if (use_fast) {
                                return rl_launch_mul_mat_q8a(qtype, src0->data, qx, sx, sxs,
                                                             static_cast<float *>(node->data),
                                                             N, K, M, row_stride);
                            }
                            return rl_launch_mul_mat_q(qtype, src0->data, static_cast<const float *>(src1->data),
                                                       static_cast<float *>(node->data), N, K, M, row_stride);
                        })) {
                        return GGML_STATUS_FAILED;
                    }
                } else {
#ifdef RL_HAVE_HIPBLASLT
                    if (!ctx->lt) {
                        GGML_LOG_ERROR("%s: hipBLASLt handle unavailable for %s\n", __func__, ggml_op_desc(node));
                        return GGML_STATUS_FAILED;
                    }
                    const int src0_f16 = src0->type == GGML_TYPE_F16 ? 1 : 0;
                    const int dst_f16  = node->type == GGML_TYPE_F16 ? 1 : 0;
                    if (!run(RL_CAT_MUL_MAT_LT, [&]() {
                            return rl_lt_mul_mat(ctx->lt, src0_f16, src0->data,
                                                 static_cast<const float *>(src1->data),
                                                 node->data, dst_f16, N, K, M);
                        })) {
                        return GGML_STATUS_FAILED;
                    }
#else
                    GGML_LOG_ERROR("%s: unsupported MUL_MAT type %s (hipBLASLt path disabled)\n",
                                   __func__, ggml_type_name(src0->type));
                    return GGML_STATUS_FAILED;
#endif
                }
                break;
            }
            case GGML_OP_MUL_MAT_ID: {
                const struct ggml_tensor * src0 = node->src[0];
                const struct ggml_tensor * src1 = node->src[1];
                const struct ggml_tensor * ids  = node->src[2];
                const int qtype = rl_qtype(src0->type);
                const int N = static_cast<int>(src0->ne[1]);
                const int K = static_cast<int>(src0->ne[0]);
                const int n_tokens = static_cast<int>(ids->ne[1]);
                const int n_expert_used = static_cast<int>(ids->ne[0]);
                const int ne11 = static_cast<int>(src1->ne[1]);
                int8_t * qx = nullptr;
                float * sx = nullptr;
                float * sxs = nullptr;
                bool use_fast = false;
                int32_t * pos_tok = nullptr; int32_t * pos_slot = nullptr; int32_t * pos_expert = nullptr;
                size_t grouped_extra = 0;
                {
                    const char * idgroup_env0 = std::getenv("GGML_ROCMLITE_ID_GROUPED");
                    const int n_expert_all0 = static_cast<int>(src0->ne[2]);
                    if ((idgroup_env0 != nullptr && idgroup_env0[0] == '1') && (src0->type == GGML_TYPE_Q4_K) &&
                        n_expert_all0 > 0 && n_expert_all0 <= 1024 && (n_tokens * n_expert_used) >= 16) {
                        grouped_extra = (size_t)(n_tokens * n_expert_used) * 3 * sizeof(int32_t);
                    }
                }
                if (rl_int8_act_enabled() && K % 32 == 0) {
                    const int rows = n_tokens * ne11;
                    const int64_t nb32 = K / 32;
                    const size_t qx_bytes = (static_cast<size_t>(rows) * K + 63u) & ~size_t(63u);
                    const size_t s_bytes = (static_cast<size_t>(rows) * nb32 * 4u + 63u) & ~size_t(63u);
                    if (ensure_scratch(qx_bytes + 2 * s_bytes + grouped_extra)) {
                        qx = static_cast<int8_t *>(ctx->scratch);
                        sx = reinterpret_cast<float *>(static_cast<char *>(ctx->scratch) + qx_bytes);
                        sxs = reinterpret_cast<float *>(static_cast<char *>(ctx->scratch) + qx_bytes + s_bytes);
                        const ggml_tensor * rms_node = nullptr;
                        const ggml_tensor * rms_w = nullptr;
                        if (src1->op == GGML_OP_RMS_NORM) {
                            rms_node = src1;
                        } else if (src1->op == GGML_OP_MUL) {
                            if (src1->src[0] && src1->src[0]->op == GGML_OP_RMS_NORM) { rms_node = src1->src[0]; rms_w = src1->src[1]; }
                            else if (src1->src[1] && src1->src[1]->op == GGML_OP_RMS_NORM) { rms_node = src1->src[1]; rms_w = src1->src[0]; }
                        }
                        const bool fuse_rms_base = (std::getenv("GGML_ROCMLITE_NO_FUSE_RMS") == nullptr) && (rms_node != nullptr) && rms_node->src[0] != nullptr && rms_node->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(rms_node->src[0]) && rms_node->src[0]->ne[0] == (int64_t)K;
                        const bool fuse_rms_w = fuse_rms_base && rms_w != nullptr && rms_w->type == GGML_TYPE_F32 && ggml_is_contiguous(rms_w) && rms_w->ne[0] == (int64_t)K;
                        const bool fuse_rms_plain = fuse_rms_base && (rms_w == nullptr) && (src1->op == GGML_OP_RMS_NORM);
                        if (fuse_rms_w) {
                            const float eps = rl_param_f32(rms_node, 0);
                            if (!run(RL_CAT_QUANT_Q8, [&]() {
                                    return rl_launch_rms_norm_w_quant_q8(
                                        static_cast<const float *>(rms_node->src[0]->data),
                                        static_cast<const float *>(rms_w->data),
                                        qx, sx, sxs, K, rows, eps);
                                })) {
                                return GGML_STATUS_FAILED;
                            }
                        } else if (fuse_rms_plain) {
                            const float eps = rl_param_f32(rms_node, 0);
                            if (!run(RL_CAT_QUANT_Q8, [&]() {
                                    return rl_launch_rms_norm_quant_q8(
                                        static_cast<const float *>(rms_node->src[0]->data),
                                        qx, sx, sxs, K, rows, eps);
                                })) {
                                return GGML_STATUS_FAILED;
                            }
                        } else {
                            if (!run(RL_CAT_QUANT_Q8, [&]() {
                                    return rl_launch_quantize_q8(static_cast<const float *>(src1->data),
                                                                 qx, sx, sxs, rows, K);
                                })) {
                                return GGML_STATUS_FAILED;
                            }
                        }
                        use_fast = true;
                    }
                }
                const int n_expert_all = static_cast<int>(src0->ne[2]);
                const bool use_grouped = grouped_extra != 0 && use_fast && qtype == 0;
                const size_t qx_bytes_g = (static_cast<size_t>(n_tokens * ne11) * K + 63u) & ~size_t(63u);
                const size_t s_bytes_g = (static_cast<size_t>(n_tokens * ne11) * (K / 32) * 4u + 63u) & ~size_t(63u);
                if (!run(RL_CAT_MUL_MAT_ID, [&]() {
                        if (use_fast && use_grouped) {
                            uint8_t * sb = static_cast<uint8_t *>(ctx->scratch) + qx_bytes_g + 2 * s_bytes_g;
                            pos_tok = reinterpret_cast<int32_t *>(sb);
                            pos_slot = reinterpret_cast<int32_t *>(sb + (size_t)(n_tokens * n_expert_used) * 4);
                            pos_expert = reinterpret_cast<int32_t *>(sb + 2 * (size_t)(n_tokens * n_expert_used) * 4);
                            return rl_launch_mul_mat_id_q8a_grouped(qtype, src0->data, qx, sx, sxs,
                                                            static_cast<const int32_t *>(ids->data),
                                                            static_cast<float *>(node->data),
                                                            N, K, n_tokens, n_expert_used, ne11, n_expert_all,
                                                            (int64_t) src0->nb[1], (int64_t) src0->nb[2],
                                                            (int64_t) ids->nb[1],
                                                            pos_tok, pos_slot, pos_expert, 16);
                        }
                        if (use_fast) {
                            return rl_launch_mul_mat_id_q8a(qtype, src0->data, qx, sx, sxs,
                                                            static_cast<const int32_t *>(ids->data),
                                                            static_cast<float *>(node->data),
                                                            N, K, n_tokens, n_expert_used, ne11,
                                                            (int64_t) src0->nb[1], (int64_t) src0->nb[2],
                                                            (int64_t) ids->nb[1]);
                        }
                        return rl_launch_mul_mat_id_q(qtype, src0->data,
                                                      static_cast<const float *>(src1->data),
                                                      static_cast<const int32_t *>(ids->data),
                                                      static_cast<float *>(node->data),
                                                      N, K, n_tokens, n_expert_used, ne11,
                                                      (int64_t) src0->nb[1], (int64_t) src0->nb[2],
                                                      (int64_t) ids->nb[1]);
                    })) {
                    return GGML_STATUS_FAILED;
                }
                break;
            }
            case GGML_OP_SOFT_MAX: {
                const struct ggml_tensor * src0 = node->src[0];
                const float scale = rl_param_f32(node, 0);
                const int64_t ne0 = node->ne[0];
                const int64_t rows = ggml_nrows(node);
                if (!run(RL_CAT_SOFT_MAX, [&]() {
                        return rl_launch_soft_max(static_cast<const float *>(src0->data),
                                                  static_cast<float *>(node->data), ne0, rows, scale);
                    })) {
                    return GGML_STATUS_FAILED;
                }
                break;
            }
            case GGML_OP_ARGSORT: {
                const struct ggml_tensor * src0 = node->src[0];
                const int order = rl_param_i32(node, 0);
                const int64_t ne0 = src0->ne[0];
                const int64_t rows = ggml_nrows(src0);
                if (!run(RL_CAT_ARGSORT, [&]() {
                        return rl_launch_argsort(static_cast<const float *>(src0->data),
                                                 static_cast<int32_t *>(node->data),
                                                 ne0, rows, order == GGML_SORT_ORDER_DESC ? 1 : 0);
                    })) {
                    return GGML_STATUS_FAILED;
                }
                break;
            }
            case GGML_OP_REPEAT: {
                const struct ggml_tensor * src0 = node->src[0];
                const int64_t dst_ne[4] = { node->ne[0], node->ne[1], node->ne[2], node->ne[3] };
                const int64_t src_ne[4] = { src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3] };
                const int elem_bytes = (int) ggml_type_size(node->type);
                if (!run(RL_CAT_REPEAT, [&]() {
                        return rl_launch_repeat(src0->data, node->data, elem_bytes,
                                                dst_ne, src_ne, ggml_nelements(node));
                    })) {
                        return GGML_STATUS_FAILED;
                    }
                break;
            }
            case GGML_OP_CONCAT: {
                const struct ggml_tensor * a = node->src[0];
                const struct ggml_tensor * b = node->src[1];
                const int dim = rl_param_i32(node, 0);
                const int64_t a_ne[4] = { a->ne[0], a->ne[1], a->ne[2], a->ne[3] };
                const int64_t b_ne[4] = { b->ne[0], b->ne[1], b->ne[2], b->ne[3] };
                const int64_t d_ne[4] = { node->ne[0], node->ne[1], node->ne[2], node->ne[3] };
                const int64_t a_nb[4] = { (int64_t) a->nb[0], (int64_t) a->nb[1], (int64_t) a->nb[2], (int64_t) a->nb[3] };
                const int64_t b_nb[4] = { (int64_t) b->nb[0], (int64_t) b->nb[1], (int64_t) b->nb[2], (int64_t) b->nb[3] };
                const int elem_bytes = (int) ggml_type_size(node->type);
                if (!run(RL_CAT_CONCAT, [&]() {
                        return rl_launch_concat(a->data, b->data, node->data, elem_bytes,
                                                a_ne, b_ne, d_ne, a_nb, b_nb, dim, ggml_nelements(node));
                    })) {
                    return GGML_STATUS_FAILED;
                }
                break;
            }
            case GGML_OP_GET_ROWS: {
                const struct ggml_tensor * src0 = node->src[0];
                const struct ggml_tensor * src1 = node->src[1];
                const int n_embd = static_cast<int>(src0->ne[0]);
                const int n_rows = static_cast<int>(src0->ne[1]);
                const int n_tokens = static_cast<int>(src1->ne[0]);
                const int64_t row_stride = src0->nb[1];
                (void) row_stride;
                const int gqtype = rl_qtype(src0->type);
                const bool quant = gqtype >= 0;
                const int ttype = quant ? gqtype : (src0->type == GGML_TYPE_F32 ? 4 : 5);
                const int64_t s0_nb[4] = { (int64_t) src0->nb[0], (int64_t) src0->nb[1], (int64_t) src0->nb[2], (int64_t) src0->nb[3] };
                const int64_t s1_nb[4] = { (int64_t) src1->nb[0], (int64_t) src1->nb[1], (int64_t) src1->nb[2], (int64_t) src1->nb[3] };
                int get_rc = 0;
                if (!run(RL_CAT_GET_ROWS, [&]() {
                        get_rc = rl_launch_get_rows_general(ttype, src0->data, src1->data,
                                                            static_cast<float *>(node->data),
                                                            src0->ne[0], src0->ne[1],
                                                            src1->ne[0], src0->ne[2], src0->ne[3],
                                                            s0_nb, s1_nb);
                        return get_rc;
                    })) {
                    GGML_LOG_ERROR("%s: get_rows failed rc=%d node=%s src0=%s(type=%s ne=%lld,%lld,%lld,%lld) src1=%s(type=%s ne=%lld,%lld,%lld,%lld) out ne=%lld,%lld,%lld,%lld quant=%d n_tokens=%d\n",
                                   __func__, get_rc, node->name, src0->name, ggml_type_name(src0->type),
                                   (long long) src0->ne[0], (long long) src0->ne[1], (long long) src0->ne[2], (long long) src0->ne[3],
                                   src1->name, ggml_type_name(src1->type),
                                   (long long) src1->ne[0], (long long) src1->ne[1], (long long) src1->ne[2], (long long) src1->ne[3],
                                   (long long) node->ne[0], (long long) node->ne[1], (long long) node->ne[2], (long long) node->ne[3],
                                   (int) quant, n_tokens);
                    return GGML_STATUS_FAILED;
                }
                break;
            }
            case GGML_OP_SET_ROWS: {
                const struct ggml_tensor * values = node->src[0];
                const struct ggml_tensor * idx    = node->src[1];
                const int nc = static_cast<int>(values->ne[0]);
                const int nr = static_cast<int>(values->ne[1]);
                const int64_t dnb[4] = { (int64_t) node->nb[0], (int64_t) node->nb[1], (int64_t) node->nb[2], (int64_t) node->nb[3] };
                const int64_t snb[4] = { (int64_t) values->nb[0], (int64_t) values->nb[1], (int64_t) values->nb[2], (int64_t) values->nb[3] };
                const int64_t inb[4] = { (int64_t) idx->nb[0], (int64_t) idx->nb[1], (int64_t) idx->nb[2], (int64_t) idx->nb[3] };
                if (!run(RL_CAT_SET_ROWS, [&]() {
                        return rl_launch_set_rows(node->data, node->type == GGML_TYPE_F16, dnb,
                                                  values->data, values->type == GGML_TYPE_F16, snb,
                                                  idx->data, idx->type == GGML_TYPE_I64, inb,
                                                  nc, nr,
                                                  static_cast<int>(values->ne[2]), static_cast<int>(values->ne[3]),
                                                  static_cast<int>(idx->ne[1]), static_cast<int>(idx->ne[2]));
                    })) {
                    return GGML_STATUS_FAILED;
                }
                break;
            }
            case GGML_OP_RMS_NORM: {
                const struct ggml_tensor * src0 = node->src[0];
                const int n = static_cast<int>(node->ne[0]);
                const int rows = static_cast<int>(ggml_nrows(node));
                const float eps = rl_param_f32(node, 0);
                if (!run(RL_CAT_RMS_NORM, [&]() {
                        return rl_launch_rms_norm(static_cast<const float *>(src0->data),
                                                  static_cast<float *>(node->data), n, rows,
                                                  static_cast<int>(src0->ne[1]), static_cast<int>(src0->ne[2]),
                                                  static_cast<int>(src0->ne[3]),
                                                  (int64_t) src0->nb[1], (int64_t) src0->nb[2], (int64_t) src0->nb[3],
                                                  eps);
                    })) {
                    return GGML_STATUS_FAILED;
                }
                break;
            }
            case GGML_OP_ROPE: {
                const struct ggml_tensor * a  = node->src[0];
                const struct ggml_tensor * b  = node->src[1];
                const struct ggml_tensor * ff = node->src[2];
                const int n_dims = rl_param_i32(node, 1);
                const int mode = rl_param_i32(node, 2);
                const bool truncate = rl_param_i32(node, 3) != 0;
                const int n_ctx_orig = rl_param_i32(node, 4);
                const float freq_base  = rl_param_f32(node, 5);
                const float freq_scale = rl_param_f32(node, 6);
                const float ext_factor = rl_param_f32(node, 7);
                const float attn_factor = rl_param_f32(node, 8);
                const float beta_fast  = rl_param_f32(node, 9);
                const float beta_slow  = rl_param_f32(node, 10);
                const int n_offs = rl_param_i32(node, 15);
                float corr0 = 0.0f, corr1 = 1.0f;
                if (ext_factor != 0.0f) {
                    const float pi = 3.14159265358979323846f;
                    float start = n_dims * std::logf(n_ctx_orig / (beta_fast * 2.0f * pi)) / (2.0f * std::logf(freq_base));
                    float end   = n_dims * std::logf(n_ctx_orig / (beta_slow * 2.0f * pi)) / (2.0f * std::logf(freq_base));
                    if (truncate) {
                        start = std::floorf(start);
                        end   = std::ceilf(end);
                    }
                    corr0 = std::max(0.0f, start);
                    corr1 = std::min(static_cast<float>(n_dims - 1), end);
                }
                if (!run(RL_CAT_ROPE, [&]() {
                        return rl_launch_rope(static_cast<const float *>(a->data),
                                              static_cast<const int32_t *>(b->data),
                                              ff ? static_cast<const float *>(ff->data) : nullptr,
                                              static_cast<float *>(node->data),
                                              static_cast<int>(node->ne[0]), static_cast<int>(node->ne[1]),
                                              static_cast<int>(node->ne[2]), n_dims, n_offs, mode,
                                              freq_base, freq_scale, ext_factor, attn_factor, corr0, corr1,
                                              (int64_t) a->nb[1], (int64_t) a->nb[2], (int64_t) a->nb[3]);
                    })) {
                    return GGML_STATUS_FAILED;
                }
                break;
            }
            case GGML_OP_GLU: {
                const struct ggml_tensor * a = node->src[0];
                const struct ggml_tensor * b = node->src[1];
                const int glu_op = rl_param_i32(node, 0);
                const int swapped = rl_param_i32(node, 1);
                const int64_t nc = node->ne[0];
                const int64_t nr = ggml_nrows(node);
                if (!run(RL_CAT_GLU, [&]() {
                        return rl_launch_glu(glu_op, swapped,
                                             static_cast<const float *>(a->data),
                                             b ? static_cast<const float *>(b->data) : nullptr,
                                             static_cast<float *>(node->data), nc, nr);
                    })) {
                    return GGML_STATUS_FAILED;
                }
                break;
            }
            case GGML_OP_UNARY: {
                const struct ggml_tensor * a = node->src[0];
                const int64_t n = ggml_nelements(node);
                const int uop = rl_param_i32(node, 0);
                int kop = 0;
                switch (uop) {
                    case GGML_UNARY_OP_GELU:       kop = 1; break;
                    case GGML_UNARY_OP_GELU_ERF:   kop = 2; break;
                    case GGML_UNARY_OP_GELU_QUICK: kop = 3; break;
                    case GGML_UNARY_OP_RELU:       kop = 4; break;
                    case GGML_UNARY_OP_TANH:       kop = 5; break;
                    case GGML_UNARY_OP_SILU:       kop = 0; break;
                    default: break;
                }
                if (!run(RL_CAT_UNARY, [&]() {
                        return rl_launch_unary(kop, static_cast<const float *>(a->data),
                                               static_cast<float *>(node->data), n);
                    })) {
                    return GGML_STATUS_FAILED;
                }
                break;
            }
            case GGML_OP_SCALE: {
                const struct ggml_tensor * a = node->src[0];
                const float scale = rl_param_f32(node, 0);
                const float bias  = rl_param_f32(node, 1);
                if (!run(RL_CAT_SCALE, [&]() {
                        return rl_launch_scale(static_cast<const float *>(a->data),
                                               static_cast<float *>(node->data),
                                               ggml_nelements(node), scale, bias);
                    })) {
                    return GGML_STATUS_FAILED;
                }
                break;
            }
            case GGML_OP_ADD:
            case GGML_OP_MUL: {
                const struct ggml_tensor * a = node->src[0];
                const struct ggml_tensor * b = node->src[1];
                const int op = node->op == GGML_OP_ADD ? 0 : 1;
                const int64_t anb[4] = { a->ne[0] == 1 ? 0 : (int64_t) a->nb[0], a->ne[1] == 1 ? 0 : (int64_t) a->nb[1],
                                         a->ne[2] == 1 ? 0 : (int64_t) a->nb[2], a->ne[3] == 1 ? 0 : (int64_t) a->nb[3] };
                const int64_t bnb[4] = { b->ne[0] == 1 ? 0 : (int64_t) b->nb[0], b->ne[1] == 1 ? 0 : (int64_t) b->nb[1],
                                         b->ne[2] == 1 ? 0 : (int64_t) b->nb[2], b->ne[3] == 1 ? 0 : (int64_t) b->nb[3] };
                if (!run(RL_CAT_ADD_MUL, [&]() {
                        return rl_launch_binary_f32(op,
                                                    static_cast<const float *>(a->data),
                                                    static_cast<const float *>(b->data),
                                                    static_cast<float *>(node->data),
                                                    node->ne[0], node->ne[1], node->ne[2], node->ne[3],
                                                    anb[0], anb[1], anb[2], anb[3],
                                                    bnb[0], bnb[1], bnb[2], bnb[3]);
                    })) {
                    return GGML_STATUS_FAILED;
                }
                break;
            }
            case GGML_OP_FLASH_ATTN_EXT: {
                const struct ggml_tensor * q = node->src[0];
                const struct ggml_tensor * k = node->src[1];
                const struct ggml_tensor * v = node->src[2];
                const struct ggml_tensor * mask = node->src[3];
                const float scale = rl_param_f32(node, 0);
                const float max_bias = rl_param_f32(node, 1);
                const float softcap = rl_param_f32(node, 2);
                const int DK = static_cast<int>(q->ne[0]);
                const int DV = static_cast<int>(v->ne[0]);
                const int n_head = static_cast<int>(q->ne[2]);
                const int n_head_kv = static_cast<int>(k->ne[2]);
                const int n_batch = static_cast<int>(q->ne[1]);
                const int n_kv = static_cast<int>(k->ne[1]);
                const int ns = static_cast<int>(q->ne[3]);
                const int64_t qnb[4] = { (int64_t) q->nb[0], (int64_t) q->nb[1], (int64_t) q->nb[2], (int64_t) q->nb[3] };
                const int64_t knb[4] = { (int64_t) k->nb[0], (int64_t) k->nb[1], (int64_t) k->nb[2], (int64_t) k->nb[3] };
                const int64_t vnb[4] = { (int64_t) v->nb[0], (int64_t) v->nb[1], (int64_t) v->nb[2], (int64_t) v->nb[3] };
                const int64_t mnb[4] = { mask ? (int64_t) mask->nb[0] : 0, mask ? (int64_t) mask->nb[1] : 0,
                                         mask ? (int64_t) mask->nb[2] : 0, mask ? (int64_t) mask->nb[3] : 0 };
                const int64_t dnb[4] = { (int64_t) node->nb[0], (int64_t) node->nb[1], (int64_t) node->nb[2], (int64_t) node->nb[3] };
                int split_kv = 1;
                const char * split_env = std::getenv("GGML_ROCMLITE_FA_SPLIT_KV");
                if (split_env != nullptr) { split_kv = std::atoi(split_env); if (split_kv < 1) split_kv = 1; if (split_kv > 4) split_kv = 4; }
                if (split_kv > 1) {
                    const size_t partial_bytes = (size_t)split_kv * (size_t)ns * (size_t)n_batch * (size_t)n_head * (size_t)(2 + DV) * sizeof(float);
                    if (!ensure_scratch(partial_bytes)) { split_kv = 1; }
                }
                void * fa_partial = nullptr;
                int fa_split = 1;
                {
                    const char * dsplit_env = std::getenv("GGML_ROCMLITE_FA_DSPLIT");
                    if (dsplit_env != nullptr && dsplit_env[0] == '1' && ns == 1 && n_kv >= 1024 &&
                        DK % 64 == 0 && DV % 64 == 0 && DK <= 256 && DV <= 256 && k->type == GGML_TYPE_F16) {
                        fa_split = (n_kv + 255) / 256;
                        if (fa_split > 16) fa_split = 16;
                        if (fa_split < 2) fa_split = 2;
                        const size_t partial_bytes = (size_t)n_head * (size_t)n_batch * (size_t)fa_split * 4u * (size_t)(2 + DV) * sizeof(float);
                        if (ensure_scratch(partial_bytes)) {
                            fa_partial = ctx->scratch;
                        } else {
                            fa_split = 1;
                        }
                    }
                }
                if (!run(RL_CAT_FLASH_ATTN, [&]() {
                        if (split_kv > 1) {
                            return rl_launch_flash_attn_split(k->type == GGML_TYPE_F16,
                                                        static_cast<const float *>(q->data), qnb,
                                                        k->data, knb, v->data, vnb,
                                                        mask ? static_cast<const uint16_t *>(mask->data) : nullptr,
                                                        mnb,
                                                        mask ? static_cast<int>(mask->ne[1]) : 1,
                                                        mask ? static_cast<int>(mask->ne[2]) : 1,
                                                        mask ? static_cast<int>(mask->ne[3]) : 1,
                                                        static_cast<float *>(node->data), dnb,
                                                        DK, DV, n_head, n_head_kv, n_batch, n_kv, ns,
                                                        static_cast<int>(k->ne[3]), static_cast<int>(v->ne[3]),
                                                        scale, max_bias, softcap,
                                                        split_kv, ctx->scratch);
                        }
                        return rl_launch_flash_attn(k->type == GGML_TYPE_F16,
                                                    static_cast<const float *>(q->data), qnb,
                                                    k->data, knb, v->data, vnb,
                                                    mask ? static_cast<const uint16_t *>(mask->data) : nullptr,
                                                    mnb,
                                                    mask ? static_cast<int>(mask->ne[1]) : 1,
                                                    mask ? static_cast<int>(mask->ne[2]) : 1,
                                                    mask ? static_cast<int>(mask->ne[3]) : 1,
                                                    static_cast<float *>(node->data), dnb,
                                                    DK, DV, n_head, n_head_kv, n_batch, n_kv, ns,
                                                    static_cast<int>(k->ne[3]), static_cast<int>(v->ne[3]),
                                                    scale, max_bias, softcap,
                                                    fa_partial, fa_split);
                    })) {
                    return GGML_STATUS_FAILED;
                }
                break;
            }
            case GGML_OP_CONT:
            case GGML_OP_CPY:
            case GGML_OP_DUP: {
                const struct ggml_tensor * src = node->src[0];
                const int64_t ne[4] = { node->ne[0], node->ne[1], node->ne[2], node->ne[3] };
                const int64_t snb[4] = { (int64_t) src->nb[0], (int64_t) src->nb[1], (int64_t) src->nb[2], (int64_t) src->nb[3] };
                const int64_t dnb[4] = { (int64_t) node->nb[0], (int64_t) node->nb[1], (int64_t) node->nb[2], (int64_t) node->nb[3] };
                if (!run(RL_CAT_COPY, [&]() {
                        return rl_launch_copy_t(src->data, src->type == GGML_TYPE_F16, ne, snb,
                                                node->data, node->type == GGML_TYPE_F16, dnb,
                                                ggml_nelements(node));
                    })) {
                        return GGML_STATUS_FAILED;
                    }
                break;
            }
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                break;
            default:
                GGML_LOG_ERROR("%s: unsupported op %s\n", __func__, ggml_op_desc(node));
                return GGML_STATUS_FAILED;
        }
    }

    if (capturing) {
        hipGraph_t cg = nullptr;
        hipError_t cerr = hipStreamEndCapture(hipStreamPerThread, &cg);
        if (cerr == hipSuccess && cg != nullptr) {
            hipGraphExec_t gex = nullptr;
            hipError_t ierr = hipGraphInstantiate(&gex, cg, nullptr, nullptr, 0);
            if (ierr == hipSuccess && gex != nullptr) {
                if (ctx->cap_exec) { hipGraphExecDestroy((hipGraphExec_t) ctx->cap_exec); }
                ctx->cap_exec = (void *) gex;
                ctx->cap_key = rl_graph_key(cgraph);
                ctx->cap_count++;
                // The capture run only recorded; execute the recorded work now.
                hipError_t lerr = hipGraphLaunch(gex, hipStreamPerThread);
                if (lerr != hipSuccess) {
                    GGML_LOG_ERROR("%s: captured graph launch failed: %s\n", __func__, rl_hip_errstr(lerr));
                    hipGraphExecDestroy(gex);
                    ctx->cap_exec = nullptr;
                    ctx->cap_attempt = false;
                }
            } else {
                ctx->cap_attempt = false;
            }
            hipGraphDestroy(cg);
        } else {
            ctx->cap_attempt = false;
        }
        return GGML_STATUS_SUCCESS;
    }

    if (trace) {
        err = hipDeviceSynchronize();
        if (err != hipSuccess) {
            GGML_LOG_ERROR("%s: hipDeviceSynchronize failed: %s\n", __func__, rl_hip_errstr(err));
            return GGML_STATUS_FAILED;
        }
        for (const rl_pending_ev & ev : pending) {
            float ms = 0.0f;
            if (hipEventElapsedTime(&ms, ev.e0, ev.e1) == hipSuccess) {
                g_trace_stats.dev_ns[ev.cat].fetch_add(static_cast<uint64_t>(ms * 1.0e6));
            }
            g_trace_stats.calls[ev.cat].fetch_add(1);
            g_trace_stats.host_ns[ev.cat].fetch_add(ev.host_ns);
            hipEventDestroy(ev.e0);
            hipEventDestroy(ev.e1);
        }
        g_trace_stats.graph_calls.fetch_add(1);
        g_trace_stats.graph_ns.fetch_add(rl_now_ns() - t_start);
    }
    return GGML_STATUS_SUCCESS;
}

static void rl_backend_synchronize(ggml_backend_t backend) {
    (void) backend;
    hipError_t err = hipDeviceSynchronize();
    if (err != hipSuccess) {
        GGML_LOG_ERROR("%s: hipDeviceSynchronize failed: %s\n", __func__, rl_hip_errstr(err));
    }
}

static const ggml_backend_i rl_backend_iface = {
    /* .get_name                = */ rl_backend_get_name,
    /* .free                    = */ rl_backend_free,
    /* .set_tensor_async        = */ nullptr,
    /* .get_tensor_async        = */ nullptr,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ rl_backend_synchronize,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ rl_backend_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
    /* .graph_optimize          = */ nullptr,
};

static ggml_guid_t rl_backend_guid() {
    static ggml_guid guid = { 0x52, 0x4f, 0x43, 0x4d, 0x4c, 0x49, 0x54, 0x45, 0xba, 0xc0, 0x77, 0x87, 0x30, 0x67, 0x00, 0x01 };
    return &guid;
}

// device interface -----------------------------------------------------------

static void rl_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    *free  = 0;
    *total = 0;
    const int i = rl_device_index(dev);
    if (hipSetDevice(i) != hipSuccess) {
        return;
    }
    size_t f = 0, t = 0;
    if (hipMemGetInfo(&f, &t) == hipSuccess) {
        *free  = f;
        *total = t;
    }
}

static enum ggml_backend_dev_type rl_device_get_type(ggml_backend_dev_t dev) {
    (void) dev;
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static ggml_backend_t rl_backend_init_for_device(int device) {
    hipError_t err = hipSetDevice(device);
    if (err != hipSuccess) {
        GGML_LOG_ERROR("%s: hipSetDevice(%d) failed: %s\n", __func__, device, rl_hip_errstr(err));
        return nullptr;
    }
    rl_backend_ctx * ctx = new rl_backend_ctx{ device };
#ifdef RL_HAVE_HIPBLASLT
    ctx->lt = rl_lt_create();
    if (!ctx->lt) {
        GGML_LOG_WARN("%s: hipBLASLt init failed; F16/F32 MUL_MAT will use CPU fallback\n", __func__);
    }
#endif
    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ rl_backend_guid(),
        /* .iface   = */ rl_backend_iface,
        /* .device  = */ nullptr,
        /* .context = */ ctx,
    };
    return backend;
}

ggml_backend_t ggml_backend_rocmlite_init(void) {
    return rl_backend_init_for_device(0);
}

bool ggml_backend_is_rocmlite(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, rl_backend_guid());
}

static void rl_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name         = rl_device_name(dev);
    props->description  = rl_device_description(dev);
    props->type         = rl_device_get_type(dev);
    props->device_id    = nullptr;
    rl_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ false,
        /* .mmap_support          = */ false,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t rl_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    (void) params;
    ggml_backend_t backend = rl_backend_init_for_device(rl_device_index(dev));
    if (backend) {
        backend->device = dev;
    }
    return backend;
}

static ggml_backend_buffer_type_t rl_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_buffer_type_t buft = rl_buffer_type();
    buft->device = dev;
    return buft;
}

static bool rl_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    (void) dev;
    if (ggml_get_src_scale(op, 0) != nullptr) {
        return false;
    }

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_MUL_MAT: {
            if (src0 == nullptr || src1 == nullptr) {
                return false;
            }
            if (op->type != GGML_TYPE_F32) {
                return false;
            }
            if (ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
                return false;
            }
            if (src1->type != GGML_TYPE_F32) {
                return false;
            }
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
                return false;
            }
            if (src0->ne[2] != 1 || src0->ne[3] != 1) {
                return false;
            }
            if (src1->ne[2] != 1 || src1->ne[3] != 1) {
                return false;
            }
            if (src1->ne[0] != src0->ne[0]) {
                return false;
            }
            if (op->ne[0] != src0->ne[1] || op->ne[1] != src1->ne[1]) {
                return false;
            }
            const int qtype = rl_qtype(src0->type);
            if (qtype >= 0) {
                const int64_t kblock = (qtype <= 1) ? 256 : 32;
                if (src0->ne[0] % kblock != 0) {
                    return false;
                }
                return true;
            }
#ifdef RL_HAVE_HIPBLASLT
            if (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_F32) {
                if (src0->type == GGML_TYPE_F32 && op->type != GGML_TYPE_F32) {
                    return false;
                }
                if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) {
                    return false;
                }
                // Generated gfx1031 kernels need dword-aligned row strides.
                if (src0->ne[0] % 16 != 0) {
                    return false;
                }
                return true;
            }
#endif
            return false;
        }

        case GGML_OP_MUL_MAT_ID: {
            if (op->type != GGML_TYPE_F32) {
                return false;
            }
            const struct ggml_tensor * ids = op->src[2];
            if (src0 == nullptr || src1 == nullptr || ids == nullptr) {
                return false;
            }
            const int qtype = rl_qtype(src0->type);
            if (qtype < 0) {
                return false;
            }
            if (src1->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
                return false;
            }
            if (op->src[3] != nullptr || op->src[4] != nullptr) {
                return false; // mul_mat_id_ext scales not supported
            }
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) ||
                !ggml_is_contiguous(op)) {
                return false;
            }
            if ((int) ids->nb[0] != 4) {
                return false; // ids may be a strided top-k view; inner stride must be I32
            }
            if (src0->ne[3] != 1 || src1->ne[3] != 1) {
                return false;
            }
            if (ids->ne[2] != 1 || ids->ne[3] != 1) {
                return false;
            }
            const int64_t kblock = (qtype <= 1) ? 256 : 32;
            if (src0->ne[0] % kblock != 0 || src1->ne[0] != src0->ne[0]) {
                return false;
            }
            if (src1->ne[1] <= 0 || ids->ne[0] % src1->ne[1] != 0) {
                return false;
            }
            if (ids->ne[1] != src1->ne[2]) {
                return false;
            }
            if (op->ne[0] != src0->ne[1] || op->ne[1] != ids->ne[0] || op->ne[2] != src1->ne[2]) {
                return false;
            }
            return true;
        }

        case GGML_OP_SOFT_MAX: {
            if (op->type != GGML_TYPE_F32 || src0 == nullptr || src0->type != GGML_TYPE_F32) {
                return false;
            }
            if (op->src[1] != nullptr || op->src[2] != nullptr) {
                return false; // mask/sinks not implemented
            }
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) {
                return false;
            }
            return ggml_are_same_shape(op, src0);
        }

        case GGML_OP_ARGSORT: {
            if (src0 == nullptr || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_I32) {
                return false;
            }
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) {
                return false;
            }
            return ggml_are_same_shape(op, src0);
        }

        case GGML_OP_REPEAT: {
            if (src0 == nullptr) {
                return false;
            }
            if (op->type != src0->type) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) {
                return false;
            }
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) {
                return false;
            }
            for (int d = 0; d < 4; ++d) {
                if (src0->ne[d] <= 0 || op->ne[d] % src0->ne[d] != 0) {
                    return false;
                }
            }
            return true;
        }

        case GGML_OP_CONCAT: {
            if (src0 == nullptr || src1 == nullptr) {
                return false;
            }
            if (op->type != src0->type || op->type != src1->type) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) {
                return false;
            }
            if (!ggml_is_contiguous(op)) {
                return false;
            }
            const int elem_bytes = (int) ggml_type_size(op->type);
            if ((int) src0->nb[0] != elem_bytes || (int) src1->nb[0] != elem_bytes) {
                return false;
            }
            const int dim = rl_param_i32(op, 0);
            if (dim < 0 || dim >= 4) {
                return false;
            }
            for (int d = 0; d < 4; ++d) {
                if (d == dim) {
                    if (op->ne[d] != src0->ne[d] + src1->ne[d]) {
                        return false;
                    }
                } else if (op->ne[d] != src0->ne[d] || src0->ne[d] != src1->ne[d]) {
                    return false;
                }
            }
            return true;
        }

        case GGML_OP_GET_ROWS: {
            if (src0 == nullptr || src1 == nullptr) {
                return false;
            }
            if (op->type != GGML_TYPE_F32) {
                return false;
            }
            if (src1->type != GGML_TYPE_I32) {
                return false;
            }
            if (!ggml_is_contiguous(op)) {
                return false;
            }
            if ((int) src0->nb[0] != (int) ggml_type_size(src0->type)) {
                return false; // rows must be element/block contiguous inside dim 0
            }
            if ((int) src1->nb[0] != 4) {
                return false;
            }
            if (src0->ne[2] != src1->ne[1] || src0->ne[3] != src1->ne[2] || src1->ne[3] != 1) {
                return false;
            }
            if (op->ne[0] != src0->ne[0] || op->ne[1] != src1->ne[0] ||
                op->ne[2] != src1->ne[1] || op->ne[3] != src1->ne[2]) {
                return false;
            }
            const int qtype = rl_qtype(src0->type);
            if (qtype >= 0) {
                const int64_t kblock = (qtype <= 1) ? 256 : 32;
                if (src0->ne[0] % kblock != 0) {
                    return false;
                }
                return true;
            }
            return src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16;
        }

        case GGML_OP_RMS_NORM: {
            if (op->type != GGML_TYPE_F32 || src0 == nullptr || src0->type != GGML_TYPE_F32) {
                return false;
            }
            if (op->src[1] != nullptr) {
                return false;
            }
            if ((int) src0->nb[0] != 4 || !ggml_is_contiguous(op)) {
                return false; // src may be a strided view in dims 1..3
            }
            if (op->ne[3] != 1) {
                return false;
            }
            if (!ggml_are_same_shape(op, src0)) {
                return false;
            }
            return true;
        }

        case GGML_OP_ROPE: {
            if (op->type != GGML_TYPE_F32 || src0 == nullptr || src0->type != GGML_TYPE_F32) {
                return false;
            }
            if (src1 == nullptr || src1->type != GGML_TYPE_I32 || !ggml_is_contiguous(src1)) {
                return false;
            }
            if ((int) src0->nb[0] != 4 || !ggml_is_contiguous(op)) {
                return false; // src may be a strided view in dims 1..3
            }
            if (!ggml_are_same_shape(op, src0)) {
                return false;
            }
            if (op->src[2] != nullptr &&
                (op->src[2]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op->src[2]))) {
                return false;
            }
            if (op->ne[3] != 1 || src1->ne[0] != op->ne[2]) {
                return false;
            }
            const int mode = rl_param_i32(op, 2);
            if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
                return false;
            }
            const int n_dims = rl_param_i32(op, 1);
            const int n_offs = rl_param_i32(op, 15);
            if (n_dims <= 0 || n_dims % 2 != 0 || n_dims > 256) {
                return false;
            }
            if (n_offs < 0 || n_offs + n_dims > op->ne[0]) {
                return false;
            }
            return true;
        }

        case GGML_OP_ADD:
        case GGML_OP_MUL: {
            if (op->type != GGML_TYPE_F32 || src0 == nullptr || src1 == nullptr) {
                return false;
            }
            if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32) {
                return false;
            }
            if (!ggml_is_contiguous(op)) {
                return false;
            }
            if ((int) src0->nb[0] != 4 || (int) src1->nb[0] != 4) {
                return false; // dim-0 must be element-contiguous; outer dims may be strided views
            }
            for (int d = 0; d < 4; ++d) {
                const int64_t n = op->ne[d];
                if (src0->ne[d] != 1 && src0->ne[d] != n) {
                    return false;
                }
                if (src1->ne[d] != 1 && src1->ne[d] != n) {
                    return false;
                }
            }
            return true;
        }

        case GGML_OP_UNARY: {
            if (op->type != GGML_TYPE_F32 || src0 == nullptr || src0->type != GGML_TYPE_F32) {
                return false;
            }
            const int uop = rl_param_i32(op, 0);
            if (uop != GGML_UNARY_OP_SILU && uop != GGML_UNARY_OP_GELU &&
                uop != GGML_UNARY_OP_GELU_ERF && uop != GGML_UNARY_OP_GELU_QUICK &&
                uop != GGML_UNARY_OP_RELU && uop != GGML_UNARY_OP_TANH) {
                return false;
            }
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) {
                return false;
            }
            return ggml_are_same_shape(op, src0);
        }

        case GGML_OP_SCALE: {
            if (op->type != GGML_TYPE_F32 || src0 == nullptr || src0->type != GGML_TYPE_F32) {
                return false;
            }
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) {
                return false;
            }
            return ggml_are_same_shape(op, src0);
        }

        case GGML_OP_GLU: {
            if (op->type != GGML_TYPE_F32 || src0 == nullptr || src0->type != GGML_TYPE_F32) {
                return false;
            }
            const int glu_op = rl_param_i32(op, 0);
            if (glu_op != GGML_GLU_OP_REGLU && glu_op != GGML_GLU_OP_GEGLU &&
                glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU_ERF &&
                glu_op != GGML_GLU_OP_GEGLU_QUICK) {
                return false;
            }
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) {
                return false;
            }
            if (src1 != nullptr) {
                if (src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1)) {
                    return false;
                }
                return ggml_are_same_shape(op, src0) && ggml_are_same_shape(op, src1);
            }
            // Split layout: src0 row length is 2 * dst row length.
            if (src0->ne[0] != 2 * op->ne[0] || src0->ne[1] != op->ne[1] ||
                src0->ne[2] != op->ne[2] || src0->ne[3] != op->ne[3]) {
                return false;
            }
            return true;
        }

        case GGML_OP_SET_ROWS: {
            const struct ggml_tensor * values = op->src[0];
            const struct ggml_tensor * idx    = op->src[1];
            if (values == nullptr || idx == nullptr) {
                return false;
            }
            if (op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32) {
                return false;
            }
            if (values->type != GGML_TYPE_F32 && values->type != GGML_TYPE_F16) {
                return false;
            }
            if (idx->type != GGML_TYPE_I64 && idx->type != GGML_TYPE_I32) {
                return false;
            }
            if (!ggml_is_contiguous_rows(op) || !ggml_is_contiguous_rows(values) || !ggml_is_contiguous(idx)) {
                return false;
            }
            if (op->ne[0] != values->ne[0] || op->ne[2] != values->ne[2] || op->ne[3] != values->ne[3]) {
                return false;
            }
            if (values->ne[1] != idx->ne[0]) {
                return false;
            }
            if (values->ne[2] % idx->ne[1] != 0 || values->ne[3] % idx->ne[2] != 0 || idx->ne[3] != 1) {
                return false;
            }
            return true;
        }

        case GGML_OP_FLASH_ATTN_EXT: {
            const struct ggml_tensor * q = op->src[0];
            const struct ggml_tensor * k = op->src[1];
            const struct ggml_tensor * v = op->src[2];
            const struct ggml_tensor * mask = op->src[3];
            if (q == nullptr || k == nullptr || v == nullptr) {
                return false;
            }
            if (op->src[4] != nullptr || op->src[5] != nullptr ||
                op->src[6] != nullptr || op->src[7] != nullptr) {
                return false; // sinks, kv_rows, bias not implemented
            }
            if (q->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32) {
                return false;
            }
            if (k->type != v->type) {
                return false;
            }
            if (q->nb[0] != 4 || k->nb[0] != ggml_type_size(k->type) ||
                v->nb[0] != ggml_type_size(v->type)) {
                return false;
            }
            if (q->ne[3] != k->ne[3] || q->ne[3] != v->ne[3]) {
                return false;
            }
            if (q->ne[0] != k->ne[0] || q->ne[0] % 32 != 0 || q->ne[0] > 256) {
                return false;
            }
            if (v->ne[0] % 32 != 0 || v->ne[0] > 256 || v->ne[0] == 0) {
                return false;
            }
            if (q->ne[2] % k->ne[2] != 0 || q->ne[2] == 0 || k->ne[2] == 0) {
                return false;
            }
            if (op->ne[0] != v->ne[0] || op->ne[1] != q->ne[2] ||
                op->ne[2] != q->ne[1] || op->ne[3] != q->ne[3]) {
                return false;
            }
            if (mask != nullptr) {
                if (mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask)) {
                    return false;
                }
                if (mask->ne[0] < k->ne[1] || mask->ne[1] == 0) {
                    return false;
                }
                if (q->ne[2] % mask->ne[2] != 0 || q->ne[3] % mask->ne[3] != 0) {
                    return false;
                }
            }
            return true;
        }

        case GGML_OP_CONT:
        case GGML_OP_CPY:
        case GGML_OP_DUP: {
            if (src0 == nullptr) {
                return false;
            }
            if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16) {
                return false;
            }
            if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) {
                return false;
            }
            if (!ggml_is_contiguous(op)) {
                return false;
            }
            if (op->ne[0] != src0->ne[0] || op->ne[1] != src0->ne[1] ||
                op->ne[2] != src0->ne[2] || op->ne[3] != src0->ne[3]) {
                return false;
            }
            if (src0->nb[0] != ggml_type_size(src0->type)) {
                return false;
            }
            return true;
        }

        default:
            return false;
    }
}

static bool rl_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    (void) dev;
    return buft == rl_buffer_type();
}

static bool rl_device_offload_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    (void) dev;
    // llama.cpp's MoE cache probes with a shape-only MUL_MAT_ID tensor (no src)
    // to ask whether this device offloads host experts for a batch size. We
    // implement quantised MUL_MAT_ID on device, so report yes.
    return op != nullptr && op->op == GGML_OP_MUL_MAT_ID && op->type == GGML_TYPE_F32;
}

static const ggml_backend_device_i rl_device_iface = {
    /* .get_name             = */ rl_device_name,
    /* .get_description      = */ rl_device_description,
    /* .get_memory           = */ rl_device_get_memory,
    /* .get_type             = */ rl_device_get_type,
    /* .get_props            = */ rl_device_get_props,
    /* .init_backend         = */ rl_device_init_backend,
    /* .get_buffer_type      = */ rl_device_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ rl_device_supports_op,
    /* .supports_buft        = */ rl_device_supports_buft,
    /* .offload_op           = */ rl_device_offload_op,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

// registry --------------------------------------------------------------------

static const char * rl_reg_get_name(ggml_backend_reg_t reg) {
    (void) reg;
    return "ROCMLITE";
}

static size_t rl_reg_get_device_count(ggml_backend_reg_t reg) {
    (void) reg;
    return static_cast<size_t>(rl_device_count_cached());
}

static ggml_backend_dev_t rl_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    static ggml_backend_device devices[RL_MAX_DEVICES] = {};
    static bool inited = false;
    static std::mutex mtx;
    std::lock_guard<std::mutex> lock(mtx);
    if (!inited) {
        for (int i = 0; i < RL_MAX_DEVICES; ++i) {
            devices[i].iface   = rl_device_iface;
            devices[i].reg     = reg;
            devices[i].context = reinterpret_cast<void *>(static_cast<intptr_t>(i));
        }
        inited = true;
    }
    if (index >= static_cast<size_t>(rl_device_count_cached())) {
        GGML_ASSERT(false && "invalid RocmLite device index");
    }
    return &devices[index];
}

static void * rl_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    (void) reg;
    (void) name;
    return nullptr;
}

static const ggml_backend_reg_i rl_reg_iface = {
    /* .get_name         = */ rl_reg_get_name,
    /* .get_device_count = */ rl_reg_get_device_count,
    /* .get_device       = */ rl_reg_get_device,
    /* .get_proc_address = */ rl_reg_get_proc_address,
};

} // namespace

ggml_backend_buffer_type_t ggml_backend_rocmlite_buffer_type(void) {
    return rl_buffer_type();
}

ggml_backend_reg_t ggml_backend_rocmlite_reg(void) {
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ rl_reg_iface,
        /* .context     = */ nullptr,
    };
    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_rocmlite_reg)
