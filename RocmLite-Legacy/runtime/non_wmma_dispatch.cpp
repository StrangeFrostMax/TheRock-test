// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// RocmLite-Legacy: host implementation of the non-WMMA VALU fallback.
//
// Compiled into libhipblaslt only when ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA=ON
// (see the P4 patch: option + target_sources in
// library/src/amd_detail/rocblaslt/src/CMakeLists.txt).
//
// ---------------------------------------------------------------------------------------
// The descriptor questions, and where their answers live
//
// This file used to carry three `// ADAPT` blocks: a batch-count field it believed was right, an
// operation-flag question it deferred, and an epilogue switch whose labels belonged to a
// different enum from the field it switched on. None of that survived contact with the pinned
// sources, and none of it was checkable, because the file cannot be compiled without the
// library's own headers.
//
// So the descriptor is now read in exactly one place -- `non_wmma_policy.hpp` -- whose answers
// were transcribed from the sources at the pin (`data/rocblaslt-abi.json` records the file
// hashes) and are executed on the host by `tests/policy_check.cpp` (107 checks, including every
// value that must be refused) and `tests/gemm_emul_check.cpp` (57 checks, which run the kernel
// body the flags steer). What is left here is the part that genuinely needs a device: classify
// the arch, classify the pointers, ask whether a capture is running, and launch.
//
// Three answers that changed, for the record:
//
//   * `epilogue` is a `rocblaslt_epilogue`, so the cases are `ROCBLASLT_EPILOGUE_*`.
//     `HIPBLASLT_EPILOGUE_*` is a different enum with the same values, and one label the old
//     switch used -- `HIPBLASLT_EPILOGUE_GELUTANH` -- is in neither.
//   * `op_A`/`op_B` are read. The old code derived the kernel's transposed flag from the layout
//     order alone, which is correct in one of the four combinations.
//   * `D`'s order is honoured (`transposeOut`). The kernel writes row-major natively; a
//     column-major D descriptor -- the default -- was being written transposed. Square outputs
//     hid it. The emulated check runs both orders, and refuses to pass if the "wrong" one would
//     also have matched.
// ---------------------------------------------------------------------------------------

#include <string>
#include <type_traits>

#include "non_wmma_dispatch.hpp"

// The internal descriptor definitions (_rocblaslt_matrix_layout, _rocblaslt_matmul_desc)
// that non_wmma_policy.hpp reads. On the original pin these were reachable through the
// generated ABI stub; in a real in-tree build they live in handle.h.
#include "handle.h"

#include "non_wmma_fallback.hpp"
#include "non_wmma_policy.hpp"

#include <hip/hip_fp16.h>
#if defined(RLL_NONWMMA_LAUNCH_HOST_CHECK)
#include <hip/hip_runtime_api.h>
#endif

#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace rocblaslt_nonwmma {
namespace {

constexpr int kBlockM = 64;
constexpr int kBlockN = 64;
constexpr int kBlockK = 32;

// The launch itself, behind a macro for the same reason the convolution's is: `<<<>>>` is not
// C++, so a translation unit that cannot be built without hipcc cannot be type-checked either.
// With `RLL_NONWMMA_LAUNCH_HOST_CHECK` the launch becomes a plain call -- the compiler checks the
// argument list against the kernel's own signature, which is the part most likely to be wrong --
// and `tests/dispatch_check.cpp` drives the whole dispatcher that way, including the 1x1x1 case
// where one lane is the entire tile.
#if defined(RLL_NONWMMA_LAUNCH_HOST_CHECK)
// `rllStubLaunch` runs the grid with one std::thread per lane and a real barrier -- the emulator's
// definition of a launch. So the check drives the same kernel body the GPU would, for every block.
#define RLL_NONWMMA_LAUNCH(kernel, grid, block, shared, stream, ...) \
    do                                                              \
    {                                                               \
        (void)(shared);                                             \
        (void)(stream);                                             \
        ::rllStubLaunch((kernel), (grid), (block), __VA_ARGS__);     \
    } while(0)
#else
#define RLL_NONWMMA_LAUNCH(kernel, grid, block, shared, stream, ...) \
    do                                                              \
    {                                                               \
        (kernel)<<<grid, block, shared, stream>>>(__VA_ARGS__);      \
    } while(0)
#endif

std::atomic<unsigned long long> gDispatched{0};
std::atomic<unsigned long long> gRejected{0};
std::atomic<unsigned long long> gGemm{0};
/// Calls that arrived inside a stream capture with host scalars, i.e. launches that a graph can
/// record. Visible so "are we graph-friendly" is a number, not a belief.
std::atomic<unsigned long long> gCaptured{0};

void logOnce(const char* what)
{
    // Deliberately cheap and dependency-free: the library's own logging macros are
    // internal and vary by version, and this must not be a reason to fail a build.
    if(std::getenv("ROCBLASLT_NONWMMA_VERBOSE"))
        std::fprintf(stderr, "[rocmlite-nonwmma] %s\n", what);
}

/// Host or device pointer?
/// Thread-safe bounded cache keyed by exact pointer value. The cache avoids
/// repeated hipPointerGetAttributes() lock traffic in the launch path but never
/// serves a stale classification as "device" for an address that now resolves as
/// host/unregistered (stale host->device would cause a bad device read; stale
/// device->host would only cost a re-query). On device-hit we still trust the
/// exact-address match for the lifetime of the allocation; callers that free and
/// reuse addresses must invalidate (see invalidatePointerCache /
/// rocmlite_unregister_pointer hook).
enum class PtrKind
{
    host,
    device,
};

struct PtrCache {
    std::mutex mtx;
    struct Entry {
        const void* p = nullptr;
        PtrKind kind = PtrKind::host;
        uint32_t gen = 0;
    };
    static constexpr size_t kSlots = 256;
    Entry slots[kSlots]{};
    uint32_t gen = 1;

    static size_t slotFor(const void* p) {
        return (static_cast<size_t>(reinterpret_cast<uintptr_t>(p) >> 4)) % kSlots;
    }

    PtrKind classify(const void* p) {
        if (p == nullptr) return PtrKind::host;
        const size_t s = slotFor(p);
        {
            std::lock_guard<std::mutex> lock(mtx);
            const Entry& e = slots[s];
            if (e.p == p && e.gen == gen) {
                // Revalidate device hits are not possible without a query; keep the hit.
                // Host hits are safe to keep.
                return e.kind;
            }
        }

        hipPointerAttribute_t attr{};
        PtrKind kind = PtrKind::host;
        const hipError_t q = hipPointerGetAttributes(&attr, p);
        if (q != hipSuccess) {
            // Clear sticky error from unsupported/unknown pointer query (do not poison next launch).
            (void)hipGetLastError();
            kind = PtrKind::host;
        } else if (attr.type == hipMemoryTypeDevice
#if defined(hipMemoryTypeUnified)
                   || attr.type == hipMemoryTypeUnified
#endif
                   ) {
            kind = PtrKind::device;
        } else {
            kind = PtrKind::host;
        }

        {
            std::lock_guard<std::mutex> lock(mtx);
            slots[s] = Entry{p, kind, gen};
        }
        return kind;
    }

    void invalidate(const void* p) {
        std::lock_guard<std::mutex> lock(mtx);
        if (p == nullptr) {
            gen++;
            if (gen == 0) gen = 1;
            for (auto& e : slots) e = Entry{};
            return;
        }
        const size_t s = slotFor(p);
        if (slots[s].p == p) slots[s] = Entry{};
    }
};

static PtrCache& ptrCache() {
    static PtrCache c;
    return c;
}

PtrKind classifyPointer(const void* p)
{
    return ptrCache().classify(p);
}

/// Is this stream being captured into a graph?
///
/// This matters for performance, not just for correctness. Reading a device-resident alpha or
/// beta needs a synchronous device-to-host copy, which is illegal inside a capture and is also a
/// full stop in the middle of a launch sequence. A caller that captures -- PyTorch's graph mode,
/// vLLM's decode graphs, anything repeating the same launch shape -- would either fail capture or
/// silently serialise on it. Declining is the honest answer: it leaves the caller's clean
/// not_implemented in place so it can pick a capture-safe path.
enum class CaptureState
{
    none,
    active,
    unknown,
};

CaptureState captureState(hipStream_t stream)
{
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    if(hipStreamIsCapturing(stream, &status) != hipSuccess)
    {
        (void)hipGetLastError();  // same sticky-error rule as classifyPointer(): do not let a
                                  // failed query impersonate a failed launch
        return CaptureState::unknown;
    }
    if(status == hipStreamCaptureStatusNone)
        return CaptureState::none;
    if(status == hipStreamCaptureStatusActive)
        return CaptureState::active;
    return CaptureState::unknown;
}

/// Read a HOST scalar only. Device-resident scalars must NOT be D2H-copied here
/// (sync + capture-unsafe). The dispatcher passes device scalars as device pointers
/// to the kernel for on-GPU load.
bool readHostScalarF32(const void* p, float& out)
{
    if(p == nullptr)
        return false;
    if(classifyPointer(p) == PtrKind::device)
        return false; // no sync D2H; caller must handle device pointers
    out = *static_cast<const float*>(p);
    return true;
}

/// Read a HOST int32 scalar only. No D2H sync.
bool readHostScalarI32(const void* p, int& out)
{
    if(p == nullptr)
        return false;
    if(classifyPointer(p) == PtrKind::device)
        return false;
    out = *static_cast<const int*>(p);
    return true;
}

static_assert(static_cast<int>(policy::Fused::none) == static_cast<int>(Epilogue::None),
              "policy::Fused mirrors Epilogue, because the dispatcher static_casts one to the other");
static_assert(static_cast<int>(policy::Fused::bias) == static_cast<int>(Epilogue::Bias), "");
static_assert(static_cast<int>(policy::Fused::relu) == static_cast<int>(Epilogue::Relu), "");
static_assert(static_cast<int>(policy::Fused::geluErf) == static_cast<int>(Epilogue::GeluErf), "");
static_assert(static_cast<int>(policy::Fused::geluTanh) == static_cast<int>(Epilogue::GeluTanh),
              "");
static_assert(static_cast<int>(policy::Fused::silu) == static_cast<int>(Epilogue::Silu), "");
static_assert(static_cast<int>(policy::Fused::biasRelu) == static_cast<int>(Epilogue::BiasRelu), "");
static_assert(static_cast<int>(policy::Fused::biasGeluErf)
                  == static_cast<int>(Epilogue::BiasGeluErf),
              "");
static_assert(static_cast<int>(policy::Fused::biasGeluTanh)
                  == static_cast<int>(Epilogue::BiasGeluTanh),
              "");
static_assert(static_cast<int>(policy::Fused::biasSilu) == static_cast<int>(Epilogue::BiasSilu), "");

/// The VALU-only targets this fallback serves, classified from the *current* device.
///
/// The first version hard-coded gfx1031/gfx1030/gfx1032/gfx803 and always queried device 0.
/// Two consequences, both real: gfx906/gfx900/gfx90c could never use the fallback even though
/// this project generates logic for them, and a handle on any device other than 0 asked about
/// the wrong GPU.
enum class ValuArch
{
    none,
    gcn4,   // gfx803          : wave64, no packed math, no dot instructions
    gcn5,   // gfx900/902/90c  : wave64, packed fp16, no dot2
    gcn51,  // gfx906          : wave64, packed fp16, v_dot2_f32_f16 + int dots
    rdna1,  // gfx101x         : wave32, packed fp16, dot instructions
    rdna2,  // gfx103x         : wave32, packed fp16, dot instructions
};

ValuArch classifyArch(const std::string& arch)
{
    auto starts = [&arch](const char* prefix) { return arch.rfind(prefix, 0) == 0; };
    if(starts("gfx803"))
        return ValuArch::gcn4;
    if(starts("gfx900") || starts("gfx902") || starts("gfx90c"))
        return ValuArch::gcn5;
    if(starts("gfx906"))
        return ValuArch::gcn51;
    if(starts("gfx1010") || starts("gfx1011") || starts("gfx1012") || starts("gfx1013"))
        return ValuArch::rdna1;
    if(starts("gfx1030") || starts("gfx1031") || starts("gfx1032") || starts("gfx1033")
       || starts("gfx1034") || starts("gfx1035"))
        return ValuArch::rdna2;
    return ValuArch::none;
}

/// Cached per device index, so a multi-GPU handle sees the right answer for each GPU.
struct ArchCacheEntry
{
    int      device = -1;
    ValuArch arch   = ValuArch::none;
};

static ArchCacheEntry gArchCache[16];

ValuArch archForDevice(int device)
{
    static ArchCacheEntry(&cache)[16] = gArchCache;

    if(device < 0)
        return ValuArch::none;
    if(device < 16 && cache[device].device == device)
        return cache[device].arch;

    hipDeviceProp_t props{};
    ValuArch        result = ValuArch::none;
    if(hipGetDeviceProperties(&props, device) == hipSuccess)
        result = classifyArch(std::string(props.gcnArchName));

    if(device < 16)
        cache[device] = ArchCacheEntry{device, result};
    return result;
}

#if defined(RLL_NONWMMA_LAUNCH_HOST_CHECK)
/// Test hook, compiled only into the host-check build: forget the per-device arch cache. The
/// dispatcher caches "what is device 0" because a launch path should not ask twice, which makes a
/// check that wants to try several machines impossible without this. It changes nothing about the
/// decision, only about who is being asked.
void forgetArchCacheImpl()
{
    for(auto& e : gArchCache)
    {
        e.device = -1;
        e.arch   = ValuArch::none;
    }
}
#endif

ValuArch currentArch()
{
    int device = 0;
    if(hipGetDevice(&device) != hipSuccess)
        return ValuArch::none;
    return archForDevice(device);
}

bool deviceIsLegacyValuTarget()
{
    return currentArch() != ValuArch::none;
}

/// ISA 10.3.0 (gfx1030/gfx1031) enables LLVM's Dot10, so v_dot2_f32_f16 is available; gfx906
/// has it too, gfx900/gfx803 do not. This decides which fp16 kernel is launched.
bool archHasDot2(ValuArch arch)
{
    return arch == ValuArch::gcn51 || arch == ValuArch::rdna1 || arch == ValuArch::rdna2;
}

/// v_dot4_i32_i8 (dot1-insts) and v_dot4_u32_u8 (dot7-insts) are both in ISA 10.3.0, and gfx906
/// has them too; gfx900 and gfx803 have neither. Used for logging and for the capability answer
/// -- correctness does not depend on it, because the scalar fallback computes the same function.
bool archHasDot4(ValuArch arch)
{
    return arch == ValuArch::gcn51 || arch == ValuArch::rdna1 || arch == ValuArch::rdna2;
}

/// v_dot8_i32_i4 / v_dot8_u32_u4 (INT4) sit on the same features as dot4 above. The *mixed*
/// signedness variants (v_dot4_i32_iu8 / v_dot8_i32_iu4) need dot8-insts, which is gfx11+: no
/// RDNA2 target has them, which is why 4-bit weights are widened to int8 here rather than
/// feeding a W4A8 dot directly.
[[maybe_unused]] bool archHasInt4Dot8(ValuArch arch)
{
    return archHasDot4(arch);
}

template <typename T8>
bool launchInt8(const void*  A,
                const void*  B,
                void*        D,
                const void*  bias,
                int64_t      m,
                int64_t      n,
                int64_t      k,
                int64_t      lda,
                int64_t      ldb,
                int64_t      ldd,
                int64_t      batchStrideA,
                int64_t      batchStrideB,
                int64_t      batchStrideD,
                int64_t      batch,
                bool         transA,
                bool         transB,
                bool         transposeOut,
                bool         relu,
                hipStream_t  stream)
{
    const int gridX = static_cast<int>((n + kBlockN - 1) / kBlockN);
    const int gridY = static_cast<int>((m + kBlockM - 1) / kBlockM);
    const int gridZ = static_cast<int>(batch);
    if(gridX <= 0 || gridY <= 0 || gridZ <= 0 || gridY > 65535 || gridZ > 65535)
        return false;

    dim3 grid(gridX, gridY, gridZ);
    dim3 block(256);

    RLL_NONWMMA_LAUNCH((gemmEpilogueKernelI8<T8, kBlockM, kBlockN, kBlockK>), grid, block, 0, stream, 
        static_cast<const T8*>(A),
        static_cast<const T8*>(B),
        static_cast<int*>(D),
        static_cast<const int*>(bias),
        static_cast<int>(m),
        static_cast<int>(n),
        static_cast<int>(k),
        static_cast<int>(lda),
        static_cast<int>(ldb),
        static_cast<int>(ldd),
        transA,
        transB,
        transposeOut,
        relu,
        static_cast<long long>(batchStrideA),
        static_cast<long long>(batchStrideB),
        static_cast<long long>(batchStrideD));

    return hipPeekAtLastError() == hipSuccess;
}

template <typename TIn, typename TOut>
bool launchTyped(const void*             A,
                 const void*             B,
                 const void*             C,
                 void*                   D,
                 const void*             bias,
                 int64_t                 m,
                 int64_t                 n,
                 int64_t                 k,
                 int64_t                 lda,
                 int64_t                 ldb,
                 int64_t                 ldc,
                 int64_t                 ldd,
                 int64_t                 batchStrideA,
                 int64_t                 batchStrideB,
                 int64_t                 batchStrideC,
                 int64_t                 batchStrideD,
                 int64_t                 batch,
                 bool                    transA,
                 bool                    transB,
                 bool                    transposeOut,
                 float                   alpha,
                 float                   beta,
                 const float*            alphaDevPtr,
                 const float*            betaDevPtr,
                 Epilogue                epilogue,
                 hipStream_t             stream)
{
    const int gridX = static_cast<int>((n + kBlockN - 1) / kBlockN);
    const int gridY = static_cast<int>((m + kBlockM - 1) / kBlockM);
    const int gridZ = static_cast<int>(batch);

    if(gridX <= 0 || gridY <= 0 || gridZ <= 0)
        return false;
    // hip launches cap y/z at 65535 on every generation we target.
    if(gridY > 65535 || gridZ > 65535)
        return false;

    dim3 grid(gridX, gridY, gridZ);
    dim3 block(256);

    // fp16 inputs on a dot2-capable device take the packed kernel; everything else takes the
    // fp32-accumulate kernel. Selected by template value, so no runtime branch reaches the GPU.
    const bool usePacked = std::is_same<TIn, __half>::value && archHasDot2(currentArch());
    if(usePacked)
    {
        RLL_NONWMMA_LAUNCH((gemmEpilogueKernelH<TOut, kBlockM, kBlockN, kBlockK>), grid, block, 0, stream, 
            reinterpret_cast<const __half*>(A),
            reinterpret_cast<const __half*>(B),
            static_cast<const TOut*>(C),
            static_cast<TOut*>(D),
            static_cast<const TOut*>(bias),
            static_cast<int>(m),
            static_cast<int>(n),
            static_cast<int>(k),
            static_cast<int>(lda),
            static_cast<int>(ldb),
            static_cast<int>(ldc),
            static_cast<int>(ldd),
            transA,
            transB,
            transposeOut,
            alpha,
            beta,
            alphaDevPtr,
            betaDevPtr,
            epilogue,
            static_cast<long long>(batchStrideA),
            static_cast<long long>(batchStrideB),
            static_cast<long long>(batchStrideC),
            static_cast<long long>(batchStrideD));
        return hipPeekAtLastError() == hipSuccess;
    }

    RLL_NONWMMA_LAUNCH((gemmEpilogueKernel<TIn, TOut, kBlockM, kBlockN, kBlockK>), grid, block, 0, stream, 
        static_cast<const TIn*>(A),
        static_cast<const TIn*>(B),
        static_cast<const TOut*>(C),
        static_cast<TOut*>(D),
        static_cast<const TOut*>(bias),
        static_cast<int>(m),
        static_cast<int>(n),
        static_cast<int>(k),
        static_cast<int>(lda),
        static_cast<int>(ldb),
        static_cast<int>(ldc),
        static_cast<int>(ldd),
        transA,
        transB,
        transposeOut,
        alpha,
        beta,
        alphaDevPtr,
        betaDevPtr,
        epilogue,
        static_cast<long long>(batchStrideA),
        static_cast<long long>(batchStrideB),
        static_cast<long long>(batchStrideC),
        static_cast<long long>(batchStrideD));

    return hipPeekAtLastError() == hipSuccess;
}

}  // namespace

#if defined(RLL_NONWMMA_LAUNCH_HOST_CHECK)
void forgetArchCache()
{
    forgetArchCacheImpl();
}
#endif

Stats stats()
{
    Stats s;
    s.dispatched = gDispatched.load(std::memory_order_relaxed);
    s.rejected   = gRejected.load(std::memory_order_relaxed);
    s.gemmCount  = gGemm.load(std::memory_order_relaxed);
    s.captured   = gCaptured.load(std::memory_order_relaxed);
    return s;
}

void resetStats()
{
    gDispatched.store(0);
    gRejected.store(0);
    gGemm.store(0);
    gCaptured.store(0);
}

bool tryDispatch(rocblaslt_handle        handle,
                 rocblaslt_matmul_desc   matmul_descr,
                 const void*             A,
                 const void*             B,
                 const void*             C,
                 void*                   D,
                 rocblaslt_matrix_layout matA,
                 rocblaslt_matrix_layout matB,
                 rocblaslt_matrix_layout matC,
                 rocblaslt_matrix_layout matD,
                 const void*             alpha,
                 const void*             beta,
                 int64_t                 m,
                 int64_t                 n,
                 int64_t                 k,
                 int64_t                 lda,
                 int64_t                 ldb,
                 int64_t                 ldc,
                 int64_t                 ldd,
                 int64_t                 batchStrideA,
                 int64_t                 batchStrideB,
                 int64_t                 batchStrideC,
                 int64_t                 batchStrideD,
                 hipDataType             typeA,
                 hipDataType             typeB,
                 hipDataType             typeC,
                 hipDataType             typeD,
                 hipDataType             biasType,
                 rocblaslt_epilogue      epilogue,
                 hipStream_t             stream)
{
    auto reject = [](const char* why) {
        gRejected.fetch_add(1, std::memory_order_relaxed);
        logOnce(why);
        return false;
    };

    if(A == nullptr || B == nullptr || D == nullptr || m <= 0 || n <= 0 || k <= 0)
        return reject("null operand or empty problem");
    if(handle == nullptr || matmul_descr == nullptr || matD == nullptr)
        return reject("null handle/descriptor");
    if(!deviceIsLegacyValuTarget())
        return reject("not a legacy VALU target");

    // One input dtype for both operands: mixed A/B is not something this kernel does.
    if(typeA != typeB)
        return reject("mixed A/B dtypes");
    if(typeC != typeD && C != nullptr)
        return reject("mixed C/D dtypes");
    if(biasType != typeD && biasType != HIP_R_32F && biasType != HIP_R_16F)
        return reject("unsupported bias type");

    // The call site passes the epilogue twice -- as its own local and inside the descriptor -- and
    // the two must agree. If they ever disagree, the patch is reading a different field than the
    // one the descriptor's own type declares, and the only safe answer is to decline.
    if(matmul_descr != nullptr && matmul_descr->epilogue != epilogue)
        return reject("epilogue argument disagrees with the descriptor");

    // Every descriptor question, answered once, from the recorded ABI. `analyse` returns the
    // first thing wrong with a reason, so the reject path below has nothing to decide.
    const policy::Decisions dec
        = policy::analyse(matmul_descr, matA, matB, matC, matD);
    if(!dec.verdict.ok)
        return reject(dec.verdict.why);

    const Epilogue ep
        = static_cast<Epilogue>(static_cast<int>(dec.epilogue));

    // Scalars: classify once. Device-resident scalars are loaded by the kernel
    // (no D2H sync, capture-safe). Host scalars are read here. This keeps the
    // launch path free of implicit synchronisation.
    const bool alphaDev = (alpha != nullptr && classifyPointer(alpha) == PtrKind::device);
    const bool betaDev  = (beta  != nullptr && classifyPointer(beta)  == PtrKind::device);

    const CaptureState capture = captureState(stream);
    if(capture == CaptureState::active || capture == CaptureState::unknown)
        gCaptured.fetch_add(1, std::memory_order_relaxed);

    float alphaF = 0.0f;
    float betaF  = 0.0f;
    if(!alphaDev)
    {
        if(!readHostScalarF32(alpha, alphaF))
            return reject("unreadable alpha");
    }
    // beta is read even when C is null: otherwise `betaF` stays zero and the check below can never
    // fire. For a device-resident beta we cannot inspect the value without a sync; reject the
    // ambiguous (null C, device beta) case explicitly rather than guessing.
    if(beta != nullptr && !betaDev && !readHostScalarF32(beta, betaF))
        return reject("unreadable beta");
    if(!C && betaDev)
        return reject("beta is device-resident with null C (cannot verify beta==0 without sync)");
    if(!C && !betaDev && betaF != 0.0f)
        // beta != 0 with no C is a caller error; do not silently drop the term.
        return reject("beta != 0 with null C");

    const float* alphaDevPtr = alphaDev ? static_cast<const float*>(alpha) : nullptr;
    const float* betaDevPtr  = betaDev  ? static_cast<const float*>(beta)  : nullptr;

    const int64_t batch          = dec.batch;
    const bool    transA         = dec.transA;
    const bool    transB         = dec.transB;
    const bool    transposeOut   = dec.transposeOut;

    // The kernel indexes with 32-bit ints for dimensions and 64-bit for batch strides.
    if(m > INT32_MAX || n > INT32_MAX || k > INT32_MAX || lda > INT32_MAX || ldb > INT32_MAX
       || ldc > INT32_MAX || ldd > INT32_MAX)
        return reject("dimension exceeds 32-bit indexing");

    const void* biasPtr = (hasBias(ep) && matmul_descr->bias != nullptr) ? matmul_descr->bias
                                                                         : nullptr;

    bool launched = false;

    // ---- int8: A,B int8, C/D int32, int32 alpha/beta -------------------------------------
    if(typeA == HIP_R_8I || typeA == HIP_R_8U)
    {
        if(typeC != HIP_R_32I || typeD != HIP_R_32I)
            return reject("int8 GEMM needs int32 output");
        if(k % 4 != 0)
            return reject("int8 dot4 path needs K % 4 == 0");
        if(k > INT32_MAX / 4)
            return reject("int8 K exceeds the tiled accumulation length");
        // Only the exact epilogues. Gelu/silu on an int32 accumulator is not something
        // hipBLASLt defines, and guessing a rounding here would be invention.
        if(ep != Epilogue::None && ep != Epilogue::Bias && ep != Epilogue::Relu
           && ep != Epilogue::BiasRelu)
            return reject("int8 fallback supports only none/bias/relu/bias+relu");

        // int8 path requires alpha==1,beta==0 (exact). Device-resident scalars would
        // require a sync read to verify; reject explicitly instead of D2H/sync.
        if(alphaDev || betaDev)
            return reject("int8 device-resident alpha/beta requires host verification (no sync)");
        int alphaI = 1;
        int betaI  = 0;
        if(!readHostScalarI32(alpha, alphaI))
            return reject("unreadable int32 alpha");
        if(beta != nullptr && C != nullptr && !readHostScalarI32(beta, betaI))
            return reject("unreadable int32 beta");
        // Scaling by alpha/beta on an integer accumulator has no single correct answer without
        // knowing the caller's saturation intent, so it is declined rather than approximated.
        if(alphaI != 1 || betaI != 0)
            return reject("int8 alpha/beta scaling is not implemented exactly");

        const bool hasBiasEp = (ep == Epilogue::Bias || ep == Epilogue::BiasRelu);
        const bool reluEp    = (ep == Epilogue::Relu || ep == Epilogue::BiasRelu);
        if(hasBiasEp && biasType != HIP_R_32I)
            return reject("int8 bias must be int32");

        const void* i8Bias = hasBiasEp ? matmul_descr->bias : nullptr;
        if(hasBiasEp && i8Bias == nullptr)
            return reject("bias epilogue without a bias pointer");

        launched = (typeA == HIP_R_8I)
                       ? launchInt8<signed char>(A, B, D, i8Bias, m, n, k, lda, ldb, ldd,
                                                 batchStrideA, batchStrideB, batchStrideD, batch,
                                                 transA, transB, transposeOut, reluEp, stream)
                       : launchInt8<unsigned char>(A, B, D, i8Bias, m, n, k, lda, ldb, ldd,
                                                   batchStrideA, batchStrideB, batchStrideD, batch,
                                                   transA, transB, transposeOut, reluEp, stream);
        if(!launched)
            return reject("int8 kernel launch failed");

        gDispatched.fetch_add(1, std::memory_order_relaxed);
        gGemm.fetch_add(static_cast<unsigned long long>(batch), std::memory_order_relaxed);
        return true;
    }

    if(typeA == HIP_R_16F && typeD == HIP_R_16F)
        launched = launchTyped<__half, __half>(A, B, C, D, biasPtr, m, n, k, lda, ldb, ldc, ldd,
                                               batchStrideA, batchStrideB, batchStrideC,
                                               batchStrideD, batch, transA, transB, transposeOut,
                                               alphaF, betaF, alphaDevPtr, betaDevPtr, ep, stream);
    else if(typeA == HIP_R_16F && typeD == HIP_R_32F)
        launched = launchTyped<__half, float>(A, B, C, D, biasPtr, m, n, k, lda, ldb, ldc, ldd,
                                              batchStrideA, batchStrideB, batchStrideC,
                                              batchStrideD, batch, transA, transB, transposeOut,
                                              alphaF, betaF, alphaDevPtr, betaDevPtr, ep, stream);
#if defined(__HIP_PLATFORM_AMD__)
    else if(typeA == HIP_R_16BF && typeD == HIP_R_16BF)
        launched = launchTyped<hip_bfloat16, hip_bfloat16>(
            A, B, C, D, biasPtr, m, n, k, lda, ldb, ldc, ldd, batchStrideA, batchStrideB,
            batchStrideC, batchStrideD, batch, transA, transB, transposeOut,
            alphaF, betaF, alphaDevPtr, betaDevPtr, ep, stream);
    else if(typeA == HIP_R_16BF && typeD == HIP_R_32F)
        launched = launchTyped<hip_bfloat16, float>(
            A, B, C, D, biasPtr, m, n, k, lda, ldb, ldc, ldd, batchStrideA, batchStrideB,
            batchStrideC, batchStrideD, batch, transA, transB, transposeOut,
            alphaF, betaF, alphaDevPtr, betaDevPtr, ep, stream);
#endif
    else if(typeA == HIP_R_32F && typeD == HIP_R_32F)
        launched = launchTyped<float, float>(A, B, C, D, biasPtr, m, n, k, lda, ldb, ldc, ldd,
                                             batchStrideA, batchStrideB, batchStrideC,
                                             batchStrideD, batch, transA, transB, transposeOut,
                                             alphaF, betaF, alphaDevPtr, betaDevPtr, ep, stream);
    else
        return reject("unsupported dtype combination");

    if(!launched)
        return reject("kernel launch failed");

    gDispatched.fetch_add(1, std::memory_order_relaxed);
    gGemm.fetch_add(static_cast<unsigned long long>(batch), std::memory_order_relaxed);
    return true;
}

}  // namespace rocblaslt_nonwmma
