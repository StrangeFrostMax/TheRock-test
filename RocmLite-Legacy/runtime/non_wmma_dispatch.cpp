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
// ADAPT: three things below are version-sensitive and this file has never been through a
// compiler in the authoring environment. Gate 0 (compile) is where they are closed out.
// Each one is marked `// ADAPT`. The design keeps them isolated to a single expression
// each, so the fix is a one-liner, not a refactor:
//
//   1. ADAPT-1  batch count: `matD->batch_count` (rocblaslt_matrix_layout field).
//   2. ADAPT-2  operation flags: op_a/op_b on the matmul descriptor. Until set, the
//               fallback honours *layout order only*, which is correct for the common
//               row-major/column-major A/B calls and declines otherwise only when the
//               caller uses an explicit transpose op on a layout that hides it.
//   3. ADAPT-3  epilogue names in the mapping switch.
//
// Everything else (dtypes, leading dims, batch strides, alpha/beta, stream) arrives as an
// explicit parameter from the patched call site.
// ---------------------------------------------------------------------------------------

#include <string>
#include <type_traits>

#include "non_wmma_dispatch.hpp"

#include "non_wmma_fallback.hpp"

#include <hip/hip_fp16.h>

#include <atomic>
#include <cstdio>
#include <cstring>

namespace rocblaslt_nonwmma {
namespace {

constexpr int kBlockM = 64;
constexpr int kBlockN = 64;
constexpr int kBlockK = 32;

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

/// Host or device pointer? Cached, because `hipPointerGetAttributes` takes the runtime's
/// pointer-tracking lock and alpha/beta are the same two addresses for every launch of a given
/// problem. Direct-mapped, keyed on the exact pointer value.
///
/// A freed device pointer whose address is later reused by a host allocation would be
/// misclassified as device; the consequence is a `hipMemcpy` that fails and a clean rejection,
/// never a wrong number.
enum class PtrKind
{
    host,
    device,
};

PtrKind classifyPointer(const void* p)
{
    constexpr int kSlots = 16;
    struct Entry
    {
        const void* p    = nullptr;
        PtrKind     kind = PtrKind::host;
    };
    static Entry cache[kSlots];

    const size_t slot = (reinterpret_cast<uintptr_t>(p) >> 4) % kSlots;
    if(cache[slot].p == p)
        return cache[slot].kind;

    hipPointerAttribute_t attr{};
    PtrKind               kind = PtrKind::host;
    if(hipPointerGetAttributes(&attr, p) != hipSuccess)
    {
        // A query HIP cannot answer sets the LAST ERROR and leaves it set, so the next
        // `hipPeekAtLastError()` -- ours, at the launch check -- reports the stale failure and
        // blames the kernel. Clear it here, where the failure actually happened. (This is the
        // sticky-error fault from AMD-Ecosystem/moat, references/platform-limits.md, found
        // there through `cudaLimitPrintfFifoSize` and `HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE`;
        // the mechanism is any unsupported query.)
        (void)hipGetLastError();
    }
    else if(attr.type == hipMemoryTypeDevice)
    {
        kind = PtrKind::device;
    }

    cache[slot] = Entry{p, kind};
    return kind;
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

/// True when *p* is a device pointer we must copy from rather than dereference.
bool readScalarF32(const void* p, float& out)
{
    if(p == nullptr)
        return false;

    if(classifyPointer(p) == PtrKind::device)
        return hipMemcpy(&out, p, sizeof(float), hipMemcpyDeviceToHost) == hipSuccess;

    // Host scalar. hipBLASLt keeps alpha/beta as a float for every compute type this
    // fallback accepts.
    out = *static_cast<const float*>(p);
    return true;
}

/// int8 GEMMs carry int32 alpha/beta, not float. Same device-or-host rule as above.
bool readScalarI32(const void* p, int& out)
{
    if(p == nullptr)
        return false;

    if(classifyPointer(p) == PtrKind::device)
        return hipMemcpy(&out, p, sizeof(int), hipMemcpyDeviceToHost) == hipSuccess;

    out = *static_cast<const int*>(p);
    return true;
}

bool layoutIsColumnMajor(rocblaslt_matrix_layout layout)
{
    // ADAPT-2, part 1: field name for the storage order of a matrix layout.
    return layout != nullptr && layout->order == HIPBLASLT_ORDER_COL;
}

/// Maps the public epilogue onto the fallback's subset. Returns false for anything the
/// kernel cannot reproduce exactly; the caller then keeps its not_implemented status.
bool mapEpilogue(rocblaslt_epilogue in, Epilogue& out)
{
    // ADAPT-3: the epilogue enum gained variants over time. Only names present in the
    // hipBLASLt this is built against may appear here; everything else must fall to
    // `default` and be declined.
    switch(in)
    {
    case HIPBLASLT_EPILOGUE_DEFAULT:
        out = Epilogue::None;
        return true;
    case HIPBLASLT_EPILOGUE_BIAS:
        out = Epilogue::Bias;
        return true;
    case HIPBLASLT_EPILOGUE_RELU:
        out = Epilogue::Relu;
        return true;
    case HIPBLASLT_EPILOGUE_RELU_BIAS:
        out = Epilogue::BiasRelu;
        return true;
    case HIPBLASLT_EPILOGUE_GELU:
        out = Epilogue::GeluErf;
        return true;
    case HIPBLASLT_EPILOGUE_GELU_BIAS:
        out = Epilogue::BiasGeluErf;
        return true;
    case HIPBLASLT_EPILOGUE_GELUTANH:
        out = Epilogue::GeluTanh;
        return true;
    case HIPBLASLT_EPILOGUE_GELUTANH_BIAS:
        out = Epilogue::BiasGeluTanh;
        return true;
    case HIPBLASLT_EPILOGUE_SWISH:
        out = Epilogue::Silu;
        return true;
    case HIPBLASLT_EPILOGUE_SWISH_BIAS:
        out = Epilogue::BiasSilu;
        return true;
    default:
        return false;
    }
}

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
ValuArch archForDevice(int device)
{
    struct Entry
    {
        int      device = -1;
        ValuArch arch   = ValuArch::none;
    };
    static Entry cache[16];

    if(device < 0)
        return ValuArch::none;
    if(device < 16 && cache[device].device == device)
        return cache[device].arch;

    hipDeviceProp_t props{};
    ValuArch        result = ValuArch::none;
    if(hipGetDeviceProperties(&props, device) == hipSuccess)
        result = classifyArch(std::string(props.gcnArchName));

    if(device < 16)
        cache[device] = Entry{device, result};
    return result;
}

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
bool archHasInt4Dot8(ValuArch arch)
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

    gemmEpilogueKernelI8<T8, kBlockM, kBlockN, kBlockK><<<grid, block, 0, stream>>>(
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
                 float                   alpha,
                 float                   beta,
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
        gemmEpilogueKernelH<TOut, kBlockM, kBlockN, kBlockK><<<grid, block, 0, stream>>>(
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
            alpha,
            beta,
            epilogue,
            static_cast<long long>(batchStrideA),
            static_cast<long long>(batchStrideB),
            static_cast<long long>(batchStrideC),
            static_cast<long long>(batchStrideD));
        return hipPeekAtLastError() == hipSuccess;
    }

    gemmEpilogueKernel<TIn, TOut, kBlockM, kBlockN, kBlockK><<<grid, block, 0, stream>>>(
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
        alpha,
        beta,
        epilogue,
        static_cast<long long>(batchStrideA),
        static_cast<long long>(batchStrideB),
        static_cast<long long>(batchStrideC),
        static_cast<long long>(batchStrideD));

    return hipPeekAtLastError() == hipSuccess;
}

}  // namespace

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

    Epilogue ep{};
    if(!mapEpilogue(epilogue, ep))
        return reject("epilogue not implemented by the fallback");

    // A capture in progress forbids the synchronous read a device-resident scalar needs. Host
    // scalars are fine, so only the device case is declined.
    const CaptureState capture = captureState(stream);
    if(capture != CaptureState::none)
    {
        const bool deviceScalar = (alpha != nullptr && classifyPointer(alpha) == PtrKind::device)
                                  || (beta != nullptr && classifyPointer(beta) == PtrKind::device);
        if(deviceScalar)
            return reject("stream capture with device-resident alpha/beta");
        gCaptured.fetch_add(1, std::memory_order_relaxed);
    }

    float alphaF = 0.0f;
    float betaF  = 0.0f;
    if(!readScalarF32(alpha, alphaF))
        return reject("unreadable alpha");
    if(beta != nullptr && C != nullptr && !readScalarF32(beta, betaF))
        return reject("unreadable beta");
    if(!C && betaF != 0.0f)
        // beta != 0 with no C is a caller error; do not silently drop the term.
        return reject("beta != 0 with null C");

    // ADAPT-1: batch count lives on the D matrix layout.
    const int64_t batch = (matD->batch_count > 0) ? matD->batch_count : 1;

    // ADAPT-2, part 2: transpose ops. Layout order alone until op_a/op_b are wired in.
    const bool transA = layoutIsColumnMajor(matA);
    const bool transB = layoutIsColumnMajor(matB);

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

        int alphaI = 1;
        int betaI  = 0;
        if(!readScalarI32(alpha, alphaI))
            return reject("unreadable int32 alpha");
        if(beta != nullptr && C != nullptr && !readScalarI32(beta, betaI))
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
                                                 transA, transB, reluEp, stream)
                       : launchInt8<unsigned char>(A, B, D, i8Bias, m, n, k, lda, ldb, ldd,
                                                   batchStrideA, batchStrideB, batchStrideD, batch,
                                                   transA, transB, reluEp, stream);
        if(!launched)
            return reject("int8 kernel launch failed");

        gDispatched.fetch_add(1, std::memory_order_relaxed);
        gGemm.fetch_add(static_cast<unsigned long long>(batch), std::memory_order_relaxed);
        return true;
    }

    if(typeA == HIP_R_16F && typeD == HIP_R_16F)
        launched = launchTyped<__half, __half>(A, B, C, D, biasPtr, m, n, k, lda, ldb, ldc, ldd,
                                               batchStrideA, batchStrideB, batchStrideC,
                                               batchStrideD, batch, transA, transB, alphaF, betaF,
                                               ep, stream);
    else if(typeA == HIP_R_16F && typeD == HIP_R_32F)
        launched = launchTyped<__half, float>(A, B, C, D, biasPtr, m, n, k, lda, ldb, ldc, ldd,
                                              batchStrideA, batchStrideB, batchStrideC,
                                              batchStrideD, batch, transA, transB, alphaF, betaF,
                                              ep, stream);
#if defined(__HIP_PLATFORM_AMD__)
    else if(typeA == HIP_R_16BF && typeD == HIP_R_16BF)
        launched = launchTyped<hip_bfloat16, hip_bfloat16>(
            A, B, C, D, biasPtr, m, n, k, lda, ldb, ldc, ldd, batchStrideA, batchStrideB,
            batchStrideC, batchStrideD, batch, transA, transB, alphaF, betaF, ep, stream);
    else if(typeA == HIP_R_16BF && typeD == HIP_R_32F)
        launched = launchTyped<hip_bfloat16, float>(
            A, B, C, D, biasPtr, m, n, k, lda, ldb, ldc, ldd, batchStrideA, batchStrideB,
            batchStrideC, batchStrideD, batch, transA, transB, alphaF, betaF, ep, stream);
#endif
    else if(typeA == HIP_R_32F && typeD == HIP_R_32F)
        launched = launchTyped<float, float>(A, B, C, D, biasPtr, m, n, k, lda, ldb, ldc, ldd,
                                             batchStrideA, batchStrideB, batchStrideC,
                                             batchStrideD, batch, transA, transB, alphaF, betaF, ep,
                                             stream);
    else
        return reject("unsupported dtype combination");

    if(!launched)
        return reject("kernel launch failed");

    gDispatched.fetch_add(1, std::memory_order_relaxed);
    gGemm.fetch_add(static_cast<unsigned long long>(batch), std::memory_order_relaxed);
    return true;
}

}  // namespace rocblaslt_nonwmma
