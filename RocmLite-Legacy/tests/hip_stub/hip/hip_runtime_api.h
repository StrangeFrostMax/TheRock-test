// A host-only stub of the HIP runtime API: enough to *parse* the device code and the launch path,
// nothing more. Used by tests/device_syntax_check.cpp and by the `-fsyntax-only` case in
// tests/test_numeric.py.
//
// Why: the kernels and the launcher live behind `#if defined(__HIPCC__)` or inside a translation
// unit that needs hipcc, so on a machine without ROCm every other test preprocesses them away. A
// typo, a wrong argument order, or a kernel signature that drifted from its launch site then costs a
// GPU session to find. This stub makes those a compile error here.
//
// It proves *nothing* about behaviour: every function returns a failure code and the launch macro
// becomes a plain call. If a test ever starts passing because of this file rather than in spite of
// it, that is the bug.
//
// The names below are only what RocmLite-Legacy uses. An unknown HIP symbol failing to compile here
// is the intended behaviour -- add it deliberately, with the version it exists in.

#pragma once

#include <cstddef>

// ---- language keywords ---------------------------------------------------------------------
#define __host__
#define __device__
#define __global__
#ifndef __restrict__
#define __restrict__
#endif
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __align__(...)
// `extern __shared__ float lds[]` becomes a plain `extern float lds[]`, which resolves to the
// buffer defined below (emulation) or to nothing at all (parse-only mode, where nothing links).
#define __shared__

// ---- the few builtin objects the kernels touch ----------------------------------------------
struct RllStubDim3
{
    unsigned x = 0, y = 0, z = 0;
    RllStubDim3() = default;
    RllStubDim3(unsigned x_, unsigned y_, unsigned z_) : x(x_), y(y_), z(z_) {}
};
typedef RllStubDim3 dim3;

#if defined(RLL_HIP_EMULATE)
// ------------------------------------------------------------------------------------------------
// Emulation mode: the kernels are compiled *and executed* here, one block at a time, with one
// std::thread per lane and a real barrier behind `__syncthreads()`.
//
// This is the difference between "the device code parses" and "the device code computes the right
// numbers". It is not a GPU: there is no wavefront, no LDS bank behaviour, no scheduling order, and
// the barrier is stronger than the hardware's. What it does check is everything a host *can* check
// -- the gather, the tile arithmetic, the double-buffer hand-off, the guards on partial tiles --
// by running the literal kernel body rather than a transcription of it.
//
// `tests/kernel_emul_check.cpp` drives it, and the same file runs under ThreadSanitizer: that is
// what makes "no thread writes the buffer another is reading" a tested claim rather than a
// comment.
#include <condition_variable>
#include <mutex>

/// A counting barrier. C++20's `std::barrier` would do, but this repository builds at -std=c++17
/// everywhere and a version split between the tests and the shipped code is not worth it.
class RllStubBarrier
{
public:
    explicit RllStubBarrier(unsigned total) : total_(total) {}
    void arrive_and_wait()
    {
        std::unique_lock<std::mutex> lock(mutex_);
        const unsigned              generation = generation_;
        if(++arrived_ == total_)
        {
            arrived_ = 0;
            ++generation_;
            condition_.notify_all();
            return;
        }
        condition_.wait(lock, [&] { return generation != generation_; });
    }

private:
    std::mutex              mutex_;
    std::condition_variable condition_;
    unsigned                total_    = 0;
    unsigned                arrived_  = 0;
    unsigned                generation_ = 0;
};

inline RllStubBarrier* rllStubBarrier = nullptr;
inline thread_local RllStubDim3 blockIdx, threadIdx;

inline void __syncthreads()
{
    if(rllStubBarrier != nullptr)
        rllStubBarrier->arrive_and_wait();
}

/// Dynamic shared memory. One block is resident at a time in the emulator, so a single buffer is
/// faithful to a real block's private LDS -- and both names the kernels use are defined here.
///
/// The buffers live in `namespace rocmlite` because the declaration inside a kernel body
/// (`extern __shared__ float lds[]`) is written *inside* that namespace and therefore looks for
/// `rocmlite::lds`, not `::lds`. Getting this wrong is a link error, which is at least honest.
namespace rocmlite {
inline float lds[16384];      ///< 64 kB, the CU's LDS on both targets
inline float lds_f32[16384];
}

#else
#define __shared__
static RllStubDim3 blockIdx, threadIdx;
static inline void   __syncthreads() {}
#endif

// ---- types ---------------------------------------------------------------------------------
typedef struct ihipStream_t*    hipStream_t;
typedef enum hipError_t
{
    hipSuccess = 0,
    hipErrorInvalidValue,
    hipErrorNotInitialized,
    hipErrorLaunchFailure
} hipError_t;

typedef enum hipStreamCaptureStatus
{
    hipStreamCaptureStatusNone = 0,
    hipStreamCaptureStatusActive,
    hipStreamCaptureStatusInvalidated
} hipStreamCaptureStatus;

typedef enum hipDeviceAttribute_t
{
    hipDeviceAttributeMaxThreadsPerBlock = 0,
    hipDeviceAttributeMaxSharedMemoryPerBlock
} hipDeviceAttribute_t;

struct hipDeviceProp_t
{
    char gcnArchName[256];
    int  maxThreadsPerBlock;
    int  sharedMemPerBlock;
};

// ---- functions -----------------------------------------------------------------------------
/// Every one of these returns hipErrorNotInitialized: there is no device, and a test that sees a
/// success here would be reading a stub, not a runtime.
inline hipError_t hipGetDevice(int* device)
{
    if(device != nullptr)
        *device = 0;
    return hipErrorNotInitialized;
}
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* props, int)
{
    (void)props;
    return hipErrorNotInitialized;
}
inline hipError_t hipDeviceGetAttribute(int* value, hipDeviceAttribute_t, int)
{
    if(value != nullptr)
        *value = 0;
    return hipErrorNotInitialized;
}
inline hipError_t hipStreamIsCapturing(hipStream_t, hipStreamCaptureStatus* status)
{
    if(status != nullptr)
        *status = hipStreamCaptureStatusNone;
    return hipErrorNotInitialized;
}
inline hipError_t hipGetLastError()
{
    return hipSuccess;
}
inline hipError_t hipPeekAtLastError()
{
    return hipSuccess;
}

// ---- memory and streams, for the gate runners that are type-checked with this stub -------------
typedef enum hipMemcpyKind
{
    hipMemcpyHostToDevice = 1,
    hipMemcpyDeviceToHost = 2,
    hipMemcpyDeviceToDevice = 3
} hipMemcpyKind;

inline hipError_t hipMalloc(void** ptr, std::size_t)
{
    if(ptr != nullptr)
        *ptr = nullptr;
    return hipErrorNotInitialized;
}
inline hipError_t hipFree(void*)
{
    return hipSuccess;
}
inline hipError_t hipMemcpy(void*, const void*, std::size_t, hipMemcpyKind)
{
    return hipErrorNotInitialized;
}
inline hipError_t hipDeviceSynchronize()
{
    return hipErrorNotInitialized;
}
inline hipError_t hipGetDeviceCount(int* count)
{
    if(count != nullptr)
        *count = 0;
    return hipSuccess;
}
inline const char* hipGetErrorString(hipError_t)
{
    return "hip stub: no runtime behind this call";
}
