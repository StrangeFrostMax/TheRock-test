// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// RocmLite-Legacy: host implementation of the convolution launch path. See conv_launch.hpp for the
// contract; this file is the part that can only be written once and then checked, not designed.
//
// Everything interesting lives in `compat/rocmlite/conv.hpp` and is tested on the host
// (`tests/conv_plan_check.cpp`, `tests/conv_check.cpp`). What is left here is the four steps that
// need a device: ask it its wave size and its LDS limit, build the plan, launch, count.
//
// The launch itself goes through `RLL_CONV_LAUNCH` so that the same source can be type-checked on a
// host compiler with a stub HIP API (`tests/hip_stub`, used by test_numeric's `-fsyntax-only` case).
// Without that, the argument list of an unbuildable launch -- the one thing most likely to be wrong
// -- would be reviewed by eye only.

#include "conv_launch.hpp"

#include <atomic>

namespace rocmlite_runtime {

using rocmlite::ConvTile;
using rocmlite::RLL_CONV_LDS_BUDGET;
using rocmlite::rllConvPlanPass;
using rocmlite::rllConvWaveFromArch;
// The four kernels are only declared when a HIP compiler (or the stub check) defines __HIPCC__:
// they are device code, and a host-only build has no business seeing them.
using rocmlite::rllConvDgradKernel;
using rocmlite::rllConvKernel;
using rocmlite::rllConvKernelF16;
using rocmlite::rllConvWgradKernel;

namespace {

// ------------------------------------------------------------------------------------ the launch

#if defined(RLL_CONV_LAUNCH_HOST_CHECK)
// Host check: a plain call, so the compiler checks the argument list against the kernel's
// signature. Nothing is launched (there is no GPU, and the stub API has no implementation).
#define RLL_CONV_LAUNCH(kernel, gridX, gridY, gridZ, block, shared, stream, ...) \
    do                                                                          \
    {                                                                           \
        (void)(gridX);                                                          \
        (void)(gridY);                                                          \
        (void)(gridZ);                                                          \
        (void)(block);                                                          \
        (void)(shared);                                                         \
        (void)(stream);                                                         \
        kernel(__VA_ARGS__);                                                    \
    } while(0)
#else
#define RLL_CONV_LAUNCH(kernel, gridX, gridY, gridZ, block, shared, stream, ...) \
    do                                                                          \
    {                                                                           \
        kernel<<<dim3(gridX, gridY, gridZ), block, shared, stream>>>(__VA_ARGS__); \
    } while(0)
#endif

std::atomic<unsigned long long> gLaunched{0};
std::atomic<unsigned long long> gRejected{0};
std::atomic<unsigned long long> gCaptured{0};

/// Is this stream inside a capture? A failed query must not be read as "no" *and* must not leave
/// the error set: hipPeekAtLastError reports the stale error, so the failure branch clears it.
bool streamIsCapturing(hipStream_t stream)
{
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    if(hipStreamIsCapturing(stream, &status) != hipSuccess)
    {
        (void)hipGetLastError();
        return false;
    }
    return status != hipStreamCaptureStatusNone;
}

void countLaunch(hipStream_t stream)
{
    gLaunched.fetch_add(1, std::memory_order_relaxed);
    if(streamIsCapturing(stream))
        gCaptured.fetch_add(1, std::memory_order_relaxed);
}

/// Query, plan, launch. Returns false without touching memory if the plan refuses or the launch
/// reports an error; the error is read *after* the launch, which is the only place it can mean
/// something.
template <typename Launch>
bool submit(const Conv2dParams& p, ConvPass pass, int device, const Launch& launch)
{
    const int   wave      = convWaveForDevice(device);
    ConvLaunchPlan plan;
    if(!rllConvPlanPass(p, wave, convMaxSharedForDevice(device), pass, &plan))
    {
        gRejected.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    launch(plan);
    if(hipGetLastError() != hipSuccess)
    {
        gRejected.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

/// The current device is the one the caller's stream belongs to; asking for it is the only way to
/// answer that does not assume device 0.
int currentDevice()
{
    int device = 0;
    if(hipGetDevice(&device) != hipSuccess)
    {
        (void)hipGetLastError();
        return 0;
    }
    return device;
}

}  // namespace

ConvStats convStats()
{
    ConvStats s;
    s.launched = gLaunched.load(std::memory_order_relaxed);
    s.rejected = gRejected.load(std::memory_order_relaxed);
    s.captured = gCaptured.load(std::memory_order_relaxed);
    return s;
}

void convResetStats()
{
    gLaunched.store(0, std::memory_order_relaxed);
    gRejected.store(0, std::memory_order_relaxed);
    gCaptured.store(0, std::memory_order_relaxed);
}

int convWaveForDevice(int device)
{
    hipDeviceProp_t props;
    if(hipGetDeviceProperties(&props, device) != hipSuccess)
    {
        (void)hipGetLastError();
        return 0;  // unknown arch: the plan refuses rather than guessing a wave size
    }
    return rllConvWaveFromArch(props.gcnArchName);
}

std::size_t convMaxSharedForDevice(int device)
{
    int bytes = 0;
    if(hipDeviceGetAttribute(&bytes, hipDeviceAttributeMaxSharedMemoryPerBlock, device) != hipSuccess
       || bytes <= 0)
    {
        // A failed query is not a licence to assume the maximum: fall back to the budget the tile
        // chooser is written against (half of the 64 kB per CU), which is safe on every target here.
        (void)hipGetLastError();
        return static_cast<std::size_t>(RLL_CONV_LDS_BUDGET);
    }
    return static_cast<std::size_t>(bytes);
}

bool convForward(const Conv2dParams& p,
                 const float*        in,
                 const float*        filter,
                 const float*        bias,
                 float*              out,
                 int                 relu,
                 hipStream_t         stream)
{
    if(in == nullptr || filter == nullptr || out == nullptr)
    {
        gRejected.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const int hasBias = (bias != nullptr) ? 1 : 0;
    const bool ok = submit(p, ConvPass::fwd, currentDevice(), [&](const ConvLaunchPlan& plan) {
        RLL_CONV_LAUNCH(rllConvKernel, plan.gridX, plan.gridY, plan.gridZ, plan.block, plan.shared,
                        stream, in, filter, p, plan.g, plan.t, hasBias, bias, relu, out);
    });
    if(ok)
        countLaunch(stream);
    return ok;
}

bool convForwardF16(const Conv2dParams&   p,
                    const unsigned short* in16,
                    const unsigned short* filter16,
                    const float*          bias,
                    float*                out,
                    int                   relu,
                    hipStream_t           stream)
{
    if(in16 == nullptr || filter16 == nullptr || out == nullptr)
    {
        gRejected.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const int hasBias = (bias != nullptr) ? 1 : 0;
    const bool ok = submit(p, ConvPass::fwd, currentDevice(), [&](const ConvLaunchPlan& plan) {
        RLL_CONV_LAUNCH(rllConvKernelF16, plan.gridX, plan.gridY, plan.gridZ, plan.block,
                        plan.shared16, stream, in16, filter16, p, plan.g, plan.t, hasBias,
                        bias, relu,
                        out);
    });
    if(ok)
        countLaunch(stream);
    return ok;
}

bool convDgrad(const Conv2dParams& p,
               const float*        dy,
               const float*        filter,
               float*              dx,
               hipStream_t         stream)
{
    if(dy == nullptr || filter == nullptr || dx == nullptr)
    {
        gRejected.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const bool ok = submit(p, ConvPass::dgrad, currentDevice(), [&](const ConvLaunchPlan& plan) {
        RLL_CONV_LAUNCH(rllConvDgradKernel, plan.gridX, plan.gridY, plan.gridZ, plan.block,
                        plan.shared, stream, dy, filter, p, plan.g, plan.t, dx);
    });
    if(ok)
        countLaunch(stream);
    return ok;
}

bool convWgrad(const Conv2dParams& p,
               const float*        x,
               const float*        dy,
               float*              dw,
               hipStream_t         stream)
{
    if(x == nullptr || dy == nullptr || dw == nullptr)
    {
        gRejected.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const bool ok = submit(p, ConvPass::wgrad, currentDevice(), [&](const ConvLaunchPlan& plan) {
        RLL_CONV_LAUNCH(rllConvWgradKernel, plan.gridX, plan.gridY, plan.gridZ, plan.block,
                        plan.shared, stream, x, dy, p, plan.g, plan.t, dw);
    });
    if(ok)
        countLaunch(stream);
    return ok;
}

}  // namespace rocmlite_runtime
