// Host-only HIP stub -- the halves the GEMM path uses. Only the names RocmLite-Legacy touches, so
// an accidental dependency on the real header shows up as a compile error here.
#pragma once

#include "hip_runtime_api.h"

struct __half
{
    unsigned short x;
};
struct __half2
{
    unsigned short x, y;
};
struct float2
{
    float x, y;
};

// Conversions the fallback's template specialisations call. Stubbed to constants, like every other
// function in this directory: the point is to parse the device code, not to compute with it.
inline float __half2float(__half) { return 0.0f; }
inline __half __float2half_rn(float) { return __half{0}; }
inline float2 __half22float2(__half2) { return float2{0.0f, 0.0f}; }
