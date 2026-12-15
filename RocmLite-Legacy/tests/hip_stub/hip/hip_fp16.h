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
