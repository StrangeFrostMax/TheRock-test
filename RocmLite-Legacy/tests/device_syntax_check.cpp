// Parse the device half of the headers on a host compiler.
//
// The kernels cannot be *built* without hipcc and a GPU, and that leaves a gap: a typo inside
// `#if defined(__HIPCC__)` is invisible to every other test in this repository, because the host
// build preprocesses the whole block away. This file defines just enough HIP to make the device
// code parse -- not to run it -- so a syntax error or a wrong name fails here instead of on the
// first real build.
//
// It proves nothing about the kernels' behaviour. `-fsyntax-only`, no linking: `extern __shared__`
// and the builtins stay unresolved on purpose.
//
//   build: g++ -std=c++17 -fsyntax-only -I compat tests/device_syntax_check.cpp

#define __HIPCC__ 1
#define __device__
#define __global__
#define __forceinline__ inline
#define __restrict__
#define __shared__
#define __launch_bounds__(...)

struct RllDim3 {
    unsigned x = 0, y = 0, z = 0;
};
static RllDim3 blockIdx, threadIdx;
static inline void __syncthreads() {}

#include <rocmlite/attention.hpp>
#include <rocmlite/conv.hpp>

int main() { return 0; }
