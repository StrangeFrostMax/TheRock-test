// Parse the device half of the headers on a host compiler.
//
// The kernels cannot be *built* without hipcc and a GPU, and that leaves a gap: a typo inside
// `#if defined(__HIPCC__)` is invisible to every other test in this repository, because the host
// build preprocesses the whole block away. This file puts `tests/hip_stub` on the include path --
// just enough HIP to parse the device code, not to run it -- so a syntax error, a wrong name or a
// kernel signature that drifted from its launch site fails here instead of on the first real build.
//
// It proves nothing about the kernels' behaviour. `-fsyntax-only`: `extern __shared__` and the
// builtins stay unresolved on purpose.
//
//   build: g++ -std=c++17 -fsyntax-only -I tests/hip_stub -I compat tests/device_syntax_check.cpp

#define __HIPCC__ 1

#include <hip/hip_runtime.h>

#include <rocmlite/attention.hpp>
#include <rocmlite/conv.hpp>

int main() { return 0; }
