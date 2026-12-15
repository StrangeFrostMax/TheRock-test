// Three compiler builtins, one header, so a header written for g++ can also compile with MSVC.
//
// Why this exists
// ---------------
// The kernels in `compat/rocmlite/` are plain C++ when no HIP compiler is in the picture, which is
// what lets the same source be executed on the host by the checks. Writing them the way the device
// wants -- `__builtin_memcpy` for the type-punning bit casts, `__builtin_popcount`, `__builtin_expf`
// -- is right on the device and on every GCC/Clang host, and *wrong* on MSVC, which has none of
// them. Windows is a supported place to run the host half of this project, so the gap is closed here
// rather than in thirty call sites.
//
// The mapping is deliberately dumb and total: every builtin the tree uses is spelled out below, and
// `tests/test_polaris.py` fails if a header starts using a fourth one without adding it here.
//
//   __builtin_memcpy  -> memcpy          (a bit cast, not a performance choice)
//   __builtin_popcount-> __popcnt / loop (MSVC has `__popcnt` in <intrin.h>; the RV32/other case
//                                         falls back to a loop so nothing silently returns 0)
//   __builtin_expf    -> expf            (libm in <cmath>)
//
// `ROCMLITE_FORCE_PORTABLE_BUILTINS` exists so the GCC/Clang build can exercise *this* path. Without
// it, the shim would only ever be compiled on a machine nobody here has, which is the same as not
// being compiled at all: `tests/test_polaris.py` builds and runs the checks with the macro set.

#ifndef ROCMLITE_PORTABLE_HPP
#define ROCMLITE_PORTABLE_HPP

#include <cmath>
#include <cstring>

#if defined(_MSC_VER) || defined(ROCMLITE_FORCE_PORTABLE_BUILTINS)

// <intrin.h> is how MSVC spells popcount; including it under GCC would drag in a header that does
// not exist, so the fallback below covers the forced-portable case on a non-MSVC host.
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#define ROCMLITE_PORTABLE_POPCOUNT_IS_INTRINSIC 1
#else
#define ROCMLITE_PORTABLE_POPCOUNT_IS_INTRINSIC 0
#endif

#ifndef __builtin_memcpy
#define __builtin_memcpy std::memcpy
#endif

#ifndef __builtin_expf
#define __builtin_expf ::expf
#endif

#ifndef __builtin_popcount
#if ROCMLITE_PORTABLE_POPCOUNT_IS_INTRINSIC
#define __builtin_popcount(x) static_cast<int>(__popcnt(static_cast<unsigned>(x)))
#else
#define __builtin_popcount(x) rocmlite_portable_popcount(static_cast<unsigned>(x))
#endif
#endif

#if !ROCMLITE_PORTABLE_POPCOUNT_IS_INTRINSIC
inline int rocmlite_portable_popcount(unsigned v)
{
    int n = 0;
    while(v)
    {
        v &= v - 1u;                 // clears the lowest set bit: one iteration per set bit
        ++n;
    }
    return n;
}
#endif

#endif  // _MSC_VER || ROCMLITE_FORCE_PORTABLE_BUILTINS

#endif  // ROCMLITE_PORTABLE_HPP
