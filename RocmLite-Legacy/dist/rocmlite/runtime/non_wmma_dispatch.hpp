// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// RocmLite-Legacy: host side of the non-WMMA VALU fallback.
//
// Contract
// --------
// `tryDispatch` is called from `rocblaslt_matmul_impl` *only* after
// `runContractionProblem` returned `rocblaslt_status_not_implemented` or
// `rocblaslt_status_not_supported`. It returns:
//
//   true  -> a kernel was launched on `stream`; the caller sets status success.
//   false -> nothing was launched and nothing was written; the caller keeps its
//            original error status. This is the path for anything the fallback cannot
//            compute *exactly* (unmapped epilogue, unsupported dtype, int8,
//            scaled/quantised problem, unsupported layout). Returning false is always
//            the correct answer when in doubt: a clean `not_implemented` is better than
//            a wrong number.
//
// The fallback never allocates, never synchronises except to read a device-resident
// alpha/beta scalar, and never touches Tensile state. It is also not a fast path; it
// exists so that a matmul the catalog cannot serve still produces correct output.
//
// All parameters are passed explicitly by the call site, which already has them as
// locals. That is deliberate: it keeps this translation unit free of the internal
// descriptor structs wherever possible, so a descriptor refactor upstream does not
// silently change what we compute.

#pragma once

#include <hip/hip_runtime_api.h>

#include <cstdint>

#include "rocblaslt.h"

namespace rocblaslt_nonwmma {

/// Counter for "how often did the fallback run", so an unexplained slow path is visible
/// instead of mysterious. Exposed through the same debug channel as the rest of the
/// library (see docs/gates.md, gate 3).
struct Stats
{
    unsigned long long dispatched = 0;  ///< kernels launched
    unsigned long long rejected   = 0;  ///< calls declined (clean not_implemented)
    unsigned long long gemmCount  = 0;  ///< 1 per launched kernel, for crossed checks
    unsigned long long captured   = 0;  ///< launches seen inside a stream capture (graph-friendly)
};

Stats stats();
void  resetStats();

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
                 hipStream_t             stream);

#if defined(RLL_NONWMMA_LAUNCH_HOST_CHECK)
/// Test hook, defined only in the host-check build (`tests/dispatch_check.cpp`, which runs the
/// dispatcher against `tests/hip_stub`). The arch is cached per device because a launch path must
/// not ask the runtime twice; a check that wants to stand in several machines' shoes has to be
/// able to forget. It is behind the same macro as the launch rewrite, so nothing that ships
/// contains it.
void forgetArchCache();
#endif

}  // namespace rocblaslt_nonwmma
