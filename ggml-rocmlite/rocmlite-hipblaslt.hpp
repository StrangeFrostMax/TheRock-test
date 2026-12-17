#pragma once

#include <cstdint>

// Host-side hipBLASLt bridge for ggml-rocmlite.
//
// Uses the patched hipBLASLt + generated gfx1031 TensileLite library
// (HHS/HSS/SSS solutions) for non-quantized MUL_MAT. Weights stay in their
// stored format (F16/F32); F32 activations are cast to F16 only when the
// operand type requires it (HSS/HHS kernels take F16 A and B).

struct rl_lt_ctx;

rl_lt_ctx * rl_lt_create();
void        rl_lt_destroy(rl_lt_ctx * ctx);

// src0: [K, N] contiguous (row-major KxN; F16 or F32)
// src1: [K, M] contiguous F32
// dst : [N, M] contiguous (F32 or F16)
// Returns 0 on success, non-zero hipBLASLt/hip error code otherwise.
int rl_lt_mul_mat(rl_lt_ctx * ctx,
                  int src0_is_f16,
                  const void * src0,
                  const float * src1,
                  void * dst,
                  int dst_is_f16,
                  int N, int K, int M);
