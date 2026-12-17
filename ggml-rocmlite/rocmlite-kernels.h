#pragma once

#include <cstdint>

// Host-side launchers implemented in rocmlite-kernels.cpp (compiled as HIP).
// qtype: 0 = Q4_K, 1 = Q6_K, 2 = Q8_0, 3 = Q5_0.
// All launchers run on the default HIP stream and return the HIP error code
// from the launch (0 = hipSuccess).

extern "C" {

int rl_launch_mul_mat_q(int qtype,
                        const void * w, const float * x, float * y,
                        int N, int K, int M, int64_t w_row_stride);

int rl_launch_get_rows_q(int qtype,
                         const void * w, const int32_t * idx, float * dst,
                         int n_embd, int n_rows, int n_tokens, int64_t w_row_stride);

// Quantise F32 activations [rows, K] into per-32-block symmetric int8:
//   qx int8 [rows, K], sx float [rows, K/32], sxs = sx * sum(qx) float [rows, K/32].
// Requires K % 32 == 0.
int rl_launch_quantize_q8(const float * x, int8_t * qx, float * sx, float * sxs, int rows, int K);
int rl_launch_rms_norm_quant_q8(const float * x, int8_t * qx, float * sx, float * sxs,
                                int n_embd, int rows, float eps);
int rl_launch_rms_norm_w_quant_q8(const float * x, const float * w,
                                  int8_t * qx, float * sx, float * sxs,
                                  int n_embd, int rows, float eps);

// Fast matmul using int8 activations + sdot4 (qtype 0..3).
int rl_launch_mul_mat_q8a(int qtype, const void * w, const int8_t * qx, const float * sx, const float * sxs,
                          float * y, int N, int K, int M, int64_t w_row_stride);

// Fast MUL_MAT_ID using int8 activations + sdot4 (qtype 0..3).
int rl_launch_mul_mat_id_q8a_grouped(int qtype, const void * w, const int8_t * qx, const float * sx, const float * sxs,
                                     const int32_t * ids, float * y,
                                     int N, int K, int n_tokens, int n_expert_used, int ne11, int n_expert,
                                     int64_t w_row_stride, int64_t w_expert_stride, int64_t ids_row_stride,
                                     int32_t * pos_tok, int32_t * pos_slot, int32_t * pos_expert, int bt);

int rl_launch_mul_mat_id_q8a(int qtype, const void * w, const int8_t * qx, const float * sx, const float * sxs,
                             const int32_t * ids, float * y,
                             int N, int K, int n_tokens, int n_expert_used, int ne11,
                             int64_t w_row_stride, int64_t w_expert_stride, int64_t ids_row_stride);

// GET_ROWS from a contiguous F32 or F16 table (idx is I32 or I64).
int rl_launch_get_rows_t(int src_is_f16, const void * table, const void * idx, int idx_is_i64, float * dst,
                         int n_embd, int n_rows, int n_tokens);

// General GET_ROWS (ggml semantics with optional 3D/4D table slices and
// strided index tensor). table_type: 0=Q4_K,1=Q6_K,2=Q8_0,3=Q5_0,4=F32,5=F16.
// dst is contiguous [nc, ne10, src0.ne2, src0.ne3]; table may be strided in
// dims 1..3 (s0_nb), idx may be strided in dims 0..2 (s1_nb, I32).
int rl_launch_get_rows_general(int table_type, const void * table, const void * idx, float * dst,
                               int64_t nc, int64_t n_rows,
                               int64_t ne10, int64_t ne11, int64_t ne12,
                               const int64_t * s0_nb, const int64_t * s1_nb);

// y[row, i] = x[row, i] * rsqrt(mean(x[row, :]^2) + eps)
// x may be a strided view (snb1..snb3 in bytes, nb0 must be 4); y is contiguous.
int rl_launch_rms_norm(const float * x, float * y, int n_embd, int n_rows,
                       int ne1, int ne2, int ne3,
                       int64_t snb1, int64_t snb2, int64_t snb3, float eps);

// Elementwise unary / binary (F32 contiguous, broadcast on dims 1..3).
// unary op codes: 0=silu, 1=gelu, 2=gelu_erf, 3=gelu_quick, 4=relu, 5=tanh
int rl_launch_unary(int op, const float * x, float * y, int64_t n);
int rl_launch_silu(const float * x, float * y, int64_t n);

// F32 scale: y[i] = x[i] * scale + bias
int rl_launch_scale(const float * x, float * y, int64_t n, float scale, float bias);

// F32 GLU: glu_op matches ggml_glu_op (0=REGLU, 1=GEGLU, 2=SWIGLU, ...);
// b may be null (split layout in a: row length 2*nc, halves selected by swapped).
int rl_launch_glu(int glu_op, int swapped, const float * a, const float * b,
                  float * dst, int64_t nc, int64_t nr);

// op: 0 = add, 1 = mul.  anb/bnb are effective byte strides (0 on broadcast
// dims) so both strided views and broadcast operands are supported.
int rl_launch_binary_f32(int op,
                         const float * a, const float * b, float * dst,
                         int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
                         int64_t anb0, int64_t anb1, int64_t anb2, int64_t anb3,
                         int64_t bnb0, int64_t bnb1, int64_t bnb2, int64_t bnb3);

// Fused SwiGLU: dst[i] = silu(a[i]) * b[i]
int rl_launch_swiglu(const float * a, const float * b, float * dst, int64_t n);

// RoPE on F32 [ne0, ne1, ne2]; mode: 0 = NORMAL, 2 = NEOX.
// a may be a strided view (snb1..snb3 in bytes, nb0 must be 4); dst is contiguous.
int rl_launch_rope(const float * a, const int32_t * pos, const float * freq_factors, float * dst,
                   int ne0, int ne1, int ne2,
                   int n_dims, int n_offs, int mode,
                   float freq_base, float freq_scale, float ext_factor, float attn_factor,
                   float corr0, float corr1,
                   int64_t snb1, int64_t snb2, int64_t snb3);

// Generic strided copy with optional dtype conversion (src/dst F32 or F16).
// Layout: [ne0, ne1, ne2, ne3]; nb0 is implicit from dtype.
int rl_launch_copy_t(const void * src, int src_is_f16, const int64_t * ne, const int64_t * src_nb,
                     void * dst, int dst_is_f16, const int64_t * dst_nb, int64_t n_elements);

// SET_ROWS: dst[idx[i, i02 % ne11, i03 % ne12], i02, i03] = src[i, i02, i03]
int rl_launch_set_rows(void * dst, int dst_is_f16, const int64_t * dst_nb,
                       const void * src, int src_is_f16, const int64_t * src_nb,
                       const void * idx, int idx_is_i64, const int64_t * idx_nb,
                       int nc, int nr, int ne02, int ne03, int ne11, int ne12);

// FLASH_ATTN_EXT: q F32 [DK, n_batch, n_head, ns]; k/v F16 or F32 [D, n_kv, n_head_kv, ns];
// mask F16 [n_kv, n_batch, 1, ns] or null; dst F32 [DV, n_head, n_batch, ns].
int rl_launch_flash_attn(int kv_is_f16,
                         const float * q, const int64_t * q_nb,
                         const void * k, const int64_t * k_nb,
                         const void * v, const int64_t * v_nb,
                         const uint16_t * mask, const int64_t * m_nb,
                         int m_ne1, int m_ne2, int m_ne3,
                         float * dst, const int64_t * d_nb,
                         int DK, int DV, int n_head, int n_head_kv, int n_batch, int n_kv, int ns,
                         int k_ne3, int v_ne3,
                         float scale, float max_bias, float logit_softcap,
                         void * partial_buf, int split_kv);

int rl_launch_flash_attn_split(int kv_is_f16,
                         const float * q, const int64_t * q_nb,
                         const void * k, const int64_t * k_nb,
                         const void * v, const int64_t * v_nb,
                         const uint16_t * mask, const int64_t * m_nb,
                         int m_ne1, int m_ne2, int m_ne3,
                         float * dst, const int64_t * d_nb,
                         int DK, int DV, int n_head, int n_head_kv, int n_batch, int n_kv, int ns,
                         int k_ne3, int v_ne3,
                         float scale, float max_bias, float logit_softcap,
                         int split_kv, void * partial_buf);

// Cast FP32 activations to FP16 for the TensileLite hipBLASLt path.
int rl_launch_cast_f32_to_f16(const float * x, void * dst_f16, int64_t n);

// MoE expert matmul: for each token t and slot s, y[t, s, :] = W_expert[ids[s, t], :, :]^T * x[t, :].
// w is [K, N, n_experts] quantized (Q4_K/Q6_K); x is [K, ne11, n_tokens] F32 contiguous;
// ids is [n_expert_used, n_tokens] I32 with byte row stride ids_row_stride
// (top-k views are strided); y is [N, n_expert_used, n_tokens] F32 contiguous.
int rl_launch_mul_mat_id_q(int qtype, const void * w, const float * x, const int32_t * ids, float * y,
                           int N, int K, int n_tokens, int n_expert_used, int ne11,
                           int64_t w_row_stride, int64_t w_expert_stride, int64_t ids_row_stride);

// Row-wise softmax over ne0 columns: y = softmax(x * scale), rows = ne1*ne2*ne3.
int rl_launch_soft_max(const float * x, float * y, int64_t ne0, int64_t rows, float scale);

// Per-row argsort of F32 values to I32 indices; desc != 0 sorts descending.
int rl_launch_argsort(const float * x, int32_t * y, int64_t ne0, int64_t rows, int desc);

// Repeat a contiguous tensor to dst_ne (each src_ne[d] divides dst_ne[d]).
int rl_launch_repeat(const void * src, void * dst, int elem_bytes,
                     const int64_t * dst_ne, const int64_t * src_ne, int64_t total);

// Concatenate F32/F16 tensors a and b along dim into a contiguous dst.
// a_nb / b_nb are the 4 element strides in bytes; dim0 stride must equal elem_bytes.
int rl_launch_concat(const void * a, const void * b, void * dst, int elem_bytes,
                     const int64_t * a_ne, const int64_t * b_ne, const int64_t * dst_ne,
                     const int64_t * a_nb, const int64_t * b_nb, int dim, int64_t total);

// Hardware probe kernels (used by rocmlite-bench to measure ISA ceilings).
int rl_launch_probe(int which, float * out, int n_blocks, int iters, const void * buf, int64_t n_bytes);

// Diagnostic: print VGPR/SGPR/LDS usage of the main matmul kernels.
void rl_print_kernel_resources(void);

// PCIe probe: one wave per block reads host-mapped (zero-copy) memory.
// which = 0: plain float4 loads; which = 1: strided float4 loads (one 16B per 64B).
int rl_launch_pcie_read(int which, const void * host_mapped, int64_t n_bytes, float * out, int n_blocks, int iters);

}
