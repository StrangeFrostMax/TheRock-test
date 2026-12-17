# RocmLite performance analysis (RX 6700 XT / gfx1031)

Evidence base: `GGML_ROCMLITE_TRACE=1` prefill trace (512-token prompt, qwen2 1.5B Q4_K_M,
`llama-cli -f prompt512 -n 1`), `rocmlite-bench` hardware probes, `GGML_ROCMLITE_KERNEL_INFO=1`
resource dump, and `rebar_probe` PCIe check. One GPU process at a time.

## 1. Flow chart

### 1.1 Where RocmLite sits in llama.cpp

```
+---------------------------------------------------------------------+
| llama.cpp / ggml                                                   |
|  llama_context -> graph build (llama-graph.cpp, model files)        |
|  ggml_backend_sched: split graph by backend support                 |
+-----------------------------------+---------------------------------+
                                    | split of supported nodes
                                    v
+---------------------------------------------------------------------+
| ROCMLite backend (ggml-rocmlite.cpp)                                |
|  device iface: supports_op / offload_op / buffer_type(hipMalloc)    |
|  rl_backend_graph_compute: for each node -> op dispatch             |
|  H2D staging: pinned double buffer -> hipMemcpyAsync (flush/fence)  |
+------+-----------------------------+--------------------------------+
       | custom quant kernels        | F16/F32 matmul
       v                             v
+----------------------------+  +------------------------------------+
| rocmlite-kernels.cpp       |  | rocmlite-hipblaslt.cpp             |
|  (HIP, wave32 gfx1031)      |  |  dynamic load hipblaslt.dll        |
|  Q4_K/Q6_K/Q8_0/Q5_0       |  |  + tensilelite-host.dll            |
|  MUL_MAT, MUL_MAT_ID,     |  |  HIPBLASLT_TENSILE_LIBPATH ->     |
|  softmax, argsort, ...     |  |  generated gfx1031 TensileLite lib |
+-------------+--------------+  +-----------------+------------------+
              |                                   |
              v                                   v
+---------------------------------------------------------------------+
| RX 6700 XT (RDNA2, 40 CU, wave32)                                    |
|  VALU: v_dot4_i32_i8 (int8), v_dot8_i32_i4 (int4), v_dot2_f32_f16     |
|  VRAM 12 GB, L2 3 MB, 384 GB/s (measured 385)                        |
+---------------------------------------------------------------------+
```

### 1.2 One MUL_MAT node (quantised path)

```
weights (VRAM, stored blocks)        activations (VRAM, F32)
         |                                   |
         |                       rl_quantize_q8 (32-value blocks)
         |                       -> qx int8 + sx float + sxs float
         v                                   v
   rl_mul_mat_*_q8 (wave32, 1 row x BT tokens per wave)
         |  per 32-value subblock: sdot4(w_nibble, x) ; scales applied in F32
         v
   Y[tok, row] (VRAM F32)
```

### 1.3 One graph compute

```
rl_backend_graph_compute
  hipSetDevice
  rl_h2d_flush            (drain queued uploads)
  for node in cgraph:
     skip non-compute / empty
     switch op -> kernel launch (trace: hipEvent around each op)
  if trace: hipDeviceSynchronize + fold events into per-category stats
  (no sync otherwise)
```

## 2. Pareto (prefill trace, dev ms, 512 tokens)

Round 1 (session start, before the int8-activation and MMQ-layout kernels):

| Rank | Component     | dev ms | share | cumulative |
|-----:|---------------|-------:|------:|-----------:|
| 1    | mul_mat_q4k   | 416.4  | 69.0% | 69.0%      |
| 2    | mul_mat_q6k   | 52.8   | 8.7%  | 77.7%      |
| 3    | flash_attn    | 49.1   | 8.1%  | 85.9%      |
| 4    | quant_q8      | 22.4   | 3.7%  | 89.6%      |
| 5    | rms_norm      | 15.9   | 2.6%  | 92.2%      |

Round 2 (after the Q4_K MMQ-layout kernel, same trace):

| Rank | Component     | dev ms | share | cumulative |
|-----:|---------------|-------:|------:|-----------:|
| 1    | mul_mat_q4k   | 170.9  | 50.6% | 50.6%      |
| 2    | mul_mat_q6k   | 51.9   | 15.4% | 66.0%      |
| 3    | flash_attn    | 49.1   | 14.5% | 80.5%      |
| 4    | add_mul       | 21.9   | 6.5%  | 87.0%      |
| 5    | rms_norm      | 14.5   | 4.3%  | 91.3%      |
| 6    | quant_q8      | 13.9   | 4.1%  | 95.4%      |
| 7    | rope          | 6.0    | 1.8%  | 97.2%      |
| 8    | set_rows      | 4.9    | 1.5%  | 98.7%      |
| 9    | glu           | 4.3    | 1.3%  | 100%       |

Graph wall 601.7 -> 355.6 ms for the same 2 graph computes. End-to-end:
1.5B pp512 833 -> 1546 t/s; DeepSeek-Coder-V2-Lite pp128 117 -> 194.5 t/s,
tg8 32.7 -> 38.0 t/s.

Round 3: the same subblock-per-lane layout for Q6_K (lane owns one 16-value
scale group = 4 sdot4 per scale application; 32 lanes = 2 blocks):
1.5B pp512 1546 -> 1647 t/s, DeepSeek pp128 195.3 / tg8 38.1. Decode is
unchanged (86.5 t/s on 1.5B): it is weight-bandwidth bound, not issue bound.

MUL_MAT_ID still uses the 8-value-per-lane layout; unlike MUL_MAT it gets no
weight reuse across tokens (one wave per token), so the next step there is
expert-grouped execution (sort tokens by expert, then run a grouped GEMM),
not a lane-layout change.

Separate one-time cost: `copy_h2d` 119.7 ms for 984 MB (8.2 GB/s) during model load.
Graph idle (split copies / sync) 18.9 ms for 2 graph computes.

Derived rates vs measured hardware ceilings:

| Metric               | Our kernel | Probe ceiling | % of ceiling |
|----------------------|-----------:|--------------:|-------------:|
| Q4_K prefill MAC/s   | ~1.85 T    | 11.6 T (sdot4) | ~16%        |
| Q4_K decode BW       | 123-141 GB/s | 385 GB/s     | ~33-37%      |
| Q6_K prefill MAC/s   | ~0.82 T    | 11.6 T        | ~7%          |
| int2 unpack worst    | 1.54 T     | -             | (unpack-bound) |

## 3. 5W1H

| | |
|---|---|
| **What** | Prefill 788 t/s and decode 86 t/s on a 1.5B model; Q4_K GEMM runs at ~16% of the measured sdot4 ceiling. |
| **Why** | One wave computes one output row: 32 lanes cover a 256-value block (8 values each) and every row re-reads activations from L2; 32-thread CTAs cap residency; scales are handled per lane in F32; activations are quantised in a separate pass; decode is a bandwidth-starved GEMV. |
| **Who** | Wave/lane mapping and CTA size in `rl_mul_mat_*`; kernel authors; no hardware configuration (ReBAR off). |
| **Where** | `rocmlite-kernels.cpp` matmul kernels (Q4_K/Q6_K/Q8_0/Q5_0/MUL_MAT_ID), `rl_quantize_q8`, flash-attention kernel, H2D stage, PCIe BAR configuration. |
| **When** | Worst at prefill (M >= 8). Decode is memory-bound. Model load pays 120 ms H2D. |
| **How** | Multi-wave workgroups with LDS-staged activations, register-blocked rows, wide vector loads, software pipelining; ReBAR in BIOS; faster attention; fold quantisation into the matmul or share it across consumers. |

## 4. Fishbone (Ishikawa)

```
 Effect: RocmLite is slow (16% of sdot4 ceiling)
 |
 +-- Kernel design ------------------+
 |   row-per-wave (GEMV shape)       |
 |   32-thread CTA (occupancy cap)   |
 |   no LDS staging of activations   |
 |   per-lane F32 scale math         |
 |   Q6_K dequant in registers      |
 |
 +-- Memory -------------------------+
 |   ReBAR OFF (256 MB BAR)          |
 |   H2D 8.2 GB/s (984 MB = 120 ms)  |
 |   weights re-read per token tile  |
 |   decode 123-141 / 385 GB/s       |
 |
 +-- Instruction mix ----------------+
 |   sdot4 only (11.6 T) vs sdot8    |
 |   int2 unpack 1.54 T worst case   |
 |   fdot2 5.8 T (fp16 path)         |
 |
 +-- Attention ----------------------+
 |   flash_attn 49 ms prefill        |
 |   KV cache set_rows 4.8 ms       |
 |
 +-- Scheduler / software -----------+
 |   18.9 ms graph idle (copies)     |
 |   quant_q8 extra pass 22 ms      |
 |   trace overhead when enabled    |
 |
 +-- Hardware -----------------------+
 |   40 CU, wave32, 384 GB/s        |
 |   L2 3 MB (small vs weight stream)|
```

## 5. Internal debate

**Three voices: Kernel Engineer (KE), Systems Architect (SA), Measurement Lead (ML).**

**ML:** The probes say sdot4 sustains 11.6 TMAC/s with 256-thread blocks; our kernel uses 32-thread
blocks and reaches ~1.85 T. The first question is occupancy, not algorithm: how many waves can a
32-thread CTA keep resident? `q4k q8 BT=16` uses 39 VGPRs, so registers are not the limit - CTA
slots are. This is a one-line experiment: same kernel, 4 waves per CTA (one row per wave).

**KE:** Agreed, but the deeper problem is arithmetic intensity. Each wave reads a full 144-byte block
for 256 weights and reuses it across BT tokens - good - but every row independently re-reads the
activation row from L2. A classic GEMM tile (e.g. 4 waves x 4 rows each, activation tile in LDS)
turns 16 global reads of the same activation into one LDS read. That is how the gap closes.

**SA:** Before rewriting, keep the system honest: (1) ReBAR is off - fix the BIOS first because it is
free and helps H2D and any host-visible path; (2) the H2D stage already got 984 MB down in 120 ms,
which is PCIe-limited, not copy-limited; (3) hipBLASLt/TensileLite already covers F16/F32, so invest
custom-kernel effort only in quantised types; (4) the scheduler now has one CPU split per graph -
llama.cpp side is mostly done, the remaining 19 ms idle is split copies.

**ML:** Order experiments by cost/benefit, and each must be A/B on identical input with correctness
re-run:

1. **CTA size sweep** (32 -> 128/256 threads, one row per wave). Cheap, potential 2x.
2. **LDS-staged activation tile** with RN>1 rows per wave. Medium cost, targets the 69% GEMM share.
3. **Wide weight loads** (uint4) + software pipeline over blocks. Helps decode bandwidth too.
4. **Fold quant_q8** into the matmul or reuse across q/k/v consumers (3.7% + removes a kernel).
5. **Attention kernel** (8.1%): tile KV in LDS, reuse Q tile.
6. **ReBAR** (user BIOS action), verify `isLargeBar = 1` afterwards.
7. **sdot8 int4 path**: only where activations can be int4 without quality loss - currently not
   acceptable for the no-dequant, coherent-output requirement; keep as a measured reference.

**KE:** One caution: the earlier RN=4 x BT=8 tiled variant used 101 VGPRs and regressed 865 -> 656 t/s.
The tile must be sized so residency does not drop. Prefer LDS sharing over register blocking, and
keep BT=16 for prefill.

**SA:** Also record the failure mode we just fixed: with a per-tensor stream sync the H2D doubled
(101 -> 217 ms). The queued double buffer with one fence per graph compute is the right shape; the
fence must stay out of the hot path.

**ML:** Converged plan: 1 -> 2 -> 3 with a gate after each (bench + accuracy + coherence), then 4/5,
then ReBAR verification. No change ships without before/after numbers.

## 5b. What was actually done and what the measurements said

1. **Graph splits fixed** (llama.cpp side): implemented MUL_MAT_ID (Q4_K/Q6_K/Q8_0/Q5_0),
   SOFT_MAX, ARGSORT, REPEAT, CONCAT (strided views), strided GET_ROWS, strided RMS_NORM/ROPE
   inputs, dim-0 broadcast ADD/MUL, added `offload_op` for MUL_MAT_ID, removed the per-graph
   `hipDeviceSynchronize` outside trace mode. DeepSeek went from 3920 to 24 CPU splits
   (only llama.cpp's host-resident token embedding input remains). Q8_0 (Llama-3.2) and
   Q5_0/MLA (GLM-4.7-Flash) now run on device and produce coherent output.

2. **Int8 activation + sdot4 path** (`quant_q8` + `_q8a` kernels): rel_L2 3.4-4.5e-3 against
   the F32 reference, all accuracy checks PASS (rocmlite-bench).

3. **Instruction accounting was the key finding.** The original kernel applies scales per
   8 values (2 sdot4 -> ~6 FMA/loads). At BT=16 that is ~16% sdot4 issue fraction,
   which exactly matches the measured 1.85 TMAC/s / 11.6 TMAC/s ceiling. The MMQ layout
   (one 32-value subblock per lane, 8 sdot4 per scale application, 32-bit index math)
   raised the dot fraction and gave +85% prefill.

4. **ISA probes** (gfx1031): sdot4 11.6 TMAC/s, sdot8 (int4) 23.3 TMAC/s,
   fdot2 5.8 TMAC/s, fp32 FMA 5.8 TFLOP/s, int2 unpack worst case 1.54 TMAC/s,
   read BW 385-425 GB/s. Scalar integer chains interleaved with sdot4 do not slow it
   (ratio 0.99): scalar and vector issue coexist on this GPU.

5. **PCIe / ReBAR**: measured H2D DMA 28.0 GB/s, D2H 28.2 GB/s, GPU reads of mapped host
   memory 28.2 GB/s - a PCIe 4.0 x16 link. `hipDeviceAttributeIsLargeBar` reports 0, but the
   pageable copy reaches 61-65% of the pinned rate, which by Kraken's aperture rule
   (`vram_guard.hpp`) means a WIDE aperture: SAM/ReBAR is effectively enabled.
   The attribute is a HINT on WDDM, not a probe. A CPU store into a fine-grained
   allocation faults the process, so CPU-mappability of VRAM is not the test.

6. **H2D path**: the pinned staging ring is CPU-memcpy-bound (~8-10 GB/s); the
   driver-staged blocking copy measured 17-18 GB/s. The backend now measures both
   once and picks the faster (Kraken's `pageable_path_choice`).

## 6. Decision table

| Priority | Action | Owner | Expected gain | Gate |
|---:|---|---|---|---|
| P0 | CTA size sweep 32/128/256 | kernel | up to 2x prefill | bench + Paris |
| P0 | ReBAR in BIOS | user | H2D / host-visible paths | `isLargeBar=1` |
| P1 | LDS activation tile + RN rows | kernel | 1.5-3x GEMM | 80/80 orientation + bench |
| P1 | Wide loads + block pipeline | kernel | decode BW 141 -> 250+ GB/s | bench |
| P2 | Fold/share quant_q8 | kernel | ~4% + one less launch | bench |
| P2 | Attention tile in LDS | kernel | up to ~2x attn | bench |
| P3 | int4 sdot8 (quality-gated) | research | 2x MAC ceiling | LongBench-style eval |


## ggml-rocmlite 6700 XT finetune — measured A/B log (Dec 2026, 1.5B Q4_K_M, `-ngl 99 -c 4096 -b 1024`, 8 graphs / 6690 nodes, one GPU process per run)

| default history | prompt t/s | wall ms | flash_attn ms | mul_mat_q4k ms |
|---|---:|---:|---:|---:|
| session start (FA2 scalar restore pending) | 814.8 | 4059 | 2176.1 | 1148.9 |
| +2-token FA restore, ALiBi-safe both-ok, 8-wave split | 936.4 | 3382.4 | 1688.5 | 1148.9 |
| +vec-FA packed f16x2 (llama.cpp fattn-vec mapping) | 1002.6 | 3161.0 | 1461.8 | 1164.0 |
| +GLDS inter-head packing (K/V staged in LDS per ic, warp per head-token) | 1062.6 | 2988.6 | 1300.0 | 1158.6 |
| +fdot2 (V_DOT2_F32_F16) KQ dot | 1080.0 | 2942.0 | 1252.2 | 1156.8 |
| +MMQ register-blocked RT=2 row tile | **1164.7** | **2731.2** | 1250.5 | **949.1** |

GQA note: model has n_gqa=6 (12 Q heads / 2 KV heads); pre-GLDS the K/V row was read 6x per ic.
A/B regressed and kept off: LDS-staged FA (3701.6 ms), causal max-skip (broke ALiBi), 16-wave/512T,
contiguous KV split, in-kernel split-KV, MMQ BT=8/BT=32, wpc=16 (launch failure), RT=4 MMQ tile,
packed-G-heads (VGPR spills, 5424 ms).
Env knobs (defaults on): `GGML_ROCMLITE_FA_VEC/FA_GLDS/FA_FDOT2=0` opt-outs, `GGML_ROCMLITE_FA_GHEAD=<G>`
register-packed heads A/B, `GGML_ROCMLITE_Q4K_MMQ_TILE=0` (off) / `4` (A/B), plus prior knobs
(`FA1`, `Q4K_TILE`, `Q4K_WPC`, `H2D_MODE`, `TRACE`, `NO_FUSE_RMS`).
Backend sources mirrored at `ggml-rocmlite/` (from the llama.cpp tree, branch rocmlite-backend).

## Decode-side finetune (llama-bench r2, 1.5B Q4_K_M, pp512/tg32)
| step | pp512 t/s | tg32 t/s |
|---|---:|---:|
| session start | 1758.38 | 86.29 |
| prefill finetune (vec/GLDS/fdot2 FA, RT=2 MMQ) | 2174.40 | ~ |
| +decode GEMV (lane-per-block M<=4) + packed decode FA | **2176.91** | **106.95** |

Decode trace decomposition (tiny prompt n=64, TRACE adds sync so absolute t/s distorted):
mul_mat_q4k 307.5 ms (32%), quant_q8 232.3 ms (24%), add_mul 134.5 ms (14%, launch-bound),
mul_mat_q6k 70.0 ms, flash_attn 57.4 ms (6%). Decode targets next: quant_q8 pack
(open bug: in-group shuffle reduce), add_mul fusion/graph-capture, paged KV (Legacy runtime).
Q4_K GEMV note: lane-per-block mapping gives 32 independent load streams/row; activations
read once per token across the wave. Open A/B: GGML_ROCMLITE_Q8_PACK=1 (packed int8 stores,
in-group shuffle reduce bug), GGML_ROCMLITE_FA_DVEC=0 opt-out.
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          
## Per-step graph capture/replay (experimental, A/B off)
- `GGML_ROCMLITE_GRAPH_CAP=1`: null-stream kernels captured via hipStreamPerThread
  (HIP_API_PER_THREAD_DEFAULT_STREAM=1 in the rocmlite target), structure+pointer
  FNV key, bounded recaptures (<=4), scratch-growth guard, capture-run executed
  post-instantiate.
- Evidence: capture/instantiate/launch all succeed on the decode step stream.
- Correctness gap: replay produced wrong generations ("of of of...") because
  per-step host-side kernel arguments (e.g. rope n_offs) are baked into the
  captured graph. Proper fix = per-node arg tracking +
  hipGraphExecKernelNodeSetParams patching on replay (next iteration).
- add_mul (134.5 ms decode bucket) is launch-bound; capture-replay or op
  fusion are the two candidate fixes.

## RocmLite vs ROCm(HIP) head-to-head (6700 XT, 1.5B Q4_K_M, same prompts)
| metric | HIP | RocmLite | HIP advantage |
|---|---:|---:|---:|
| pp512 (bench r2) | 4350.9 | 2176.9 | 2.00x |
| tg32 (bench r2) | 219.6 | 107.0 | 2.05x |
| 4K prompt | 3865.7 t/s | 1266.9 t/s | 3.05x |
| decode n16 after 4K prompt | 160.5 t/s | 22.5 -> 78.2 t/s (with FA_DSPLIT) | 7.1x -> 2.05x |

Attribution via -fa 0: HIP FA = 8% of prefill; RocmLite FA = 44% pre-load of FA work.
Root causes ranked: (1) decode FA serial per-warp kv walk -> fixed with
FlashDecoding split-KV+combine (22.5 -> 78.2 t/s, GGML_ROCMLITE_FA_DSPLIT=1);
(2) MMQ 1-row/wave vs HIP 8-row shared-activation (pp gap even without FA 3.27x);
(3) decode GEMV 8/32-lane waste at K=2048 (need multi-row mapping);
(4) HIP GGML_HIP_GRAPHS=ON removes launch overhead; our capture needs arg patching.
