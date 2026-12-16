# GCN4 (gfx803, Polaris): what it has, what it can run, what it cannot

gfx803 is the oldest and least capable target this project serves: Polaris 10/20/30, the
RX 470/480/570/580 class. It is asked about often because those cards are everywhere in the
second-hand market. This page records the verified answer rather than the remembered one, and
it separates three different questions that "does gfx803 work?" hides:

1. what the **instruction set** has,
2. what **this project's kernels** do with it,
3. what **upstream ROCm components** actually support it at the pinned commit.

---

## 1. The instruction set, verified

From LLVM `GCNFeatures.td`: gfx803 is `FeatureISAVersion8_0_3`, which is `FeatureVolcanicIslands`
plus `FeatureLDSBankCount32` and `FeatureUnpackedD16VMem` — that is the entire delta. The
generation block is a closed list of 51 features, so absences below are absences from the
compiler's model of the ISA, not from a summary of it.

| capability | gfx803 | evidence |
| --- | --- | --- |
| wavefront width | **64 only** | `FeatureWavefrontSize64`, `FeatureSupportsWave64`; there is no `FeatureWavefrontSize32` in any gfx8/gfx9 generation |
| 64-lane SIMD | yes | GCN SIMD64: unlike RDNA2, one wave is one hardware issue |
| packed fp16 math | **no** | no `FeatureVOP3PInsts` (that is `FeatureGFX9`): no `v_pk_*_f16`, no `v_dot2_f32_f16` |
| dot products | **none** | `Dot1`/`Dot7`/`Dot10` arrive with gfx906 and gfx10.3 |
| SDWA (sub-dword addressing) | yes | `FeatureSDWA`, `FeatureSDWAMac`, `FeatureSDWAOutModsVOPC` |
| DPP (cross-lane moves) | yes | `FeatureDPP`, `FeatureDPPBroadcasts`, `FeatureDPPWavefrontShifts` |
| LDS per CU | 64 KB addressable | `FeatureAddressableLocalMemorySize65536`, `FeatureLDSAllocGranularity512` |
| LDS banks | 32 | `FeatureLDSBankCount32` |
| waves per CU | 10 | `FeatureMaxWavesPerEU10` |
| fp64 | present, slow | `FeatureFP64`; Polaris runs fp64 at 1/16 of fp32 — any fp64 solver/FFT path is a niche, not a feature |
| buffer/atomics | no system-scope atomics | no `FeatureScalarAtomics`; the platform has no PCIe atomics either |
| flat scratch | offset-based | no `FeatureFlatScratchInsts`/`FeatureArchitectedFlatScratch` |
| 16-bit instructions | yes | `Feature16BitInsts`, `FeatureGFX8Insts` (`FeatureUnpackedD16VMem` in the ISA delta) |
| image/SAD/QSAD/MSAD instructions | yes | `FeatureSadInsts`, `FeatureQsadInsts`, `FeatureMsadInsts`, `FeatureMqsadPkInsts` |

Two of those deserve emphasis because they are the usual misinformation:

- **gfx803 has no packed fp16 and no dot product.** An fp16 GEMM there is fp32 math on converted
  halves: correct, and exactly as fast as fp32. There is no trick that changes this.
- **wave64 is native here.** This is the one target where the wave64 question from
  `docs/wave-size.md` has the opposite answer to gfx1031: 256-thread blocks are four full
  wavefronts, which is what the hardware wants.

## 2. What this project's kernels do on it

| path | behaviour on gfx803 | why |
| --- | --- | --- |
| fp32 GEMM | `gemmEpilogueKernel`, 64x64x32 tile, 16.5 KB LDS per block | the only real path; 3 blocks/CU fit in LDS, waves cap it at 10 |
| fp16 GEMM | same kernel, halves converted on load, fp32 accumulate | no `v_pk_*`, so this is the only correct-and-fast option |
| packed fp16 kernel | **not selected** (`archHasDot2` is false for `gcn4`) | the instruction does not exist; the kernel would fall back to two FMAs and gain nothing |
| int8 GEMM | runs, through the scalar shift/mask fallback | no `v_dot4`. Correct int32 results, and **slower than fp32**; `arch_caps.int8_strategy("gfx803")` says so in as many words |
| WMMA stand-in | works as VALU code | it is a VALU algorithm either way; on gfx803 its fragments are just more registers |
| wave-width assumptions | none | `tools/wave_audit.py`: no `warpSize`, no wave intrinsic, no lane arithmetic anywhere in `runtime/` or `compat/` |

## 3. Upstream support at `rocm-libraries@702906f4` (10.4.x)

Read out of the pinned tree, not remembered. These are the component facts that decide whether a
Polaris build is real:

| component | gfx803 at 10.4 | evidence |
| --- | --- | --- |
| rocBLAS | **no** | `TARGET_LIST_ROCM_5.7` contains `gfx803`; `TARGET_LIST_ROCM_6.0` does not, and nothing since re-added it. No logic library is generated for Polaris |
| rocFFT | yes | `DEFAULT_GPUS` lists `gfx803` first |
| rocSPARSE | yes | default GPU targets include `gfx803` in both the SPIR-V and non-SPIR-V paths |
| MIOpen | **no** | `ALL_GPU_DATABASES` starts at `gfx900`; there is no gfx803 entry, so there are no solvers to select |
| RCCL | **no** | `DEFAULT_GPUS` starts at `gfx906`, and Polaris has no PCIe atomics for cross-device traffic |
| rocPRIM / hipCUB / libhipcxx | yes | header-only templates; nothing arch-specific to miss |
| hipBLASLt | **no** | excluded for gfx103X by upstream and for gfx8/gfx9 by target tables; this project's fallback exists for exactly that reason |

The consequence, and the honest summary of "what can we add to GCN4": **the BLAS on Polaris is
this project's VALU kernel, not rocBLAS.** That is not a gap that better flags can close —
rocBLAS's answer for gfx803 stopped existing at ROCm 6.0. FFT and sparse are real (upstream
supports the arch), convolution is not (no MIOpen solvers), and multi-GPU is not (no RCCL, no
atomics).

## 4. What could still be added, and what cannot

**Cannot, by hardware:** packed fp16 math, a dot instruction of any width, PCIe atomics, wave32.

### Why the atomics line reads the way it does

The refusal is a decision in `amdkfd`, and the exact shape of it is worth recording, because it is
the difference between "this card cannot" and "this card is not given a way to":

```c
/* drivers/gpu/drm/amd/amdkfd/kfd_device.c, the legacy branch (Linux v6.6) */
if (asic_type != CHIP_HAWAII && !vf)
        kfd->device_info.needs_pci_atomics = true;    /* Polaris lands here */
...
if (!kfd->pci_atomic_requested && kfd->device_info.needs_pci_atomics &&
    (!kfd->device_info.no_atomic_fw_version ||
     kfd->mec_fw_version < kfd->device_info.no_atomic_fw_version)) {
        dev_info(kfd_device, "skipped device %x:%x, PCI rejects atomics %d<%d\n", ...);
        return false;
}
```

Three things follow, and the first two are the reason the page does not treat a patch as a route:

- **`no_atomic_fw_version` is the firmware escape, and Polaris never gets one.** Navi1x gets 145,
  Navi2x 92/14/3, GFX11 either 509 or 0 depending on RS64 -- a new enough MEC firmware lets them
  run *without* atomics. `gfx803` keeps the zero, so the condition collapses to "atomics missing,
  device skipped".
- **It is a policy line, not a fuse.** `CHIP_HAWAII` (gfx7) is exempted explicitly, and `!vf`
  exempts virtual functions. A driver patch could move that condition -- and would then need
  software-emulated atomics behind it, which is the thing `docs/spec-audit.md` refuses to fake. So
  the honest reading is "KFD requires atomics of this card and provides no emulation", not
  "the silicon forbids it".
- **The topology flag bits are `1<<2` and `1<<3`.** `kfd_crat.h`: `NO_ATOMICS_32_BIT` is `0x4`,
  `NO_ATOMICS_64_BIT` is `0x8`, `NO_PEER_TO_PEER_DMA` is `0x10`, `ENABLED` is `0x1`,
  `NON_COHERENT` is `0x2`. Any check written against `0x200`/`0x400` is testing bits in
  `CRAT_IOLINK_FLAGS_RESERVED_MASK` and will report a blocked platform as healthy.
  `verify/gate0_environment.sh` decodes them; `tests/test_gate0_atomics.py` executes the decoder
  rather than grepping for it.

**Could be written here, in this order of value:**

1. **A convolution path that does not need MIOpen** — implicit-GEMM conv on the same tiling as
   the fp32 kernel would give Polaris (and gfx1031) a working `conv2d`. It is the largest real
   gap for every VALU-only target, and it is a kernel, not a flag.
2. **int8 with a better scalar decomposition** — grouping four byte products into one 32-bit
   multiply is possible with `v_mad_u32_u24`-style tricks, but SDWA plus DPP would matter more
   than the multiply count, and none of it is worth writing blind. On a part with no dot4 the
   ceiling is "not slower than fp32", which is not an interesting ceiling.
3. **DPP instead of LDS for the transpose** — the fp16 and int8 kernels stage B transposed; on
   gfx803 DPP can move data across lanes without going through LDS at all. It is a real
   optimisation opportunity and it is **tuning**, which is deferred until there is a GPU to
   measure on.
4. **Occupancy work** — 16.5 KB per fp32 block and a 10-wave cap is the interesting budget here.

**Deliberately not done:** forcing `-mwavefrontsize64` (already the default on gfx8), adding an
int8 fast path that cannot beat fp32, or porting rocBLAS's Tensile logic to Polaris.

## 5. What was recorded, and where

| fact | lives in |
| --- | --- |
| generation features (vop3p, sdwa, dpp, LDS granularity, waves per CU) | `tools/arch_caps.py`, printed by `--target gfx803` |
| int8 verdict for a part with no dot4 | `arch_caps.int8_strategy()` |
| per-component gfx803 support | `tools/edition_matrix.py`, key `"gfx803"` |
| "no width assumptions in the kernels" | `tools/wave_audit.py`, `tests/test_wave_audit.py` |
| the assertions that keep all of the above true | `tests/test_gcn4.py` |

## Convolution: there is no MIOpen, so there is a kernel

MIOpen's GPU databases start at gfx900, so gfx803 has no library convolution at 10.4 -- the same
hole gfx1031 has, for a different reason. `compat/rocmlite/conv.hpp` fills it with an implicit
GEMM over the GEMM fallback's tiling, and `tools/arch_caps.py --target gfx803 --conv` states what
this part can do with it: **scalar `v_mac_f32`, no `v_dot4`, no packed fp16, no `v_dot2`** -- the
gather's bytes go through SDWA, the cross-lane sums through DPP, and a 64-wide wave covers two
output rows of a 64-row tile.

The GCN3 ISA reference (rev 1.1) is the primary source for that row: `V_MAC_F32` is
`D.f = S0.f * S1.f + D.f`, SDWA is "Sub Dword Addressing", and the LDS is 64 kB per CU. The document
is GCN3 (gfx8.0) and Polaris is gfx8.1, so it corroborates the *absence* of the `V_DOT` family on
this lineage -- the document contains none -- while the "no dot on gfx803" claim itself rests on
LLVM's feature gating. `docs/conv.md` separates the two, and has the forward/dgrad/wgrad table and
the 131 host checks behind them.
