# The integer dot matrix, and a claim-by-claim check of AMD's RDNA2 notes

This page exists because a summary of the RDNA2 `V_DOT*` instructions was handed to the project
as fact. Some of it is right, some of it is right for the wrong reason, and one number is
unverifiable. Since the plan is to *use* these instructions, the summary was checked line by line
against primary sources, and the answers are recorded here rather than remembered.

## Sources, and what each one can and cannot support

| source | what it establishes | limitation |
| --- | --- | --- |
| `clang/include/clang/Basic/BuiltinsAMDGPU.td` (llvm/llvm-project) | the builtin's name, signature, and the **subtarget feature it requires** | says nothing about throughput |
| `llvm/lib/Target/AMDGPU/VOP3PInstructions.td` | which instruction each builtin lowers to, and the predicate on that instruction | ditto |
| `llvm/lib/Target/AMDGPU/GCNFeatures.td` | which features an ISA version enables | feature lists are the compiler's model of the ISA, not the ISA itself |
| AMD, *"RDNA 2" Instruction Set Architecture Reference Guide*, 30 Nov 2020 | the architectural definition (VOP3P chapter) | the PDF is 500+ pages and the fetch available here parses only the first 30, so the `V_DOT` tables themselves were **not readable in this environment** |
| a third-party silicon probe on gfx1035/gfx1036 (RDNA2), quoted in a public PR | observed wraparound and clamp behaviour of `v_dot8_*` on real RDNA2 hardware | not our test, and not independent of its author |
| this repository's `runtime/dot_scalar.hpp` + `tests/kernel_model_check.cpp` | that *our* packing, extension and wrapping agree with the documented semantics | CPU model, not silicon |

Everything below that is marked CONFIRMED is confirmed by the LLVM table plus at least one other
source. Nothing here is confirmed by a GPU we ran.

## The matrix

`dot1-insts`, `dot7-insts`, `dot8-insts`, `dot10-insts` are LLVM feature names;
"10.3.0" is `FeatureISAVersion10_3_0`, which gfx1030 **and** gfx1031 both use.

| instruction | builtin | requires | gfx803 | gfx900/90c | gfx906 | gfx10.1 | **gfx10.3 (gfx1031)** | gfx11 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v_dot2_f32_f16` | `__builtin_amdgcn_fdot2` | `dot10-insts` | no | no | yes | yes | **yes** | yes |
| `v_dot2_i32_i16` / `u32_u16` | `__builtin_amdgcn_sdot2` / `udot2` | `dot2-insts` | no | no | yes | yes | **yes** | yes |
| `v_dot4_i32_i8` | `__builtin_amdgcn_sdot4` | `dot1-insts` | no | no | yes | yes | **yes** | yes |
| `v_dot4_u32_u8` | `__builtin_amdgcn_udot4` | `dot7-insts` | no | no | yes | yes | **yes** | yes |
| `v_dot8_i32_i4` | `__builtin_amdgcn_sdot8` | `dot1-insts` | no | no | yes | yes | **yes** | yes |
| `v_dot8_u32_u4` | `__builtin_amdgcn_udot8` | `dot7-insts` | no | no | yes | yes | **yes** | yes |
| `v_dot4_i32_iu8` (mixed sign) | `__builtin_amdgcn_sudot4` | `dot8-insts` | no | no | no | no | **no** | yes |
| `v_dot8_i32_iu4` (mixed sign) | `__builtin_amdgcn_sudot8` | `dot8-insts` | no | no | no | no | **no** | yes |

**One cell of this table was wrong, and it cost a build.** The `v_dot2_i32_i16` row used to say
"(no dedicated builtin)". LLVM's `IntrinsicsAMDGPU.td` lists `int_amdgcn_sdot2` and
`int_amdgcn_udot2` with `ClangBuiltin<"__builtin_amdgcn_sdot2">` and `..._udot2`, lowering onto
`V_DOT2_I32_I16` / `V_DOT2_U32_U16`, which `FeatureISAVersion10_3_0` enables with `dot2-insts`.
So the 16-bit dot is reachable from HIP and was simply never used here; it is now
`pi_dot_i16x2` / `pi_dot_u16x2` in `compat/rocmlite/packed_int.hpp`, executed on the host with the
builtin faked so the instruction branch runs. `tools/isa_inventory.py` derives this row from the
tables instead of from prose.

The gfx10.1 column is marked from `FeatureISAVersion10_1_0`'s intent, not from a table this
project fetched; `tools/arch_caps.py` keeps gfx1010 at "unverified" for exactly that reason.

## Claim by claim

**1. "`V_DOT8_I32_I4` / `V_DOT8_U32_U4` exist on RDNA2" — CONFIRMED.**
`FeatureISAVersion10_3_0` enables `Dot1` and `Dot7`; `V_DOT8_I32_I4` is gated on
`HasSignedDotInsts` (satisfied by `Dot1`) and `V_DOT8_U32_U4` on `HasDot7Insts`. This is the
same feature set that makes `v_dot4_i32_i8` legal, so RDNA2 has the 4-bit dot too — not just
RDNA3/4.

**2. "8 elements per 32-bit VGPR, INT32 accumulator" — CONFIRMED by construction.**
Eight nibbles per dword is arithmetic, not a claim. The accumulation is modulo 2^32 with
`clamp=0`; with `clamp=1` the result saturates instead. Our helpers always pass `clamp=false`,
and `tests/kernel_model_check.cpp` asserts the wraparound (`wrap_i32(2147483647 + 3)`), so a
kernel cannot silently pick up saturating behaviour.

**3. "Zero-pad the upper 16 bits for a four-element INT4 dot" — CONFIRMED, and now tested.**
Packing four nibbles into the low half makes the upper four products `0 * 0`, which is free. The
failure mode is subtle and now pinned: the test packs a *dirty* upper half and asserts the result
changes. If someone later "optimises" the zeroing away, the test fails rather than the numerics
drifting.

**4. "RDNA2 lacks a native mixed-width `V_DOT_I32_I8_I4`, so W4A8 must widen to int8 and use
`V_DOT4_I32_I8`" — CONFIRMED, with a sharper reason than the summary gave.**
The constraint is not width, it is *signedness*. RDNA2 has dot4 and dot8 in matched signedness
(signed×signed, unsigned×unsigned). The mixed-sign forms `v_dot4_i32_iu8`/`v_dot8_i32_iu4` are
gated on `dot8-insts`, which is gfx11 and later. So on gfx1031 a W4A8 inner loop must
sign-extend nibbles to int8 and use `v_dot4_i32_i8` — or zero-extend to uint8 and use
`v_dot4_u32_u8`. Both are implemented; neither mixed form is claimed anywhere in this tree, and
`test_kernel_static.py` fails if `sudot4`/`sudot8` show up.

**5. "Executes on the SIMD32 VALU at 8 INT4 ops/clock/lane, 4× the throughput of FP32 FMA" —
NOT VERIFIED, and deliberately not used.**
The op-count half is definitional: one instruction replaces eight nibble multiplies. The
throughput half cannot be established from anything available here — the ISA guide does not
publish instruction rates, no AMD document was found in this session that states the `V_DOT`
issue rate for RDNA2, and the public microbenchmark numbers that do exist disagree in magnitude
(one project measures ~3.2× int8-dot over fp32 on a *different* generation). A number like "4×"
that we cannot measure, cite or reproduce is exactly the kind of claim this audit has been
removing, so:

> RocmLite-Legacy claims **instruction count and exact semantics**, never speedups. Anything
> performance-shaped waits for the measurement gate on the 6700 XT, as agreed.

**6. "Exposed via `__builtin_amdgcn_sdot8` / `udot8`" — CONFIRMED, with a caveat that matters.**
The names and signatures are right (`BuiltinsAMDGPU.td`). The caveat: these builtins are
*subtarget-gated*, so on a gfx900 device image `__has_builtin` is false and the source must still
compile. That is why every helper here has a scalar fallback and why one source file builds the
whole fat binary.

**7. "DX12/Vulkan expose only 8-bit dot4; 4-bit dot8 needs vendor extensions or HIP" —
plausible, out of scope, NOT verified.** This project ships no SPIR-V or D3D path, so the claim
changes nothing and is not repeated in our docs.

## What the check changed in the code

| change | why |
| --- | --- |
| `runtime/non_wmma_int8`-style kernel `gemmEpilogueKernelI8` (in `non_wmma_fallback.hpp`) | int8 GEMM now uses `v_dot4_i32_i8` / `v_dot4_u32_u8` instead of being unimplemented — closing finding F12 with an instruction the card really has |
| `runtime/dot_scalar.hpp` | the fallbacks live in one place, compiled by both the kernel and the CPU model, so the model tests the shipped code |
| `rllSdot8` / `rllUdot8` + `tests/kernel_model_check.cpp` (int4 suite) | the INT4 route exists and its zero-padding contract is tested, including the mutation |
| `arch_caps.py`: `int4_dot8`, `mixed_dot_iu`; `limits.hpp`: `ROCMLITE_NATIVE_DOT8_I4`, `ROCMLITE_NATIVE_MIXED_DOT_IU` | the capability model can now answer "does this part have a 4-bit dot, and does it have the mixed-sign one" without anyone recalling it |
| dispatcher refusals (`K % 4 != 0`, `alpha != 1`, `beta != 0`, non-exact epilogues) | a partial dot4 group or integer scaling has no defined answer here; declining keeps the caller's clean `not_implemented` |

## What is still not done

- **W4A8/W4A16 kernels.** The route is now documented and its instructions exist; the widening
  loop is not written. It is a kernel, not a flag, and it needs the same model-check treatment.
- **`v_dot2_i32_i16`** exists on gfx1031 and is unused. Nothing in the library needs int16 dots
  yet; adding a kernel for it would be code without a caller.
- **Instruction rates on real silicon.** Unmeasured, as above. Gate 1 remains the only thing that
  can turn any of this into a number.
- **The ISA guide's own tables.** The fetch parsed the first 30 pages only; the `V_DOT` entries
  are cited from LLVM's encoding definitions, not from the PDF's chapter and verse.

## RDNA2 feature coverage: what this tree actually uses

"Use all of RDNA2" cannot mean "use every instruction" -- a GEMM library has no use for a BVH
intersector. What it can mean, and what is checked here, is that every feature which *could*
change a kernel is either used or explicitly accounted for.

| feature | ISA 10.3.0 | status in this tree |
| --- | --- | --- |
| wave32 | yes | **used** -- 256-thread blocks are 8 wave32; the kernels are written for 16x16 thread grids that assume 32-lane waves |
| packed fp16 (`v_pk_*_f16`, `half2`) | yes | **used** -- fp16 staging is in halves/`__half2`, and the packed kernel does two fp16 MACs per instruction before dot2 gets involved |
| `v_dot2_f32_f16` | yes (`Dot10`) | **used** -- `rllFdot2` in the fp16 kernel |
| `v_dot2_i32_i16` / `u32_u16` | yes (`Dot2`) | **available, unused** -- no int16 matmul in the library; adding a kernel with no caller would be code nobody exercises |
| `v_dot4_i32_i8` / `u32_u8` | yes (`Dot1`/`Dot7`) | **used** -- int8 GEMM (`gemmEpilogueKernelI8`) |
| `v_dot8_i32_i4` / `u32_u4` | yes (`Dot1`/`Dot7`) | **helpers only** -- `rllSdot8`/`rllUdot8` with the tested zero-padding contract; no 4-bit kernel yet |
| mixed-sign `v_dot4_i32_iu8` | **no** (`Dot8` is gfx11+) | **absent, and not claimed** -- W4A8 must widen nibbles to int8 first |
| SDWA (`v_sdwa` / sub-dword writes) | yes | **not used** -- nothing in a GEMM needs byte/word insert into a live VGPR; it matters for tuning, which is deferred |
| LDS 64 KB per CU, 1024 B allocation granularity | yes (`FeatureLDSAllocGranularity1024`) | **not needed** -- static tiles are 8.5 KB (fp16), 4.5 KB (int8) and 16.5 KB (fp32) per block, all under the 64 KB static ceiling, so no dynamic-shared-memory opt-in is required or done |
| `v_pk_fmac_f16` | yes | **not used** -- the kernels accumulate in fp32 for accuracy; a packed-fp16 accumulator is a different numerical contract |
| MFMA / WMMA / bf16 dot / fp8 | **no** | **absent**: bf16 and fp8 are software paths (`compat/rocmlite/numeric.hpp`), and `wmma.hpp` is an explicit VALU stand-in, never described as hardware |
| BVH / ray-tracing instructions | yes on 10.3 | **not applicable** -- no ray tracing in a BLAS library |

The LDS figures are computed from the declared tiles, not measured: `64 x (32+pad) bytes` per
operand for fp16/int8 and `64 x (32+1) x 4` for fp32, times two operands. Worth stating because
"RDNA2 has 64 KB of LDS" is often read as "use dynamic LDS"; these kernels do not need to.

## Corroboration from the GCN ISA reference

*Graphics Core Next Architecture, Generation 3* (rev 1.1, August 2016 -- the gfx8.0 instruction
set) contains **no `V_DOT2_F32_F16`, no `V_DOT4_I32_I8` and no `V_DOT8_*` at all**; its scalar
multiply-add is `V_MAC_F32: D.f = S0.f * S1.f + D.f`, and it defines SDWA ("Sub Dword Addressing")
and a 64 kB LDS per CU. That is consistent with the table above and is a primary source for the
gfx8.0 half of it.

It is **not** the definition of gfx803, which is GCN4 / gfx8.1: the document does not cover that
stepping, so "gfx803 has no dot instructions" here rests on LLVM's `FeatureDot*` gating rather than
on this PDF. Where a document ends and an inference begins is recorded deliberately -- the same
mistake in the other direction (an unverified capability read as present) is the one that put
`v_dot2_f32_f16` in the gfx803 convolution plan for a day.
