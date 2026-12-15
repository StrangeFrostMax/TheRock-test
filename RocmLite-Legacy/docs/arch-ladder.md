# The architecture ladder

This edition targets four VALU parts and one of them is much older than the others. The rule
that keeps that from becoming four forks is: **every kernel has one inner-product primitive,
and that primitive is the only thing that changes per architecture.** Everything above it --
the tiling, the epilogue, the quantised format, the attention schedule -- is the same source.

The ladder is not an aspiration. Each rung is a decision recorded in `tools/arch_caps.py`,
selected at runtime from the device (`gcnArchName`), and named in the artefacts that carry it:
`runtime/gguf_gemm.hpp` for the quantised operator, `tools/gen_logic_suite.py` for the library
logic, and `tools/sdk_plan.py` for the install plan.

## The rungs

| rung | part | fp16 inner product | int8 | 4-bit | wave | role |
| --- | --- | --- | --- | --- | --- | --- |
| **FMA** | `gfx803` Polaris | unpack to fp32, `v_fma_f32` (1x rate) | scalar `sdot` | nibble extract | 64 | correctness only |
| **PK** | `gfx900` Vega 10 | `v_pk_fma_f16` (2x rate, no dot) | scalar `sdot` | nibble extract | 64 | packed fp16 |
| **DOT2** | `gfx906` Vega 20 | `v_dot2_f32_f16` | -- | -- | 64 | **reference** |
| **DOT4** | `gfx906`, `gfx1031` | -- | `v_dot4_i32_i8` (4 products) | `v_dot8_i32_i4` | 64 / 32 | int8 GEMM |

`gfx906` has all three of `v_dot2_f32_f16`, `v_dot4_i32_i8` and `v_dot8_i32_i4`; `gfx1031` has
the same set at wave32. That is why **Vega 20 is the reference target** and not the 580: every
rung of every kernel has a real instruction to land on there, so a kernel is written once
against the fastest rung and degrades by swapping the primitive. `gfx803` has none of them --
no packed fp16, no `v_dot*`, no usable bf16 -- so it is the correctness rung and nothing more.

What "the latest methods" means here, concretely, given that no card in scope has a matrix core:

1. **implicit-GEMM convolution over the VALU pipeline** -- implemented, executed on the host
   (`compat/rocmlite/conv.hpp`, `tests/kernel_emulate`), NHWC and NCHW;
2. **a tuned dot2 fp16 tile and a dot4 int8 tile** for the reference part -- the tile shapes
   are in `tools/gen_logic_suite.py` (`TILES_VEGA20`: 64x64x16, 128x64x32, 128x128x32, four
   64-lane waves per workgroup), the rung is in the solution name;
3. **fused dequantise-and-multiply for GGUF weights** -- implemented as three rungs of its own,
   below;
4. **tiled attention with online softmax** -- implemented and host-verified, with the dot
   primitive as its only per-arch choice.

## The quantised operator: a ladder inside the ladder

`runtime/gguf_gemm.hpp` computes `y[row] = <dequant(weight_row), x>` for Q4_0, Q8_0 and (opt-in)
Q4_K blocks. No device in this edition can multiply a 4-bit integer, so the weights are always
unpacked first; the rung is *what they are unpacked into*:

| rung | name in the plan | what it does | what it costs |
| --- | --- | --- | --- |
| 0 | `FMA` | dequantise to fp32, `fmaf`, four independent accumulators | nothing: this is the reference behaviour |
| 1 | `F16` | dequantise to fp16 pairs, `v_dot2_f32_f16` where present, two `fmaf` otherwise | the weight's low mantissa bits (2^-11 per operand) |
| 2 | `I8` | leave the weights integer (Q4_0's nibbles sign-extend losslessly), quantise the **activation** block to int8 against a per-block scale, `v_dot4_i32_i8` | the activation's low bits, `|x - x_hat| <= sx/2` per block |

`rllGgufBestRung(has_dot2_f16, has_dot4_i8)` picks the widest rung the device has, preferring
the int8 dot; `arch_caps.gguf_rung()` reports the same three names from the capability table,
and a test asserts the two agree on the order. A caller that wants the reference behaviour asks
for `FMA` explicitly -- "fastest available" and "exactly what the format says" are different
questions and the code does not answer them with one word.

The bounds in the table are *derived* and checked, not asserted: `tests/gguf_gemm_check.cpp`
computes a `double` reference from the bit layout, then requires rung 0 within fp32 rounding,
rung 1 within the fp16 storage bound and rung 2 within `(sx/2) * sum|w|` per block. It also
requires that the lossy rungs **differ** from rung 0 -- a tolerance that no rung can exceed
proves nothing -- and two mutations of the shipped header (a swapped nibble order, a halved
block scale) each make the run fail at the check that names them.

Q4_K is behind `-DRLL_GGUF_EXPERIMENTAL_Q4K=1` and off by default. Its 6-bit scale/minimum
split is checked against literals at the documented bit positions and a full super-block
decode is checked with hand-written expected integers, but there is no `.gguf` file here to
read: the decode is verified against a description, not against a real format producer. Until
someone runs it on a real file, a kernel whose *format decode* is unverified should not be the
path a user gets by default.

## The 580: what it is good for, and what it is not

The RX 580 does have a real benefit -- as a **host for the modern stack**, not as a target for
modern instructions. [Schaka/rocm-gfx803](https://github.com/Schaka/rocm-gfx803) keeps gfx803
alive by building ROCm 10.x from source with a legacy-doorbell patch (ROCm 7+ refuses to create
an HSA agent on the card at all): ROCr/CLR, rocBLAS, MIOpen, rocSOLVER, MIGraphX, PyTorch, ONNX
Runtime, Triton, and a vLLM fork with hand-written `gfx803_kernels/*.hip`. On their RX 470 they
report a dispatching agent, 27/27 fp16 GEMM+conv, a Triton dot canary, a 202/202 torch op
suite, and ~30 tok/s decode on a 2B model. **Those are their numbers on their box; we have not
reproduced them and this repository has no GPU.**

Two things about our own earlier prose are corrected by that:

* "the 580 has no MIOpen" was a statement about *ROCm 10.4's target table*, not about
  feasibility. MIOpen convolution demonstrably runs on Polaris when built from source with that
  patch set.
* the ISA limits are confirmed independently: fp16 `tl.dot` aborts without the patch, and bf16
  is unusable (no bf16 instruction; a bf16-accumulator fallback measures 3.1e-03 relative error
  against 3.9e-04 for fp16 and produces incoherent text).

So the 580 has two routes, and they are labelled as different things:

**Route A -- frameworks: the community stack.** `tools/sdk_plan.py` records the image, the tag,
and the constraints *as quoted from that project's README*: bf16 unusable, VRAM at or below the
VBIOS-rated clock or MIOpen `pool_sweep` raises GPU VM faults, `LD_PRELOAD`/`PYTHONPATH`/
`HSA_OVERRIDE_GFX_VERSION` already set in the image, `TENSOR_TOPK_OPT_LEVEL=-O0` with PyTorch at
ROCm 10.1. The plan deliberately carries **no digest**: a floating tag is not a pin, and
inventing a `sha256` would look reproducible while being nothing of the kind. Resolving one is
an install-time step.

**Route B -- this library: librocmlite.so and the VALU kernels.** The path for a prefix with no
MIOpen and no hipBLASLt, and the correctness oracle for Route A. It is the `FMA` rung, and the
plan says so rather than implying otherwise.

What neither route should do: claim a speedup we have not measured, or enable a dot/bf16 path
on silicon that has neither.

## Rules the code enforces

* **The rung comes from the device, never from a `-D` flag.** `sdk_plan.py` records the
  per-target defines it refuses to ship for exactly this reason: a compile-time target define is
  a second source of truth that goes stale on a multi-GPU host.
* **The K step must divide by the rung's group size.** `v_dot2` consumes two reduction steps and
  `v_dot4` four, so `DepthU` must be even / a multiple of four. `gen_logic_suite.py` raises
  instead of emitting a solution that would not assemble.
* **The rung is in the name.** A generated solution is called
  `VALU_DOT2_HHS_HPA_MT128x128x32_WG32_8_1`; a logic file says which primitive it targets
  instead of leaving it to the reader.
* **A gate is a script, not a sentence.** `verify/gate*.sh` either runs on a card or reports the
  reason it cannot; the plan's per-card table is generated from the same facts.

## What is measured, and what is argued

Measured here, on the host: the arithmetic of every rung against a `double` reference; the
format decode against an independently written expression; the sensitivity of those checks to
two real mutations; the schema validity of every generated logic document; the tile shapes the
generator emits. Argued, and labelled as such: that a 128x128x32 dot2 tile is a good shape for
Vega 20 (it is a register- and wave-width argument, and no `TensileBenchmarkLibraryClient` has
run); that the int8 rung is faster than the fp16 one (it is fewer instructions per product on
paper, and nothing here has been timed).

Not done, and not implied: nothing in this repository has been built with `hipcc`, nothing has
run on a GPU, and no number above is ours except the ones the host checks print.

## Known limitation

`runtime/non_wmma_fallback.hpp` gates its `v_dot2_f32_f16` path on `__has_builtin` alone. That is
a *compiler-level* test: a fat binary built from one source for several targets would take the
instruction path on a device that cannot execute it. `runtime/gguf_gemm.hpp` gates on the
builtin **and** the ISA macro for that reason. The fallback's kernel has not been changed here
-- it is a separate, running-free change with its own consequence (a gfx803 build that fails to
assemble rather than quietly emulating) -- and it is recorded rather than fixed silently.
