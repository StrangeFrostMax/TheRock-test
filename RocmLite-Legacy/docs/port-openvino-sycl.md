# Porting this convolution to OpenVINO and SYCL — a spec sheet

This is a **plan**, not code and not a result. Nothing in it has been built, run or measured. It says
what would have to be true, in what order, and which of the checks that exist here would have to be
rebuilt there — so that the port cannot quietly become a demo.

Two targets, deliberately separated, because they are different jobs:

| target | what you are actually writing | who owns the convolution |
| --- | --- | --- |
| **OpenVINO** | a graph that *uses* a convolution, plus a device plugin if you must replace one | `ov::op::v1::*` → the Intel GPU plugin → oneDNN / OCL kernels |
| **SYCL** | the kernel itself, with work-groups where this project has blocks | you |

Writing a good OpenVINO program is mostly *not* writing a kernel. Deciding to write a kernel is a
separate decision with its own justification, and section 8 is where that justification has to be
argued rather than assumed.

## 1. What is backend-independent, and must be carried over unchanged

These are not implementation details. They are what makes the current code testable, and a port that
drops them loses the ability to know whether it works.

1. **One plan, computed once on the host, passed to the kernel.** Grid, block, tile, local-memory
   bytes and every refusal are decided in one place. A kernel that recomputes its own tiling
   disagrees with its launcher the moment either changes, and the symptom is wrong answers with no
   error.
2. **The plan is a pure function of (problem, device limits).** Here: `(params, wave, maxShared)`.
   There: the same signature with the device numbers that target actually has.
3. **Coverage, not plausibility.** Every output element written exactly once — on shapes chosen to
   be indivisible by the tile (6160 pixels, 100 channels, 48·3·3 reduction), so a truncating grid
   cannot pass by luck.
4. **An independent reference, never the implementation's own helpers.** Double precision, written
   from the definition of a convolution. In this repository that rule is enforced by a test that
   forbids the references from calling `rllConv*`; in a port it must be enforced the same way.
5. **The three passes are the same function differentiated.** `dgrad` and `wgrad` are checked by the
   adjoint identity `<dy, conv(x,w)> = <dgrad(dy,w), x> = <wgrad(x,dy), w>`, which cannot be
   satisfied by accident. Keep it.
6. **Gates are labelled.** "Executed on the host", "executed on a device", "argued" are three
   different claims and never share a sentence.

## 2. Vocabulary map

| here | OpenVINO | SYCL (DPC++) |
| --- | --- | --- |
| `rllConvPlanPass` | n/a at graph level; the plugin's `ImplementationDesc` selection if you write one | your own host function, same role |
| grid `(gridX, gridY, gridZ)` | n/a | `nd_range<3>{global, local}`; local = work-group |
| `block = 256` threads | n/a | work-group size 256 (query `max_work_group_size`) |
| wave32 / wave64 | n/a | sub-group size, `info::device::sub_group_sizes` |
| LDS, `extern __shared__` | local memory / SLM, chosen by the kernel | `local_accessor<T, 1>` + `group_barrier(group)` |
| `__syncthreads()` | barrier between SIMD functions | `group_barrier(group)` / `group_barrier(sub_group)` for sub-group scope |
| `threadIdx.x / 16`, `% 16` | work-item linear id | `item.get_local_linear_id()` |
| `blockIdx.{x,y,z}` | work-group id | `nd_item::get_group(...)` |
| gfx name table → capability | **forbidden** — query the device | **forbidden** — `sycl::aspect`, `info::device::*` |
| `rocmlite::conv.hpp` | an op + a reference implementation | a header, same shape as today's |

Names in the right-hand columns are the intended ones; **confirm each against the pinned SDK
version before writing code against it**. They are listed to make the port's surface visible, not to
assert an API that this document cannot compile.

## 3. The kernels' sequencing contract

The current kernels are correct in flow, and the emulator plus ThreadSanitizer are what say so.
Whatever the backend, the same four rules apply, because they are what makes a double-buffered K loop
safe:

1. **Stage, then barrier, then consume.** Stage tile 0, `barrier`, then loop.
2. **In the loop: stage the *next* tile into the other buffer, multiply the current one, one
   barrier at the end of the iteration, then swap.** Exactly one barrier per K step. Stage-before-MAC
   is what hides the gather; the single end-of-iteration barrier is what makes it safe — staging
   writes the buffer the *previous* iteration's MAC read, and that MAC finished before the barrier.
3. **The epilogue runs after the loop, no barrier needed**, because every thread writes distinct
   output elements.
4. **Nothing in the kernel decides the tiling.** It reads `g` and `t` from arguments.

Under SYCL this becomes `group_barrier(item.get_group())` at the same two places. Two things do *not*
carry over for free and must be checked on device: `group_barrier` includes a memory fence, which is
what you want; and if a work-group is not uniformly converged (divergent early return before a
barrier), the behaviour is undefined — the same rule as `__syncthreads()`, enforced less visibly.

## 4. Phase plan, with exit criteria

Each phase's exit criteria are tests that must pass *before* the next phase starts. This is the
sequencing the question is about: the reference and the plan come first, the kernel third, the
framework fourth, the stopwatch last.

| phase | deliverable | exit criteria |
| --- | --- | --- |
| **P0** | reference harness: double-precision direct convolution for fwd/dgrad/wgrad, plus the adjoint identity | runs on CPU with no device; fails when a deliberately broken reference is substituted (mutation) |
| **P1** | host plan for the target: shape → tile → local bytes → ranges, plus refusals | coverage over indivisible shapes; refusal cases; the device limit is *queried*, never assumed |
| **P2** | direct SYCL kernel (one work-item per output element, no local memory) | every P0 case passes on device at fp32; this is the correctness floor every later phase is compared against |
| **P3** | tiled implicit-GEMM kernel: `local_accessor`, double buffer, `group_barrier`, both layouts | every P0 case passes; ThreadSanitizer/`-fsanitize=address` clean on the CPU-device backend (OpenCL CPU / `-O0` host device); local accessor use never exceeds `local_mem_size` (a bounds check, not a hope) |
| **P4** | fp16: `sycl::half` inputs, fp32 accumulators, exact decode | matches the decoded-operand reference; bounded against a "no widening" variant so the widening is *shown* to matter |
| **P5** | dgrad and wgrad | adjoint identity to rounding on device, both layouts, stride 1 and 2 |
| **P6** | OpenVINO: either use `ov::op::v1::Convolution` honestly (preferred) or register a plugin implementation | numeric parity against `P0` on the same tensors; plugin path reproduces the reference implementation's layout/format decisions it claims to |
| **P7** | measurement | see section 6 — and only now |

Skip P0/P1 and P2–P5 become unfalsifiable. Skip P2 and a tiled-kernel bug has no floor to compare
against. Skip P6's parity check and you have two programs that both claim to convolve.

## 5. OpenVINO specifics

**Use the library first.** `ov::op::v1::Convolution`, `ov::op::v1::GroupConvolution` and
`ov::op::v1::GroupConvolutionBackpropData` cover dilation, strides, asymmetric padding, groups,
depthwise and NHWC/NCHW, on the GPU plugin, in fp32/fp16/int8. A hand-written kernel that reproduces
one of those is a regression with extra steps unless it fuses something the library cannot.

**What this project's code becomes**, then:

| here | OpenVINO |
| --- | --- |
| `convForward` | `Convolution` / `GroupConvolution` node |
| `convDgrad` | `GroupConvolutionBackpropData` (inference does not need it; training does) |
| `convWgrad` | `GroupConvolutionBackpropFilters` |
| bias + ReLU epilogue | `Add` + `Relu`, or `ov::op::v1::Convolution` + fused `Clamp`; ask the plugin for fusion instead of assuming it |
| layout choice (`ConvLayout`) | `ov::Layout` strings and `ov::op::v1::Transpose`/`Reshape` at the boundaries; the plugin *converts internally* to its own blocking (fsv16/fsv32) and that is fine |
| fp16 factors | `ov::element::f16` model + `ov::hint::inference_precision`; accumulation precision is the plugin's business |
| plan/refusals | the plugin's; you keep refusals only for your own op/extension |

**Where a custom kernel is justified at all** in the OpenVINO world: an op the plugin does not have
(not a convolution), or a fusion it refuses. In both cases the machinery is an `ov::op::Op` extension
plus a `ImplementationManager` for the plugin, and the tests in P6 apply: same tensor, same numbers as
P0, plus a test that the extension is actually selected (a fallback that silently uses the built-in
implementation is how "we wrote a kernel" becomes "we wrote dead code").

**The one thing not to port:** the premise. This repository exists partly because it will not depend
on MIOpen. OpenVINO's GPU plugin *is* the runtime; the port's value is the test doctrine and the
kernel, not independence from oneDNN.

## 6. SYCL specifics

* **Work-group = block.** `nd_range<3>` with `local = {1, 1, 256}` (or a 1-D `nd_range`), linear id
  inside the group is what `threadIdx.x` was. `item.get_local_linear_id() / 16` and `% 16` map
  directly onto `lr`/`lc`.
* **Local memory.** `local_accessor<float, 1> lds{range{bufFloats}, cgh}`; the two-buffer layout and
  the `+1` bank padding carry over unchanged. Check `device.get_info<info::device::local_mem_size>()`
  against `plan.localBytes` and *refuse* — the same rule as `maxShared`, and the same failure mode if
  you skip it.
* **Sub-groups instead of waves.** Query `sub_group_sizes`; do not assume 32 (Intel GPUs vary by part
  and by compiled kernel). Request a size with the implementation-defined attribute only after the
  default is measured; the tile chooser's wave parameter becomes "sub-group size the kernel was
  compiled for", and the plan must be built for the same value.
* **FP16.** `aspect::fp16` for storage; accumulate in `float`; the pair-sum that `v_dot2_f32_f16`
  does here maps to `sycl::vec<half, 2>` arithmetic or to a matrix engine (`joint_matrix`,
  `dpas`/XMX) — the latter is a different kernel, not a flag, and gets its own P2-equivalent floor.
* **Sequencing.** `queue` ordering is a choice: in-order queue for a first port (simplest, correct),
  out-of-order with events afterwards. No `queue.wait()` inside the launch path — the same
  graph-capture-style discipline this repository's launch path follows, for the same reason.
* **Buffers vs USM.** USM pointers make the host/kernel boundary look like CUDA and are the easiest
  way to keep the existing signatures; `buffer`/`accessor` gives the runtime freedom to move data.
  Pick one in P1 and write it down; mixing them is where first ports lose a day.
* **Barriers.** `group_barrier(group)` per K step, exactly where `__syncthreads()` is now. It is a
  memory fence as well, so no extra fence is needed; and every work-item in the group must reach it.

## 7. Tests and gates, restated

| gate | what it proves | what it cannot |
| --- | --- | --- |
| **E — emulated** | the kernel's arithmetic and hand-off, on the host, at every parameter combination the case list covers | anything about a wavefront/sub-group, local-memory banks, or speed |
| **G0 — compile** | the kernel builds for the target (`icpx -fsycl`, `ov::Core` model load) | that it runs |
| **G1 — numerics** | device output matches the P0 reference for every case | that it is fast, or that the framework agrees |
| **G2 — framework parity** | OpenVINO's `Convolution` and your op produce the same tensors as the reference on the same inputs | that either is error-free outside the tested shapes |
| **G3 — measurement** | nothing. It *is* the measurement | — |

For G3: state the methodology before the numbers — device, driver, SDK version, warm-up iterations,
median of N, whether clocks were locked, and what the roofline is (bandwidth-bound or compute-bound,
from arithmetic intensity). A speedup quoted without those is an argument, and this repository's rule
is that arguments say so.

Two disciplines carry over verbatim and are the reason the current code is trustworthy at all:

* **a mutation for every claim** — break the thing on purpose, and show the check fails;
* **a skipped case is a failure** — an invalid shape or a refused plan must not silently return.
  Three of this repository's own fixtures were listed as coverage while never running, until the
  second rule was added.

## 8. Feature matrix: library or kernel

| feature | OpenVINO / oneDNN | custom SYCL kernel needed? |
| --- | --- | --- |
| fwd conv, stride/dilation/asymmetric pad | yes | no |
| groups, depthwise | yes (`GroupConvolution`) | no |
| NHWC | yes (plugin converts any layout) | only if you fix a layout for a reason |
| fp16 inference | yes | only for a specific packed dot or XMX shape |
| int8 | yes (quantised, per-channel) | no |
| bias + ReLU fusion | yes | only if the plugin declines it |
| dgrad / wgrad | yes, in oneDNN; OpenVINO exposes backprop for training graphs | rarely |
| a fused epilogue the plugin lacks | no | yes — and then P6's "is it selected?" test |
| unusual precision (bf16 with fp32 master weights) | partly | only with a measurement to justify it |

The honest default for the OpenVINO half of this question is: **use the library, spend the effort on
tests and on knowing when the plugin changes its mind about formats.**

## 9. Risks, and the ones that will actually bite

1. **Format negotiation.** The GPU plugin picks blocked layouts; a hand-written kernel with its own
   layout will be surrounded by reorders whose cost dwarfs the kernel's. Measure the whole graph.
2. **Sub-group size is not a constant.** A kernel compiled for 16 or 32 sub-groups silently changes
   its `lr`/`lc` decomposition. The plan must be built for the compiled value, and the emulator's
   wave parameter is the template for that rule.
3. **`joint_matrix` / DPAS is a different algorithm**, not an optimisation flag: tile shapes,
   accumulator layout and padding rules all change, and it needs its own floor (P2-equivalent) before
   it is trusted.
4. **fp16 accumulation.** Accumulating in fp16 on some paths is the classic silent accuracy cliff.
   The current rule — fp32 accumulators, exact fp16 decode, and a bounded comparison against the
   un-widened variant — should be kept.
5. **Work-group size vs occupancy.** 256 is a choice that fits 64 kB of LDS here; on a part with
   different SLM and register budgets it is a guess. Query, then measure.
6. **Dead code through fallback.** An extension or a kernel that is registered but never selected
   passes every numeric test that the library also passes. Assert selection.

## 10. Deliverable checklist

For a port to be "complete" in the sense this repository uses the word:

- [ ] P0 references and the adjoint identity, in double, device-free.
- [ ] P1 plan with refusals, coverage over indivisible shapes, device limits queried.
- [ ] P2 direct kernel on device, all cases.
- [ ] P3 tiled kernel, both layouts, sanitizer-clean, local-memory bound checked.
- [ ] P4 fp16 with widening shown to matter.
- [ ] P5 dgrad/wgrad, adjoint identity on device.
- [ ] P6 OpenVINO parity test + a test that the custom implementation is the one selected.
- [ ] G3 measurement with methodology stated before numbers.
- [ ] A mutation for every guard, and a failure for every skipped case.
- [ ] Docs that say which of the above has actually run, and on what.

## 11. What this document does not claim

It is not a benchmark, not a compatibility statement about any SDK version, and not evidence that a
SYCL or OpenVINO implementation of this convolution exists. It is the sequence and the acceptance
criteria — the part that is expensive to get wrong and cheap to write down first.
