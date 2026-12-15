# HIP graphs and this project: the contract, path by path

AI/ML workloads repeat the same launch shape thousands of times — a decode loop is the extreme
case. HIP graphs are how that launch cost is removed: record once, instantiate, replay. A graph can
only contain work that is *stream-ordered and pointer-stable*, so a library that allocates, syncs
or blocks inside a launch cannot be captured at all.

This page states what this project's paths guarantee, what is checked on every commit, and what
still needs a GPU to prove.

## The contract, per path

| path | capturable | notes |
| --- | --- | --- |
| GEMM, fp32 / bf16 (generic kernel) | **yes** | no allocation, no barrier beyond `__syncthreads`, no stream API |
| GEMM, fp16 (packed `v_dot2_f32_f16`) | **yes** | same; the arch decision is made on the host from the device's own `gcnArchName` |
| GEMM, int8 (`v_dot4_*`) | **yes** | same; the dispatcher's `K % 4 == 0`, `alpha == 1`, `beta == 0` checks are host-side predicates, not work |
| GEMM, int4 (`v_dot8_*`) | n/a | there is no int4 GEMM kernel yet — only the `rllSdot8`/`rllUdot8` primitives — so there is nothing to capture. The primitives themselves are pure and device-side |
| convolution, all four kernels (implicit GEMM) — entry point `runtime/conv_launch.cpp` | **yes**, by construction | the launches in `convForward`/`convForwardF16`/`convDgrad`/`convWgrad` allocate nothing, synchronise nothing and copy nothing; LDS comes from `extern __shared__` sized by `rllConvPlanPass`, which is a host-side computation. Barriers are inside the kernel — one before the K loop, one per iteration — and capture records kernels, not their barriers. The static test forbids every capture-hostile call in the file. **Never recorded yet**: a capture of a conv launch needs gate 1 |
| attention (`rllAttentionKernel`), fp32 KV | **yes** | one thread per query row: no barrier, no shared memory, no LDS sizing |
| attention, **int8 KV** and **int4 KV** | **yes** | same kernel, same signature: the packed cache is read through the params, not allocated per launch. 4x / 8x less KV memory and still recordable |
| alpha/beta as **host** scalars | **yes** | the common case |
| alpha/beta as **device** scalars | **no — declined** | reading them needs a synchronous device-to-host copy, which is illegal inside a capture. `tryDispatch` returns `false` with a specific reason so the caller keeps its clean `not_implemented` and can choose another path |

The device-scalar case is the only one that is refused, and it is refused rather than quietly
serialising — that is the difference between a library that works under `torch.compile`-style graph
capture and one that mysteriously stalls inside it.

## What changed to get here

Before this pass the fallback read `alpha`/`beta` like this on every launch:

```cpp
hipPointerGetAttributes(&attr, p);                 // runtime pointer lock, every call
hipMemcpy(&out, p, 4, hipMemcpyDeviceToHost);      // synchronous, mid-launch
```

The second line alone makes a capture impossible. Now:

- `classifyPointer()` caches host/device in 16 direct-mapped slots, so the lock leaves the
  steady-state path.
- `captureState()` queries `hipStreamIsCapturing`: host scalars proceed (so the fallback **is**
  graph-recordable), device scalars are declined with a reason.
- `stats().captured` counts launches seen inside a capture. "Graph-friendly" is a counter, not a
  belief.

## What is enforced on every commit

`tests/test_kernel_static.py` fails the build if a launch path contains any of:

```
hipMalloc  hipFree  hipHostMalloc  hipHostFree  hipMallocManaged
hipDeviceSynchronize  hipStreamSynchronize  hipEventSynchronize
hipStreamWaitEvent  hipMemcpyAsync  hipMemsetAsync  hipGraph*
```

and if the device sources allocate (`malloc`, `new`), if `attention.hpp` grows a HIP include (it
must stay host-testable), or if the attention kernel grows a `__syncthreads` or `__shared__`
declaration. It also pins that exactly two device-to-host copies exist, both of them a four-byte
alpha/beta read guarded by the capture check.

## What is *not* proven, and how it would be

Static checks cannot prove a capture succeeds, that a replayed graph produces the same numbers as
an eager run, or that replay is actually faster. Those need the GPU. At gate 1, in this order:

1. **capture succeeds** — record `rllAttentionKernel` and a fallback GEMM into one graph with
   `hipStreamBeginCapture`, instantiate, launch, compare against the eager result bit-for-bit.
   Same kernel, same pointers: it should be identical, not merely close.
2. **the refusal works** — repeat with a device-resident alpha and confirm capture is not corrupted
   and the caller's status is unchanged.
3. **replay is faster** — N iterations of a small GEMM, eager versus replayed, wall clock. That
   number is the entire value of graphs, and it is the only one worth quoting.
4. **both widths** — the same three checks on gfx803 (wave64) and gfx1031 (wave32). A graph that
   records on one and not the other is a real failure mode, and it is cheap to test once there is
   hardware.

Until then: the code is capture-safe *by construction and by static check*, no more. Saying
"graphs work" without those four runs would be the same overclaim this project has spent several
passes removing.
