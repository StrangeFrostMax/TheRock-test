# A replacement ROCr layer: what it would take, and whether it would be faster

The question: could we write a ROCr layer of our own — the way we wrote a BLAS — and "translate"
it for better performance, and would that be faster?

Short answer: **ROCm's runtime is not the bottleneck for anything this project does, and there is
nothing to translate it from.** What *was* in our control is a capture-hostile launch path, and
that is now fixed.

---

## 1. What ROCr actually is

The stack under a HIP call, bottom-up:

```
  hipBLASLt / this fallback          <- where our patches live
  HIP (CLR: hipamd)                  <- API, argument marshalling, module cache
  ROCr (hsa-runtime64)               <- queues, AQL packets, signals, executables, SVM
  libhsakmt (thunk)                  <- /dev/kfd ioctls, doorbells, memory mapping
  amdgpu kernel driver (KFD)         <- hardware queues, VM, scheduling
  GPU
```

In this tree those sources arrive from `rocm-systems` (`core/CMakeLists.txt` points at
`projects/rocr-runtime`), so a patched ROCr is *buildable* in principle — that is not the
question. The question is whether it is the lever.

There is also no CUDA artefact to translate it from. ROCr's opposite number on NVIDIA is the
closed-source kernel driver plus `libcuda`; CUDA's user-visible runtime (`libcudart`) maps onto
HIP, which is why MOAT-style porting lands at the HIP layer and stops there. "Translate a ROCr
layer" would mean "invent a runtime", with the KFD ABI as the specification.

## 2. Where launch time actually goes

Per dispatch, in the order the cost is paid:

1. **HIP entry + argument marshalling** — build the kernarg buffer, walk the argument list. Tens
   to a few hundred nanoseconds for a typical GEMM descriptor set.
2. **Queue slot + AQL packet write** — a 64-byte packet into user-mapped memory, plus the
   `hsa_signal` for completion. Sub-microsecond.
3. **Doorbell** — a userspace MMIO store. Sub-microsecond.
4. **Completion wait** — interrupt or spin; only paid when the caller synchronises.

Nothing in that list crosses into the kernel except the doorbell store. There is no ioctl per
launch, no allocation, no driver round trip. That is why a few microseconds is the whole budget,
and why a "leaner" runtime has almost nothing to remove: the remaining cost is the hardware's
scheduling latency, which the driver and the command processor own.

**What a replacement could plausibly win** is *packet batching*: write N packets, ring the
doorbell once. That is already available above ROCr as **HIP graphs**, and it is the standard
answer for launch-bound loops (LLM decode with thousands of tiny launches). Rewriting ROCr to get
it would be reimplementing a solved feature at the wrong layer, against a versioned KFD ABI and
the fine-grained memory model, SVM, IPC handles, P2P, exception handling and the `hsa_amd_*`
extensions that PyTorch, RCCL and rocprof all depend on.

**And it cannot help this hardware.** A 64×64×32 tile on gfx1031 does 131 072 multiply-adds per
block; the GEMM takes tens of microseconds at best, the launch takes a few, and on gfx803 the
fp32 tile is slower still. Shaving two microseconds off a launch is noise next to "there is no
matrix hardware and no logic library". The 10–100× is in the kernel and in the missing upstream
support, not in the runtime.

## 3. What *was* wrong, at our layer

One real defect, found while looking: the fallback's scalar reader.

```cpp
// before: on every launch, for a device-resident alpha/beta
hipPointerGetAttributes(&attr, p);                  // takes the runtime's pointer lock
hipMemcpy(&out, p, 4, hipMemcpyDeviceToHost);       // synchronous, in the launch path
```

Two problems:

1. **It breaks stream capture.** `hipMemcpy` device→host is illegal inside a graph capture and,
   even outside one, it is a full stop in the middle of a launch sequence. Any caller that
   captures — PyTorch graph mode, vLLM decode graphs, anything replaying a launch shape — would
   either fail capture or silently serialise on it.
2. **It paid a runtime lookup per launch** for what is, in practice, the same two pointers every
   time.

Fixed in `runtime/non_wmma_dispatch.cpp`:

- `classifyPointer()` — a 16-slot direct-mapped cache keyed on the pointer value, so
  `hipPointerGetAttributes` leaves the steady-state path. A freed device address later reused by
  a host allocation would be misclassified, and the consequence is a failing `hipMemcpy` and a
  clean rejection — never a wrong number.
- `captureState()` — queries `hipStreamIsCapturing`. Inside a capture, host scalars are fine and
  the launch proceeds (that is what makes the fallback graph-recordable); device-resident scalars
  are declined with a specific reason, leaving the caller its clean `not_implemented` instead of
  breaking its graph.
- `stats().captured` — counts launches seen inside a capture, so "is this path graph-friendly" is
  a number rather than a belief.
- A static test now fails if the launch path grows a third device-to-host copy.

## 4. What would actually make this faster, in order

1. **Kernel quality** — bigger tiles, better LDS reuse, and the DPP-for-transpose idea on GCN4.
   This is where the 10–100× is. Deferred until there is a GPU to measure on, as agreed.
2. **Wiring the missing pieces** — an implicit-GEMM convolution so MIOpen's absence stops being
   fatal, and `Tensile` dot2 logic for gfx1031 so the packed path is used by the tuned kernels.
3. **Graph capture** — now that the launch path is capture-safe, a caller can amortise launches.
   Worth measuring at gate 1; worth nothing to reimplement in ROCr.
4. **ROCm runtime tuning** — the existing knobs (`HSA_ENABLE_SDMA`, `HIP_LAUNCH_BLOCKING=0`,
   queue counts) before any code. Not a rewrite.

## 5. The measurement that would settle it

At gate 1, on the 6700 XT, in this order:

| what | how | the number that decides anything |
| --- | --- | --- |
| launch latency | 100 000 back-to-back 1-thread dispatches, wall clock ÷ N | if it is ≪ our GEMM time, the runtime is irrelevant |
| launch latency, captured | the same loop recorded into a HIP graph and replayed | the gap is what graphs buy — not what ROCr would |
| our GEMM | M=N=K=4096, fp16 and fp32 | the only number a user feels |
| fallback vs Tensile | same shape, `ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA=ON/OFF` | whether the fallback is ever chosen in practice |

Until those exist, "would a new runtime be faster" has no answer that is not a guess — and this
project has spent several passes removing guesses. What is known is narrower and sufficient: the
runtime is not on the critical path for a GEMM, and our launch path is now capture-safe, which it
was not before.
