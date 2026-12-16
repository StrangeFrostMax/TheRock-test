# Verification gates

Four gates, in increasing cost. Three run here without a GPU/compiler; gate 0 also runs
here. Gates 1-3 need a machine with the ROCm toolchain and the target GPU — **no result
from them is claimed in this repository**, because none has been executed.

| Gate | Question | Needs | Failure it catches |
| --- | --- | --- | --- |
| 0 | Is the environment what we think it is? | `hipcc`/`rocminfo` (degrades to INFO) | wrong gfx target, `HSA_OVERRIDE_GFX_VERSION` masking the real target, missing toolchain |
| 1 | Does the installed library contain code objects for the target? | an install prefix | a build that "succeeds" with an empty Tensile library |
| 2 | Are the numbers right, with a fused epilogue? | GPU + `hipcc` | library loads, launches, returns garbage; wrong bias axis; tanh-GELU substituted for erf-GELU |
| 3 | Does PyTorch get a correct answer through hipBLASLt? | GPU + torch | framework-level fallback that silently uses something else, or wrong output |

## Gate 0 — `verify/gate0_environment.sh`

Reports the toolchain, whether `clang`/`hipcc` accept `--offload-arch=gfx1031|gfx803`, the
devices `rocminfo` sees, whether `HSA_OVERRIDE_GFX_VERSION` is set (it must be unset for
gates 2-3 to mean anything on a 6700 XT), and whether the installed hipBLASLt has
`TensileLibrary_*_gfx1031.dat`.

It also reports **PCIe atomics**, and that section runs *before* the device list on purpose.
`amdkfd` refuses `gfx803` outright on a platform that does not route PCIe atomics
(`kfd_device.c`, the legacy branch: Polaris is marked as needing them and is never given the
`no_atomic_fw_version` escape newer ASICs have), so a 580 on such a machine is absent from
`rocminfo` — and "gfx803 not present" is the wrong explanation for a device that was refused
before any library was loaded. The section reads the kernel log's
`skipped device ... PCI rejects atomics`, the KFD topology's `io_links/*/properties` flags
(`NO_ATOMICS_32_BIT` is `1<<2`, `NO_ATOMICS_64_BIT` is `1<<3`, `NO_PEER_TO_PEER_DMA` is `1<<4`;
`0x200`/`0x400` are reserved bits and testing them reports a blocked platform as healthy), and
`lspci -vvv`'s `DevCap2`/`DevCtl2` when root is available. Nothing in this repository fixes a
missing atomics path: the fallback replaces hipBLASLt, and hipBLASLt needs a device HIP can open.

This gate exists because Phase 2 of the original plan is about to be attempted on
assumptions. If `rocminfo` says `gfx1030` because `HSA_OVERRIDE_GFX_VERSION=10.3.0` is
exported, every downstream result is about gfx1030.

## Gate 1 — `verify/gate1_codeobjects.sh [logic_dir]`

Checks `$ROCM_PATH/lib/hipblaslt/library` for `*_gfx1031.dat` **and** `.co` files (a `.dat`
without a `.co` is a catalog pointing at nothing), greps the payload, and — if
`llvm-objdump` is present — tries the offload-bundle listing.

Expectation management: hipBLASLt ships Tensile code objects as loose `.co` files next to
`.dat` catalogs, so `llvm-objdump --offloading libhipblaslt.so` normally reports **nothing**
for Tensile kernels. That is why the loose-file check is the primary assertion here and the
offload check is INFO, not FAIL.

## Gate 2 — `verify/gate2_matmul_epilogue.{cpp,sh}`

A standalone program, public hipBLASLt API only: fp16 in, fp16 out, f32 compute,
`HIPBLASLT_EPILOGUE_GELU_BIAS`, `alpha=1 beta=0`, compared against an fp64 CPU reference
with the same fp16-rounded inputs. Pass is `max |err| < 1e-2`.

Why this and not a plain GEMM: the interesting failures on a non-WMMA part are epilogue
failures (bias axis, activation approximation, accumulator layout). A plain GEMM passes
long before the epilogue does. The tolerance is set so a tanh GELU substituted for the erf
form fails at these sizes.

The runner prints `SKIP` rather than failing when there is no GPU or no `hipcc`, and
captures `HIPBLASLT_LOG_LEVEL=5` output so an algorithm selection or a fallback dispatch is
visible in the log next to the numeric result.

Both gate 2 runners accept `RLL_ARCH=<gfx target>`: unset, they use whatever device the machine has;
set, they compile with `--offload-arch=<target>` and SKIP if the local device is a different card
rather than reporting a pass for the wrong silicon. That matters here because the two cards this
project exists for are `gfx1031` and `gfx803`, and one machine holds one of them. The matmul-epilogue
gate additionally SKIPs when the prefix has no hipBLASLt, which is the case for the standalone
`gfx803` install.

## Gate 2, convolution — `verify/gate2_conv.{cpp,sh}`

The same idea for the convolution, which is not a hipBLASLt entry point and therefore needs its own
runner: allocate, upload, launch through `rocmlite_runtime::conv*`, download, compare against a
reference written from the definition of a convolution (a clamped triple loop, sharing no code with
`conv.hpp`). Cases: 1x1, 3x3 pad 1, stride 2, groups = 2, depthwise, NHWC, fp16 factors — plus dgrad
and wgrad launches and the two refusal paths.

The reference is deliberately *not* the header's host algorithm: comparing one implementation with
itself proves nothing. It is the same rule gate 2 applies to hipBLASLt — an independent reference,
an explicit tolerance, and a `SKIP` (never a pass) when there is no device.

## Gate 3 — `verify/gate3_torch_hipblaslt.py`

`F.gelu(F.linear(x, w, b))` in fp16 and fp32 at 512x2048x2048, compared against an fp64 CPU
reference, with `TORCH_BLAS_PREFER_HIPBLASLT=1`. It asserts numerics, not just "the call
returned": the entire point of the project is that the answer is right on a 6700 XT.

It `SKIP`s on a machine whose device name is not a 6700/580-class part or whose arch string
is neither `gfx1031` nor `gfx803`, so it cannot produce a green tick on unrelated hardware.

## What is verified *in this repository*, instead

Since gates 1-3 cannot run here, the things that can be verified are verified, by
`tests/run_tests.sh` (214 tests, ~80 s, no ROCm; the ones that skip do so for a missing
PyYAML or a missing host compiler):

| Claim | Test |
| --- | --- |
| Every patch anchor exists exactly once in the pinned tree | `apply_patches.py --check` against a slice fetched by `setup_reference_tree.sh` (manual, documented below) |
| Patching is idempotent | `test_patch_engine.InsertAfterBehaviour.test_second_apply_is_a_no_op` |
| A conflicting anchor cannot half-apply a patch | `test_patch_engine.Atomicity` |
| Generated logic matches the 14-key dict schema of this release | `test_logic_suite.Generator.test_writes_schema_valid_files` |
| A 9-element positional document (the master plan's schema) is rejected | `test_logic_suite.Validator.test_positional_list_document_rejected` |
| Char data types (`"h"`) are rejected; numeric enums are required | `test_logic_suite.Validator.test_char_datatypes_rejected` |
| Every generated solution is VALU-only (`MI: []`, `EnableMatrixInstruction: false`) | `test_logic_suite.Generator.test_all_solutions_are_valu` |
| No MFMA/WMMA defaults leak from the seed file | `test_logic_suite.Generator.test_default_solution_carries_no_per_solution_decisions` |
| The target/exclusion report matches the real target table | `test_target_support.ParseTable` |
| The table parser survives `#` inside quoted strings and comments in blocks | `test_target_support.ParseSynthetic` |

The manual anchor check, end to end (~5 s, 1.3 MB of download):

```bash
./setup_reference_tree.sh /tmp/rll-slice
python3 tools/apply_patches.py --tree /tmp/rll-slice --check --diff
python3 tools/gen_logic_suite.py \
  --reference-yaml /tmp/rll-slice/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/aldebaran/104CU/Equality/aldebaran_Cijk_Ailk_Bjlk_BBS_BH_UserArgs.yaml \
  --out /tmp/rll-logic
```

Last run of that sequence, at the pinned commit: all anchors PENDING (applicable), then
APPLIED and idempotent on a second run; 72 logic documents generated (24 gfx1031, 24
gfx906, 16 gfx900, 8 gfx803 -- the dot4 parts also carry an int8 variant), 0 schema failures;
the patched Python passes `py_compile`.

## The fallback layer's arithmetic (the first executed gate)

`compat/rocmlite/{numeric,sparse24}.hpp` and the host mode of `wmma.hpp` are plain C++, so
`tests/test_numeric.py` compiles them with g++ and runs the checks against independent
references: fp8 decoders for all 256 codepoints, encoder round-trip for every representable
value, bf16 against IEEE round-to-nearest-even, `df64` against a double reference including a
cancellation case fp32 cannot survive, and the 2:4 codec against the dense tensor it came from
(plus rejection of tensors that are not 2:4). 788 + 8 checks, no failures.

What it proves: the arithmetic semantics of the fallback layer. What it does not: that the
device kernels select the intended instructions, or that anything is fast.

## The convolution kernels, executed on the host

The second executed gate, added because "the kernels have never run" was true for too long:
`tests/kernel_emul_check.cpp` compiles the literal kernel bodies against an emulating stub HIP
runtime (`tests/hip_stub`, `-DRLL_HIP_EMULATE`) -- `threadIdx`/`blockIdx` as `thread_local`, a
counting barrier for `__syncthreads()`, two flat 64 kB LDS buffers -- and drives one host thread per
lane. 144 checks: forward, fp16, dgrad and wgrad against independent double references, both wave
sizes, NCHW and NHWC, groups, depthwise, stride, bias+ReLU, a 100-channel layer with two column
blocks, dilation, asymmetric padding and stride, and an audit that every knob of `Conv2dParams` is
covered by a case that actually executed (a case with an impossible shape or a refused plan is a
failure, not a skip), and a poison-the-LDS check: the buffer is filled with `1e30`, so a write past `plan.shared` (or
`plan.shared16`) fails, and so does multiplying an operand the stage never wrote. Guards: five
mutations applied to a copy of `compat/rocmlite/` must fail, and the schedule runs clean under
ThreadSanitizer (with the barrier removed, ThreadSanitizer reports four races). It found the fp16 launch asking the driver for the fp32 LDS size, which is twice what the
kernel touches.

What it proves: the kernel bodies compute the right numbers, stay inside their LDS request, and hand
buffers over without a race. What it does not: anything about a wavefront -- there are no lanes, no
LDS banks, no scheduler, and the barrier is stronger than hardware's. It is **not** a GPU run, and
`docs/conv.md` says so where the numbers are.

## The kernel-model gate

`tests/kernel_model_check.cpp` models the fp16 kernel's staging and pairing in plain C++ and
compares it with a reference GEMM — including a *mutation* case: the original N-wise pairing
must fail the comparison, or the test proves nothing. It also asserts the alignment invariant
the packed loads depend on (even padded K stride).

What it proves: the algebra the kernel is supposed to perform, and that a specific historical
defect is detectable. What it does not: that the kernel compiles, or that the GPU agrees.

## The bundle gate

`dist/build_rocmlite.sh <new-dir>` is a different kind of evidence: it proves the *artifact*,
not the tooling, reconstructs the code base. It copies the pristine payload, applies
`rocmlite.patch`, and then verifies every file against `MANIFEST.final.sha256`. `tests/
test_dist.py` runs that script into a scratch directory and additionally asserts that
`gfx1031` is registered, the runtime files exist, the 72 logic documents sit under
`Logic/asm_full/<schedule>/<N>CU/Equality/`, the metadata records `compiled: false`, and a
second invocation refuses to overwrite. What it does not prove: that the result compiles.

## Faults adopted from MOAT, and what enforces them

[AMD-Ecosystem/moat](https://github.com/AMD-Ecosystem/moat) is a CUDA-to-HIP porting project whose
most useful export is not code: it is a fault list, accumulated from ports that actually ran. Two
of its reference documents describe faults that would bite *here*, on code this project ships. Both
are now gates rather than prose.

| MOAT fault | why it is ours | what enforces it now |
| --- | --- | --- |
| **Compute capability is not a hardware identity on AMD.** gfx900, gfx906, gfx908 and gfx90a all report 9.0, so a table keyed on major.minor hands one part's kernels to another in a fat binary (`references/platform-limits.md`). | Three of the four GCN targets here — gfx900, gfx906, gfx90c — are exactly those 9.0 parts. | `tests/test_arch_identity.py`: the colliding targets must still get *different* strategy answers, and an AST/C++ scan forbids `.major`/`.minor` anywhere in the runtime or tools. |
| **`gcnArchName` carries feature suffixes** (`gfx90a:sramecc+:xnack-`), so a table keyed on the bare name misses real devices. Strip the suffix and select on the name. | `tools/arch_caps.py` keyed on exact strings: `--target gfx1031` worked, `--target gfx1031:sramecc+` said "not modelled". | `normalise_arch()` plus nine tests: every table key round-trips, a suffixed lookup equals the plain one, and an unmodelled target is an **error, never a fallback guess**. |
| **A failed device query leaves the last error set**, so the next `hipPeekAtLastError()` blames the kernel for something a query did. Check or clear at the query. | `classifyPointer()` and `captureState()` query the runtime on every launch, and the launch path ends in a last-error check. | Fixed in `runtime/non_wmma_dispatch.cpp` (both sites clear the error), pinned by a static test. |
| **A passing assertion COUNT is not a list of what was tested** (`references/validation.md`). An early abort hides every later check, and a floor can be met by the wrong ones. | This project used count floors — `>= 40` — as its guard. | `ROCMLITE_CHECK_NAMES=1` makes the suite print every check's name; a test asserts each capability `docs/attention.md` claims has a check that executes. It immediately found one: GQA and MQA were only checked structurally. |
| **FMA contraction is a build flag, not a property of the source** (`references/faults-numerics.md`). clang and nvcc default to `fast`, and `fast` can fuse two copies of one expression differently. | Every numeric claim here is "kernel vs double reference, to 1e-5" — a tolerance that a contraction change could move. | Measured, not assumed: the attention suite passes under `-ffp-contract=off`, `on` **and** `fast`, and that is a test. |

Deliberately **not** taken, with the reason:

- **The Windows gate, the graphics-interop waiver, the NVRTC/Triton sections.** Nothing here builds
  for Windows, compiles kernels at runtime, or touches a graphics pipeline.
- **The CUDA no-regression compile.** MOAT has a CUDA build to regress against; this project has a
  double-precision reference instead, which is a stronger oracle for arithmetic and says nothing
  about compilation.
- **`AMD_LOG_LEVEL=3` dispatch counting.** It is the right method for proving a GPU test touched the
  GPU, and it needs a GPU. It is recorded in `docs/graphs.md` as the method for gate 1, not claimed
  as a gate that has run.

## What is pending, in one place

`docs/pending.md` is generated from the tests and the pages: every check that skips in this
environment with its reason and the command that would run it, every gate with what it needs, and
every conditional next step the pages state. It exists because "pending" was spread across nine
documents and a reader could not tell which of the four gates had ever run.

## What none of this proves

- That `rocisa` accepts any gfx10.3 instruction the generator emits (`P2` is opt-in for
  this reason; gate 0's compile is the check).
- That `non_wmma_dispatch.cpp` compiles **with `hipcc`**. It compiles on every test run against
  `tests/rocblaslt_stub` (the recorded ABI) and `tests/hip_stub`, and gate 0's compile section
  builds it with `hipcc --offload-arch=gfx1031` when `ROCMLITE_LIB_ROOT` points at a hipBLASLt
  tree — but no such build has been run here, and the stub is not a substitute for one.
- Performance. A VALU-only library on RDNA2 is slower than a matrix-core part by
  construction; the bootstrap tiles are plausible, not tuned.
