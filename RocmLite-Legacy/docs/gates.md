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

## Gate 3 — `verify/gate3_torch_hipblaslt.py`

`F.gelu(F.linear(x, w, b))` in fp16 and fp32 at 512x2048x2048, compared against an fp64 CPU
reference, with `TORCH_BLAS_PREFER_HIPBLASLT=1`. It asserts numerics, not just "the call
returned": the entire point of the project is that the answer is right on a 6700 XT.

It `SKIP`s on a machine whose device name is not a 6700/580-class part or whose arch string
is neither `gfx1031` nor `gfx803`, so it cannot produce a green tick on unrelated hardware.

## What is verified *in this repository*, instead

Since gates 1-3 cannot run here, the things that can be verified are verified, by
`tests/run_tests.sh` (49 tests, ~3 s, no ROCm; 10 of them skip if PyYAML is absent):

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
APPLIED and idempotent on a second run; 64 logic documents generated (20 gfx1031, 20
gfx906, 16 gfx900, 8 gfx803), 0 schema failures; the patched Python passes `py_compile`.

## The fallback layer's arithmetic (the only executed gate)

`compat/rocmlite/{numeric,sparse24}.hpp` and the host mode of `wmma.hpp` are plain C++, so
`tests/test_numeric.py` compiles them with g++ and runs the checks against independent
references: fp8 decoders for all 256 codepoints, encoder round-trip for every representable
value, bf16 against IEEE round-to-nearest-even, `df64` against a double reference including a
cancellation case fp32 cannot survive, and the 2:4 codec against the dense tensor it came from
(plus rejection of tensors that are not 2:4). 788 + 8 checks, no failures.

What it proves: the arithmetic semantics of the fallback layer. What it does not: that the
device kernels select the intended instructions, or that anything is fast.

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
`gfx1031` is registered, the three runtime files exist, the 64 logic documents sit under
`Logic/asm_full/<schedule>/<N>CU/Equality/`, the metadata records `compiled: false`, and a
second invocation refuses to overwrite. What it does not prove: that the result compiles.

## What none of this proves

- That `rocisa` accepts any gfx10.3 instruction the generator emits (`P2` is opt-in for
  this reason; gate 0's compile is the check).
- That `non_wmma_dispatch.cpp` compiles: three `// ADAPT:` sites are version-sensitive and
  are closed out by the first real build, not by inspection.
- Performance. A VALU-only library on RDNA2 is slower than a matrix-core part by
  construction; the bootstrap tiles are plausible, not tuned.
