# Six-way audit, reconciliation, and what changed

This is an implementation-integrity audit of RocmLite-Legacy — code, wiring, tests and claims —
run as **six independent passes**, each with its own question, followed by a **debate** where the
passes disagreed. It follows the `goli-mat-de` audit matrix: findings carry FACT / HYPOTHESIS /
RESULT / CONCLUSION, each is tied to a file and a live path, and anything not executed says so.

The motivating suspicion was correct: **some of the shims and one of the kernels were not just
weak, they were wrong.** Two defects would have produced silently incorrect results, one would
not have compiled, and one capability claim disabled a feature the card actually has.

- Revision audited: `main` @ `30947b8` (PR #4), plus the fixes described in §6 on this branch.
- Environment: Python 3.11, g++ 12, git, no `hipcc`, no cmake, no GPU, no ROCm.
- Not audited: anything requiring the GPU (kernel execution, throughput, numerics on device),
  and the TheRock CMake build itself.

---

## 1. The six passes

| # | lens | question | verdict |
| --- | --- | --- | --- |
| A | **ISA / RDNA2** | Does the code use the instructions it claims, on the architecture it claims? | **FAIL** — one builtin does not exist, pairing is on the wrong axis |
| B | **Wiring / dispatch** | Does the code that exists actually get selected and called? | **FAIL** — the fp16 kernel was never launched; tier-B GPUs rejected |
| C | **Shim integrity** | Are the fallbacks honest about what they are? | **FAIL** — the WMMA shim's signature matched nothing, fp8 encoder unusable |
| D | **Build / packaging** | Does the artifact do what the docs say it does? | **PASS with 2 defects** — token leaked into the manifest |
| E | **Tests / claims** | Do the tests test the target, and are claims bounded by evidence? | **SUSPECT** — no guard against invented builtins; two capability claims wrong |
| F | **Product / scope** | Is the "ROCm replacement" story true end to end? | **PARTIAL** — fp8 and int8 routes documented ahead of implementation |

Coverage ledger (abridged; status is about *inspection*, not behaviour):

| unit | inspected | executed | status |
| --- | --- | --- | --- |
| `runtime/non_wmma_fallback.hpp` (469 lines) | full | — | FAIL (A1, A2) |
| `runtime/non_wmma_dispatch.cpp` (≈390 lines) | full | — | FAIL (B1, B2, B3) |
| `compat/rocmlite/{limits,numeric,sparse24,wmma}.hpp` | full | numeric + sparse24 + wmma host mode | FAIL (C1, C2, C3, A3) |
| `tools/*.py` (9 tools) | full | most, by the test suite | PASS |
| `dist/` bundle | full | full, by rebuild | PASS (D2 fixed) |
| docs (`README`, `sdk.md`, `rocmLite-10.4.md`, `gates.md`) | full | — | PARTIAL (F1, F2) |
| TheRock CMake build, hipcc compile, GPU run | — | — | **NOT RUN / BLOCKED** |

---

## 2. Findings

Priority is severity; confidence is separate. Every "fix" below is on this branch.

### F01 — the fp16 dot2 path cannot compile · **P0** · confidence: high

- **FACT.** `runtime/non_wmma_fallback.hpp` called `__builtin_amdgcn_fdot2_f32_f16(...)`.
  clang's AMDGPU builtin table defines `__builtin_amdgcn_fdot2` (feature `dot10-insts`),
  `__builtin_amdgcn_fdot2_f16_f16` / `_bf16_bf16` (`dot9-insts`), and
  `__builtin_amdgcn_fdot2_f32_bf16` (`dot12-insts`). There is no `_f32_f16` spelling.
- **CONCLUSION.** `RLL_ENABLE_DOT2` was dead on arrival: enabling it is a compile error, not a
  slow path. The claim "packed fp16 path available behind a macro" was false.
- **FIX.** Use `__builtin_amdgcn_fdot2(half2, half2, float, clamp)` behind
  `__has_builtin(__builtin_amdgcn_fdot2)`, with a two-FMA fallback so the same source compiles
  for gfx803 and gfx1031 from one fat binary. A static test now rejects any
  `__builtin_amdgcn_*` name that is not in a verified table.

### F02 — the dot2 kernel summed the wrong operands · **P0** · confidence: high

- **FACT.** B was staged row-major and read as
  `*reinterpret_cast<const __half2*>(&sB[k][tx * TN + n])`, i.e. the pair
  `(B[k][c], B[k][c+1])` — adjacent **columns**. A dot2 needs two adjacent **K** values,
  `(B[k][c], B[k+1][c])`. For odd `n` the address is also only 2-byte aligned, which is an
  illegal LDS access for a 32-bit load.
- **RESULT.** A model of the two variants (`tests/kernel_model_check.cpp`) shows the shipped
  pairing misses the reference GEMM by orders of magnitude, while the corrected one matches to
  <1e-4. The mutation check is part of the suite: if someone reintroduces the bug, the test
  that "passes" now must fail.
- **FIX.** Stage B transposed (`sBt[col][k] = B[k][col]`), pair both operands along K, keep the
  padded K stride even. Static tests pin the pairing axis and the alignment invariant.

### F03 — our own capability claims were wrong, and cost a real feature · **P1** · confidence: high

- **FACT (evidence).** LLVM `GCNFeatures.td`: `FeatureISAVersion10_3_0` — the feature set
  gfx1030 **and** gfx1031 use — enables `Dot1, Dot2, Dot5, Dot6, Dot7, Dot10`.
  `VOP3PInstructions.td` gates `V_DOT2_F32_F16` on `HasDot10Insts`, `V_DOT4_U32_U8` on
  `HasDot7Insts`, and signed `V_DOT4_I32_I8` on `HasSignedDotInsts` (`Dot1 || Dot8`).
  gfx906 (`9_0_6`) enables `Dot1, Dot2, Dot7, Dot10`; gfx900 (`9_0_0`) has none of them.
- **CONCLUSION.** RDNA2 **has** fp16 dot2 and int dot4. `arch_caps.py` said "unverified" and
  `limits.hpp` said native = 0, which switched off instructions the card implements — the exact
  opposite of "use all of RDNA2". bf16 dot2 (Dot9) genuinely is absent, and that distinction
  survives the correction.
- **FIX.** `dot2_f16 = "yes"`, `dot4_i8 = True` for gfx1030/gfx1031; evidence and the
  Dot9 caveat recorded in the data and in `limits.hpp`. RDNA1 stays `unverified` because its
  ISA revision was not in the table that was fetched — an honest gap, not a guess.

### F04 — the fallback refused the very GPUs this project added · **P1** · confidence: high

- **FACT.** `deviceIsLegacyValuTarget()` whitelisted `gfx1031/gfx1030/gfx1032/gfx803`. gfx906,
  gfx900, gfx90c — tier B, with 64 logic documents generated for them — were rejected with
  "not a legacy VALU target".
- **FIX.** A `ValuArch` classifier covering gfx803 / 900 / 902 / 90c / 906 / 101x / 103x, used by
  both the gate and the kernel selection.

### F05 — the packed kernel was never launched · **P1** · confidence: high

- **FACT.** `launchTyped` only ever launched `gemmEpilogueKernel<...>`; `gemmEpilogueKernelH`
  had no call site. The fp16 path existed as source and nothing else.
- **FIX.** fp16 inputs on a dot2-capable arch launch the packed kernel; the choice is made from
  the device's own `gcnArchName`, per device.

### F06 — device 0 was assumed · **P2** · confidence: high

- **FACT.** `hipGetDeviceProperties(&props, 0)` and a single static cache meant a handle on
  device 1 was classified by asking about device 0.
- **FIX.** `hipGetDevice()` then a per-index cache.

### F07 — the WMMA shim was not usable as a shim · **P1** · confidence: high

- **FACT.** rocWMMA's signature is
  `fragment<matrix_a, M, N, K, T, layout>`; the shim declared `fragment<kind, T, AccumT>`.
  Neither the template arguments nor the enumerator names matched, so **no existing rocWMMA
  code could compile against it** — the "source-shaped compatibility" claim was unsupported.
- **FIX.** Unscoped `fragment_type` / `layout_t` enumerators and the rocWMMA-shaped template,
  with `static_assert` on the only implemented shape (16x16x16). The host-mode test now uses the
  rocWMMA-style declaration, so the claim is exercised, not asserted.

### F08 — the fp8 encoder was a 127-iteration scan per element · **P2** · confidence: high

- **FACT.** `float_to_fp8_e4m3`/`_e5m2` searched every finite codepoint per value. Correct, and
  unusable in a kernel: 127 iterations and a branch per element.
- **FIX.** O(1) decompose-round-recompose with `nearbyintf` (RNE). The old scan is retained in
  the test as an oracle: all 127 round-trips, every midpoint, and 20 000 random values agree
  exactly (`1178` checks).

### F09 — 2:4 decompression trusted its metadata · **P2** · confidence: high

- **FACT.** `sparse24_decompress`/`_dot` did not check that each mask has exactly two bits.
  A corrupt or hostile mask with three bits consumes more packed values than exist — an
  out-of-bounds read. `compress` validated; `decompress` did not.
- **FIX.** Both now validate and return `false`; tests cover 3-of-4, 0-of-4 and a valid but
  differently-positioned 2-of-4 mask (no false rejection).

### F10 — a dead LDS helper whose arithmetic was wrong for fp16 · **P3** · confidence: high

- **FACT.** `sharedMemBytesForTile` had no caller and computed `sizeof(float)` with the fp32 pad,
  so for the fp16 kernel (pad +2 halves) it was wrong. Declared in the header, defined in the
  cpp, never used.
- **FIX.** Removed from both. A test asserts it stays gone.

### F11 — the fp8 "route" is codecs, not a GEMM · **P2** · confidence: high

- **FACT.** `docs/sdk.md` listed fp8 as an emulated *feature route*. What exists is
  `numeric.hpp` (codecs + per-tensor scaling policy). No conversion is hooked into hipBLASLt's
  datatype dispatch, so an fp8 GEMM cannot run end to end.
- **CONCLUSION.** The doc claimed more than the code delivered. **FIX.** The matrix now says
  "codecs + scaling implemented; GEMM wiring NOT implemented", with the hook point named.
  Implementing it is a separate patch (hipBLASLt dtype dispatch is upstream code).

### F12 — int8 dp4a: the ISA has it, no kernel does · **P2** · confidence: high

- **FACT.** RDNA2 has `v_dot4_u32_u8` (Dot7) and signed dot4 (Dot1). `limits.hpp` said "RDNA2
  has no v_dot4; dp4a must be synthesised", and no int8 kernel exists.
- **CONCLUSION.** Both halves were wrong: the hardware has it, and the software never used it.
  **FIX.** Capability corrected; the documentation now separates "ISA has it" from "kernel
  written", and an `udot4` GEMM is on the follow-up list rather than described as done.

### F13 — the installed SDK manifest kept a build-time token · **P3** · confidence: high

- **FACT.** `build_rocmlite.sh` substituted `@PREFIX@` in `rocmlite-env.sh` but copied
  `rocmlite-sdk.json` verbatim, so an installed prefix reported `"prefix": "@PREFIX@"`.
- **FIX.** The runner substitutes it too; the dist test asserts no token survives.

**F12 closed on this branch:** the int8 route now runs `v_dot4_i32_i8` / `v_dot4_u32_u8` through
`gemmEpilogueKernelI8`, with `K % 4 == 0` and integer alpha/beta restrictions enforced by the
dispatcher rather than assumed, and the scalar fallback (`runtime/dot_scalar.hpp`) compiled by the
CPU model so the shipped code is what the test exercises. The INT4 route (`v_dot8_*`) is
implemented as helpers with its zero-padding contract tested, but has no kernel yet; see
`docs/isa-dot-matrix.md` for the claim-by-claim source check.

### F14 — nothing stopped the next invented builtin · **P2** · confidence: high

- **FACT.** F01 was found by reading, not by a test; the suite would have passed with the
  impossible builtin in place.
- **FIX.** `tests/test_kernel_static.py` fails on any `__builtin_amdgcn_*` outside a verified
  table (with the feature that gates it), and strips comments so prose may still name the bad
  spelling while explaining it.

### F16 — the packed loads depended on luck for alignment · **P1** · confidence: high

- **FACT.** `__shared__ __half sA[...]` and `__shared__ signed char sA[...]` only guarantee the
  natural alignment of their element type — 2 bytes and 1 byte. The kernels then do 4-byte
  `half2` and dword loads out of them. An even/4-multiple padded stride guarantees every *row
  start* is aligned relative to the base, but says nothing about the base itself: whether the
  load was legal depended on the compiler's placement choice, which is not a contract.
- **CONCLUSION.** This survived the previous pass because the review checked the stride and not
  the base. It is the same class of bug as F02's alignment half, one level further out.
- **FIX.** `__align__(16)` on all four shared tile declarations, and a static test that fails if
  the qualifier disappears. The stride assertions stay — both are needed.

### F15 — two claims contradicted each other · **P3** · confidence: high

- **FACT.** `docs/rocmLite-10.4.md` described "dot2 unverified / opt-in" while `arch_caps.py`
  said the same thing for a different reason, and `sdk_plan.py` then derived "emulated".
- **FIX.** One source of truth (`arch_caps.py`), tests asserting the routes, docs regenerated.

---

## 3. The debate

The passes disagreed in four places. Each is recorded with the arguments that were actually in
conflict, because the resolution is a decision, not a fact.

### Debate 1 — Was the dot2 kernel worth repairing, or should it be deleted?

- *Against repair:* it never ran, it cannot be compiled here, and the fp32 kernel is correct on
  every target. Deleting it removes an untested code path.
- *For repair:* the fp16 GEMM is the main inference case; the generic kernel converts every
  operand to fp32 and wastes the packed-math rate the architecture has. Deleting would make
  "use all of RDNA2" untrue by construction.
- **Resolved: repair.** With one change of substance: the kernel no longer depends on a
  compile-time macro. `rllFdot2` degrades to two FMAs when the builtin is unavailable, so the
  file compiles on every target and the *dispatcher* decides, per device, whether the packed
  kernel is used. That also made the "which arch has dot2" question explicit and testable.

### Debate 2 — Should `P2` (Tensile's dot2 allowlist) become default-on?

- *For default-on:* F03 proves ISA 10.3.0 has Dot10, so admitting gfx1031 is correct; leaving it
  opt-in keeps a feature off for no reason.
- *Against:* the allowlist changes **generated assembly** inside Tensile, which is a different
  claim from "the instruction exists". TensileLite's assembler path for 10.3.1 has no CI in this
  tree, and a rejected instruction aborts library creation at build time.
- **Resolved: keep it opt-in, and fix the rationale.** Evidence now says the instruction exists,
  so the patch is no longer "speculative"; it is "correct but unexercised in this tree". The
  runtime path does not depend on it — the dispatcher's kernel selection does the work.

### Debate 3 — Is the WMMA shim defensible at all?

- *Against any shim:* it cannot be as good as a VALU rocWMMA backend, fragments hold whole tiles
  (register pressure), and a shim that silently differs from the real API is worse than nothing.
- *For a corrected shim:* the alternative for a user is no rocWMMA at all. The failure mode of a
  shim is only dangerous when its signature *looks* compatible and is not — which was F07.
- **Resolved: keep it, honest and signature-correct.** It now matches rocWMMA's template shape,
  refuses other tile shapes at compile time, and states the register cost in the header instead
  of in a footnote. It is not routed through any internal path: the hipBLASLt fallback and the
  numeric layer stand on their own.

### Debate 4 — Do the fp8/int8 claims get implemented now or demoted?

- *For implementing now:* the user asked for the features to be present.
- *Against:* fp8 GEMM needs a hook in hipBLASLt's datatype dispatch (upstream code, not ours),
  and an `udot4` kernel needs its own correctness work; doing either hastily is how the first
  wrong kernel happened.
- **Resolved: demote the claims, implement the codecs.** `numeric.hpp` is finished and verified;
  the matrix says plainly what is not wired. Follow-ups are listed in §5 rather than described
  as done.

---

## 4. What was executed, and what was not

Executed in this environment (g++ 12, `-std=c++17 -O2 -Wall -Wextra -Werror`):

| suite | checks | result |
| --- | --- | --- |
| `tests/numeric_check.cpp` (fp8, bf16, df64, 2:4) | 1178 | PASS |
| `tests/wmma_check.cpp` (rocWMMA-shaped tile algorithm, host mode) | 8 | PASS |
| `tests/kernel_model_check.cpp` (staging/pairing + mutation checks) | 28 | PASS |
| `tests/run_tests.sh` (all offline suites) | 125 tests | PASS |

**Not run, and not claimed:** the hipBLASLt kernel has never been through `hipcc`; no GEMM has
executed on a GPU; no throughput number exists; `dist/` was rebuilt and its self-check passed,
but that verifies a source transformation, not behaviour. The kernel fixes are *reasoned and
modelled*, not *observed*: gate 1 on the 6700 XT remains the only thing that can close them.

---

## 5. Residual risks and follow-ups (not created as issues)

1. **The packed kernel is unbuilt.** Highest residual risk: it is now correct by construction and
   by model, but a compile error or a bad `launch_bounds` would only appear under hipcc.
2. **`v_dot4_u32_u8` not exercised.** The ISA has it, the capability model now says so, and no
   kernel uses it. An int8 GEMM with `__builtin_amdgcn_udot4` is the natural next kernel.
3. **fp8 GEMM unwired** — needs a hook in hipBLASLt's datatype dispatch (upstream file).
4. **RDNA1 (gfx1010) dot2 unverified** — the ISA revision was not in the fetched table.
5. **MIOpen on gfx1031** builds by the target table, but its kernel DB quality on Navi 22 is
   unmeasured.
6. **Performance is untouched**: no tuning, no packed intrinsics in the shim, no double
   buffering. As agreed, that comes after correctness.

No issues, tickets or reminders were created from this list — that needs explicit authorisation
and a destination.
