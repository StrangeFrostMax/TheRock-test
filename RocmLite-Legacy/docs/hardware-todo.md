# Hardware session: assess, fix, build, tune

The plan for the first session with the two cards in it. Everything in this repository that is not
an instruction count is waiting on that session, and this page is the order to do it in.

**The rule that makes it a method rather than a wish list: no phase starts until the previous one's
exit criterion is met, and nothing counts until its number is written in §6.** A tuning run that
produces no recorded number did not happen — it produced an opinion, and this project already has
more of those than it wants.

| phase | question | exit criterion |
| --- | --- | --- |
| **0 · Assess** | what is actually in the machine? | every probe in §1 recorded, for both cards, with the driver and stack versions |
| **1 · Fix** | does the code compile and produce *correct* numbers on the card? | every gate in §2 has run once, passing or with a named defect |
| **2 · Build** | is there an installable artifact a user can consume? | §3's two artifacts install and pass their smoke tests |
| **3 · Tune** | which of this repository's open arguments resolve which way? | each §4 row has a number in §6 and a verdict in the page that owns the argument |

Two cards, two very different sessions. **gfx803 (RX 580, GCN4, Polaris 20, 36 CU, wave64, 256 GB/s)**
has no stack at all — everything comes from `runtime/` built by `build-fallback-gfx803.sh`. **gfx1031
(RX 6700 XT, RDNA2, Navi 22, 40 CU, wave32, 96 MB Infinity Cache)** gets TheRock's stack plus the
patched `hipBLASLt`. Do the 6700 XT first: it has more paths to test and a working runtime to test
them under, so the 580's session starts with the host-side lessons already learned.

---

## §1 Assess — what is in the machine

Run once per card, record verbatim. `docs/pending.md` is the register of what is unrun; this section
is where its first two rows get answered.

| probe | command | record | why it is here |
| --- | --- | --- | --- |
| **kfd accepted the 580 at all** | `journalctl -k \| grep 'rejects atomics'`, `grep flags /sys/class/kfd/kfd/topology/nodes/*/io_links/*/properties`, `lspci -vvv` `DevCap2`/`DevCtl2` | present/absent, and the raw flags | this is the precondition for every other 580 probe: on a platform without PCIe atomics `amdkfd` skips the device and `rocminfo` simply will not list it. Gate 0's atomics section reports it; a missing device here is a refusal, not an absence |
| device present and named | `rocminfo` | agent name, `gfx` target, marketing name | a `gfx1031` reported as `gfx1030` changes which logic documents are legal |
| wave width as the runtime sees it | `rocminfo \| grep -i wave` | 32 or 64 | the whole kernel family is chosen by this; `rllConvWaveFromArch` refuses an unknown name rather than guessing |
| CU count | `rocminfo` | 36 (580) / 40 (6700 XT) | decides whether a kernel has enough waves in flight — the argument against the two-row wave32 kernel is exactly this number |
| LDS per CU | `rocminfo` | 64 kB on both | vets the `RLL_CONV_LDS_BUDGET` and `piWgLdsBytes` arithmetic against silicon |
| clock and power state | `rocm-smi` | current clocks, whether the card is idle-clocked | a first timing taken at idle clock is the most common wrong number in this kind of work |
| host↔device bandwidth | `rocm-bandwidth-test` | GB/s, both directions | the number every "is this bandwidth-bound" sentence assumes |
| toolchain | `hipcc --version`, `clang --version`, `dpkg -l \| grep rocm` | versions, `HSA_OVERRIDE_GFX_VERSION` if set | an override in the environment silently re-targets everything below |
| the tree's own view | `python3 tools/check_target_support.py --target gfx1031`, `... gfx803` | which TheRock artifacts exist per target | gfx803 should come back `NO-TARGET`; if it does not, the plan in `docs/sdk.md` §4a needs re-reading |

**Exit:** both cards' rows filled, including the negative result for gfx803 on each TheRock row.

---

## §2 Fix — make it correct before making it fast

Ordered by what blocks what. Each item names the check that already exists, so "does it work" is not
a judgement call.

### Both cards

| # | what | how | pass criterion |
| --- | --- | --- | --- |
| F1 | the device kernels compile under a real `hipcc` | `verify/gate0_environment.sh`, then `hipcc -c` each translation unit in `runtime/` and `compat/` | compiles with no `-Werror` failure; this has **never** happened in this repository |
| F2 | the device code is syntactically what the stub said it was | `tests/device_syntax_check.cpp` already parses it against a stub | the real compiler agrees with the stub; where it does not, the stub is the defect |
| F3 | the fallback GEMM runs and matches the host | `verify/gate1_codeobjects.sh` for 6700 XT, `build-fallback-gfx803.sh` + the same for 580 | element-for-element against the double reference in `tests/gemm_emul_check.cpp`, on the card |
| F4 | the convolution runs | `verify/gate2_conv.sh` | forward, dgrad, wgrad against the double reference; adjoint identity holds on hardware |
| F5 | the quantised matvec and tile run | build `polaris_gemv_check`'s kernels, or the library's own path | every row inside its quantisation bound **on the card**, not just on the host |

### 6700 XT only

| # | what | how | pass criterion |
| --- | --- | --- | --- |
| F6 | the patcher's edits still apply at the pin | `tools/apply_patches.py --tree <slice> --check` | `PENDING=3`, no `ANCHOR MISS`; already true against a freshly fetched slice |
| F7 | `hipBLASLt` builds with the fallback wired in | lean stack build, `-DROCBLASLT_ENABLE_ROCM_LITE_NONWMMA=ON` | library links; the dispatcher's counters show the fallback being *chosen* at least once |
| F8 | the generated logic loads | `rocblaslt-bench` against a generated solution set | no schema rejection; the rung in the solution name matches what ran |
| F8b | the epilogue gate runs | `verify/gate2_matmul_epilogue.sh` | bias/activation epilogues against the reference, on the card |
| F9 | attention's device kernel runs | the attention path in `verify/` | matches `rllAttentionRow` on the host; the two tiled kernels in `attention_tile.hpp` and `polaris_wgtile.hpp` run and agree with their host models |

### 580 only

| # | what | how | pass criterion |
| --- | --- | --- | --- |
| F10 | `librocmlite.so` builds for gfx803 without the stack | `verify/build_lean_stack.sh --target gfx803` then the standalone build | `.so` produced; no ROCm library dependency outside `libamdhip64` |
| F11 | wave64 code actually runs as wave64 | `rocminfo` + one kernel reading `__builtin_amdgcn_wavefrontsize` (a *check*, not a runtime branch) | 64, and `tools/wave_audit.py` still reports 0 fatal |
| F12 | the 2-way LDS conflict is the floor, measured | the `piLdsConflictDegree` model against a timing microbenchmark | the measured conflict cost orders the strides the way `docs/polaris-int.md`'s table does; if it does not, the table is wrong and says so |

**Exit:** every row has passed, or has a defect recorded in the page that owns it. A failed gate is a
result; a gate that was skipped is not.

---

## §3 Build — the two artifacts

| card | artifact | command | smoke test |
| --- | --- | --- | --- |
| 6700 XT | TheRock stack + patched `hipBLASLt`, logic for gfx1031 | `tools/sdk_plan.py --targets gfx1031 --write <prefix>` then the lean build | `rocblaslt-bench` on M=N=K=4096 fp16 picks a generated solution; the fallback counter moves when `ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA=1` |
| 580 | `librocmlite.so` from `runtime/` | `verify/build_lean_stack.sh --target gfx803` | one matvec and one conv through the public entry points, values checked against the host |

**Exit:** both artifacts install into a prefix that did not previously have them, and both pass their
smoke test from that prefix rather than from the build tree.

---

## §4 Tune — the measurements that decide the arguments

Every row here is an argument this repository currently makes with instruction counts. The page that
owns it is named, because the number goes back there and changes it. **The decision rule is written
before the measurement, which is the whole point**: a rule invented after the number is a
rationalisation.

### 6700 XT (gfx1031, wave32, 40 CU)

| # | measurement | metric | decision rule | owner |
| --- | --- | --- | --- | --- |
| T1 | mixed int4×int8: two `v_dot4` after widening vs eight multiplies | ns/block-dot, both paths, same data | if the widening costs more than six multiplies, `pi_dot_i4x8_i8x8_best` loses and the `_best` should say so on this card | `docs/navi22.md` #1 |
| T2 | int4-activation rung vs int8 rung, on a real model | tokens/s **and** accuracy against the fp16 reference | adopt only if the accuracy loss is inside `piNavBlockErrorBoundI4` *and* the speedup is measurable; otherwise the rung stays opt-in and the page says why | `docs/navi22.md` #2 |
| T3 | lane-strided vs contiguous block mapping | L2 sector count per row (profiler), then ns/row | the argument is about cache lines; whichever mapping issues fewer sectors per row wins, regardless of the timing noise | `docs/navi22.md` #3 |
| T4 | int8 GEMM rung `I8` vs fp16 rung `F16` | ns, same shapes, both rungs | if `I8` does not beat `F16` by more than the quantisation overhead, the int8 rung is for memory, not throughput, and the page must say which | `docs/navi22.md` #4 |
| T5 | wave32 tile 128×128×32 vs the baseline | ns, and the achieved occupancy | if `DepthU` 32 buys nothing next to occupancy, the tile profile is decoration and should be documented as such | `docs/navi22.md` #5 |
| T6 | LDS conflict cost, 32 banks, 32 lanes | ns for a known-conflict gather vs a conflict-free one | the model predicts degrees; this prices them. The price is what makes `PG_ACT_STRIDE` worth its padding | `docs/navi22.md` #6 |
| T7 | Infinity Cache | ns for a 4-bit GEMV that re-reads a matrix that fits in 96 MB, vs one that does not | if the cache absorbs the re-read, tiling decisions can ignore it; if not, they cannot. Either way the page stops hedging | `docs/navi22.md` #7 |
| T8 | two rows per wave32 vs one (both variants written) | ns/row, at row counts that do and do not fill 40 CUs | the prediction is that it loses below ~80 rows because the wave count halves; if it wins anyway, the prediction was wrong about what limits a wave | `docs/navi22.md`, "What is not" |
| T9 | HIP graph replay | eager vs replayed, per §5 of `docs/rocr.md` | if replay is not faster than the launch it replaces, graphs are a capture-safety feature and not a performance one | `docs/graphs.md` #1, `docs/graphs.md` #2, `docs/graphs.md` #3, `docs/graphs.md` #4 |

### 580 (gfx803, wave64, 36 CU, 256 GB/s)

| # | measurement | metric | decision rule | owner |
| --- | --- | --- | --- | --- |
| U1 | `pi_binary_dot_row` vs `pi_dot_i8x4` at equal bytes read | ns/row, same matrices | the binary rung reads 32× fewer bytes; if it does not win by more than the accuracy it costs, the BNN substrate is a curiosity | `docs/polaris-int.md` #1 |
| U2 | LDS bandwidth and the cost of a conflict | ns, conflict-free vs the two-way floor vs the 16-way stride | confirms or corrects the bank table in `docs/polaris-int.md`; a table that disagrees with the card is the sort of thing that must change | `docs/polaris-int.md` #2 |
| U3 | gather/scatter throughput | GB/s for the im2col gather | conv's gather is half the kernel; if it is at bandwidth, the tiling is done and only the arithmetic is left | `docs/polaris-int.md` #3 |
| U4 | fused dequant+GEMM at rung `FMA` | ns, fused vs unfused | if the fusion buys nothing, say so and stop claiming it | `docs/polaris-int.md` #4 |
| U5 | `v_sad_u8` distance | ns/row and rows/s | the retrieval path's entire claim is one instruction; if it is memory-bound, the instruction was never the story | `docs/polaris-int.md` #5 |
| U6 | 8 rows per wave vs 4 and vs 16 | ns/row for all three | `PG_ROWS = 8` is argued from a register budget that was never measured; this is the row that makes it a choice | `docs/polaris-int.md` #6 |
| U7 | the matvec's two weight layouts | ns/row, q4_0 on disk vs `I4_32` repacked | the repack costs a pass over the weights at load; it must earn that back per token | `docs/polaris-int.md` #7 |
| U8 | the workgroup tile (`polaris_wgtile.hpp`) vs the eight-row tile | ns/row for 32-row and 36-row outputs, plus achieved occupancy | the trade is 1 accumulator per lane instead of 8 against a 256-thread scheduling unit and a partial-workgroup tail. If occupancy does not rise, the tile has no reason to exist and `polaris_tile.hpp` stays the default | `docs/polaris-int.md` C, `compat/rocmlite/polaris_wgtile.hpp` |
| U9 | staged vs unstaged activations | ns/row, and LDS occupancy | staging costs a copy and a barrier per workgroup; it must repay in global reads | `docs/polaris-int.md` #2, `polaris_lds.hpp` |
| U10 | the int16 rung (`pi_dot_i16x2`) against the fp16 rung | ns/block, and accuracy | `docs/isa-inventory.md` prices it as dominated; a measurement is the only thing that could overturn that, and it would have to beat fp16 at twice the bytes | `docs/isa-inventory.md`, "Priced out" |

### Both cards, capability work the inventory ranked

These are not tunings — they are the four things `docs/isa-inventory.md` says to use next, and each
one is only worth doing if §4's numbers say the kernel around it is not already memory-bound.

| # | item | what would justify it | owner |
| --- | --- | --- | --- |
| C1 | masked SAD family (`v_msad_u8`, `v_mqsad_u32_u8`) for retrieval and K-quant scale search | U5 showing the distance path is compute-bound | `docs/isa-inventory.md` #1 |
| C2 | `v_perm_b32` in the int4→int8 widening | T1 showing the widening dominates | `docs/isa-inventory.md` #2 |
| C3 | pack-and-convert ops in the quantiser | the quantiser showing up in a profile at all | `docs/isa-inventory.md` #3 |
| C4 | `s_memrealtime` in a gate | nothing — it is how the other rows get measured, so it is the first one to write | `docs/isa-inventory.md` #4 |

---

## §5 What to do when a number contradicts this repository

The expected case, and the reason the pages are written the way they are. Three steps, in order:

1. **Record the number in §6 and in the page that owned the claim**, with the card, the stack
   version, the clocks, and the shape. A number without its conditions is not evidence.
2. **Change the claim, not the measurement.** If U8 shows the workgroup tile losing, the header's
   argument for it loses with it, and the tile becomes a documented dead end — the way the int16
   weight format already is after `docs/isa-inventory.md` priced it.
3. **Leave the correction visible.** `docs/isa-inventory.md` records two false claims it found;
   `docs/navi22.md` keeps the sentence it disproved, quoted, with the arithmetic under it. That is
   the house style, and it applies to this page too.

---

## §6 The record

Fill this in during the session. One row per completed measurement; `—` in a number column means the
run did not produce one, which is itself worth knowing.

| date | card | item | shape / conditions | number | verdict | where it changed |
| --- | --- | --- | --- | --- | --- | --- |
| | 6700 XT | §1 probes | | | | |
| | 580 | §1 probes | | | | |
| | | | | | | |

---

## What this page is not

It is not a schedule: it has no dates and no owners, because it is written by the repository for
whoever runs the session. It does not include the *results* — those go in §6 and in the pages that
own each argument. And it does not promise that everything here will pass: the likeliest outcome of a
first hardware session is that F1 and F3 find defects, which is what they are for.

`docs/pending.md` is the machine-generated half of this picture: every check that skips here, plus the
conditional items in §4 quoted from their own pages. This document is the human half — the order, the
grouping by card, and the decision rules written before the numbers exist.
