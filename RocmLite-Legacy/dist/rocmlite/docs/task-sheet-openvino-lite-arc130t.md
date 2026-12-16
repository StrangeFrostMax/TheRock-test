# Task sheet: OpenVINO-lite for Arc 130T (Core Ultra 5 225H)

**What this is.** A work order — written to be pasted as a prompt — for making a **lite OpenVINO**
that runs on one laptop: Intel Core Ultra 5 225H, Arc 130T graphics, integrated AI Boost NPU.
"Lite" in the sense the name implies: one pinned OpenVINO tag, built from that tag's own source,
carrying only the pieces these three devices need, with **every shipped file accounted for** —
because the OpenVINO SDK, like every modern vendor SDK, is part source and part prebuilt binary,
and the difference decides what you can change, what you can only pin, and what you can only
measure.

**Nothing from ROCm, HIP, MIOpen, or any other repository is used, ported, or required here.** Not a
kernel, not a header, not a doctrine about wavefronts. What transfers is a habit of evidence: a claim
carries a tag, every guard has a mutation, and a skipped case is a failure (§7, §5).

**How to use it.** Paste the whole document as a prompt, then work the tasks in order. It assumes an
implementer (human or agent) with no memory of the conversation that produced it: every fact it needs
is either in it or is a command it tells you to run. Anything marked `[probe]` is the *question* —
the answer comes from the machine or the pinned tag, never from this page.

---

## §0 What "lite" means here, and what it does not

Three readings of "OpenVINO-lite". Pick one **in writing**, in `docs/scope.md`, before L1 — because
reading 3 is a different project and starting it by accident is the main risk of this sheet.

| reading | what you build | cost | this sheet |
| --- | --- | --- | --- |
| **1. Pruned SDK** *(default)* | the pinned tag, built from source with plugins/frontends trimmed to CPU + GPU + NPU, everything Intel ships that you cannot rebuild inventoried and pinned | days | L0–L9 below |
| **2. Wrapped SDK** | the stock wheel, plus a thin layer: model cache policy, knob control, and custom kernels around the graph | hours | L7, L8, L9 only |
| **3. Re-implemented runtime** | your own loader that reads OpenVINO IR and dispatches to Level Zero yourself | months, and the NPU is closed to you | **not this sheet**; L0–L1 are still its first two tasks |

The default is reading 1, because it is the only reading where "lite" is a measurable property: after
L6 you can say how many files, how many megabytes, and how many shared libraries at load, before and
after — and those are facts, not adjectives.

**Out of scope, deliberately:** training, model conversion for frameworks you do not use, multi-node,
and any performance tuning before L6's prune has a passing test list. Each is a named non-goal so the
project cannot grow sideways.

---

## §1 The machine

### §1.1 What the vendor says

| fact | value | tag |
| --- | --- | --- |
| CPU | Core Ultra 5 225H, Arrow Lake-H; 4 P-core (Lion Cove) + 8 E-core (Skymont) + 2 LP E-core; 14 threads, no SMT; 28 W base / 115 W turbo | `[vendor-spec]` |
| ISA | AVX2 + AVX-VNNI + Deep Learning Boost; **no AVX-512** | `[vendor-spec]` |
| Memory | dual-channel DDR5-6400 or LPDDR5X-8400, **≈102–134 GB/s**, shared with the GPU | `[vendor-spec]` |
| iGPU | **Arc 130T**, Xe-LPG+: 7 Xe cores, 112 EUs, 896 shaders, ≤2.2 GHz, XMX matrix engines, ~3.9 TFLOPS FP32 / ~7.9 FP16 / 63 TOPS INT8 | `[vendor-spec]` |
| NPU | **Intel AI Boost, NPU 3720, PCI `0xAD1D`**, 13 TOPS INT8, executes precompiled models over Level Zero | `[vendor-spec]` |
| OpenVINO support | **2025.0** is the first release listing Core Ultra 200H as fully supported; the NPU plugin needs the platform's Level Zero driver and does not run parts of a graph on the CPU by itself | `[vendor-spec]` |
| power | one package, one budget: sustained GPU or NPU work competes with the CPU for the same watts | `[vendor-spec]` |

Two consequences before any code exists. First, this machine is **bandwidth-bound before it is
compute-bound** — ≈134 GB/s against 63 TOPS is a ratio of about 2 bytes per int8 operation for any
workload that streams weights. Second, the NPU is rated **3.5× below the GPU** on int8 — so "the NPU
is the AI part" is a hypothesis to be tested in L5, not a design.

### §1.2 Pin these on the machine first (L0)

Record verbatim; where the machine disagrees with §1.1, the machine wins and §1.1 gets corrected.

```bash
lscpu | egrep 'Model name|Thread|Core|MHz|Flags'          # expect avx2, avx_vnni, no avx512
lspci -nn | egrep -i 'vga|display|3d|npu'                  # Arc 130T, and 0xAD1D or its absence
ls /dev/dri                                                # renderD* is what Level Zero needs
lsmod | egrep -i 'intel_vpu|xe|i915|mei'                   # the NPU's kernel module, by name
sycl-ls                                                   # oneAPI devices, drivers, sub-group sizes
python3 -c "import openvino as ov; c=ov.Core(); print(ov.__version__); print(c.available_devices)"
python3 -c "import openvino as ov; print(ov.get_properties('GPU').keys() if hasattr(ov,'get_properties') else 'n/a')"
```

---

## §2 The SDK as it ships: source, third-party, blob, driver

This is the heart of the project, and the reason a "lite" OpenVINO is a different exercise from a
"lite" ROCm. Four categories, and the discipline is to put **every file** into exactly one.

| category | what it means | examples (verify against your tag — `[probe]`) | you may |
| --- | --- | --- | --- |
| **S** — source in the tag | the tag builds it from its own tree | core runtime; CPU plugin (oneDNN is vendored); GPU plugin; NPU plugin's *wrapper*; IR/ONNX frontends; AUTO / HETERO / BATCH meta-plugins; Python bindings | **change, trim, rebuild** |
| **T** — third-party, needed at build time | external packages the source links against | Intel Graphics Compiler; Level Zero loader + headers; OpenCL ICD loader; TBB (or use `THREADING=SEQ`); CMake ≥ tag's minimum | **pin, record version, never patch** |
| **B** — shipped blob, no public source for this purpose | a binary whose job you cannot redo | the NPU compiler component (which of *driver-side* and *plugin-side* you have is exactly what L5 must determine); firmware | **pin, hash, and write down that it is not yours** |
| **D** — driver / kernel | below the SDK | the NPU kernel module, the GPU's DRM driver, the L0 driver | **never touch**; record version, because it changes results |

The single most useful thing this project produces is the table that says, per file, which of S/T/B/D
it is. It answers, without argument, every later question of the form "can we make this smaller?" —
because if it is B or D, the answer is no, and if it is S, the answer is "how much does it cost to
keep?"

---

## §3 The tasks

Sequence rule: **a task does not start until the previous task's acceptance test passes**, and every
acceptance test is a program, not a paragraph. Every task also names its **mutation** — the
deliberate break that shows the check is load-bearing.

### L0 · The machine, pinned
Record §1.2 verbatim into `env/pinned.md`, with date, kernel version, driver versions, OpenVINO
version, and oneAPI version if present.
**Accept:** the file exists and contains every command's output; a script `tools/check_env.py` fails
if any of the eight keys is missing or stale.
**Mutation:** delete the NPU driver line — `check_env.py` must fail, naming it.
**Trap:** a fresh laptop may have no NPU module loaded, or a preview driver. That is a `[probe]`
result: write `[blocked: no /dev/accel, module absent]` and carry on to L1. **Do not install a
random driver mid-session** — an unpinned driver makes every later number uncomparable.

### L1 · Inventory the SDK you already have
Before building anything, account for the install you are holding: recursively list the `openvino`
package directory (and/or the system install), and for each file record path, size, sha256, ELF-ness,
and whether the pinned tag contains a source target for it.
**Accept:** `docs/provenance.md` with one row per file, and `tools/inventory.py --check` that fails
when a file on disk has no row. Column "category" must be S/T/B/D (§2) and every B and D row must
name how its version is pinned.
**Mutation:** drop a row for any `.so` — the check fails.
**Trap:** counting the wheel's bundled TBB or the frontends as "the runtime". They are separate
decisions; mixing them is how a "lite" build stays enormous.

### L2 · Pin the tag, and read its build surface
Choose one OpenVINO tag (a release, not a branch; record the commit). Extract the **actual** option
list — do not trust any list, including this one:
```bash
grep -rn "option(ENABLE_\|ov_option(ENABLE_" <tag>/cmake <tag>/src --include=CMakeLists.txt | sort -u
git -C <tag> submodule status | tee env/submodules.txt
```
**Accept:** `docs/options.md` generated from the tag, plus `tools/check_sheet.py` that greps this
document's option names against `docs/options.md` and **fails on any name the tag does not define**.
That checker is the sheet's own mutation: if this page names a flag that does not exist, the page is
wrong and the checker says so before you lose an afternoon.
**Mutation:** add a plausible-looking option this page invented (for instance disabling a frontend
that the tag always builds) to `docs/options.md` and run `tools/check_sheet.py` — it must reject the
name. If it does not, the checker is reading its own copy of the list instead of the tag's.
**Trap:** `[probe]` — option names drift between releases (`ENABLE_INTEL_NPU`, the GPU backend
switch, the threading model). A name copied from a blog post is the single most common way a
from-source build dies.

### L3 · Minimal build: CPU only
Build from the pinned tag with everything off except the core, the IR frontend, the CPU plugin, and
the Python bindings. Record the exact `cmake` line in `docs/build.md` — not a description of it.
**Accept:** installs; `available_devices == ["CPU"]`; one IR runs; `tests/test_lite_runtime.py`
passes; the loaded-library list (`LD_DEBUG=files` or `strace -e openat`) is captured as the
**baseline** the later prunes are measured against.
**Mutation:** turn one required plugin off in the same line — configure must fail rather than
silently produce a runtime that cannot load a model.
**Trap:** the first build is the slow one; record its wall time and the toolchain versions in
`env/pinned.md`, because "it takes 40 minutes" is a fact people will need and nobody writes down.

### L4 · Add the GPU plugin (Arc 130T)
Enable the GPU plugin. This is where the **T** category first bites: the plugin needs IGC and a Level
Zero/OpenCL stack at build time.
**Accept:** `available_devices` contains `GPU`; a model's outputs match the CPU plugin within a stated
tolerance **and** the custom-vs-parent comparison is a bounded numeric test, not a visual check;
IGC and L0 versions in `env/pinned.md`; first `compile_model` time recorded separately from inference.
**Mutation:** build against a mismatched IGC version — the configure or load must fail loudly; record
the failure text, because that string is what the next person will search for.
**Trap:** `[probe]` — which backend the GPU plugin uses in your tag (OpenCL vs a Level Zero path) is
a CMake question, and it decides whether your custom kernel is written in OpenCL C or SYCL (§L8).
Read the tag's GPU plugin CMake and record the answer.

### L5 · Add the NPU plugin, and settle what is closed
Enable the NPU plugin. Then answer, with evidence, the question §2 leaves open: **is the compiler
inside the plugin, or does the driver compile?** Find the setting in the tag's NPU plugin headers, and
record which side ran.
**Accept:** either `available_devices` lists `NPU` and a static-shape model compiles and infers, **or**
a `[blocked: …]` row naming the query that failed and its output. Both are acceptable results; a blank
is not. Compile time is recorded separately from steady-state inference. `env/pinned.md` gains the NPU
driver version and the compiler's provenance (S or B).
**Mutation:** feed the NPU a model with a dynamic shape — the failure must be explicit and recorded
verbatim, because that error text is the most useful line in the whole document.
**Trap:** first compile of a real graph takes minutes and is not inference. Another: with the NPU
plugin, host-side pre/post-processing is *your* code, so a timing loop that includes it measures you.

### L6 · Prune, and prove the prune is free
Peel the build back to the three devices: drop frontends you do not feed, meta-plugins you do not use,
samples, tests, and any plugin whose device is absent. Options, `[probe]` by name: `ENABLE_SAMPLES`, `ENABLE_TESTS`, `ENABLE_FUNCTIONAL_TESTS`, `ENABLE_PYTHON`, the
per-frontend `ENABLE_OV_*_FRONTEND` switches, the per-device `ENABLE_INTEL_*` switches, `ENABLE_LTO`,
and the threading choice (`THREADING=SEQ` removes the TBB dependency entirely — at a cost you must
measure, not assume).
**Accept:** a before/after table with **file count**, **install size**, **number of shared libraries
loaded at first inference**, **cold start to first result**, and **the same test ids passing on both
builds** — same ids, zero skips.
**Mutation:** in the pruned build, load a model needing a dropped frontend; it must fail with a
message naming the frontend. A prune that fails silently is a bug you are shipping.
**Trap:** size is not the only budget. A `THREADING=SEQ` build is smaller and slower; a stripped build
loses nothing at runtime and everything in a stack trace. Record both sides; do not trade one for the
other without writing down which you preferred and why.

### L7 · The knob matrix — one factor at a time
For one representative model, vary exactly one knob per run: performance hint (latency vs throughput),
number of streams/requests, inference precision hint, model cache directory, and — on this laptop
specifically — **the GPU power/throttle hint**, because 28 W base and a shared package budget mean the
fastest configuration can be the one that thermally settles worst.
**Accept:** a table with one row per run, each row carrying device, driver, SDK version, model, batch,
warm-up count, N, median and IQR, and the roofline check of §9; plus `tools/check_knobs.py` that fails
if a row is missing a condition.
**Mutation:** set a knob to a value the tag does not accept — it must throw, and the exception text
must be recorded. That is how you learn the accepted values instead of guessing them.
**Trap:** caching. `CACHE_DIR` turns a slow first inference into a fast one and will otherwise be
reported as an optimisation of the *kernel*.

### L8 · The extension path, chosen by evidence
Sooner or later a model needs an operation the plugins do not have. Find the **sanctioned** hook in
your tag — not the one a blog describes:
```bash
grep -rn "custom_op\|CustomOp\|evaluate(" <tag>/src/core/include <tag>/src/plugins/*/include | head -40
grep -rln "op/extension" <tag>/src --include=*.hpp | head
```
Then pick, with a written reason:
1. an `ov::Op` with `evaluate()` — always runnable on the host, and on other devices only where a
   plugin supports it or the graph is split (`HETERO`), and the split costs copies;
2. a kernel inside the GPU plugin, **if** the tag exposes a public hook for it (`[probe]`: read the
   plugin's own headers; if there is none, say so — "the plugin has no public custom-kernel API in this
   tag" is a finding, and inventing one is a fork);
3. a SYCL kernel run *around* the graph: graph in, tensor out, kernel, tensor back in.
**Accept:** parity against a double-precision host reference for the custom operation alone; a
measured boundary cost (device→host→device bytes and microseconds) for path 3; and a one-paragraph
verdict naming the path chosen and the number that decided it.
**Mutation:** make the custom op return a deliberately wrong value — the parity test must fail. If it
passes, your test is comparing the op against itself.
**Trap:** an `ov::Op` with a host `evaluate()` lets a graph compile on the GPU and then run that node
on the CPU with a copy on either side. It is correct, it is slow, and it will look like the GPU is
slow. Measure the copies.

### L9 · Verdicts, and only now numbers
Write `docs/verdicts.md`: one row per (device, model, shape) with the configuration, the tags from §7,
and a decision — *keep / low-power tier / reject* — for each of CPU, GPU, NPU.
**Accept:** every row carries a tag and its conditions; `tools/check_verdicts.py` rejects a row with a
number and no conditions.
**Mutation:** delete a conditions cell — the checker fails.
**Trap:** comparing devices measured at different clock states, on AC vs battery, or with different
cache warmth. Pin those three in every row or the table is fiction.

---

## §4 The lite budget (empty until L6 fills it)

| measure | stock install | L3 (CPU only) | L4 (+GPU) | L6 (pruned) | how it is taken |
| --- | --- | --- | --- | --- | --- |
| files under the install prefix | — | — | — | — | `find … -type f | wc -l` |
| install size | — | — | — | — | `du -sb` |
| shared libraries loaded at first inference | — | — | — | — | `LD_DEBUG=files`, counted |
| cold start to first result (s) | — | — | — | — | timer around load+compile+infer |
| cold `compile_model` (s), cache empty | — | — | — | — | timer, cache cleared between runs |
| warm `compile_model` (s), cache full | — | — | — | — | same, cache dir intact |
| devices available | — | — | — | — | `Core().available_devices` |

Every cell is `—` on purpose. A budget with numbers invented before the measurement is worse than no
budget: it gets quoted.

---

## §5 The checks

| check | proves | does not prove | runs |
| --- | --- | --- | --- |
| `tools/check_env.py` | the machine record is complete | that it is current | host |
| `tools/inventory.py --check` | every installed file is classified S/T/B/D | that the classification is right | host |
| `tools/check_sheet.py` | this document's option names exist in the tag | that the chosen options are the right ones | host, needs the tag |
| `tests/test_lite_runtime.py` | the build loads, lists the expected devices, and runs a model | anything about speed | host + devices |
| `tools/check_knobs.py` | every measurement row carries its conditions | that the conditions were the same | host, over the results |
| `tools/check_verdicts.py` | every verdict row is tagged and conditioned | that the verdict is honest | host |
| `tests/test_provenance.py` | no `B`/`D` file is described as rebuilt | — | host |

---

## §6 Report format and evidence tags

Every factual sentence you produce ends with one tag:

| tag | means |
| --- | --- |
| `[host-run]` | produced by a program on this machine's CPU, command named |
| `[device-run]` | produced on the GPU or NPU, with device, driver, SDK, model, shape, N named |
| `[vendor-spec]` | from Intel's or OpenVINO's published documentation, quoted |
| `[probe]` | a question this project intends to answer by running something, stated as a question |
| `[repo-fact]` | read out of the pinned tag or the install in front of you, path given |
| `[argued]` | reasoning, prediction, or design choice not yet measured |

No tag means `[argued]`. A `[device-run]` line missing its conditions is downgraded by
`tools/check_knobs.py`. **Deliver, in order:** `env/pinned.md`; `docs/provenance.md`;
`docs/options.md`; the budget table; `docs/verdicts.md`; and a one-page "what did not work", which is
the page the next person reads first.

---

## §7 Guardrails

1. **Do not modify a `T` (third-party) package** to make the build go. Pin it, or change the build.
2. **Do not describe a `B` (blob) or `D` (driver) as yours**, rebuilt, patched, or understood. Write
   down its hash and its version and stop there.
3. **Do not name a CMake option this sheet gave you without checking the tag defines it** (L2's
   checker exists precisely because this page may be wrong).
4. **Do not assume the NPU exists**, is enabled, or is faster. It is a `[probe]` until `available_devices`
   says otherwise, and even then it is only as good as L5's numbers.
5. **Do not compare a cached run to an uncached one**, a throttled run to an unthrottled one, or AC to
   battery without saying so in the row.
6. **Do not leave an extension with a host `evaluate()` in a path you describe as accelerated.** It is
   correct, it is a copy, and it must be labelled.
7. **Do not remove a plugin and call the tests equivalent** — the same test ids must pass, same count,
   zero skips.
8. **Do not quote size or speed from this document.** Every number in §4 is a dash until L6 runs.

---

## §8 Definition of done

- [ ] `docs/scope.md` names which of §0's three readings this is.
- [ ] `env/pinned.md` complete: date, kernel, drivers (GPU + NPU), OpenVINO tag and commit, IGC, L0, TBB, toolchain.
- [ ] `docs/provenance.md` classifies every installed file as S/T/B/D, with hashes for B and D.
- [ ] A from-source build of the pinned tag produces exactly the devices this laptop has; `docs/build.md` holds the literal `cmake` line.
- [ ] The pruned build passes the same test ids as the unpruned one, with zero skips.
- [ ] The budget table (§4) is filled, with the command that produced each column.
- [ ] `docs/verdicts.md` decides CPU vs GPU vs NPU per model, tagged and conditioned.
- [ ] One page of "what did not work", each dead end with the number or error text that killed it.

---

## §9 Decision rules, written before the numbers

| # | question | the number that decides it | the rule |
| --- | --- | --- | --- |
| Q1 | Does the prune cost anything at runtime? | test ids passing, and cold start, before vs after | if any test id is lost or skipped, the prune is not free — revert that piece |
| Q2 | Is the from-source build worth its maintenance? | build wall time + patch surface vs wheel update cadence | if the tag needs more than a handful of local patches to build, prefer reading 2 (wrapped SDK) and say so |
| Q3 | Is the GPU the right device for this model? | tokens/s or ms/batch on GPU vs CPU, same tensors | GPU stays only if it beats the 4 P-cores by more than the boundary copies cost |
| Q4 | Is the NPU ever the right device? | steady-state rate GPU vs NPU on the same IR and precision, plus package power if measurable | NPU wins only if within ~20% of GPU rate **and** measurably cooler/cheaper; otherwise it is the idle/low-power tier |
| Q5 | Does `THREADING=SEQ` pay? | install size and loaded-lib count saved vs inference slowdown | keep it only if the slowdown is inside the noise of your own measurement |
| Q6 | Does the cache earn its disk? | warm vs cold `compile_model` | keep the cache if warm compile is a small fraction of cold and the model actually changes rarely |
| Q7 | Is the throttle hint a tuning knob or a correctness matter? | sustained rate over ≥5 minutes, throttled vs not | if the ranking flips between 10 s and 5 min, short runs are not evidence — report the sustained number |

---

## §10 What this sheet does not claim

It is not a benchmark and not a compatibility statement. Nothing in it has been run on the machine it
describes: the vendor figures in §1.1 are Intel's marketing spec, the OpenVINO support statement is a
release note's, and every option name in §3 is flagged `[probe]` because the tag, not this page, is
the authority. The budget table is deliberately empty. What this document fixes is the order of work,
the acceptance test for each step, and the tag every claim must carry — the three things that cost
nothing to write down now and are impossible to reconstruct later.
