# What we borrowed, from three projects that do not share our problem

Three repositories were read on 2026-12-16 and asked the only question worth asking of an
unrelated project: **which of its structures solves a problem we already have?** Not its code —
none of these three runs a VALU-only GEMM on a GCN4 card, and two of them are not even GPU
projects.

- [FEX-Emu/FEX](https://github.com/FEX-Emu/FEX) — a usermode x86/x86-64 emulator for Arm64 Linux.
- [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) — accelerator kernels driving NVMe
  queues directly, plus `PureLRU`, a standalone GPU LRU cache manager.
- [amcchord/ClassicMac](https://github.com/amcchord/ClassicMac) — a self-contained app around a
  custom QEMU build, running classic Mac OS on Apple Silicon, Windows and Linux.

**What was read:** the README of each, FEX's `docs/SourceOutline.md`, MFlashKV's build and PureLRU
sections, and ClassicMac's manual chapter "Architecture & How It Works". That is a README-level
reading, not a source review — which is why everything below is described as a *structure* and
never as "their implementation does X, so X works".

---

## Adopted, with the check that keeps it honest

### 1. A generated surface instead of a hand-written one (FEX)

**In FEX:** the guest/host thunk pair for a library is not written by hand. `ThunkLibs/` generates
it from the library's own headers, so a 1:1 forward is mechanical and the ABI is transcribed once.
The failure that prevents is a name that is believed correct until a build disagrees.

**Here:** `tools/dispatch_surface.py` (new, `[host-verified]`). It reads the recorded transcript
`data/rocblaslt-abi.json` — which already carries each struct's field *types* and each enum's
values, with the sha256 of every file it was read from — and compares it against the two sources
that read the descriptor. It prints the table a thunk generator would emit: per switch, the field
switched on, the enum its labels must come from, the values handled, and the values declined.

It fails on four things, each with a file and a line: a field the pin does not declare; a `case`
label from the **wrong enum**; a value that reaches no case and no `default:`; and a constant that
looks like an ABI value but is not one.

The wrong-enum check is the reason the tool exists. `runtime/non_wmma_policy.hpp` records the
defect in its own header: an epilogue switch whose labels were `HIPBLASLT_EPILOGUE_*` — a
*different* enum from the `rocblaslt_epilogue` field it switched on — including one label,
`HIPBLASLT_EPILOGUE_GELUTANH`, that exists in neither enum. Until now that bug was caught by a
human reading `abi_contract.py`'s output. It is now caught by resolving the switched expression's
declared type and requiring the label's enum to match.

It is not the same check as `abi_contract.py --check`, which proves the stub is a byte-for-byte
emission of the transcript — that check cannot see a source that reads a name the transcript does
not declare, because both sides come from the same file.

**Cost:** one tool, nine tests, no device. `tests/test_dispatch_surface.py` plants each of the four
defects in a temporary copy of the header and requires the tool to name it — plus one test in the
other direction, because a *macro* that happens to share a prefix (`ROCBLASLT_NONWMMA_VERBOSE`)
must be ignored or the check cries wolf and gets deleted by the first person who runs it.

### 2. A paged-KV directory with a policy (MFlashKV)

**In MFlashKV:** `PureLRU` is a standalone LRU over integer keys and physical slots. The
application owns the data, the library returns slots, miss flags and evicted keys, and a query
(`lru_view`) reads the directory without touching recency. It builds independently of the
transport, the network stack and any inference framework.

**Here:** `compat/rocmlite/kv_lru.hpp` (new, `[host-verified]` by `tests/kv_lru_check.cpp`,
77 checks). `attention.hpp` reads a paged KV cache through a block table and assumes every page is
resident; this adds the missing decision. The arithmetic is why it matters, and it is arithmetic,
not a measurement:

| | |
| --- | --- |
| one token of K and V, 32 layers, 8 KV heads × 128 dims, fp16 | 128 KiB |
| 8k context | 1 GiB |
| 32k context | 4 GiB |

A 3.5 GiB 4-bit 7B model plus 4 GiB of KV does not fit in 8 GiB, so *something* must be evicted and
the previous answer was "whatever the caller left out".

The directory is deterministic on purpose (lowest free slot, ties broken by the lowest slot index),
so the check can compare against a reference written from the definition in a *different*
representation — an ordered list from least to most recently used, i.e. the shape a `seed_lru`
takes — rather than agreeing with itself. `has()`/`slot_of()`/`key_in()` are queries and do not
touch recency; a test asserts the wrong victim would have been evicted if they did, because a
prefetch probe that pins pages is the failure mode this contract exists to prevent.

**What is not borrowed, and why:** the transport. MFlashKV's interesting half is kernels that write
an NVMe submission queue and ring a doorbell. gfx803 has no PCIe atomics, neither card does
peer-to-peer storage DMA, and taking a controller away from a laptop's filesystem is a data-loss
footgun their own README documents at length. The policy is portable; the doorbell is not.
`[needs-runtime]` nothing — this file needs no device at all.

### 3. One descriptor, many backends

**In MFlashKV:** every backend (CUDA, HIP, MUSA, Ascend) accepts the same descriptor array, the
same device-side request count and the same per-request status layout; each supplies only
connection setup and launch. That is a testable invariant — the same descriptor must produce the
same answer everywhere.

**Here:** not new code. It is the invariant written into `docs/port-openvino-sycl.md`'s sequencing
contract and into the OpenVINO-lite sheet's L9 verdict table: the plan is backend-independent, and
the test is that the same plan gives the same answer on every device. Recorded here because both
projects arrived at it, which is worth knowing when the temptation is to let each backend grow its
own plan struct.

---

## Documented, deliberately not built

Three more, each a real fit and each a change we should not make without a deliberate go-ahead.

### 4. Checkpoints as a first-class object (ClassicMac)

**In ClassicMac:** a machine is a `.classic` bundle — config, disk, NVRAM, checkpoints — so "go
back" is a file operation, and their manual has a chapter on it.

**Here:** an SDK-prefix checkpoint for the OpenVINO-lite work (`docs/task-sheet-openvino-lite-arc130t.md`).
After L3 and L6, a prefix becomes `(tar + file list + hashes + the literal cmake line + driver
versions)`. That is how a regression gets bisected without a 40-minute rebuild, and how L6's "same
test ids, zero skips" claim is re-checked later rather than remembered. It is a tar and a manifest —
the reason it is not done here is that the prefix it would checkpoint does not exist yet.

### 5. A schema for the settings, not just a list (ClassicMac, and FEX again)

**In ClassicMac:** the manual's "Configuration, Bundles & CLI Reference" chapter documents a
schema. **In FEX:** configuration is per-application, and the documentation says what each switch
*breaks* — `TSOEnabled=0` is offered together with the consequence.

**Here:** the fallback's opt-ins and refusals should be one validated schema whose entries each
carry (what it skips, what it is safe on, what it breaks). This repository already generates
`docs/pending.md` from the tree for exactly this reason — so the register cannot drift from the
code. The same trick applied to settings is the obvious next step, and it is a documentation
change with a validator, not a kernel change.

### 6. Idle detection as a measured behaviour (ClassicMac)

**In ClassicMac:** recognising the guest's idle loop dropped idle host CPU from ~100% to ~38% on a
G4.

**Here:** on a 28 W part, a decode loop that spin-polls the GPU burns package power between tokens.
Spin versus yield versus blocking wait is a latency-versus-power trade, and it belongs in the
OpenVINO-lite sheet's Q7 as a control: without it, "the NPU is cooler" may be a statement about
who polls harder, not about the device.

---

## What none of these three gives us, and one thing to stop expecting

None of them shares our problem, and it is worth being blunt about the three nearest misses:

- **FEX's splatter backend and IR** solve instruction-set translation. We translate no ISA. What
  transfers is the generated boundary, nothing below it.
- **MFlashKV's transports** need peer DMA and doorbells that these two cards do not have.
- **ClassicMac's QEMU patch stack** is an emulator's problem, not an accelerator's.

And the thing to stop expecting: none of the three has anything to say about whether a VALU-only
GEMM is fast. They are all answers to "how do you make a structure survive contact with a machine
you cannot change" — which is our problem, stated for a different machine.

---

## The record

| idea | source | status | check |
| --- | --- | --- | --- |
| generated dispatch surface | FEX | adopted | `tools/dispatch_surface.py`, 9 tests |
| paged-KV directory with LRU | MFlashKV `PureLRU` | adopted | `compat/rocmlite/kv_lru.hpp`, 77 checks |
| one descriptor, many backends | MFlashKV | recorded as an invariant | the port spec's sequencing contract |
| prefix checkpoints | ClassicMac | documented, blocked on a prefix | the OpenVINO-lite sheet, L3/L6 |
| settings schema with consequences | ClassicMac, FEX | documented | — |
| idle-aware polling as a control | ClassicMac | documented | OpenVINO-lite sheet, Q7 |
| NVMe doorbells from a kernel | MFlashKV | **rejected** | gfx803 has no PCIe atomics |
| ISA translation, splatter IR | FEX | **not applicable** | we translate no ISA |
