# Wave width: is wave64 faster, and what MOAT is good for

Two questions came in together: what can this project take from
[AMD-Ecosystem/moat](https://github.com/AMD-Ecosystem/moat), and — since MOAT runs a wave64
gate — can wave64 be used here, and would it be faster?

Short answers: **on gfx1031, no, wave64 would be slower**; on gfx803/gfx900/gfx906 it is the
native width and is already what those images get. And MOAT's most useful export is not code, it
is two things: the *gate* idea, and a catalogue of wave-width faults that ports actually hit.

---

## 1. What MOAT is

MOAT ports CUDA repositories to HIP with agent-driven pipelines and records each port as a pull
request to its upstream. Its coverage model is three gates — `wave64`, `wave32`, `windows` — and
a port counts as proven only when a real GPU of that class has run its real test suite. Its
`config/arches.toml` carries the one hardware fact the whole model rests on:

```toml
[wave]
wave64 = ["gfx8", "gfx9"]                 # GCN, CDNA
wave32 = ["gfx10", "gfx11", "gfx12"]      # RDNA
```

with the note that an unrecognised family "is an ERROR and not a guess".

That table is the independent confirmation of what this project already assumed, and it is now
used as an oracle rather than a memory: `tools/wave_audit.py --arches` fails if
`tools/arch_caps.py` ever disagrees with it, for every target we model.

## 2. Why MOAT runs wave64 — and why that is not an optimisation

MOAT's wave64 gate isn't there because wave64 is fast. It is there because **CDNA cards are the
data-centre GPUs** (MI200/MI300 class) and they are wave64-only, while Radeon cards are wave32.
A CUDA port that validated on one width may be silently wrong on the other — that is the failure
the gate exists to catch. Their own waiver text makes the point again: the only reason a port may
skip the wave64 gate is that CDNA cannot create a graphics context.

So "MOAT is doing wave64" means "MOAT validates on both widths", not "wave64 is the faster path".

## 3. The hardware answer for our targets

| target | family | native wavefront | hardware shape | wave64 in practice |
| --- | --- | --- | --- | --- |
| gfx803 (RX 570/580) | GCN4 | **64** | SIMD64 | native: full rate, and what the image already compiles to |
| gfx900 / gfx902 / gfx90c | GCN5 | **64** | SIMD64 | native |
| gfx906 (MI50) | GCN5.1 | **64** | SIMD64 | native |
| **gfx1031 (RX 6700 XT)** | **RDNA2** | **32** | **SIMD32** | **executes as two 32-lane halves over two cycles** |

RDNA's compute unit is built from SIMD32 units. A wave64 instruction is not one wider operation
there; it is two wave32 operations issued back to back. So on gfx1031:

- **throughput does not improve** — the same total lanes per cycle, spread over twice the time
  measured per instruction;
- **concurrency drops by half** — half as many waves resident per CU for the same block, so less
  latency hiding for the same occupancy budget;
- **VGPR pressure per wave doubles**, which is what usually turns "wave64 for a quick win" into
  a spill.

None of that is measured here — there is no GPU in this environment — but it follows from the
SIMD32 datapath, which is architectural, not a tuning detail. Forcing
`-mwavefrontsize64` on the RDNA2 image would be a pessimisation dressed as an optimisation.

### The part that *is* free

Wavefront size is a **per-target default**, not a project-wide constant: a gfx9 target compiles
to wave64 and a gfx10 target to wave32, and hipBLASLt's fat binary builds one image per
`--offload-arch`. So the correct setup for this project is the one it already has:

> the fallback kernels are compiled per architecture with the architecture's own width, and they
> contain no code that can tell the difference.

That last clause is the part that has to be *verified* rather than assumed, which is what the
audit below does.

## 4. What we took from MOAT

MOAT's fault lists kept paying after this document was written: two more of its entries are now
gates rather than prose — device identity by `gcnArchName` rather than compute capability, and
clearing the sticky error a failed query leaves behind. `docs/gates.md` ("Faults adopted from MOAT")
is the current list, including the two we deliberately did not take.

### 4.1 The gate, as far as it can be honoured here

MOAT proves a port by executing on both widths. This project cannot execute on either, so the
honest substitute is the static half plus an explicit statement of what is missing:

| what MOAT gates | what happens here |
| --- | --- |
| runs correctly on wave32 hardware | **not run** — no GPU. Static proof only: no width-dependent construct, block sizes multiples of 64 |
| runs correctly on wave64 hardware | **not run** — same. The wave64 images are the gfx8/gfx9 ones |
| the audit | executed: `tools/wave_audit.py`, enforced by `tests/test_wave_audit.py` |

### 4.2 Their fault catalogue, as our check list

`references/faults-wavefront.md` in MOAT's `cuda-to-rocm` skill is the most reusable artefact in
the repository: a list of concrete ways warp-width assumptions break a port. Mapped onto this
project's code:

| MOAT fault | applies here? |
| --- | --- |
| hardcoded 32 (`warpSize`, lane math) | no — and now enforced: the audit fails on `warpSize`, `threadIdx.x % 32`, `tid % 32` |
| wave intrinsics (`__shfl*`, `__ballot*`, `__activemask`, `__match_any*`, `__reduce_*`) | none present; `__syncthreads` is the only collective in the kernels, and it is width-independent |
| block narrower than a wavefront breaks `blockDim/warpSize` reductions | not applicable: no block reductions; blocks are 256 threads = 8×wave32 / 4×wave64, so never narrower than one wavefront |
| a wave64 fix that breaks wave32 | avoided by construction: there is no width-specific code path to regress |
| shared-memory sized from a width | not applicable: tiles are sized from the block tile, not from the wavefront |
| `__syncthreads()` missing before LDS reuse | already fixed in an earlier pass (both sides of the compute phase) |
| `-mwavefrontsize64` on an RDNA card is not a substitute for a real wave64 run | adopted as policy: the flag is **not** set here at all, and the docs say why |

### 4.3 One more cross-check it provided

MOAT's `no-hip-equivalent.md` lists rocWMMA's supported architectures from its own
`internal/config.hpp`: gfx908/90a/942/950, gfx110x/115x, gfx120x/1250 — **no gfx103x**. That is an
independent statement of a fact this project acted on earlier: on gfx1031 there is no rocWMMA to
route to, which is why `compat/rocmlite/wmma.hpp` exists as an explicitly-labelled VALU stand-in
and why rocWMMA is not in the enabled component set. It also repeats the warning that WMMA calls
are wave-collective, so `blockDim.x` must be a wavefront width — irrelevant here, since the
stand-in is not wave-collective and its test runs on the host.

Two smaller items worth recording so nobody re-derives them: `__AMDGCN_WAVEFRONT_SIZE` is not
defined by ROCm 10.x clang (use the `__GFX8__`/`__GFX9__` predefines if device code ever needs a
width), and RDNA gives a block 64 KB of LDS — which is why our static tiles (8.5 KB fp16, 4.5 KB
int8, 16.5 KB fp32) need no dynamic-LDS opt-in at all.

### 4.4 What we deliberately did not take

- **The porting pipeline and agent harness.** The `intake/planner/porter/reviewer/validator`
  sequence solves "port an unfamiliar repository". This project is already inside hipBLASLt; the
  remaining problems are architectural, and an intake queue would not help.
- **`-mwavefrontsize64` as a build flag.** See above: it is global to a compilation, so in a fat
  binary it would penalise the RDNA2 image to change nothing on GCN.
- **A second compilation of the kernel TU at the other width.** This is the only way to get an
  explicit "this image is wave64" build, and it is what Tensile does per solution. It doubles
  kernel compile time and buys nothing while the per-arch default already picks the right width.
  If gate 1 ever shows a wave64 penalty on gfx906, that is the experiment — a measurement, not a
  guess, which is exactly the line this project has been holding.

## 5. The audit, concretely

```
$ python3 tools/wave_audit.py
wave audit: 0 fatal, 0 to review, across 2 path(s)
wave widths: agree with the gfx8/gfx9=64, gfx10+=32 rule
```

It has two halves, and both are negative-capable:

- `--scan runtime compat` reports `warpSize`, wave intrinsics, 64-bit mask helpers and hardcoded
  lane arithmetic. Comments are stripped first, so prose *about* the rule is not a violation —
  the kernel headers discuss width explicitly and must stay free to do so.
- `--arches` compares `arch_caps.py` with MOAT's family rule for every modelled target.

`tests/test_wave_audit.py` keeps it honest in both directions: it plants `warpSize`,
`__shfl_down_sync`, `__ballot_sync` and `threadIdx.x % 32` into a scratch file and requires the
audit to find all four (and to ignore the commented-out mention), and it asserts the widths for
every target this edition models.

## 6. What would make wave width a performance question

Only a measurement can, and only on the parts where it is plausibly not already optimal:

1. On **gfx906/gfx900/gfx803** the images are already wave64; comparing them against a
   `-mwavefrontsize64`-forced wave32 build would quantify the concurrency cost, not the width.
2. On **gfx1031** the interesting experiment is the opposite direction: confirm the default is
   wave32 and that nothing in the Tensile path overrides it.
3. **Occupancy** (how many waves per CU the 8.5 KB fp16 tile allows) is the lever that actually
   matters for these kernels, and it is deferred with the rest of the tuning as agreed.

Until one of those runs, the answer to "won't wave64 be faster?" is: on the card this project
targets, no — and on the cards where it is native, it is already happening.
