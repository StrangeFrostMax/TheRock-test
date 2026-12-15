# Coverage: what the master plan asked for, and where it actually lives

The question this file answers: *the plan described a whole lean ROCm stack — why does the
change set only touch hipBLASLt/TensileLite?*

Because in this repository that stack already exists, is pinned, and for the primary target
is already green. "Lean" here is a set of feature flags, not a subset of git clones.

Run the mechanical version of this page:

```bash
python3 tools/check_target_support.py --target gfx1031
python3 tools/check_target_support.py --list
```

## The primary target is already Release-Ready for the core stack

`SUPPORTED_GPUS.md` (Linux table, line 75; Windows table, line 116):

```
| RDNA2 | gfx1031 | ✅ | ✅ | ✅ |
```

Build-passing, sanity-tested and release-ready — for the compiler, device libraries,
comgr, ROCR, HIP, and the rest of the stack TheRock builds. So the master plan's Phase 2
(ROCR atomics, clr wavefront sizing, device-libs rebuild) is not merely unsafe, it is
**unnecessary for gfx1031**: those components already build and run on Navi 22, and any
patch to them would apply to every other target too.

What gfx1031 does *not* get (`cmake/therock_amdgpu_targets.cmake:138-147`,
`EXCLUDE_TARGET_PROJECTS`):

| Project | Kind | In RocmLite-Legacy? |
| --- | --- | --- |
| hipBLASLt | compute | **yes** — patches P1–P4 + P5 re-include |
| hipSPARSELt | compute | no |
| rocWMMA | compute | no (meaningless without matrix cores) |
| hipTensor | compute | no |
| composable_kernel | compute | no (CK is MFMA/WMMA-oriented; a VALU CK backend is its own project) |
| rocprofiler-compute | tool | no |

So the gap in the plan's terms is "compute libraries for a matrix-core-less part", of which
hipBLASLt is the one that PyTorch actually routes `linear`/attention matmuls through.

## Component map

| Master-plan item | Real location in this repo | Needed for gfx1031? | Status after this change set |
| --- | --- | --- | --- |
| ROCm-Device-Libs | submodule `compiler/amd-llvm` (oclc) | already built | untouched — works (release-ready) |
| ROCm-CompilerSupport (comgr) | `compiler/amd-llvm` / comgr subproject | already built | untouched |
| ROCR-Runtime | `rocm-systems` submodule (ROCR/ROCr-Runtime) | already built | untouched; no atomics forcing |
| clr (HIP runtime) | `rocm-systems` submodule (clr) | already built | untouched; no `warpSize` redefinition |
| hipBLASLt | `rocm-libraries` → `projects/hipblaslt` @ `702906f4` | **excluded by policy** | P1/P3/P4 (+P2 opt-in), P5 re-include |
| rocBLAS | `rocm-libraries` → `projects/rocblas` | built | untouched |
| TensileLite | `rocm-libraries` → `projects/hipblaslt/tensilelite` | — | P1 (+P2 opt-in), logic generator |
| "Lean" component selection | `cmake/therock_features.cmake`, README flag tables | `THEROCK_ENABLE_ALL=OFF`, `THEROCK_RESET_FEATURES=ON`, per-component `THEROCK_ENABLE_*` | scripted in `verify/build_lean_stack.sh` |
| Source acquisition | `build_tools/fetch_sources.py` (submodules + DVC) | — | used by that script; 1.3 MB slice for patching |
| PyTorch wheels (Phase 7.2) | `build_tools/build_python_packages.py` (rocm/sdk wheels) + `external-builds/pytorch/build_prod_wheels.py` | — | supported build path; no wheel surgery |
| Verification gates | `verify/gate0..3` | — | implemented |

## What is genuinely missing (and not hidden)

1. **gfx803 is not a target in this repository at all.** `grep -c gfx803` returns 0 in
   `cmake/therock_amdgpu_targets.cmake`, `SUPPORTED_GPUS.md`, `RELEASES.md`,
   `docs/packaging/`, and `build_tools/`. `therock_validate_amdgpu_targets()` rejects
   unknown names with a `FATAL_ERROR`, so `-DTHEROCK_AMDGPU_TARGETS=gfx803` fails at
   configure time. Bringing gfx803 up is a bring-up project — target entry, a stack that
   still compiles for GCN4, wave64 kernels, CI — not a patch. RocmLite-Legacy can *emit*
   gfx803 logic documents (TensileLite still knows `(8,0,3)`/`r9nano`) but nothing in this
   tree can build or validate them. Saying otherwise would be the same mistake the master
   plan made.
2. **The non-WMMA dispatcher now compiles and runs on the host** — but not with `hipcc`. The three
   `// ADAPT:` sites are gone: the descriptor is read in `runtime/non_wmma_policy.hpp`, whose field
   and enum names were transcribed from the pinned sources into `data/rocblaslt-abi.json`, and a
   generated stub (`tests/rocblaslt_stub`) lets `tests/dispatch_check.cpp` build the real translation
   unit and drive it through the stub HIP runtime. Gate 0's compile step builds it with `hipcc` when
   one exists and says `STUB` when it used the type-check instead. The transcript itself is now
   checked, not asserted: `setup_reference_tree.sh` fetches the six recorded files, and
   `tools/abi_contract.py --tree <slice>` re-hashes them — run against that slice it prints
   `ABI contract: OK`. The bundle carries both halves (`payload/` plus the stub under
   `rocmlite/data/`), so the same check answers with no network and no checkout.
3. **No GPU numerics.** Gates 2 and 3 require hardware; nothing here claims them.
4. **Phase 2 patches are not implemented**, on the grounds above: unnecessary for gfx1031,
   unsafe for everything else, and (for gfx803) the wrong layer of the problem — the
   runtime would first have to be brought up at all.
5. **The bootstrap logic library is untuned.** It makes hipBLASLt answer; it does not make
   it fast. Every file carries a `bootstrap` header comment and `efficiency: 1.0`.

## If you actually want the "lean ecosystem, all hand-built" shape

That is a different repository, not a different patch set: it means vendoring
`amd-llvm`/oclc, comgr, ROCR, clr and hipBLASLt at chosen pins, replacing TheRock's
subproject graph with a script, and maintaining the ABI agreement between them by hand.
The cost is exactly what TheRock exists to remove. `verify/build_lean_stack.sh` gives the
lean *result* (four components, everything else off) while keeping the build graph that
keeps those pins consistent.
