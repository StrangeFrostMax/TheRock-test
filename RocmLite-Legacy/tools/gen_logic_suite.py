#!/usr/bin/env python3
"""Generate library-logic files for the VALU targets: gfx1031, gfx906, gfx900, gfx803.

What this does
--------------
Builds dict-schema (v5.0.0) logic documents for non-WMMA targets, seeding `ProblemType`
and `DefaultSolution` from a **shipped file of the same release** and overriding only the
keys that define our problem. Seeds because those two blocks carry 74 and 167 keys, most
of them release plumbing; hand-authoring them is how a generator produces a file that
parses against one ROCm version and not the next.

The three things that make a solution plausible rather than arbitrary
-------------------------------------------------------------------
* **A rung**: which inner product the target's ISA can actually execute, taken from
  `arch_caps.CAPS` rather than from a per-arch if-chain, and written into the solution name
  so a logic file says what it is. `DOT2` = `v_dot2_f32_f16`, `PK` = packed fp16 with no dot,
  `FMA` = unpacked fp32, `DOT4`/`SDOT` = the int8 dot and its scalar equivalent.
* **A tile the wave size supports**: gfx1031 is wave32, so 256 threads is eight waves and the
  thread grid is 16x16; gfx803 is wave64 with no dot to exploit and keeps the baseline shapes.
* **A K step the rung divides**: a DOT2 tile cannot use an odd `DepthU` and a DOT4 tile needs
  a multiple of four, because the instruction consumes that many reduction steps at once. The
  generator raises rather than emitting a solution that would not assemble.

What this deliberately does not do
----------------------------------
It does not autotune, and it does not invent efficiency numbers. Every `ExactLogic`
efficiency is 1.0 and every file is marked `bootstrap`. These libraries make hipBLASLt
*answer* on a 6700 XT; they do not make it fast. Replace them with real
`TensileBenchmarkLibraryClient` output before quoting a number. The gfx1031 tiles are sized
for a wave32 part with the dot instructions, which is a shape argument, not a measurement.

Unsigned int8 is not generated: this release's `DataTypeEnum` snapshot has no `u8` entry
(`data/logic_schema_ref.json`), so `v_dot4_u32_u8` exists only in the runtime fallback, where
the caller chooses it, and not in a logic document.

Usage
-----
  gen_logic_suite.py --reference-yaml <shipped logic yaml> --out <Logic/asm_full dir>
  gen_logic_suite.py --reference-yaml ... --out ... --arch gfx1031 --dry-run
  gen_logic_suite.py --reference-yaml ... --out ... --tensilelite <tensilelite dir>

`--tensilelite` additionally constructs the real `ProblemType`/`Solution` objects from the
generated documents, which is the only check that proves TensileLite will accept them. It
needs the compiled `rocisa` extension, i.e. a real hipBLASLt build environment.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import arch_caps  # noqa: E402
import logic_schema as ls  # noqa: E402

# --------------------------------------------------------------------------- targets

#: (name, dtype tag, input dtype, output dtype, HPA)
Variant = Tuple[str, str, str, str, bool]

TARGETS: Dict[str, Dict[str, Any]] = {
    "gfx1031": {
        "schedule": "navi22",
        "architecture": "gfx1031",
        "cu_count": 40,
        "isa": [10, 3, 1],
        "wavefront": 32,
        "devices": ["Device 73df", "Device 73ff"],
        # RDNA2 has packed fp16 and no matrix cores. bf16 input is allowed (it converts to
        # fp32 for the MAC); there is no bf16 dot2 on gfx10.3, so HPA-only.
        "variants": [
            ("HHS_HPA", "f16", "f16", True),   # fp16 in/out, fp32 accumulate
            ("HSS_HPA", "f16", "f32", True),   # fp16 in, fp32 out
            ("HH", "f16", "f16", False),       # pure fp16
            ("BBS_HPA", "bf16", "bf16", True),  # bf16 in/out, fp32 accumulate
            ("SSS", "f32", "f32", False),      # fp32 in/out
            # int8 in, i32 out: the one variant that has an instruction of its own on this
            # part (v_dot4_i32_i8). Only dot4 targets get it -- see the gfx900/gfx803 rows.
            ("I8S", "i8", "i32", True),
        ],
    },
    # GCN5 (Vega). Both are already in SUPPORTED_ISA and architectureMap, so unlike
    # gfx1031 they need no registration patch: they are excluded from the hipBLASLt build
    # by TheRock policy and have no logic library. 60/64 CU are the full-die counts; a
    # smaller part just under-occupies the largest tile.
    "gfx906": {
        "schedule": "vega20",
        "architecture": "gfx906",
        "cu_count": 60,
        "isa": [9, 0, 6],
        "wavefront": 64,
        "devices": ["Device 66af", "Device 66a1", "Device 66a3"],  # VII, MI50, MI60
        # GCN5.1: packed fp16 *and* v_dot2_f32_f16 / v_dot4_i32_i8. The best legacy part
        # for inference on this list; dot2 is the reason to prefer it over gfx900, and this is
        # the reference target the VALU tiles are shaped against.
        "variants": [
            ("HHS_HPA", "f16", "f16", True),
            ("HSS_HPA", "f16", "f32", True),
            ("HH", "f16", "f16", False),
            ("BBS_HPA", "bf16", "bf16", True),
            ("SSS", "f32", "f32", False),
            ("I8S", "i8", "i32", True),
        ],
    },
    "gfx900": {
        "schedule": "vega10",
        "architecture": "gfx900",
        "cu_count": 64,
        "isa": [9, 0, 0],
        "wavefront": 64,
        "devices": ["Device 687f"],  # RX Vega 56/64, MI25
        # GCN5: packed fp16, no dot-product instructions. fp16 GEMM must be built from
        # v_pk_fma_f16 pairs; emulating dot2 costs more instructions than it saves.
        "variants": [
            ("HHS_HPA", "f16", "f16", True),
            ("HSS_HPA", "f16", "f32", True),
            ("HH", "f16", "f16", False),
            ("SSS", "f32", "f32", False),
        ],
    },
    "gfx803": {
        "schedule": "r9nano",  # already in architectureMap: gfx803 -> r9nano
        "architecture": "gfx803",
        "cu_count": 36,
        "isa": [8, 0, 3],
        "wavefront": 64,
        "devices": ["Device 67df", "Device 67ef"],
        # GCN4: no packed fp16 math, no dot product instructions. fp16 input is allowed
        # via unpack-to-fp32, which is slow but correct.
        "variants": [
            ("SSS", "f32", "f32", False),
            ("HHS_HPA", "f16", "f16", True),
        ],
    },
}

#: (label, transposeA, transposeB)
TRANSPOSES = (("NN", False, False), ("NT", False, True), ("TN", True, False), ("TT", True, True))

#: What an inner product consumes per instruction. `DepthU` must be a multiple of this or the
#: last group in a K tile has no complete operand group, which is a solution the assembler
#: rejects -- so the generator refuses it here instead of shipping it.
RUNG_K_STEP = {"DOT2": 2, "PK": 2, "FMA": 1, "DOT4": 4, "SDOT": 1}

#: Three shapes per problem, picked by problem size at lookup time.
#:
#: Baseline (gfx1031 wave32, and gfx900 which has no dot but a workgroup of the same size):
#: 64x64 for skinny/low-occupancy, 128x64 balanced, 128x128 compute-bound. Every workgroup is
#: 256 threads, which is 8 waves of 32 or 4 waves of 64.
TILES_BASELINE = (
    # id, workgroup, threadtile, depthu, gsu, pgr
    (0, [16, 16, 1], [4, 4], 16, 1, 1),
    (1, [16, 16, 1], [8, 4], 16, 1, 2),
    (2, [16, 16, 1], [8, 8], 32, 1, 2),
)

#: Navi 22 (gfx1031, wave32) -- the profile for the card this edition is for. 256 threads is
#: eight 32-lane waves, so the thread grid stays 16x16 and each lane owns a 4x4..8x8 strip. The
#: difference from the baseline is the K step: 32 on both compute tiles, so a `v_dot2_f32_f16`
#: group (2 reduction steps) and a `v_dot4_i32_i8` quad (4) always divide the tile, and the inner
#: loop does not carry a half-group tail. The compute-bound tile is 128x128x32 -- 64 accumulators
#: per lane, the largest micro-tile that still leaves room for A and B fragments.
#:
#: These numbers are a *shape* argument, not a tuning result: no
#: TensileBenchmarkLibraryClient has run, and `docs/arch-ladder.md` says so.
TILES_NAVI22 = (
    (0, [16, 16, 1], [4, 4], 16, 1, 1),    # 64x64,  decode / low occupancy
    (1, [16, 16, 1], [8, 4], 32, 1, 2),    # 128x64, balanced
    (2, [16, 16, 1], [8, 8], 32, 1, 2),    # 128x128, compute-bound
)

#: Which profile an architecture gets. A target absent from this map gets the baseline rather
#: than an error, and not as a slight: `gfx900` and `gfx906` are modelled by these tools but
#: nobody here owns one, so their documents keep the baseline shapes. The two cards this edition
#: serves are `gfx1031` (above) and `gfx803` (baseline: a wave64 part with no dot to exploit, so
#: DepthU 16 on the middle tile is a deliberate standing-still rather than an oversight).
TILES_BY_ARCH = {
    "gfx1031": TILES_NAVI22,
}

#: Sizes worth an exact entry: the shapes a transformer hits. Everything else falls through
#: to RangeLogic/`LibraryType: Equality` best-match, which is why these are a starting
#: point rather than a tuning table.
EXACT_SIZES = (
    (1, 4096, 1, 4096),      # single-token decode GEMV
    (1, 11008, 1, 4096),     # MLP up-projection, decode
    (128, 4096, 1, 4096),    # small prefill
    (1024, 4096, 1, 4096),   # prefill
    (4096, 4096, 1, 4096),   # square
    (2048, 8192, 1, 8192),   # large MLP
)


def inner_rung(arch: str, in_dtype: str) -> str:
    """The rung this (arch, input type) can execute, in the four names the docs use.

    Read from `arch_caps` on purpose: the capability table is where the ISA facts live, and a
    second copy of "does gfx906 have dot2" in this file would be the copy that goes stale.
    """
    caps = arch_caps.CAPS[arch]
    if in_dtype == "i8":
        return "DOT4" if caps.dot4_i8 else "SDOT"
    if in_dtype == "f16":
        if caps.dot2_f16 == "yes":
            return "DOT2"
        return "PK" if caps.packed_f16 else "FMA"
    # fp32 and bf16 both multiply on the FMA pipe; bf16 has no dot on any legacy target.
    return "FMA"


def tiles_for(cfg: Dict[str, Any]) -> Tuple[Any, ...]:
    return TILES_BY_ARCH.get(cfg["architecture"], TILES_BASELINE)


def pick_solution(size: Tuple[int, int, int, int]) -> int:
    """Size -> tile profile. Mirrors the intent of the three tiles above."""
    m, n, _batch, _k = size
    if m <= 16 or n <= 16:
        return 0        # GEMV-ish: occupancy beats tile size
    if min(m, n) <= 1024:
        return 1
    return 2


# --------------------------------------------------------------------------- documents


#: Keys that must never be inherited from the seed's DefaultSolution (see build_document).
DEFAULT_SOLUTION_POISON = (
    "ISA",
    "WavefrontSize",
    "MatrixInstruction",
    "EnableMatrixInstruction",
    "MIArchVgpr",
    "WaveSplitK",
    "WaveSeparateGlobalReadA",
    "WaveSeparateGlobalReadB",
    "WaveSeparateGlobalReadMetadata",
    "CUCount",
    "KernelNameMin",
    "SolutionNameMin",
    "SolutionIndex",
    "DepthU",
    "WorkGroup",
    "ThreadTile",
    "MacroTile0",
    "MacroTile1",
    "GlobalSplitU",
    "LdsPadA",
    "LdsPadB",
)


def build_problem_type(seed: Dict[str, Any], in_dtype: str, out_dtype: str, hpa: bool,
                       trans_a: bool, trans_b: bool) -> Dict[str, Any]:
    pt = copy.deepcopy(seed)
    pt["OperationType"] = pt.get("OperationType", "GEMM")
    pt["DataType"] = ls.DTYPE[in_dtype]
    pt["DataTypeA"] = ls.DTYPE[in_dtype]
    pt["DataTypeB"] = ls.DTYPE[in_dtype]
    pt["DestDataType"] = ls.DTYPE[out_dtype]
    pt["DataTypeE"] = ls.DTYPE[out_dtype]
    # Accumulation is fp32 for the floating variants and i32 for int8: `v_dot4_i32_i8` produces a
    # 32-bit integer, and calling that accumulate "fp32" would describe a kernel that converts on
    # every instruction.
    pt["ComputeDataType"] = ls.DTYPE["i32" if in_dtype == "i8" else "f32"]
    if in_dtype == "i8":
        # The seed's f32 here would describe an activation pipeline that converts back to float on
        # every instruction; on int8 the activation is int8 and the product is int32.
        pt["ActivationComputeDataType"] = ls.DTYPE["i32"]
    pt["HighPrecisionAccumulate"] = bool(hpa)
    pt["TransposeA"] = bool(trans_a)
    pt["TransposeB"] = bool(trans_b)
    pt["UseBeta"] = True
    pt["Batched"] = True
    pt["GroupedGemm"] = False
    pt["Gradient"] = False
    pt["UseInitialStridesAB"] = False
    pt["Activation"] = False
    pt["ActivationType"] = "none"
    pt["BiasDataTypeList"] = []
    # C[m,n] += sum_k A[m,k] B[k,n] with the standard (0,3,2)/(1,3,2) assignments.
    pt["IndexAssignmentsA"] = [0, 3, 2]
    pt["IndexAssignmentsB"] = [1, 3, 2]
    pt["Index0"] = 0
    pt["Index1"] = 1
    pt["Index01A"] = 0
    pt["Index01B"] = 1
    return pt


def build_solution(index: int, cfg: Dict[str, Any], variant_tag: str,
                   problem_type: Dict[str, Any], tiles: Tuple[Any, ...] | None = None) -> Dict[str, Any]:
    profile = tiles if tiles is not None else tiles_for(cfg)
    _, wg, tt, depth_u, gsu, pgr = profile[index]
    wavefront = cfg["wavefront"]
    is_rdna2 = cfg["architecture"] == "gfx1031"
    in_dtype = "i8" if problem_type["DataType"] == ls.DTYPE["i8"] else (
        "f16" if problem_type["DataType"] == ls.DTYPE["f16"] else "f32")
    rung = inner_rung(cfg["architecture"], in_dtype)

    # A K step the rung cannot consume in whole groups is a solution the assembler rejects.
    step = RUNG_K_STEP[rung]
    if depth_u % step != 0:
        raise ValueError(
            f"{cfg['architecture']}: rung {rung} consumes {step} reduction steps per instruction "
            f"but the tile has DepthU={depth_u}"
        )

    # 4-wide global reads are right for fp16 on RDNA2 and for int8 everywhere it is generated
    # (four bytes are one dword, and one dword is one dot4); GCN4 and fp32 stay conservative.
    if in_dtype == "i8":
        vec = 4
    else:
        vec = 4 if (is_rdna2 and in_dtype == "f16") else (2 if is_rdna2 else 1)

    macro0 = wg[0] * tt[0]
    macro1 = wg[1] * tt[1]
    return {
        "SolutionIndex": index,
        "SolutionNameMin": f"VALU_{rung}_{variant_tag}_MT{macro0}x{macro1}x{depth_u}_WG{wg[0]}_{wg[1]}_{wg[2]}",
        "ISA": list(cfg["isa"]),
        "WavefrontSize": wavefront,
        "EnableMatrixInstruction": False,
        "MatrixInstruction": [],
        "WorkGroup": list(wg),
        "ThreadTile": list(tt),
        "MacroTile0": macro0,
        "MacroTile1": macro1,
        "DepthU": depth_u,
        "GlobalSplitU": gsu,
        "PrefetchGlobalRead": pgr,
        "PrefetchLocalRead": 1,
        "VectorWidthA": vec,
        "VectorWidthB": vec,
        "GlobalReadVectorWidthA": vec,
        "GlobalReadVectorWidthB": vec,
        "EdgeType": "ShiftPtr",
        "BufferLoad": False,
        "BufferStore": False,
        "1LDSBuffer": 0,
        "LdsPadA": 1 if is_rdna2 else 0,
        "LdsPadB": 1 if is_rdna2 else 0,
    }


def build_document(cfg: Dict[str, Any], variant_tag: str, in_dtype: str, out_dtype: str,
                   hpa: bool, trans_a: bool, trans_b: bool, reference: Dict[str, Any],
                   schema: Dict[str, Any]) -> Dict[str, Any]:
    problem_type = build_problem_type(
        reference["ProblemType"], in_dtype, out_dtype, hpa, trans_a, trans_b
    )
    tiles = tiles_for(cfg)
    solutions = []
    for i in range(len(tiles)):
        sol = build_solution(i, cfg, variant_tag, problem_type, tiles)
        solutions.append(sol)

    exact_logic = [[list(size), [pick_solution(size), 1.0]] for size in EXACT_SIZES]

    default_solution = copy.deepcopy(reference.get("DefaultSolution") or {})
    # Values that must not leak from the reference architecture into a VALU solution.
    # Every key here is either target identity or a per-solution decision that this
    # generator sets explicitly; inheriting one from an MFMA/WMMA part is how a
    # "VALU" library ends up carrying an MFMA register layout.
    for poison in DEFAULT_SOLUTION_POISON:
        default_solution.pop(poison, None)

    return {
        "MinimumRequiredVersion": schema["minimum_required_version"],
        "ScheduleName": cfg["schedule"],
        "ArchitectureName": cfg["architecture"],
        "CUCount": cfg["cu_count"],
        "DeviceNames": list(cfg["devices"]),
        "ProblemType": problem_type,
        "DefaultSolution": default_solution,
        "Solutions": solutions,
        "IndexOrder": list(ls.INDEX_ORDER),
        "ExactLogic": exact_logic,
        "RangeLogic": None,
        "TileSelectionIndices": None,
        "PerfMetric": reference.get("PerfMetric", "DeviceEfficiency"),
        "LibraryType": "Equality",
    }


def output_path(out_root: Path, cfg: Dict[str, Any], variant_tag: str, t_tag: str) -> Path:
    """Follow the shipped directory convention: asm_full/<schedule>/<N>CU/<LibraryType>/."""
    return (
        out_root
        / cfg["schedule"]
        / f"{cfg['cu_count']}CU"
        / "Equality"
        / f"{cfg['schedule']}_Cijk_Ailk_Bjlk_{variant_tag}_{t_tag}_RocmLite.yaml"
    )


# --------------------------------------------------------------------------- strict mode


def strict_check(docs: List[Tuple[Path, Dict[str, Any]]], tensilelite_dir: Path) -> List[str]:
    """Construct real ProblemType/Solution objects from each document.

    Requires the compiled `rocisa` extension, so this only runs in a hipBLASLt build
    environment. Returns a list of problems; empty means TensileLite accepted everything.
    """
    problems: List[str] = []
    sys.path.insert(0, str(tensilelite_dir))
    sys.path.insert(0, str(tensilelite_dir / "rocisa"))
    try:
        from tensilelite.SolutionStructs.Problem import ProblemType  # type: ignore
        from tensilelite.SolutionStructs.Solution import Solution  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependent
        return [
            f"strict mode unavailable ({type(exc).__name__}: {exc}); "
            "run this inside a hipBLASLt build environment"
        ]

    for path, doc in docs:
        try:
            ProblemType(doc["ProblemType"], False, srcFile=str(path), raiseOnTypeMismatch=True)
        except Exception as exc:
            problems.append(f"{path.name}: ProblemType rejected: {exc}")
            continue
        for raw in doc["Solutions"]:
            state = dict(doc.get("DefaultSolution") or {})
            state.update(raw)
            state["ProblemType"] = doc["ProblemType"]
            try:
                Solution(state, False)
            except Exception as exc:
                problems.append(f"{path.name}: solution {raw['SolutionIndex']} rejected: {exc}")
    return problems


# --------------------------------------------------------------------------- main


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference-yaml", required=True,
                    help="a shipped Logic/asm_full/*.yaml from the same release (seed)")
    ap.add_argument("--out", required=True, help="Logic/asm_full directory to write into")
    ap.add_argument("--arch", action="append", choices=sorted(TARGETS), help="default: every modelled target")
    ap.add_argument("--tensilelite", type=Path, default=None,
                    help="tensilelite/ dir for strict ProblemType/Solution checking")
    ap.add_argument("--dry-run", action="store_true", help="validate and report, write nothing")
    ap.add_argument("--check-only", action="store_true", help="validate the reference and target list")
    ap.add_argument("--force", action="store_true", help="overwrite existing generated files")
    args = ap.parse_args(argv)

    schema = ls.load_schema()

    ref_path = Path(args.reference_yaml)
    if not ref_path.is_file():
        print(f"error: reference yaml not found: {ref_path}", file=sys.stderr)
        return 2
    with open(ref_path, "r", encoding="utf-8") as f:
        reference = yaml.safe_load(f)
    if not isinstance(reference, dict) or "ProblemType" not in reference:
        print(f"error: {ref_path} is not a dict-schema logic file (no ProblemType block)", file=sys.stderr)
        return 2
    if list(reference.keys()) != list(schema["root_keys"]):
        print(
            "warning: reference root keys differ from the schema snapshot; the snapshot was "
            "taken from a different release. Regenerate data/logic_schema_ref.json.",
            file=sys.stderr,
        )

    arches = args.arch or sorted(TARGETS)
    out_root = Path(args.out)

    docs: List[Tuple[Path, Dict[str, Any]]] = []
    failures = 0
    for arch in arches:
        cfg = TARGETS[arch]
        for variant_tag, in_dtype, out_dtype, hpa in cfg["variants"]:
            for t_tag, trans_a, trans_b in TRANSPOSES:
                doc = build_document(cfg, variant_tag, in_dtype, out_dtype, hpa, trans_a, trans_b,
                                     reference, schema)
                path = output_path(out_root, cfg, variant_tag, t_tag)
                errs = ls.validate(doc, schema)
                if errs:
                    failures += 1
                    print(f"SCHEMA FAIL {path.relative_to(out_root)}", file=sys.stderr)
                    for e in errs:
                        print(f"    {e}", file=sys.stderr)
                    continue
                docs.append((path, doc))

    print(f"generated {len(docs)} documents ({failures} schema failures)")
    if failures:
        return 1
    if args.check_only:
        return 0

    if args.tensilelite:
        problems = strict_check(docs, args.tensilelite)
        if problems:
            print("strict check failed:", file=sys.stderr)
            for p in problems:
                print(f"    {p}", file=sys.stderr)
            return 1
        print("strict check: TensileLite accepted every problem type and solution")

    if args.dry_run:
        for path, _doc in docs:
            print(f"would write {path}")
        return 0

    written = skipped = 0
    for path, doc in docs:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not args.force:
            skipped += 1
            continue
        with open(path, "w", encoding="utf-8") as f:
            f.write("# Bootstrap library generated by RocmLite-Legacy gen_logic_suite.py\n"
                    "# Tiles are plausible, not tuned. Replace with autotuner output.\n")
            yaml.safe_dump(doc, f, sort_keys=False, default_flow_style=None, width=1000)
        written += 1

    print(f"wrote {written}, skipped {skipped} existing")
    for arch in arches:
        cfg = TARGETS[arch]
        rungs = sorted({inner_rung(arch, d) for _, d, _, _ in cfg["variants"]})
        print(f"  {arch}: schedule={cfg['schedule']} CU={cfg['cu_count']} isa={cfg['isa']} "
              f"rungs={'/'.join(rungs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
