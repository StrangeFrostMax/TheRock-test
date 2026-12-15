"""Library-logic schema, as this release actually implements it.

The schema in `data/logic_schema_ref.json` was extracted from a shipped file
(`asm_full/aldebaran/104CU/Equality/aldebaran_Cijk_Ailk_Bjlk_BBS_BH_UserArgs.yaml` at
rocm-libraries `702906f4`), not from memory, because the format is version-specific and
the widely-copied 9-element positional description is from an older Tensile.

Facts encoded here, all checked against `tensilelite/tensilelite/LibraryIO.py`:

* A logic file is a **mapping** with these 14 root keys, in this order
  (`LOGIC_ROOT_KEY_ORDER` in LibraryIO.py).
* `MinimumRequiredVersion` is `tensilelite.__version__` (5.0.0 in this tree), not a
  constant a generator may pick.
* `ProblemType` has 74 keys and its data types are **numeric** (`Utilities/DataTypes.py`
  `TYPE_PROPERTIES` order == `rocisa.DataTypeEnum`), not the `"h"`/`"B"`/`"I8"` chars of
  the old benchmarking YAMLs.
* `Solutions` entries are filled from `DefaultSolution` by
  `LibraryIO.fillSolutionDefaults`, which is why a solution dict may be sparse but must
  not contain a key that exists in neither block.
* `ExactLogic` entries are `[[M, N, batch, K], [solutionIndex, efficiency]]`, with sizes
  ordered by `IndexOrder` (`[2, 3, 0, 1]` => (M, N, batch, K)).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SCHEMA_PATH = DATA_DIR / "logic_schema_ref.json"

#: `rocisa.DataTypeEnum` / `TYPE_PROPERTIES` order. Numeric on purpose.
DTYPE = {
    "f32": 0,
    "f64": 1,
    "c32": 2,
    "c64": 3,
    "f16": 4,
    "i8x4": 5,
    "i32": 6,
    "bf16": 7,
    "i8": 8,
    "i64": 9,
    "xf32": 10,
}

#: `LibraryType` values understood by `LibraryIO.prepareLibraryLogicDict`.
LIBRARY_TYPES = ("Equality", "GridBased", "FreeSize", "StreamK", "MeshBased", "MLPClassification")

INDEX_ORDER = [2, 3, 0, 1]


def load_schema(path: Path = SCHEMA_PATH) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate(doc: Any, schema: Optional[Dict[str, Any]] = None) -> List[str]:
    """Return a list of human-readable schema violations. Empty means structurally valid.

    This is a *structural* validator on purpose: it catches the mistakes a generator
    makes (wrong root key set, char data types, dangling solution indices, a solution key
    that exists in neither block). Semantic validity — will the assembler actually emit
    this kernel — is decided by `Solution(...)` and by building the library, which
    `--tensilelite` mode delegates to the real classes.
    """
    s = schema or load_schema()
    errs: List[str] = []

    if not isinstance(doc, dict):
        return [f"logic document must be a mapping, got {type(doc).__name__}"]

    got = list(doc.keys())
    want = list(s["root_keys"])
    if got != want:
        missing = [k for k in want if k not in got]
        extra = [k for k in got if k not in want]
        if missing:
            errs.append(f"missing root keys: {missing}")
        if extra:
            errs.append(f"unknown root keys: {extra}")
        if not missing and not extra:
            errs.append(f"root keys out of order; expected {want}")

    if doc.get("MinimumRequiredVersion") != s["minimum_required_version"]:
        errs.append(
            "MinimumRequiredVersion "
            f"{doc.get('MinimumRequiredVersion')!r} != tree version "
            f"{s['minimum_required_version']!r} (use tensilelite.__version__)"
        )

    if doc.get("IndexOrder") != INDEX_ORDER:
        errs.append(f"IndexOrder must be {INDEX_ORDER}, got {doc.get('IndexOrder')!r}")

    if doc.get("LibraryType") not in LIBRARY_TYPES:
        errs.append(f"LibraryType {doc.get('LibraryType')!r} not in {LIBRARY_TYPES}")

    if not _is_int(doc.get("CUCount")) or doc.get("CUCount", 0) <= 0:
        errs.append(f"CUCount must be a positive int, got {doc.get('CUCount')!r}")

    devices = doc.get("DeviceNames")
    if not isinstance(devices, list) or not devices:
        errs.append("DeviceNames must be a non-empty list")
    else:
        for d in devices:
            if not isinstance(d, str) or not d.startswith("Device "):
                errs.append(f"DeviceNames entry {d!r} must look like 'Device 73df'")

    pt = doc.get("ProblemType")
    if not isinstance(pt, dict):
        errs.append("ProblemType must be a mapping")
    else:
        want_pt = set(s["problem_type_keys"])
        missing = sorted(want_pt - set(pt))
        extra = sorted(set(pt) - want_pt)
        if missing:
            errs.append(f"ProblemType missing {len(missing)} keys, e.g. {missing[:6]}")
        if extra:
            errs.append(f"ProblemType has unknown keys: {extra[:6]}")
        for key in ("DataType", "DataTypeA", "DataTypeB", "DestDataType", "ComputeDataType"):
            if key in pt and not _is_int(pt[key]):
                errs.append(f"ProblemType.{key} must be the numeric enum value, got {pt[key]!r}")

    ds = doc.get("DefaultSolution")
    if ds is not None:
        want_ds = set(s["default_solution_keys"])
        unknown = sorted(set(ds) - want_ds)
        if unknown:
            errs.append(f"DefaultSolution has unknown keys: {unknown[:6]}")

    sols = doc.get("Solutions")
    if not isinstance(sols, list) or not sols:
        errs.append("Solutions must be a non-empty list")
        return errs

    known_sol_keys = set(s["solution_keys"]) | set(s.get("default_solution_keys") or ())
    for i, sol in enumerate(sols):
        if not isinstance(sol, dict):
            errs.append(f"Solutions[{i}] must be a mapping")
            continue
        if sol.get("SolutionIndex") != i:
            errs.append(f"Solutions[{i}].SolutionIndex is {sol.get('SolutionIndex')!r}, expected {i}")
        unknown = sorted(set(sol) - known_sol_keys)
        if unknown:
            errs.append(f"Solutions[{i}] has keys present in neither block: {unknown[:6]}")
        isa = sol.get("ISA")
        if not (isinstance(isa, list) and len(isa) == 3 and all(_is_int(x) for x in isa)):
            errs.append(f"Solutions[{i}].ISA must be [major, minor, stepping]")
        wg = sol.get("WorkGroup")
        if not (isinstance(wg, list) and len(wg) == 3):
            errs.append(f"Solutions[{i}].WorkGroup must have 3 entries")
        tt = sol.get("ThreadTile")
        if not (isinstance(tt, list) and len(tt) == 2):
            errs.append(f"Solutions[{i}].ThreadTile must have 2 entries")
        if not _is_int(sol.get("DepthU")) or sol.get("DepthU", 0) <= 0:
            errs.append(f"Solutions[{i}].DepthU must be a positive int")
        emi = sol.get("EnableMatrixInstruction")
        if not isinstance(emi, bool):
            errs.append(f"Solutions[{i}].EnableMatrixInstruction must be a bool")
        mi = sol.get("MatrixInstruction")
        if not isinstance(mi, list):
            errs.append(f"Solutions[{i}].MatrixInstruction must be a list ([] for VALU)")
        elif emi is False and mi:
            errs.append(
                f"Solutions[{i}]: MatrixInstruction {mi!r} with EnableMatrixInstruction=false"
            )
        if emi is False and isinstance(wg, list) and isinstance(tt, list) and len(wg) == 3 and len(tt) == 2:
            # Non-MI tensors are indexed by macro tile = subgroup * thread tile.
            if sol.get("MacroTile0") is not None and sol["MacroTile0"] != wg[0] * tt[0]:
                errs.append(f"Solutions[{i}].MacroTile0 != WorkGroup[0]*ThreadTile[0]")
            if sol.get("MacroTile1") is not None and sol["MacroTile1"] != wg[1] * tt[1]:
                errs.append(f"Solutions[{i}].MacroTile1 != WorkGroup[1]*ThreadTile[1]")
        wf = sol.get("WavefrontSize")
        if wf is not None and wf not in (32, 64):
            errs.append(f"Solutions[{i}].WavefrontSize must be 32 or 64, got {wf!r}")

    exact = doc.get("ExactLogic")
    if exact is not None:
        if not isinstance(exact, list):
            errs.append("ExactLogic must be a list or null")
        else:
            for j, entry in enumerate(exact):
                if not (isinstance(entry, list) and len(entry) == 2):
                    errs.append(f"ExactLogic[{j}] must be [[M,N,batch,K],[index,efficiency]]")
                    continue
                sizes, choice = entry
                if not (isinstance(sizes, list) and len(sizes) == 4 and all(_is_int(x) for x in sizes)):
                    errs.append(f"ExactLogic[{j}] sizes must be 4 ints ordered by IndexOrder")
                if not (isinstance(choice, list) and len(choice) == 2):
                    errs.append(f"ExactLogic[{j}] choice must be [solutionIndex, efficiency]")
                    continue
                idx = choice[0]
                if not _is_int(idx) or not (0 <= idx < len(sols)):
                    errs.append(f"ExactLogic[{j}] references solution {idx!r} of {len(sols)}")

    rl = doc.get("RangeLogic")
    if rl is not None and not isinstance(rl, list):
        errs.append("RangeLogic must be a list or null")

    return errs
