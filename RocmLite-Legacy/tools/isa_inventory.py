#!/usr/bin/env python3
"""Per-card inventory of what the two cards' ISAs actually offer, and what this repo uses.

Why this exists
---------------
`tools/arch_caps.py` answers "which capabilities does this target have", one boolean at a
time, for the seven things the library needed to decide a build. That is the right shape for a
build decision and the wrong shape for the question "what is on this card that we are not
using". This tool is the second question: a row per instruction or feature, the evidence for
it existing, whether *this repository* uses it, and what it would buy for inference.

Three kinds of claim, labelled separately
----------------------------------------
  * **ISA facts** -- the instruction exists, or the feature is enabled, for a given gfx. These
    are recorded in `data/isa-transcript.json`, transcribed from an LLVM checkout with the
    sha256 of every file, exactly like `data/rocblaslt-abi.json` transcribes the rocBLASLt ABI.
    `--tree` re-reads a checkout and re-derives them; `--check` verifies the record against
    itself and against the repository.
  * **utilisation facts** -- whether this repository uses the thing. That is a grep, and a grep
    is checkable, so it is checked: a row marked `used` must have its pattern in `runtime/` or
    `compat/`, and a row marked `unused` must not. A utilisation inventory that is written from
    memory is exactly the kind of document that says a wave32 matvec is missing after it has
    been written.
  * **judgement** -- what a thing would buy for AI/ML. Not checkable, marked as judgement in
    the doc, and never a throughput number: this repository publishes instruction counts and
    computed degrees, not times.

What the gating rule is, and why it is not "the encoding exists"
---------------------------------------------------------------
An instruction is offered on a target when two things hold: the encoding exists for that
generation, and the predicate LLVM puts on the pseudo-instruction is satisfied. Both are
recorded per row:

  * `encoding` (default) -- availability is the encoding family. `_vi`, `_gfx6_gfx7` and
    `_gfx7` families are used by gfx8; anything naming `gfx10` is used by gfx10.3.
  * `feature` -- availability is the named `Feature*` being in `FeatureISAVersion<gfx>`'s
    resolved list. This is the only honest rule for the dot instructions: `VOP3P_Real_vi`
    exists because gfx90a has packed math, and gfx803 does not have `v_dot2_i32_i16` even
    though the encoding family line is present.

A row may name both; then the feature decides and the encoding is recorded as the mechanism.

Usage
-----
    python3 tools/isa_inventory.py --check
    python3 tools/isa_inventory.py --write          # regenerate docs/isa-inventory.md
    python3 tools/isa_inventory.py --extract <llvm-src-root>   # rebuild the transcript
    python3 tools/isa_inventory.py --tree <llvm-src-root>      # verify the transcript
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "data" / "isa-transcript.json").is_file() else HERE.parent
TRANSCRIPT = ROOT / "data" / "isa-transcript.json"
INVENTORY = ROOT / "data" / "isa-inventory.json"
DOC = ROOT / "docs" / "isa-inventory.md"

AMDGPU_DIR = "llvm/lib/Target/AMDGPU"
INTRINSICS = "llvm/include/llvm/IR/IntrinsicsAMDGPU.td"

#: td files the transcript is built from. Kept explicit so `--extract` cannot quietly skip one
#: and leave a row ungrounded.
TD_FILES = (
    f"{AMDGPU_DIR}/GCNFeatures.td",
    f"{AMDGPU_DIR}/VOP1Instructions.td",
    f"{AMDGPU_DIR}/VOP2Instructions.td",
    f"{AMDGPU_DIR}/VOP3Instructions.td",
    f"{AMDGPU_DIR}/VOP3PInstructions.td",
    f"{AMDGPU_DIR}/DSInstructions.td",
    f"{AMDGPU_DIR}/SMInstructions.td",
    INTRINSICS,
)

#: Encoding-family tokens that gfx8 (Volcanic Islands) uses. `_gfx7_gfx10` counts because the
#: first half of the multiclass is the SI-encoding definition gfx7..gfx9 share.
GFX8_FAMILY = ("_vi", "_gfx6_gfx7", "_gfx7", "_gfx8")
GFX10_FAMILY = ("gfx10",)

CARDS = ("gfx803", "gfx1031")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- extract


def parse_features(text: str) -> Dict[str, dict]:
    """`defm Dot1Insts : AMDGPUSubtargetFeature<"dot1-insts", "Has v_dot4_i32_i8 ...">`."""
    out = {}
    for m in re.finditer(
        r'defm\s+(\w+)\s*:\s*AMDGPUSubtargetFeature<"([^"]+)",\s*\n?\s*"([^"]+)"', text
    ):
        # `defm Dot1Insts : AMDGPUSubtargetFeature<...>` defines both `Dot1Insts` (the feature
        # bit) and `FeatureDot1Insts` (the thing FeatureSet lists and predicates name). Rows
        # name the latter, so the key is the latter.
        out["Feature" + m.group(1)] = {"token": m.group(2), "description": m.group(3)}
    return out


def parse_feature_sets(text: str) -> Dict[str, List[str]]:
    """Resolve feature sets, following both kinds of implication LLVM uses.

    Two constructs, and missing either one produces a confidently wrong answer:
    `FeatureISAVersion*` (the per-gfx list, which uses `!listconcat(Other.Features, [...])`)
    and `GCNSubtargetFeatureGeneration` (the generation umbrella: `FeatureVolcanicIslands`
    *implies* the VI instruction set, including the SAD family). Resolving only the first says
    gfx803 has no `v_msad_u8`, which is exactly the kind of sentence this tool exists to stop.
    """
    raw: Dict[str, str] = {}
    for m in re.finditer(r"def\s+(FeatureISAVersion\w+)\s*:\s*FeatureSet<\s*(.*?)\s*>;",
                         text, re.S):
        raw[m.group(1)] = m.group(2)
    for m in re.finditer(
        r"def\s+(Feature\w+)\s*:\s*GCNSubtargetFeatureGeneration<.*?\[(.*?)\]\s*>;",
        text, re.S,
    ):
        raw.setdefault(m.group(1), m.group(2))

    resolved: Dict[str, List[str]] = {}

    def resolve(name: str, seen: tuple = ()) -> List[str]:
        if name in resolved:
            return resolved[name]
        if name not in raw or name in seen:
            return []
        body = raw[name]
        names: List[str] = []
        for ref in re.findall(r"(FeatureISAVersion\w+)\.Features", body):
            names += resolve(ref, seen + (name,))
        for feat in re.findall(r"\b(Feature\w+)\b", body):
            if feat.startswith("FeatureISAVersion") or feat == "Features":
                continue
            # A generation umbrella (`FeatureVolcanicIslands`) stands for the instruction set
            # it implies, so it resolves to them rather than being counted as one capability.
            if feat in raw:
                names += resolve(feat, seen + (name,))
            else:
                names.append(feat)
        resolved[name] = sorted(set(names))
        return resolved[name]

    for name in raw:
        resolve(name)
    return resolved


def parse_builtins(text: str) -> Dict[str, str]:
    """`def int_amdgcn_sdot2 : ClangBuiltin<"__builtin_amdgcn_sdot2">` -> {intrinsic: builtin}."""
    out = {}
    for m in re.finditer(r"def\s+(int_amdgcn_\w+)\s*:\s*[^;]*?ClangBuiltin<\"(__builtin_amdgcn_\w+)\">",
                         text, re.S):
        out[m.group(1)] = m.group(2)
    return out


def parse_instructions(directory: Path, names: List[str]) -> Dict[str, List[dict]]:
    """Every `def`/`defm` line for each pseudo name, with the class token after the colon."""
    found: Dict[str, List[dict]] = {n: [] for n in names}
    for td in sorted(directory.glob("*.td")):
        lines = td.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, line in enumerate(lines, 1):
            for name in names:
                # A suffix is allowed because LLVM splits some instructions by generation or by
                # operand selection (`DS_BPERMUTE_B32_vi`, `V_ALIGNBIT_B32_opsel`). Missing those
                # was a real defect here: it made the 580 look as if it had no `ds_bpermute_b32`
                # and the 6700 XT no funnel shift.
                m = re.match(rf"\s*defm?\s+({name}(?:_[A-Za-z0-9]+)?)\s*:", line)
                if not m:
                    continue
                token = None
                kind = re.match(r"\s*defm?\s+\S+\s*:\s*([A-Za-z0-9_]+)", line)
                if kind:
                    token = kind.group(1)
                found[name].append({"file": td.name, "line": idx, "def": m.group(1),
                                    "text": line.strip(), "class": token})
    return found


def extract(root: Path) -> dict:
    """Rebuild the transcript from an LLVM checkout (or the subset of one this reads)."""
    amdgpu = root / AMDGPU_DIR
    files, hashes = [], {}
    for rel in TD_FILES:
        path = root / rel
        if not path.is_file():
            raise SystemExit(f"error: {rel} not found under {root}")
        hashes[rel] = sha256_of(path)

    features = parse_features((amdgpu / "GCNFeatures.td").read_text(encoding="utf-8"))
    sets = parse_feature_sets((amdgpu / "GCNFeatures.td").read_text(encoding="utf-8"))
    by_card = {card: sets.get(card_iso(card), []) for card in CARDS}
    builtins = parse_builtins((root / INTRINSICS).read_text(encoding="utf-8"))

    inventory = json.loads(INVENTORY.read_text(encoding="utf-8"))
    names = sorted({row["pseudo"] for row in inventory["rows"] if row.get("pseudo")})
    instructions = parse_instructions(amdgpu, names)

    return {
        "about": (
            "ISA facts for gfx803 (GCN4, Polaris) and gfx1031 (RDNA2, Navi 22), transcribed "
            "from an LLVM checkout so that tools/isa_inventory.py can derive which instructions "
            "and features each card has without a GPU, a compiler or an internet connection."
        ),
        "provenance": {
            "repository": "llvm/llvm-project",
            "commit": "",  # filled by --extract --commit
            "how": "gh api repos/llvm/llvm-project/contents/<path>?ref=<commit> | base64 -d",
            "note": [
                "The feature sets are the compiler's model of the ISA, not the ISA itself.",
                "A feature missing from a set means LLVM will not assemble the instruction for",
                "that target; it does not by itself prove the silicon cannot do it. Rows that",
                "hit that distinction say so in `note`.",
            ],
        },
        "files": [{"path": rel, "sha256": hashes[rel]} for rel in TD_FILES],
        "features": features,
        "feature_sets": by_card,
        "builtins": builtins,
        "instructions": instructions,
    }


# --------------------------------------------------------------------------- derive


def strip_comments(text: str) -> str:
    """Remove `//` and `/* */` comments so utilisation greps see code only."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def gate(row: dict, card: str, transcript: dict) -> str:
    """`yes`, `encoding-only`, or `no` for one row on one card.

    `encoding-only` is a real, distinct answer: the instruction can be encoded for that
    generation but LLVM's predicate refuses it. It is not a yes and it is not a no.
    """
    iso = transcript["feature_sets"][card]
    feature = row.get("feature")
    if feature:
        return "yes" if feature in iso else "no"

    entries = transcript["instructions"].get(row.get("pseudo") or "", [])
    families = [e["class"] for e in entries if e.get("class")]
    tokens = GFX8_FAMILY if card == "gfx803" else GFX10_FAMILY
    return "yes" if any(tok in fam for fam in families for tok in tokens) else "no"


def card_iso(card: str) -> str:
    return "FeatureISAVersion8_0_3" if card == "gfx803" else "FeatureISAVersion10_3_0"


# --------------------------------------------------------------------------- check


def check(transcript: dict, inventory: dict) -> List[str]:
    problems: List[str] = []

    # 1. provenance is pinned and hashed
    if not re.fullmatch(r"[0-9a-f]{40}", transcript["provenance"].get("commit", "")):
        problems.append("provenance.commit is not a pinned 40-hex commit")
    for entry in transcript["files"]:
        if not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
            problems.append(f"provenance: bad sha256 for {entry['path']}")
    for card in CARDS:
        if not transcript["feature_sets"].get(card):
            problems.append(f"feature set for {card} is missing from the transcript")

    # 2. every row is well formed and its recorded answer matches the derivation
    seen = set()
    for row in inventory["rows"]:
        rid = row.get("id")
        if not rid:
            problems.append(f"row without an id: {row}")
            continue
        key = (rid, row.get("card"))
        if key in seen:
            problems.append(f"duplicate row: {rid} on {row.get('card')}")
        seen.add(key)
        if row.get("card") not in CARDS:
            problems.append(f"{rid}: card must be one of {CARDS}")
            continue
        derived = gate(row, row["card"], transcript)
        recorded = row.get("available")
        if recorded != derived:
            problems.append(
                f"{rid}: row says available={recorded!r} on {row['card']}, "
                f"the evidence derives {derived!r}"
            )
        if row.get("feature") and row["feature"] not in transcript["features"]:
            problems.append(f"{rid}: feature {row['feature']} is not defined in the transcript")
        if row.get("builtin") and row["builtin"] not in transcript["builtins"].values():
            problems.append(f"{rid}: {row['builtin']} is not a clang builtin in the transcript")
        if row.get("pseudo") and derived != "no":
            if not transcript["instructions"].get(row["pseudo"]):
                problems.append(f"{rid}: pseudo {row['pseudo']} has no def in the transcript")

    # 2b. the two rows of one capability describe one primitive, so they must agree about
    #     whether it exists here; a disagreement is a typo, not a nuance.
    states: Dict[str, set] = {}
    for row in inventory["rows"]:
        states.setdefault(row.get("id"), set()).add(row.get("repo"))
    for rid, seen_states in states.items():
        if len(seen_states) > 1:
            problems.append(f"{rid}: rows disagree about repo state: {sorted(seen_states)}")

    # 3. utilisation claims are greps -- of *code*, not of prose. A comment that says a builtin
    #    exists is not a use of it (this repository has a comment explaining `v_perm_b32` on
    #    gfx803, which would otherwise read as "used"), so comments are stripped first, the same
    #    way the ABI ghost-label scan and the staging test do it.
    sources = [(p, strip_comments(p.read_text(encoding="utf-8", errors="replace")))
               for d in ("runtime", "compat") for p in sorted((ROOT / d).rglob("*.*"))]
    for row in inventory["rows"]:
        patterns = row.get("repo_patterns") or []
        hits = [(p, pat) for p, text in sources for pat in patterns if pat in text]
        state = row.get("repo")
        if state == "used" and not hits:
            problems.append(f"{row['id']}: marked used, none of {patterns} appears in runtime/ or compat/")
        if state == "unused" and hits:
            where = ", ".join(sorted({str(p.relative_to(ROOT)) for p, _ in hits})[:3])
            problems.append(f"{row['id']}: marked unused, but {hits[0][1]!r} appears in {where}")
        if state == "partial" and not hits:
            problems.append(f"{row['id']}: marked partial, but nothing of {patterns} is present")
        if state not in ("used", "unused", "partial", "absent"):
            problems.append(f"{row['id']}: repo state {state!r} is not one of used/unused/partial/absent")

    # 4. the doc says what the data says
    if DOC.is_file():
        text = DOC.read_text(encoding="utf-8")
        for row in inventory["rows"]:
            if row["id"] not in text:
                problems.append(f"{row['id']} is in the inventory but not in docs/isa-inventory.md")
        if render_table(inventory) not in text:
            problems.append("docs/isa-inventory.md is out of date: run --write")
    else:
        problems.append("docs/isa-inventory.md is missing")

    return problems


def verify_tree(transcript: dict, root: Path) -> List[str]:
    """Re-derive the transcript from a checkout and compare. Skips nothing quietly."""
    problems: List[str] = []
    for entry in transcript["files"]:
        path = root / entry["path"]
        if not path.is_file():
            problems.append(f"missing in tree: {entry['path']}")
            continue
        digest = sha256_of(path)
        if digest != entry["sha256"]:
            problems.append(f"sha256 differs for {entry['path']}: tree has {digest}, "
                            f"transcript recorded {entry['sha256']}")
    if problems:
        return problems

    rebuilt = extract(root)
    rebuilt["provenance"]["commit"] = transcript["provenance"]["commit"]
    for section in ("features", "feature_sets", "builtins"):
        if rebuilt[section] != transcript[section]:
            problems.append(f"{section} differs from the checkout")
    for name, rows in transcript["instructions"].items():
        if rebuilt["instructions"].get(name) != rows:
            problems.append(f"instruction {name} differs from the checkout")
    return problems


# --------------------------------------------------------------------------- render

MARK_BEGIN = "<!-- BEGIN INVENTORY (generated by tools/isa_inventory.py --write) -->"
MARK_END = "<!-- END INVENTORY -->"

SYMBOL = {"yes": "yes", "no": "—", "encoding-only": "enc only"}


def render_table(inventory: dict) -> str:
    by_id = {(r["id"], r["card"]): r for r in inventory["rows"]}
    lines = ["| what | instruction / feature | builtin | gfx803 | gfx1031 | implemented here |",
             "| --- | --- | --- | --- | --- | --- |"]
    for row in inventory["rows"]:
        if row["card"] != "gfx803":
            continue
        twin = by_id.get((row["id"], "gfx1031"))
        g803 = SYMBOL[row["available"]]
        g1031 = SYMBOL[twin["available"]] if twin else "n/a"
        builtin = row.get("builtin") or (twin or {}).get("builtin") or "—"
        instr = f"`{row['pseudo']}`" if row.get("pseudo") else "—"
        state = row.get("repo") if twin is None or twin.get("repo") == row.get("repo") else \
            f"{row.get('repo')} / {twin.get('repo')}"
        # A `|` inside a cell ends the cell, so `a & b | c` has to be escaped or the table breaks
        # in a way that looks like a formatting accident and is actually a lost row.
        cell = lambda t: str(t).replace("|", "\\|")  # noqa: E731
        lines.append(f"| **{cell(row['id'])}** — {cell(row['what'])} | {instr} | `{builtin}` | "
                     f"{g803} | {g1031} | {state} |")
    return "\n".join(lines)


def render_sections(inventory: dict) -> str:
    """The table, then one line per capability rather than one per (capability, card)."""
    out = [render_table(inventory)]
    return "\n".join(out)


def write_doc(inventory: dict) -> None:
    text = DOC.read_text(encoding="utf-8")
    body = f"{MARK_BEGIN}\n{render_sections(inventory)}\n{MARK_END}"
    if MARK_BEGIN in text:
        text = re.sub(re.escape(MARK_BEGIN) + r".*?" + re.escape(MARK_END), body, text, flags=re.S)
    else:
        text = text + "\n" + body + "\n"
    DOC.write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------- main


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="verify the record and the doc")
    ap.add_argument("--write", action="store_true", help="regenerate the doc's table")
    ap.add_argument("--extract", metavar="LLVM_ROOT", help="rebuild the transcript from a checkout")
    ap.add_argument("--tree", metavar="LLVM_ROOT", help="re-read a checkout and compare")
    ap.add_argument("--commit", help="llvm commit for --extract")
    args = ap.parse_args(argv)

    if args.extract:
        root = Path(args.extract)
        snap = extract(root)
        if args.commit:
            snap["provenance"]["commit"] = args.commit
        elif TRANSCRIPT.is_file():
            snap["provenance"]["commit"] = json.loads(
                TRANSCRIPT.read_text(encoding="utf-8"))["provenance"]["commit"]
        TRANSCRIPT.write_text(json.dumps(snap, indent=1) + "\n", encoding="utf-8")
        print(f"transcript: {TRANSCRIPT} ({len(snap['instructions'])} instructions, "
              f"{len(snap['builtins'])} builtins)")
        return 0

    transcript = json.loads(TRANSCRIPT.read_text(encoding="utf-8"))
    inventory = json.loads(INVENTORY.read_text(encoding="utf-8"))

    if args.write:
        write_doc(inventory)
        print(f"doc: {DOC}")

    problems: List[str] = []
    if args.tree:
        tree = Path(args.tree)
        if not tree.is_dir():
            print(f"not a directory: {tree}", file=sys.stderr)
            return 2
        problems += verify_tree(transcript, tree)
        print(f"checked against tree {tree}")
    if args.check or not (args.write or args.tree):
        problems += check(transcript, inventory)

    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print(f"  - {p}")
        return 1

    print("ISA inventory: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
