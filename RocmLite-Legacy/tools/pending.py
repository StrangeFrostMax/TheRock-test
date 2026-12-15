#!/usr/bin/env python3
"""Every test that cannot run here, and every "if it comes back X, do Y" the docs contain.

Two things in this repository are conditional, and until now both were spread across nine pages:

  * **pending tests** -- checks that exist and skip in this environment because they need a GPU, a
    compiler, an external checkout, or a third-party module. Each has a *reason* and a *way to run
    it*, and the reason is the interesting part: "skipped" is not "passed".
  * **conditional next steps** -- the numbered lists under headings like "What would make this page
    change" and "What to measure first". Each is a decision waiting on a measurement: the page says
    what number would change it, and this file says which page, in what order, and what would have
    to be run to get it.

Neither list is retyped here. Both are *extracted* -- the skip reasons from the tests themselves,
the conditional items from the pages' own headings -- so the register cannot claim something the
tree does not say, and a new skip or a new numbered item shows up in `--check` before it can be
forgotten. That is the same discipline as `tools/isa_inventory.py`: the doc is generated from the
record, and the record is generated from the sources.

    python3 tools/pending.py --check      # fail if the record or the doc is stale
    python3 tools/pending.py --write      # regenerate data/pending.json and the doc's section

What this deliberately does not do: judge. It does not reorder the pages' priorities, predict which
gate will pass, or turn "needs a GPU" into "will pass on a GPU". It answers *what is left* and *what
would settle it*, and nothing else.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "data" / "pending.json").is_file() else HERE.parent
RECORD = ROOT / "data" / "pending.json"
DOC = ROOT / "docs" / "pending.md"
TESTS = ROOT / "tests"
VERIFY = ROOT / "verify"

BEGIN = "<!-- BEGIN PENDING -->"
END = "<!-- END PENDING -->"

#: The headings whose following numbered list is a set of conditional next steps. Matched against
#: the page's own heading text, so a page that renames its section stops being counted and this
#: list has to be updated deliberately rather than silently.
CONDITIONAL_HEADINGS = (
    "What would make this page change",
    "What to measure first",
    "What to use next",
    "The measurement that would settle it",
    "What is *not* proven, and how it would be",
)

#: The external trees a check can be pointed at, and the script that fetches one. The script is
#: checked for existence: a register that tells a reader to run a script that does not exist is
#: worse than one that says nothing.
EXTERNAL_TREES = (
    {
        "env": "ROCMLITE_LLVM_TREE",
        "what": "an LLVM checkout, for the ISA inventory's faithful re-read",
        "script": "setup_llvm_subset.sh",
        "runs": "python3 tools/isa_inventory.py --tree <dir>",
        "needs": "network, once (8 .td files, ~1 MB)",
    },
    {
        "env": "rocm-libraries checkout",
        "what": "the pinned rocm-libraries slice, for the ABI contract and the patcher",
        "script": "setup_reference_tree.sh",
        "runs": "python3 tools/abi_contract.py --tree <dir>",
        "needs": "network, once (~12 files at the pin)",
    },
)

#: Tools that need a third-party module this repo does not vendor.
SOFT_REQUIREMENTS = (
    {"module": "yaml", "package": "PyYAML", "tests": 18, "why": "the generated library logic is YAML"},
)

#: Gates. `needs` is what the script itself checks for -- read from its source, not asserted here.
GATE_GLOB = "gate*.sh"


def strip_markdown(text: str) -> str:
    return re.sub(r"`([^`]*)`", r"\1", text)


def find_skip_reasons() -> list[dict]:
    """Every `skipTest(...)` in `tests/`, with the test that owns it.

    The reason string is taken verbatim: a register that paraphrases a skip reason is a second
    source of truth for why something did not run.
    """
    out: list[dict] = []
    for path in sorted(TESTS.glob("test_*.py")):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"skipTest\(\s*(f?)\"((?:[^\"\\]|\\.)*)\"", text):
            # An f-string's reason interpolates a value; the register records the sentence around the
            # interpolation rather than the expression that filled it, because the expression is not
            # the reason.
            reason = re.sub(r"\{[^}]*\}", "\u2026", match.group(2))
            # The enclosing `def` (the nearest one above the call).
            before = text[: match.start()]
            defs = re.findall(r"def (\w+)\(", before)
            out.append(
                {
                    "file": path.name,
                    "test": defs[-1] if defs else "?",
                    "reason": reason,
                    "dynamic": match.group(1) == "f",
                }
            )
    return out


def find_conditional_items() -> list[dict]:
    """Every numbered item under a conditional heading, with its page and its headline.

    The text is kept verbatim and wrapped as one line: the pages are the source, and a register
    that shortens an argument is how an argument gets lost.
    """
    out: list[dict] = []
    for path in sorted((ROOT / "docs").glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        heading = None
        for i, line in enumerate(lines):
            if line.startswith("## "):
                title = line[3:].strip()
                heading = next((h for h in CONDITIONAL_HEADINGS if h in title), None)
                continue
            if heading is None:
                continue
            item = re.match(r"\s*(\d+)\.\s+(.*)", line)
            if not item:
                continue
            index = int(item.group(1))
            body = item.group(2).strip()
            # Continuation lines are indented; they belong to the item until a blank line or a
            # new numbered entry.
            j = i + 1
            while j < len(lines) and lines[j].startswith("   ") and not re.match(r"\s*\d+\.\s", lines[j]):
                body += " " + lines[j].strip()
                j += 1
            headline = re.match(r"\*\*(.+?)\*\*", body)
            out.append(
                {
                    "doc": path.name,
                    "section": heading,
                    "index": index,
                    "headline": strip_markdown(headline.group(1) if headline else body[:60]),
                    "text": " ".join(strip_markdown(body).split()),
                }
            )
    return out


def find_gates() -> list[dict]:
    out: list[dict] = []
    for path in sorted(VERIFY.glob(GATE_GLOB)):
        text = path.read_text(encoding="utf-8", errors="replace")
        needs = []
        for token, label in (
            ("rocminfo", "ROCm runtime (rocminfo)"),
            ("hipcc", "hipcc"),
            ("rocm-sdk", "an installed SDK"),
            ("python3", "python3"),
            ("torch", "torch"),
        ):
            if token in text:
                needs.append(label)
        out.append({"script": f"verify/{path.name}", "needs": needs, "exists": True})
    return out


def build() -> dict:
    return {
        "about": [
            "Every check that skips in this environment, and every conditional next step the pages",
            "state. Generated by tools/pending.py from the tests and the pages themselves; run",
            "--check to see whether it is stale.",
        ],
        "skips": find_skip_reasons(),
        "external_trees": [
            {**t, "script_exists": (ROOT / t["script"]).is_file()} for t in EXTERNAL_TREES
        ],
        "soft_requirements": list(SOFT_REQUIREMENTS),
        "gates": find_gates(),
        "conditional": find_conditional_items(),
    }


# --------------------------------------------------------------------------- render


def render(record: dict) -> str:
    lines: list[str] = []
    skips = record["skips"]
    soft = record["soft_requirements"]
    trees = record["external_trees"]
    gates = record["gates"]
    cond = record["conditional"]

    total_soft = sum(s["tests"] for s in soft)
    lines.append(f"{len(skips)} skip sites, {len(soft)} optional module ({total_soft} tests), "
                 f"{len(trees)} external trees, {len(gates)} gates, {len(cond)} conditional items.")

    lines.append("")
    lines.append("### Skips, and why each one is a skip")
    lines.append("")
    lines.append("| test | file | skips when |")
    lines.append("| --- | --- | --- |")
    seen: set[tuple[str, str]] = set()
    for s in skips:
        key = (s["file"], s["test"])
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"| `{s['test']}` | `{s['file']}` | {s['reason']} |")

    lines.append("")
    lines.append("### External trees, and the script that fetches one")
    lines.append("")
    lines.append("| tree | what it unlocks | fetch | then | needs |")
    lines.append("| --- | --- | --- | --- | --- |")
    for t in trees:
        script = f"`{t['script']}`" if t["script_exists"] else f"**missing: `{t['script']}`**"
        lines.append(f"| `{t['env']}` | {t['what']} | {script} | `{t['runs']}` | {t['needs']} |")

    lines.append("")
    lines.append("### Optional modules")
    lines.append("")
    for s in soft:
        lines.append(f"- **{s['package']}** (`import {s['module']}`): {s['tests']} tests, because {s['why']}.")
        lines.append(f"  `python3 -m pip install --user {s['package'].lower()}`")

    lines.append("")
    lines.append("### Gates, and what each one needs")
    lines.append("")
    lines.append("| gate | needs |")
    lines.append("| --- | --- |")
    for g in gates:
        needs = ", ".join(g["needs"]) if g["needs"] else "nothing beyond a shell"
        lines.append(f"| `{g['script']}` | {needs} |")

    lines.append("")
    lines.append("### Conditional next steps")
    lines.append("")
    lines.append("Each row is a measurement that would settle a decision. The text is the page's own, "
                 "not a summary of it.")
    lines.append("")
    lines.append("| page | # | what would settle it |")
    lines.append("| --- | --- | --- |")
    for c in cond:
        lines.append(f"| `{c['doc']}` | {c['index']} | {c['headline']} |")
    return "\n".join(lines)


def apply_to_doc(record: dict) -> str:
    text = DOC.read_text(encoding="utf-8") if DOC.is_file() else (
        "# What is pending, and what would settle it\n\n"
        "Generated by `tools/pending.py`; do not edit between the markers.\n\n"
        f"{BEGIN}\n{END}\n"
    )
    if BEGIN not in text or END not in text:
        raise SystemExit(f"{DOC}: missing {BEGIN} / {END} markers")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    return f"{head}{BEGIN}\n{render(record)}\n{END}{tail}"


# --------------------------------------------------------------------------- main


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if the record or the doc is stale")
    ap.add_argument("--write", action="store_true", help="regenerate the record and the doc")
    args = ap.parse_args(argv)

    if not args.check and not args.write:
        ap.error("one of --check or --write is required")

    record = build()
    rendered = apply_to_doc(record)
    problems: list[str] = []

    for t in record["external_trees"]:
        if not t["script_exists"]:
            problems.append(f"{t['script']} is named by the register and does not exist")

    if args.write:
        RECORD.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        DOC.write_text(rendered, encoding="utf-8")
        print(f"wrote {RECORD.relative_to(ROOT)} and {DOC.relative_to(ROOT)}")
    else:
        if not RECORD.is_file():
            problems.append(f"{RECORD.relative_to(ROOT)} is missing: run --write")
        else:
            on_disk = json.loads(RECORD.read_text(encoding="utf-8"))
            for key in ("skips", "conditional", "gates", "external_trees"):
                if on_disk.get(key) != record[key]:
                    problems.append(f"{key} changed in the tree since the record was written")
        if not DOC.is_file():
            problems.append(f"{DOC.relative_to(ROOT)} is missing: run --write")
        elif apply_to_doc(json.loads(RECORD.read_text(encoding="utf-8"))) != DOC.read_text(
            encoding="utf-8"
        ):
            problems.append("the doc's section does not match the record: run --write")

    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        return 1
    print(f"pending: OK ({len(record['skips'])} skips, {len(record['conditional'])} conditional items)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
