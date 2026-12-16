#!/usr/bin/env python3
"""Which rocBLASLt descriptor surface the fallback owns, generated from the recorded ABI.

The idea is FEX's, at a much smaller scale. FEX does not hand-write its guest/host thunk pair for
a library: `ThunkLibs/` generates it from the library's own headers, so a 1:1 forward is
mechanical and the ABI is transcribed once. The failure that discipline prevents is the one this
repository has already had -- a name believed correct until a build said otherwise, and an
epilogue switch whose case labels belonged to a *different enum* from the field it switched on
(`HIPBLASLT_EPILOGUE_*` labels for a `rocblaslt_epilogue` field, plus one label that exists in
neither enum).

Here the "library" is rocBLASLt's matmul descriptor, there is one call site, and the transcript
already exists: `data/rocblaslt-abi.json`, recording each struct's field *types* and each enum's
values. So this tool does the part a generator would do -- compare what the code mentions against
what the transcript declares -- and prints the table such a generator would emit:

    per switch: the field it reads, the enum its labels must come from, which values are
                handled, and which fall through to `default:` and are therefore declined.

Four ways to fail, each with the file and line:

  1. **A field read the pin does not declare.** `abi_contract.py --check` cannot see this: it
     compares the stub against the transcript, and the stub is generated from the same file.
  2. **A `case` label from the wrong enum.** The historical bug, checked mechanically: the label's
     enum is looked up from the switched field's declared type and must match.
  3. **A value that reaches no case and no `default:`.** Then it falls through silently, which is
     the silent-fallback shape this project forbids -- the question is not "did it crash" but
     "was it refused on purpose".
  4. **A constant that looks like an ABI value but is not one.** Prefixes are derived from the
     transcript, not hard-coded, so a build macro such as `ROCBLASLT_NONWMMA_VERBOSE` is ignored
     while a drift in the real name is still caught.

`--check` exits 1; `--report` prints the table. Neither needs a device, a compiler or a network --
only the transcript and the sources that read it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Same resolution as `abi_contract.py`: in the tree the tools live in `tools/` and the records in
# `data/`; in the shipped bundle both sit in `rocmlite/`, so the tool finds its data beside itself.
ROOT = HERE if (HERE / "data" / "rocblaslt-abi.json").is_file() else HERE.parent
ABI = ROOT / "data" / "rocblaslt-abi.json"
DEFAULT_SOURCES = ("runtime/non_wmma_policy.hpp", "runtime/non_wmma_dispatch.cpp")

CONSTANT = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b")
POINTER_READ = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*->\s*([A-Za-z_][A-Za-z0-9_]*)")
SWITCH = re.compile(r"\bswitch\s*\(([^)]*)\)")
CASE = re.compile(r"\bcase\s+([A-Za-z_][A-Za-z0-9_]*)\s*:")
DEFAULT_LABEL = re.compile(r"\bdefault\s*:")


def strip_comments(text: str) -> str:
    """Blank comments out, preserving newlines so line numbers still mean something.

    The project's own rule, learned the hard way: a grep check that does not strip comments reads
    its own documentation. `non_wmma_policy.hpp` discusses `HIPBLASLT_EPILOGUE_GELUTANH` in a
    comment precisely because it must never appear in code.
    """
    out = []
    i = 0
    n = len(text)
    while i < n:
        two = text[i:i + 2]
        if two == "//":
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif two == "/*":
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("".join("\n" if ch == "\n" else " " for ch in text[i:j]))
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def block_after(text: str, start: int) -> str:
    """The text of the brace-delimited block that follows `start`, or "" if there is none.

    Counting braces is what keeps a nested switch's labels from being attributed to its parent,
    and a case label after a switch's end from being attributed to it at all.
    """
    open_at = text.find("{", start)
    if open_at < 0:
        return ""
    depth = 0
    for i in range(open_at, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[open_at:i + 1]
    return text[open_at:]


class Transcript:
    def __init__(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        self.fields: dict[str, list[str]] = {}
        self.field_type: dict[str, str] = {}
        for struct, body in data.get("structs", {}).items():
            for field, ftype in body.get("fields", []):
                self.fields.setdefault(field, []).append(struct)
                self.field_type.setdefault(field, ftype)
        self.enums: dict[str, dict[str, int]] = {}
        for enum, body in data.get("enums", {}).items():
            if isinstance(body, dict):
                self.enums[enum] = dict(body)
            elif isinstance(body, list):
                self.enums[enum] = {name: index for index, name in enumerate(body)}
        self.const_enum: dict[str, str] = {}
        for enum, values in self.enums.items():
            for name in values:
                self.const_enum[name] = enum
        # A family prefix per enum, from the longest common prefix of its own values: this is what
        # lets a *macro* that happens to start with a similar word be ignored without a hard-coded
        # exception list.
        self.family: dict[str, str] = {}
        for enum, values in self.enums.items():
            if values:
                self.family[enum] = _common_prefix(list(values))
        self.prefixes = sorted({p for p in self.family.values() if p}, key=len, reverse=True)

    def enum_of_field(self, field: str) -> str | None:
        ftype = self.field_type.get(field)
        return ftype if ftype in self.enums else None

    def enum_of_variable(self, text: str, name: str) -> str | None:
        """The enum a local or a parameter was declared with.

        Half the switches here are on a parameter (`switch(in)` in `fusedEpilogue`), so resolving
        only field types would leave the epilogue switch -- the one that historically had the bug --
        unchecked. The declaration is in the same file, one line above.
        """
        for enum in self.enums:
            if re.search(rf"\b{re.escape(enum)}\s+{re.escape(name)}\b", text):
                return enum
        return None

    def looks_like_a_value(self, name: str) -> bool:
        return any(name.startswith(prefix) for prefix in self.prefixes)


def _common_prefix(names: list[str]) -> str:
    if not names:
        return ""
    prefix = names[0]
    for name in names[1:]:
        while not name.startswith(prefix):
            prefix = prefix[:-1]
            if not prefix:
                return ""
    return prefix


def analyse(transcript: Transcript, sources: list[Path]) -> dict:
    problems: list[str] = []
    field_reads: dict[str, list[str]] = {}
    switches: list[dict] = []
    unknown_constants: list[str] = []

    for path in sources:
        raw = path.read_text(encoding="utf-8")
        clean = strip_comments(raw)
        rel = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name

        for m in POINTER_READ.finditer(clean):
            obj, field = m.group(1), m.group(2)
            field_reads.setdefault(field, []).append(f"{rel}:{line_of(clean, m.start())} ({obj})")
            if field not in transcript.fields:
                problems.append(
                    f"{rel}:{line_of(clean, m.start())}: reads `{obj}->{field}`, "
                    f"which the recorded ABI does not declare")

        for m in CONSTANT.finditer(clean):
            name = m.group(0)
            if transcript.looks_like_a_value(name) and name not in transcript.const_enum:
                unknown_constants.append(f"{rel}: {name}")

        for m in SWITCH.finditer(clean):
            expr = " ".join(m.group(1).split())
            body = block_after(clean, m.end())
            labels = [c.group(1) for c in CASE.finditer(body)]
            entry = {
                "file": rel,
                "line": line_of(clean, m.start()),
                "expr": expr,
                "labels": labels,
                "default": bool(DEFAULT_LABEL.search(body)),
                "enum": None,
                "field": None,
            }
            bare = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)", expr)
            if bare:
                entry["enum"] = transcript.enum_of_variable(clean, bare.group(1))
                entry["field"] = bare.group(1)
            field_match = re.search(r"->\s*([A-Za-z_][A-Za-z0-9_]*)", expr)
            if field_match:
                field = field_match.group(1)
                entry["field"] = field
                entry["enum"] = transcript.enum_of_field(field)
                if entry["enum"] is None and field in transcript.field_type:
                    problems.append(
                        f"{rel}:{line_of(clean, m.start())}: switches on `{field}`, whose recorded "
                        f"type `{transcript.field_type[field]}` is not an enum in the transcript")
            switches.append(entry)

            for label in labels:
                if label not in transcript.const_enum:
                    if transcript.looks_like_a_value(label):
                        problems.append(
                            f"{rel}: `case {label}` is not a value of any recorded enum")
                    continue
                if entry["enum"] and transcript.const_enum[label] != entry["enum"]:
                    problems.append(
                        f"{rel}: `case {label}` is a `{transcript.const_enum[label]}` value, but "
                        f"the switch is on `{field}`, which is a `{entry['enum']}`")

            if entry["enum"]:
                handled = {l for l in labels if transcript.const_enum.get(l) == entry["enum"]}
                declined = set(transcript.enums[entry["enum"]]) - handled
                entry["handled"], entry["declined"] = handled, declined
                if declined and not entry["default"]:
                    problems.append(
                        f"{rel}:{entry['line']}: `{expr}` has no `default:` and "
                        f"{len(declined)} value(s) reach no case, e.g. {sorted(declined)[0]}")
            else:
                entry["handled"], entry["declined"] = set(labels), set()

    for unknown in sort_uniq(unknown_constants):
        problems.append(f"{unknown} is not a value of any recorded enum")

    return {"problems": problems, "field_reads": field_reads, "switches": switches}


def sort_uniq(items: list[str]) -> list[str]:
    return sorted(set(items))


def report(result: dict, transcript: Transcript) -> str:
    lines = ["descriptor fields the fallback reads"]
    for field in sorted(result["field_reads"]):
        owners = transcript.fields.get(field) or ["<undeclared>"]
        lines.append(f"  {field:<16} {', '.join(sorted(owners)):<28} "
                     f"{', '.join(result['field_reads'][field])}")
    lines.append("")
    lines.append("switches over the descriptor")
    for sw in result["switches"]:
        enum = sw["enum"] or "<unresolved>"
        total = len(transcript.enums.get(sw["enum"], {})) if sw["enum"] else 0
        lines.append(f"  {sw['file']}:{sw['line']}  switch({sw['expr']})  -> {enum}")
        if sw["enum"]:
            lines.append(f"      {len(sw['handled'])}/{total} handled, "
                         f"{len(sw['declined'])} declined by "
                         f"{'`default:`' if sw['default'] else '**nothing** (no default)'}")
            for name in sorted(sw["declined"]):
                lines.append(f"      declined: {name}")
    return "\n".join(lines)


_TRANSCRIPT: Transcript


def main(argv: list[str] | None = None) -> int:
    global _TRANSCRIPT
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--abi", type=Path, default=ABI, help="the recorded ABI transcript")
    parser.add_argument("--source", type=Path, action="append", default=None,
                        help="a source file to scan (repeatable); default: the two that read the ABI")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="exit 1 on any drift (default)")
    mode.add_argument("--report", action="store_true", help="print the owned/declined table")
    args = parser.parse_args(argv)

    if not args.abi.is_file():
        print(f"dispatch surface: no transcript at {args.abi}", file=sys.stderr)
        return 2
    _TRANSCRIPT = Transcript(args.abi)

    sources = args.source or [ROOT / name for name in DEFAULT_SOURCES]
    missing = [str(s) for s in sources if not s.is_file()]
    if missing:
        print(f"dispatch surface: missing source(s): {', '.join(missing)}", file=sys.stderr)
        return 2

    result = analyse(_TRANSCRIPT, sources)
    if args.report:
        print(report(result, _TRANSCRIPT))
    if result["problems"]:
        print(f"dispatch surface: {len(result['problems'])} problem(s)", file=sys.stderr)
        for problem in result["problems"]:
            print(f"  {problem}", file=sys.stderr)
        return 1
    if not args.report:
        print(f"dispatch surface: OK ({len(result['field_reads'])} field(s), "
              f"{len(result['switches'])} switch(es))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
