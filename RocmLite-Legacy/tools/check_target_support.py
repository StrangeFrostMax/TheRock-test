#!/usr/bin/env python3
"""What does TheRock actually build for a given gfx target, and what is excluded?

TheRock's target table (`cmake/therock_amdgpu_targets.cmake`) associates every gfx target
with a product name, a family, and — crucially — an `EXCLUDE_TARGET_PROJECTS` list naming
projects that are *deliberately not built* for it. That list is the real answer to "what is
missing for my GPU", and it is a fact about this repository, not something to infer.

This tool reads that table (and the status table in SUPPORTED_GPUS.md) and reports it.
It is read-only and needs nothing but Python.

  check_target_support.py --list
  check_target_support.py --target gfx1031
  check_target_support.py --target gfx803          # exits 2: not a target at all

Why it matters for this project: gfx1031 is Release-Ready for the whole core stack
(compiler, runtime, HIP) and excluded only from six libraries, one of which is hipBLASLt.
That is why RocmLite-Legacy patches one project instead of rebuilding a "lean ROCm stack"
out of six standalone clones.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

KEYWORDS = ("FAMILY", "EXCLUDE_TARGET_PROJECTS")

#: Projects whose absence is a compute-library gap rather than a tooling gap. Used only to
#: label rows in the report, never to change behaviour.
COMPUTE_LIBS = {
    "hipBLASLt",
    "hipSPARSELt",
    "rocWMMA",
    "hipTensor",
    "composable_kernel",
    "MIOpen",
    "rocFFT",
    "rocBLAS",
}

_TOKEN_RE = re.compile(r'"([^"]*)"|([^\s()"]+)')


@dataclass
class Target:
    name: str
    product: str = ""
    families: List[str] = field(default_factory=list)
    excludes: List[str] = field(default_factory=list)
    line: int = 0

    @property
    def is_buildable_everywhere(self) -> bool:
        return not self.excludes


def _strip_comments(text: str) -> str:
    """Remove `#` comments, but not inside a quoted string.

    A naive `re.sub(r"#[^\n]*", ...)` corrupts any quoted value containing `#` (product
    names in this table are free-form, and CMake string literals are not comment-aware),
    which silently truncates the block and loses its EXCLUDE list. The synthetic test in
    tests/test_target_support.py pins this behaviour.
    """
    out: List[str] = []
    in_quote = False
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == '"':
            in_quote = not in_quote
            out.append(ch)
        elif ch == "#" and not in_quote:
            while i < len(text) and text[i] != "\n":
                i += 1
            continue
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _call_bodies(text: str, call: str) -> List[tuple[int, str]]:
    """Yield (line_number, body) for each balanced `call(...)` invocation."""
    out: List[tuple[int, str]] = []
    needle = call + "("
    start = 0
    while True:
        i = text.find(needle, start)
        if i < 0:
            return out
        depth = 0
        j = i + len(needle) - 1
        while j < len(text):
            if text[j] == "(":
                depth += 1
            elif text[j] == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        body = text[i + len(needle):j]
        out.append((text.count("\n", 0, i) + 1, body))
        start = j + 1


def parse_targets(path: Path) -> Dict[str, Target]:
    raw = path.read_text(encoding="utf-8")
    targets: Dict[str, Target] = {}
    for line, body in _call_bodies(raw, "therock_add_amdgpu_target"):
        body = _strip_comments(body)
        tokens: List[tuple[str, bool]] = []  # (value, was_quoted)
        for m in _TOKEN_RE.finditer(body):
            if m.group(1) is not None:
                tokens.append((m.group(1), True))
            else:
                tokens.append((m.group(2), False))
        if not tokens:
            continue
        tgt = Target(name=tokens[0][0], line=line)
        rest = tokens[1:]
        if rest and rest[0][1]:
            tgt.product = rest[0][0]
            rest = rest[1:]
        mode = None
        for value, quoted in rest:
            if not quoted and value in KEYWORDS:
                mode = value
                continue
            if mode == "FAMILY":
                tgt.families.append(value)
            elif mode == "EXCLUDE_TARGET_PROJECTS":
                tgt.excludes.append(value)
        targets[tgt.name] = tgt
    return targets


_ROW_RE = re.compile(r"^\|\s*(?P<arch>[^|]+?)\s*\|\s*(?P<target>gfx[0-9A-Za-z]+)\s*\|(?P<cells>.*)\|\s*$")


def parse_supported_gpus(path: Path) -> Dict[str, str]:
    """arch/target -> a compact status string from SUPPORTED_GPUS.md's tables."""
    if not path.is_file():
        return {}
    status: Dict[str, str] = {}
    columns: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.startswith("|") and "LLVM target" in raw:
            columns = [c.strip() for c in raw.strip("|").split("|")]
            continue
        m = _ROW_RE.match(raw)
        if not m or not columns:
            continue
        cells = [c.strip() for c in m.group("cells").split("|")]
        marks = [c for c in cells if c in ("✅", "⬜", "")]
        status[m.group("target")] = f"{len([c for c in marks if c == '✅'])}/{len(marks)} gates"
    return status


def report(target: Target, status: Optional[str]) -> str:
    lines = [
        f"target        : {target.name}",
        f"product       : {target.product}",
        f"families      : {', '.join(target.families) or '(none)'}",
        f"SUPPORTED_GPUS: {status or 'not listed (no CI coverage for this target)'}",
        f"table line    : cmake/therock_amdgpu_targets.cmake:{target.line}",
    ]
    if not target.excludes:
        lines.append("excluded      : (none — every project builds for this target)")
        return "\n".join(lines)

    lines.append(f"excluded      : {len(target.excludes)} project(s)")
    for proj in target.excludes:
        kind = "compute library" if proj in COMPUTE_LIBS else "tool/library"
        note = ""
        if proj == "hipBLASLt":
            note = "  <- RocmLite-Legacy reintroduces this one (patch P5)"
        lines.append(f"                - {proj:<22} ({kind}){note}")
    compute_gap = [p for p in target.excludes if p in COMPUTE_LIBS]
    if compute_gap:
        lines.append("")
        lines.append(f"{len(compute_gap)} compute libraries are absent on this target. Matmul-heavy")
        lines.append("workloads (PyTorch linear/attention) degrade to whatever the framework does")
        lines.append("without them; hipBLASLt is the one RocmLite-Legacy addresses.")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--therock", type=Path, default=here.parent.parent,
                    help="TheRock checkout (default: this repository)")
    ap.add_argument("--target", help="gfx target to report on")
    ap.add_argument("--list", action="store_true", help="list every target")
    args = ap.parse_args(argv)

    table = args.therock / "cmake/therock_amdgpu_targets.cmake"
    if not table.is_file():
        print(f"error: {table} not found (is --therock a TheRock checkout?)", file=sys.stderr)
        return 2
    targets = parse_targets(table)
    status = parse_supported_gpus(args.therock / "SUPPORTED_GPUS.md")

    if args.list:
        width = max((len(t.product) for t in targets.values()), default=10)
        for name in sorted(targets):
            t = targets[name]
            mark = "release-ready" if status.get(name, "").startswith("3/3") else "-"
            print(f"  {name:<10} {t.product:<{width}}  excluded={len(t.excludes):<2} {mark}")
        print(f"\n{len(targets)} targets; {sum(1 for t in targets.values() if t.is_buildable_everywhere)} "
              "build every project")
        return 0

    if not args.target:
        print("error: pass --target <gfx> or --list", file=sys.stderr)
        return 2

    target = targets.get(args.target)
    if target is None:
        print(f"error: '{args.target}' is not a TheRock target.", file=sys.stderr)
        near = sorted(n for n in targets if n[:6] == args.target[:6])
        if near:
            print(f"       same generation: {', '.join(near)}", file=sys.stderr)
        else:
            print("       it cannot be requested at all: therock_validate_amdgpu_targets()")
            print("       rejects unknown names with a FATAL_ERROR, so building the stack for")
            print("       it is a bring-up project, not a configure flag.", file=sys.stderr)
        return 2

    print(report(target, status.get(args.target)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
