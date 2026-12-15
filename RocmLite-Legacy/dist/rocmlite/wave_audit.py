#!/usr/bin/env python3
"""Wave-width audit for the ROCm fallback sources.

Why this exists
---------------
MOAT (github.com/AMD-Ecosystem/moat) expresses port coverage as *gates*: a port is proven
only when it has run on a wave64 part and on a wave32 part. That is the right shape for a
CUDA port, because a warp is always 32 lanes on NVIDIA and a wavefront is 64 on gfx8/gfx9 and
32 on gfx10+. This project cannot run either gate -- there is no GPU in the build environment --
so what is left is the static half: prove the sources contain no assumption about the width,
so that whichever image the fat binary selects is correct by construction.

The widths, from AMD's architecture and from MOAT's `config/arches.toml`:

    wave64 : gfx8, gfx9   (GCN, CDNA)          native width 64
    wave32 : gfx10, gfx11, gfx12 (RDNA)        native width 32

Two independent things are checked here:

  scan    -- device sources must contain no width-dependent construct: no `warpSize`, no wave
             intrinsics (`__shfl*`, `__ballot*`, `__activemask`, `__match_any*`, `__reduce_*`),
             no lane arithmetic that hardcodes 32/64.
  arches  -- our own capability model (`tools/arch_caps.py`) must agree with that family rule.
             It is a second, independent statement of the same fact, so disagreement is a bug
             in one of them, not a matter of taste.

Usage:
    python3 tools/wave_audit.py --scan runtime compat
    python3 tools/wave_audit.py --arches
    python3 tools/wave_audit.py            # both
Exit status is 1 if a fatal finding remains.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Iterable, List, NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

#: Families whose wavefront is 64 lanes. Everything gfx10+ is 32. This is MOAT's rule
#: (config/arches.toml [wave]); it matches AMD's own architecture split and is used here as an
#: external oracle for arch_caps.py rather than as a source of truth for the hardware.
WAVE64_PREFIXES = ("gfx8", "gfx9")
WAVE32_PREFIXES = ("gfx10", "gfx11", "gfx12")

DEVICE_SUFFIXES = {".hpp", ".cpp", ".h", ".hip", ".cuh"}


class Finding(NamedTuple):
    path: str
    line: int
    rule: str
    severity: str     # "fatal" | "review"
    text: str


#: (regex, severity, why). Deliberately short: every rule here is something MOAT documents as a
#: real cross-width failure, not a style opinion.
RULES = (
    (re.compile(r"\bwarpSize\b"),
     "fatal",
     "warpSize is 64 on gfx8/gfx9 and 32 on gfx10+; device code must not branch on it"),
    (re.compile(r"__shfl(_(up|down|xor|bfly))?(_sync)?\s*\("),
     "fatal",
     "shuffle semantics and the default width follow the wavefront; needs per-width review"),
    (re.compile(r"__ballot(_sync)?\s*\(|__activemask\s*\(|__match_any(_sync)?\s*\("),
     "fatal",
     "lane masks are wavefront-wide: a 64-bit mask in 32-lane code traps under HIP_LAUNCH_BLOCKING"),
    (re.compile(r"__reduce_(add|min|max|and|or|xor)(_sync)?\s*\("),
     "fatal",
     "wave reductions are width-dependent by definition"),
    (re.compile(r"(__popcll|__ffsll|__fns)\s*\("),
     "review",
     "64-bit mask helpers are only meaningful if the mask really is wavefront-wide"),
    (re.compile(r"\bthreadIdx\.x\s*%\s*(32|64)\b|\bthreadIdx\.x\s*/\s*(32|64)\b"),
     "review",
     "lane arithmetic that hardcodes a width"),
    (re.compile(r"\btid\s*%\s*(32|64)\b"),
     "review",
     "lane arithmetic that hardcodes a width"),
)


def strip_comments(text: str) -> str:
    """Prose explaining why a construct is *not* used must not count as using it."""
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def scan_file(path: Path) -> List[Finding]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    body = strip_comments(raw)
    raw_lines = raw.splitlines()
    code_lines = body.splitlines()
    out: List[Finding] = []
    for idx, line in enumerate(code_lines):
        for pattern, severity, why in RULES:
            if pattern.search(line):
                shown = raw_lines[idx].strip() if idx < len(raw_lines) else line.strip()
                out.append(Finding(str(path), idx + 1, why, severity, shown[:110]))
    return out


def scan(paths: Iterable[Path]) -> List[Finding]:
    findings: List[Finding] = []
    for root in paths:
        files = [root] if root.is_file() else sorted(
            p for p in root.rglob("*") if p.suffix in DEVICE_SUFFIXES)
        for path in files:
            findings.extend(scan_file(path))
    return findings


def expected_wave(gfx: str) -> int:
    if gfx.startswith(WAVE64_PREFIXES):
        return 64
    if gfx.startswith(WAVE32_PREFIXES):
        return 32
    raise ValueError(f"no wavefront rule for {gfx}: add the family rather than guessing")


def check_arches() -> List[str]:
    sys.path.insert(0, str(HERE))
    import arch_caps  # noqa: E402  (local import: keeps --scan usable alone)

    problems: List[str] = []
    for gfx, caps in sorted(arch_caps.CAPS.items()):
        try:
            want = expected_wave(gfx)
        except ValueError as exc:
            problems.append(str(exc))
            continue
        if caps.wave != want:
            problems.append(f"{gfx}: arch_caps says wave{caps.wave}, the family rule says wave{want}")
    return problems


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", nargs="+", metavar="PATH",
                    help="files or directories of device code to scan (default: runtime compat)")
    ap.add_argument("--arches", action="store_true", help="check arch_caps wave widths")
    ap.add_argument("--quiet", action="store_true", help="only print problems")
    args = ap.parse_args(argv)

    do_scan = bool(args.scan) or not args.arches
    do_arches = args.arches or not args.scan
    status = 0

    if do_scan:
        targets = [Path(p) for p in (args.scan or ["runtime", "compat"])]
        targets = [t if t.is_absolute() else ROOT / t for t in targets]
        findings = scan(targets)
        fatal = [f for f in findings if f.severity == "fatal"]
        review = [f for f in findings if f.severity == "review"]
        for f in findings:
            print(f"{f.severity.upper():6} {Path(f.path).relative_to(ROOT) if Path(f.path).is_relative_to(ROOT) else f.path}"
                  f":{f.line}: {f.rule}\n       {f.text}")
        if not args.quiet:
            print(f"\nwave audit: {len(fatal)} fatal, {len(review)} to review, "
                  f"across {len(targets)} path(s)")
        status |= 1 if fatal else 0

    if do_arches:
        problems = check_arches()
        for p in problems:
            print(f"FATAL  arches: {p}")
        if not args.quiet:
            print(f"wave widths: {'agree with the gfx8/gfx9=64, gfx10+=32 rule' if not problems else 'DISAGREE'}")
        status |= 1 if problems else 0

    return status


if __name__ == "__main__":
    sys.exit(main())
