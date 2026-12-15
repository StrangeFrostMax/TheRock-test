#!/usr/bin/env python3
"""Inventory the device-code payload of an installed ROCm SDK, a wheel, or a library dir.

Why this exists: "do we need to hack the bytecode too?" is a question about *what device
code actually ships*. You cannot answer it by reading CMake. You answer it by looking at
the payload: for every library, which `gfx*` code objects are present, and in what form
(Tensile YAML logic, `.hsaco` bundles, MIOpen solver DB, `.so` with embedded kernels).

This is also the first thing to run after installing the `rocm-sdk-devel` wheel, because a
wheel that ships host libraries but no code object for your GPU looks perfectly healthy
until the first kernel launch. The command that turns that into a fact:

    inspect_sdk.py /path/to/site-packages/_rocm_sdk_devel --require gfx1031,gfx906

Exit codes: 0 = inventory produced; 1 = some library with device code lacks a required
target; 2 = usage error / nothing found.

Nothing here needs ROCm, a GPU, or network access.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple

GFX_RE = re.compile(r"gfx[0-9a-f]{2,4}", re.IGNORECASE)
GFX_BYTES_RE = re.compile(rb"gfx[0-9a-f]{2,4}", re.IGNORECASE)

#: File kinds that carry executable device code.
KERNEL_EXT = {".hsaco", ".co", ".cubin", ".yaml", ".dat", ".bin", ".s", ".asm", ".json"}
HOST_EXT = {".so", ".a", ".dll", ".lib"}
#: Names that identify a component inside a path.
KNOWN = (
    "hipblaslt", "rocblas", "hipblas", "miopen", "rocfft", "hipfft", "rocrand", "hiprand",
    "rocprim", "hipcub", "rocthrust", "rocsparse", "hipsparse", "hipsparselt", "rocsolver",
    "rocalution", "rocwmma", "composablekernel", "hiptensor", "rccl", "rocshmem", "rpp",
    "hipdnn", "rocroller", "tensile", "origami", "migraphx", "rocprofiler", "rocm_sysdeps",
)
#: Files larger than this are scanned only by name (we are looking for markers, not data).
SCAN_LIMIT = 8 * 1024 * 1024
#: Directories whose contents are never device payload.
SKIP_DIRS = {"__pycache__", ".git", "include", "headers", "cmake", "pkgconfig"}


@dataclass
class Entry:
    name: str            # path inside the payload (posix style)
    size: int
    archs: Set[str] = field(default_factory=set)
    kind: str = "other"


def classify(name: str) -> str:
    suffix = Path(name).suffix.lower()
    if suffix in KERNEL_EXT:
        return "kernel-data"
    if suffix in HOST_EXT:
        return "host"
    return "other"


def component_of(name: str) -> str:
    low = name.lower()
    best, best_len = None, 0
    for known in KNOWN:
        if known in low and len(known) > best_len:
            best, best_len = known, len(known)
    if best:
        return best
    parts = [p for p in name.split("/") if p]
    if len(parts) >= 3:
        return "/".join(parts[:2])
    return parts[0] if parts else "?"


def scan_bytes(blob: bytes) -> Set[str]:
    return {m.group(0).decode("ascii", "ignore").lower() for m in GFX_BYTES_RE.finditer(blob)}


def iter_dir(root: Path) -> Iterator[Tuple[str, int, Optional[bytes]]]:
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.relative_to(root).parts[:-1]):
            continue
        rel = p.relative_to(root).as_posix()
        size = p.stat().st_size
        blob = None
        if classify(rel) in ("kernel-data", "host") and size <= SCAN_LIMIT:
            try:
                blob = p.read_bytes()
            except OSError:
                blob = None
        yield rel, size, blob


def iter_wheel(path: Path) -> Iterator[Tuple[str, int, Optional[bytes]]]:
    with zipfile.ZipFile(path) as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            if info.is_dir():
                continue
            rel = info.filename
            if any(part in SKIP_DIRS for part in rel.split("/")[:-1]):
                continue
            blob = None
            if classify(rel) in ("kernel-data", "host") and info.file_size <= SCAN_LIMIT:
                try:
                    with zf.open(info) as fh:
                        blob = fh.read()
                except (OSError, RuntimeError):
                    blob = None
            yield rel, info.file_size, blob


def inventory(entries: Iterable[Tuple[str, int, Optional[bytes]]]) -> Dict[str, dict]:
    comps: Dict[str, dict] = defaultdict(
        lambda: {"files": 0, "bytes": 0, "kernels": 0, "host": 0, "archs": set(), "formats": set()}
    )
    for name, size, blob in entries:
        comp = component_of(name)
        kind = classify(name)
        c = comps[comp]
        c["files"] += 1
        c["bytes"] += size
        if kind == "kernel-data":
            c["kernels"] += 1
            c["formats"].add(Path(name).suffix.lower())
        elif kind == "host":
            c["host"] += 1
        archs = {a for a in GFX_RE.findall(name)}
        archs = {a.lower() for a in archs}
        if blob:
            archs |= scan_bytes(blob)
        c["archs"] |= archs
    for c in comps.values():
        c["archs"] = sorted(c["archs"])
        c["formats"] = sorted(c["formats"])
    return dict(sorted(comps.items()))


def required_gaps(inv: Dict[str, dict], required: List[str]) -> List[str]:
    gaps = []
    for comp, c in inv.items():
        has_device = c["kernels"] > 0
        if not has_device:
            continue  # host-only component: nothing to be missing
        for t in required:
            if t.lower() not in c["archs"]:
                gaps.append(f"{comp}: no {t} code object ({c['kernels']} kernel files, archs={c['archs'] or 'none'})")
    return gaps


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path, help="SDK dir, site-packages dir, library dir, or .whl")
    ap.add_argument("--require", default="", help="comma separated gfx targets that must be present")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--top", type=int, default=0, help="only the N largest components")
    args = ap.parse_args(argv)

    if not args.path.exists():
        print(f"error: {args.path} does not exist", file=sys.stderr)
        return 2
    if args.path.suffix == ".whl" or args.path.is_file():
        if not zipfile.is_zipfile(args.path):
            print(f"error: {args.path} is not a wheel/zip", file=sys.stderr)
            return 2
        entries = iter_wheel(args.path)
    else:
        entries = iter_dir(args.path)

    inv = inventory(entries)
    if not inv:
        print(f"error: no files found under {args.path}", file=sys.stderr)
        return 2
    if args.top:
        inv = dict(sorted(inv.items(), key=lambda kv: kv[1]["bytes"], reverse=True)[: args.top])

    required = [t.strip() for t in args.require.split(",") if t.strip()]
    gaps = required_gaps(inv, required)

    if args.json:
        print(json.dumps({"path": str(args.path), "required": required, "components": inv, "gaps": gaps}, indent=2))
        return 1 if gaps else 0

    total_files = sum(c["files"] for c in inv.values())
    total_mb = sum(c["bytes"] for c in inv.values()) / 1e6
    all_archs = sorted({a for c in inv.values() for a in c["archs"]})
    print(f"payload : {args.path}")
    print(f"totals  : {total_files} files, {total_mb:.1f} MB, archs seen: {', '.join(all_archs) or 'none'}")
    print()
    print(f"{'component':24} {'files':>6} {'MB':>8} {'kernels':>8} {'host':>5}  archs")
    for comp, c in inv.items():
        if c["kernels"] == 0 and c["host"] == 0 and c["files"] < 3:
            continue
        print(
            f"{comp:24} {c['files']:6d} {c['bytes']/1e6:8.1f} {c['kernels']:8d} {c['host']:5d}  "
            f"{','.join(c['archs']) or '-'}"
        )
    if required:
        print()
        if gaps:
            print(f"MISSING for required targets ({', '.join(required)}):")
            for g in gaps:
                print(f"  - {g}")
            return 1
        print(f"all components with device code carry {', '.join(required)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
