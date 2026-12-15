#!/usr/bin/env python3
"""Apply / inspect the RocmLite-Legacy change set.

Examples
--------
  # what would change, in a real hipBLASLt tree, without touching it
  apply_patches.py --tree /data/rocm-libraries --check --diff

  # apply the default set (P1, P3, P4)
  apply_patches.py --tree /data/rocm-libraries --apply

  # add the dot2 widening (P2) and the TheRock re-include (P5)
  apply_patches.py --tree /data/rocm-libraries --apply --with dot2 --with therock

  # apply only the TheRock side, against this repository
  apply_patches.py --therock . --apply --with therock

Exit codes: 0 = tree is (now) in the desired state, 1 = at least one patch conflicts or is
ambiguous, 2 = the tree could not be located.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

import patch_engine as pe  # noqa: E402
import rll_patches as rp  # noqa: E402

TREE_KINDS = ("hipblaslt", "therock")


def _patches_for(kind: str, with_sets: Iterable[str], include_optional: bool) -> List[pe.Patch]:
    """Patches whose edit paths belong to *kind*'s tree."""
    selected = pe.select(rp.ALL_PATCHES, with_sets=with_sets, include_optional=include_optional)
    return [p for p in selected if kind in p.sets]


def _report(result: pe.PatchResult, verbose: bool) -> None:
    symbol = {pe.State.PENDING: "+", pe.State.APPLIED: "="}.get(result.state, "!")
    print(f"  [{symbol}] {result.patch.id}: {result.patch.title}  ({result.state.value})")
    if verbose or result.state is not pe.State.APPLIED:
        for r in result.results:
            mark = "+" if r.state is pe.State.PENDING else ("=" if r.state is pe.State.APPLIED else "!")
            note = f"  # {r.edit.note}" if r.edit.note else ""
            print(f"        [{mark}] {r.edit.path} :: {r.state.value} - {r.detail}{note}")


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="RocmLite-Legacy patcher", formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tree", help="rocm-libraries (or standalone hipBLASLt) checkout")
    ap.add_argument("--therock", help="TheRock checkout for the gfx1031 re-include patch "
                                     "(defaults to this repository when --with therock is used)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="report state, change nothing (default)")
    mode.add_argument("--apply", action="store_true", help="apply pending edits")
    ap.add_argument("--diff", action="store_true", help="print a unified diff")
    ap.add_argument("--with", dest="with_sets", action="append", default=[],
                    help="enable an optional patch set (dot2, therock, hipblaslt)")
    ap.add_argument("--all-optional", action="store_true", help="enable every optional patch")
    ap.add_argument("--only", action="append", default=[], help="restrict to specific patch ids")
    ap.add_argument("--list", action="store_true", help="list patches and exit")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    if args.list:
        for p in rp.ALL_PATCHES:
            kind = "optional" if p.optional else "default"
            print(f"{p.id}\n    {p.title}\n    sets={list(p.sets)} ({kind})")
        return 0

    patches = pe.select(rp.ALL_PATCHES, args.with_sets, include_optional=args.all_optional)
    if args.only:
        patches = [p for p in patches if p.id in args.only]
        if not patches:
            print(f"error: --only matched no patch; known ids: "
                  f"{[p.id for p in rp.ALL_PATCHES]}", file=sys.stderr)
            return 2

    wanted_kinds = []
    if args.tree:
        wanted_kinds.append(rp.HIPBLASLT)
    if args.therock or rp.THEROCK in args.with_sets or args.all_optional:
        wanted_kinds.append(rp.THEROCK)
    if not wanted_kinds:
        print("error: give --tree <rocm-libraries> and/or --therock <TheRock>", file=sys.stderr)
        return 2

    roots = {}
    for kind in wanted_kinds:
        raw = args.tree if kind == rp.HIPBLASLT else (args.therock or ".")
        try:
            roots[kind] = pe.RESOLVERS[kind](raw)
        except pe.ResolutionError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    rc = 0
    for kind in wanted_kinds:
        chunk = [p for p in patches if kind in p.sets]
        if not chunk:
            continue
        root = roots[kind]
        print(f"{kind}: {root}")
        results = []
        for patch in chunk:
            result = pe.apply(root, patch) if args.apply else pe.check(root, patch)
            results.append(result)
            _report(result, args.verbose)
            if not result.ok:
                rc = 1
            elif args.apply and result.state is pe.State.PENDING:
                # Never report success for an edit that did not take: a silent no-op here
                # means the next build says "gfx1031 unsupported" and nobody knows why.
                print(f"  internal error: {patch.id} still PENDING after --apply", file=sys.stderr)
                rc = 1
        if args.diff:
            for patch in chunk:
                text = pe.unified_diff(root, patch)
                if text:
                    print(text)
        summary = {s.value: 0 for s in pe.State}
        for r in results:
            summary[r.state.value] += 1
        print(f"  summary: " + ", ".join(f"{k}={v}" for k, v in summary.items() if v))
        if args.apply and rc == 0:
            print("  tree is in the desired state")
        elif rc != 0:
            print("  resolve the conflicting anchors above against the new sources; "
                  "do not force them", file=sys.stderr)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
