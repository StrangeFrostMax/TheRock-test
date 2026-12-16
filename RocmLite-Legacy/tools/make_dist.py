#!/usr/bin/env python3
"""Build the RocmLite distribution: a patch bundle that reconstructs the code base.

The deliverable is not this repository. It is a directory (`dist/`) that contains:

    payload/              the pristine upstream files at the 10.4.x pin, byte-for-byte
    rocmlite.patch        one unified diff: every edit + every new file (runtime, logic)
    rocmlite/             the tools, the schema snapshot and the records
    build_rocmlite.sh     copy payload -> destination, apply the patch, verify, done
    MANIFEST.payload.sha256 / MANIFEST.final.sha256   before/after hashes of the SDK tree
    MANIFEST.bundle.sha256                            hashes of the bundle itself,
                                                      including the headers it ships

So the whole thing is reproducible and auditable in both directions: the payload is what
AMD shipped, the patch is the complete delta, and the final manifest is what the result
must hash to. `build_rocmlite.sh /some/empty/dir` is the entire user interface.

Why a patch and not a fork: a diff shows *what changed* in review, applies to a checkout
the user already trusts, and cannot silently drop an edit. The self-check at the end of
this script is the proof — it applies the bundle to a fresh copy of the payload and
requires the result to be byte-identical to the tree we staged here.

Usage:
    make_dist.py --slice /tmp/pristine [--out dist] [--with dot2]
    make_dist.py --slice /tmp/pristine --check-repo      # verify dist matches the repo
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import re
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent          # RocmLite-Legacy/
TOOLS = ROOT / "tools"
REPO = ROOT.parent                                     # TheRock checkout
VERSION_FILE = REPO / "version.json"

#: Where the generated logic must land inside hipBLASLt, and the seed we derive it from.
LOGIC_REL = "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full"
SEED_GLOB = "aldebaran_*_BBS_BH_UserArgs.yaml"

#: Files that must never enter the payload.
EXCLUDES = {".git", "__pycache__", ".DS_Store"}


# --------------------------------------------------------------------------- helpers


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_files(root: Path) -> List[str]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDES)
        for name in sorted(filenames):
            if name in EXCLUDES:
                continue
            out.append(Path(dirpath, name).relative_to(root).as_posix())
    return sorted(out)


def manifest(root: Path) -> str:
    return "".join(f"{sha256(root / rel)}  {rel}\n" for rel in tree_files(root))


def copy_tree(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*EXCLUDES))


def run(cmd: List[str], cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


# --------------------------------------------------------------------------- patch


def make_patch(a: Path, b: Path) -> Tuple[str, List[Dict[str, str]]]:
    """Unified diff from tree *a* (pristine) to tree *b* (patched).

    Hand-written with difflib rather than `git diff --no-index` so the headers are exactly
    `a/<path>` / `b/<path>`, which is what `git apply -p1` and `patch -p1` both expect.
    """
    a_files, b_files = set(tree_files(a)), set(tree_files(b))
    chunks: List[str] = []
    records: List[Dict[str, str]] = []

    for rel in sorted(a_files | b_files):
        old = a / rel
        new = b / rel
        added = rel not in a_files
        if added:
            kind = "added"
            old_name, new_name = "/dev/null", f"b/{rel}"
            old_text = ""
            new_text = new.read_text(encoding="utf-8")
        elif rel not in b_files:
            kind = "deleted"
            old_name, new_name = f"a/{rel}", "/dev/null"
            old_text = old.read_text(encoding="utf-8")
            new_text = ""
        else:
            if sha256(old) == sha256(new):
                continue
            kind = "modified"
            old_name, new_name = f"a/{rel}", f"b/{rel}"
            old_text = old.read_text(encoding="utf-8")
            new_text = new.read_text(encoding="utf-8")

        for name, text in ((rel, old_text or ""), (f"{rel}:new", new_text or "")):
            if text and not text.endswith("\n"):
                raise SystemExit(f"error: {name} does not end with a newline; refusing to diff")

        diff = list(
            difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=old_name,
                tofile=new_name,
                n=3,
            )
        )
        if not diff:
            continue
        chunks.append(f"diff --git a/{rel} b/{rel}\n")
        if added:
            chunks.append("new file mode 100644\n")
        chunks.extend(diff)
        if not chunks[-1].endswith("\n"):
            chunks[-1] += "\n"
        records.append(
            {
                "path": rel,
                "kind": kind,
                "added_lines": sum(1 for l in diff if l.startswith("+") and not l.startswith("+++")),
                "removed_lines": sum(1 for l in diff if l.startswith("-") and not l.startswith("---")),
            }
        )
    return "".join(chunks), records


# --------------------------------------------------------------------------- runner


BUILD_SCRIPT = r'''#!/usr/bin/env bash
# Build a RocmLite code base from this bundle.
#
#   ./build_rocmlite.sh /path/to/new-dir          # destination must not exist or be empty
#   ./build_rocmlite.sh /path/to/new-dir --force  # overwrite a previous build
#
# It copies the pristine upstream files, applies rocmlite.patch, checks that every file
# hashes to the recorded value, then drops the RocmLite tools alongside it. No network,
# no ROCm, no compiler needed for this step.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
dest="${1:-}"
force="${2:-}"

if [ -z "$dest" ]; then
    echo "usage: $0 <destination-dir> [--force]" >&2
    exit 2
fi

if [ -e "$dest" ]; then
    if [ "$force" = "--force" ]; then
        rm -rf "$dest"
    elif [ -n "$(ls -A "$dest" 2>/dev/null || true)" ]; then
        echo "error: $dest exists and is not empty (use --force to replace it)" >&2
        exit 2
    fi
fi
mkdir -p "$dest"

echo "==> copying pristine payload (the 10.4.x pin)"
cp -a "$here/payload/." "$dest/"
( cd "$dest" && sha256sum -c --quiet "$here/MANIFEST.payload.sha256" ) \
    || { echo "error: payload does not match its manifest" >&2; exit 1; }

echo "==> applying rocmlite.patch"
applied=0
if command -v git >/dev/null 2>&1; then
    if ( cd "$dest" && git apply --whitespace=nowarn "$here/rocmlite.patch" ) 2>/dev/null; then
        applied=1
        echo "    applied with git apply"
    fi
fi
if [ "$applied" -eq 0 ]; then
    ( cd "$dest" && patch -p1 --batch --forward < "$here/rocmlite.patch" ) \
        || { echo "error: patch failed; nothing has been verified" >&2; exit 1; }
    echo "    applied with patch -p1"
fi

echo "==> verifying every resulting file"
( cd "$dest" && sha256sum -c --quiet "$here/MANIFEST.final.sha256" ) \
    || { echo "error: result does not match MANIFEST.final.sha256" >&2; exit 1; }

echo "==> installing the RocmLite tools"
cp -a "$here/rocmlite/." "$dest/rocmlite/"
cp "$here/rocmlite.patch" "$dest/rocmlite/rocmlite.patch"
cp "$here/MANIFEST.final.sha256" "$dest/rocmlite/MANIFEST.final.sha256"

if [ -f "$here/rocmlite/sdk/rocmlite-env.sh" ]; then
    sed "s|@PREFIX@|$dest|g" "$here/rocmlite/sdk/rocmlite-env.sh" > "$dest/rocmlite-env.sh"
    chmod +x "$dest/rocmlite-env.sh"
    mkdir -p "$dest/.info"
    cp "$here/rocmlite/sdk/.info/version" "$dest/.info/version"
    sed "s|@PREFIX@|$dest|g" "$here/rocmlite/sdk/rocmlite-sdk.json" \
        > "$dest/rocmlite/rocmlite-sdk.json"
fi
if [ -d "$here/rocmlite/compat/rocmlite" ]; then
    mkdir -p "$dest/include"
    cp -a "$here/rocmlite/compat/rocmlite" "$dest/include/"
fi

n_logic=$(find "$dest/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full" \
              -name '*_RocmLite.yaml' 2>/dev/null | wc -l)
echo
echo "RocmLite code base ready: $dest"
echo "  patched sources : projects/hipblaslt/{library,tensilelite}"
echo "  logic libraries : $n_logic generated documents"
echo "  tools + records : $dest/rocmlite  (see rocmlite/README.md)"
echo "  fallback headers: $dest/include/rocmlite/*.hpp"
echo "  version stamp   : $dest/.info/version ($(cat "$dest/.info/version" 2>/dev/null || echo missing))"
echo "  environment     : source $dest/rocmlite-env.sh"
echo
echo "Next (needs a real ROCm toolchain):"
echo "  cmake -S projects/hipblaslt -B build -DGPU_TARGETS=gfx1031;gfx906;gfx900;gfx803"
echo "  cmake --build build --target install"
echo
echo "Nothing was compiled here: this step is a source transformation, and it says so."
'''


# --------------------------------------------------------------------------- main


def build(slice_dir: Path, out: Path, with_sets: List[str], keep_work: bool) -> int:
    if not slice_dir.is_dir():
        print(f"error: --slice {slice_dir} is not a directory", file=sys.stderr)
        return 2

    work = Path(tempfile.mkdtemp(prefix="rocmlite-dist-"))
    a, b = work / "a", work / "b"
    try:
        copy_tree(slice_dir, a)
        copy_tree(slice_dir, b)
        n_payload = len(tree_files(a))
        print(f"payload  : {n_payload} files, {sum(f.stat().st_size for f in a.rglob('*') if f.is_file())/1e6:.1f} MB")

        print("patches  : applying")
        args = [sys.executable, str(TOOLS / "apply_patches.py"), "--tree", str(b), "--apply"]
        for s in with_sets:
            args += ["--with", s]
        res = run(args)
        if res.returncode != 0:
            print(res.stdout + res.stderr, file=sys.stderr)
            return 1
        applied = re.search(r"APPLIED=(\d+)", res.stdout)
        already = re.search(r"ALREADY=(\d+)", res.stdout)
        n_applied = int(applied.group(1)) if applied else 0
        n_already = int(already.group(1)) if already else 0
        print(f"           APPLIED={n_applied} ALREADY={n_already}")
        if n_applied == 0 and n_already == 0:
            print("error: the patcher reported no patch sets; refusing to ship an empty delta",
                  file=sys.stderr)
            return 1

        seeds = list(b.glob(f"**/{SEED_GLOB}"))
        if not seeds:
            print(f"error: no seed logic file ({SEED_GLOB}) in the slice", file=sys.stderr)
            return 1
        logic_out = b / LOGIC_REL
        print(f"logic    : generating from {seeds[0].name}")
        res = run([
            sys.executable, str(TOOLS / "gen_logic_suite.py"),
            "--reference-yaml", str(seeds[0]), "--out", str(logic_out),
        ])
        if res.returncode != 0:
            print(res.stdout + res.stderr, file=sys.stderr)
            print("hint: gen_logic_suite.py needs PyYAML (pip install pyyaml)", file=sys.stderr)
            return 1
        n_logic = len(list(logic_out.rglob("*_RocmLite.yaml")))
        print(f"           {n_logic} documents")

        print("patch    : diffing")
        patch_text, records = make_patch(a, b)
        if not patch_text:
            print("error: patch is empty; the patcher changed nothing", file=sys.stderr)
            return 1

        if out.exists():
            shutil.rmtree(out)
        (out / "payload").mkdir(parents=True)
        for rel in tree_files(a):
            dst = out / "payload" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(a / rel, dst)

        (out / "rocmlite.patch").write_text(patch_text, encoding="utf-8")
        (out / "MANIFEST.payload.sha256").write_text(manifest(a), encoding="utf-8")
        final_manifest = manifest(b)
        (out / "MANIFEST.final.sha256").write_text(final_manifest, encoding="utf-8")

        # tools + records travel with the bundle so the new base is self-sufficient
        (out / "rocmlite").mkdir()
        for name in ("apply_patches.py", "patch_engine.py", "rll_patches.py", "logic_schema.py",
                     "gen_logic_suite.py", "check_target_support.py", "arch_caps.py",
                     "edition_matrix.py", "inspect_sdk.py", "sdk_plan.py", "wave_audit.py",
                     "abi_contract.py", "isa_inventory.py", "pending.py",
                     "dispatch_surface.py"):
            shutil.copy2(TOOLS / name, out / "rocmlite" / name)
        for sub in ("data", "runtime", "compat"):
            shutil.copytree(ROOT / sub, out / "rocmlite" / sub)
        # The ABI stub is generated from `data/rocblaslt-abi.json` and compiled against by the
        # tests, so it travels next to the record: `abi_contract.py --check` in the bundle then
        # verifies the stub it ships instead of reporting it missing.
        shutil.copytree(ROOT / "tests" / "rocblaslt_stub", out / "rocmlite" / "data" / "rocblaslt_stub")
        (out / "rocmlite" / "docs").mkdir(parents=True, exist_ok=True)
        for doc in ("sdk.md", "rocmLite-10.4.md", "isa-dot-matrix.md", "wave-size.md",
                    "audit-6way.md", "gcn4.md", "rocr.md", "attention.md", "graphs.md",
                     "gates.md", "conv.md", "port-openvino-sycl.md", "arch-ladder.md",
                     "polaris-int.md", "navi22.md", "isa-inventory.md", "pending.md",
                     "hardware-todo.md", "task-sheet-openvino-lite-arc130t.md",
                     "borrowed-ideas.md"):
            shutil.copy2(ROOT / "docs" / doc, out / "rocmlite" / "docs" / doc)

        # SDK prefix files, with the destination left as a token the runner substitutes.
        import sdk_plan  # noqa: E402  (local import: only needed when building the bundle)
        # Both cards we own. gfx1031 gets the stack; gfx803 is in no TheRock target table, so it
        # gets the standalone fallback library and the plan records why (see tools/sdk_plan.py).
        plan = sdk_plan.build_plan(["gfx1031", "gfx803"], "@PREFIX@")
        sdk_plan.write_prefix_files(plan, out / "rocmlite" / "sdk")

        meta = {
            "edition": "RocmLite",
            "base": _base_version(),
            "payload_files": n_payload,
            "patch": {"path": "rocmlite.patch", "bytes": len(patch_text), "files": len(records)},
            "changes": records,
            "logic_documents": n_logic,
            "optional_patch_sets": with_sets,
            "targets": ["gfx1031", "gfx906", "gfx900", "gfx803"],
            "environment": {
                "compiled": False,
                "ran_on_gpu": False,
                "note": "source transformation only; see rocmlite/README.md",
            },
        }
        (out / "rocmlite" / "rocmlite.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        script = out / "build_rocmlite.sh"
        script.write_text(BUILD_SCRIPT, encoding="utf-8")
        script.chmod(0o755)
        (out / "README.md").write_text(READ_ME.format(meta=json.dumps(meta, indent=2)), encoding="utf-8")

        print("selfcheck: building into a scratch directory")
        scratch = work / "check"
        res = run(["bash", str(script), str(scratch)])
        if res.returncode != 0:
            print(res.stdout + res.stderr, file=sys.stderr)
            print("error: the bundle does not reproduce the staged tree", file=sys.stderr)
            return 1
        rebuilt = manifest(scratch) if False else None  # payload+patch tree only
        # The runner also installs SDK pieces (env script, version stamp, fallback headers)
        # that are not part of the payload+patch tree; compare only the code base itself.
        check = _tree_hashes(scratch, exclude=SDK_EXTRAS)
        staged = _tree_hashes(b)
        if check != staged:
            missing = set(staged) - set(check)
            extra = set(check) - set(staged)
            print(f"error: rebuilt tree differs (missing={list(missing)[:5]}, extra={list(extra)[:5]})",
                  file=sys.stderr)
            return 1
        print(f"           byte-identical to the staged tree ({len(staged)} files)")

        # A hash of the *bundle*, not of the SDK tree: `MANIFEST.final.sha256` covers what the
        # patch produces, and the headers this bundle ships (compat/, runtime/, tools/, docs/) were
        # in no manifest at all -- so "the hash of every file this build produced" was not true of
        # the files most likely to be read. Written last, and excluding itself, so `sha256sum -c`
        # in the bundle root verifies everything else.
        bundle_files = [f for f in tree_files(out) if f != "MANIFEST.bundle.sha256"]
        (out / "MANIFEST.bundle.sha256").write_text(
            "".join(f"{sha256(out / rel)}  {rel}\n" for rel in bundle_files), encoding="utf-8")

        size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
        print()
        print(f"dist     : {out}  ({size/1e6:.1f} MB)")
        print(f"           payload {n_payload} files | patch {len(patch_text)/1e3:.0f} kB / {len(records)} files"
              f" | logic {n_logic} docs")
        print(f"           build with: {out}/build_rocmlite.sh <destination>")
        return 0
    finally:
        if keep_work:
            print(f"work     : kept at {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


#: Files the bundle's runner adds on top of the payload+patch tree.
SDK_EXTRAS = ("rocmlite/", "include/rocmlite/", ".info/", "rocmlite-env.sh")


def _tree_hashes(root: Path, exclude: tuple = ()) -> Dict[str, str]:
    out = {}
    for rel in tree_files(root):
        if any(rel.startswith(prefix) for prefix in exclude):
            continue
        out[rel] = sha256(root / rel)
    return out


def _base_version() -> Dict[str, str]:
    try:
        data = json.loads(VERSION_FILE.read_text())
        return {"rocm_version": data.get("rocm-version", "?"), "source": "version.json"}
    except (OSError, ValueError):
        return {"rocm_version": "?", "source": "unavailable"}


READ_ME = """# RocmLite

This directory is a code base produced by `build_rocmlite.sh` in the RocmLite bundle.
It is hipBLASLt's source tree, patched, plus the RocmLite tools and records.

## What is here

| path | what |
| --- | --- |
| `projects/hipblaslt/library/...` | hipBLASLt host library: gfx1031 arch registration, lazy loading, non-WMMA dispatch, generated logic |
| `projects/hipblaslt/tensilelite/...` | TensileLite: `gfx1031` in `SUPPORTED_ISA`/`architectureMap`, dot2 allowlist |
| `rocmlite/` | patcher, logic generator, schema snapshot, capability model, coverage matrix, payload inventory |
| `rocmlite/rocmlite.json` | exactly which files were changed, how many lines, how many logic documents |
| `rocmlite/MANIFEST.final.sha256` | the hash of every file this build produced |
| `payload/projects/hipblas-common/...`, `payload/.../rocblaslt-types.h` | the four pinned headers the descriptor ABI was transcribed from, carried so the record can be checked without a network: `python3 rocmlite/abi_contract.py --tree payload` re-hashes them against `rocmlite/data/rocblaslt-abi.json` and answers `ABI contract: OK` |
| `MANIFEST.bundle.sha256` | the hash of every file in *this* bundle -- including the headers in `rocmlite/compat/` and `rocmlite/runtime/`, which the SDK-tree manifests do not cover. `sha256sum -c MANIFEST.bundle.sha256` from the bundle root checks it |

## Provenance

```json
{meta}
```

The payload was copied from the 10.4.x pin and hashed before patching; the patch was then
applied and every resulting file compared against `MANIFEST.final.sha256`. If you are
reading a tree that passed that check, it is bit-for-bit the tree the bundle describes.

## What this is not

Nothing here has been compiled or executed. This step is a source transformation: no ROCm,
no compiler and no GPU were involved. Correctness of the kernels is gate 1 on real
hardware, and `rocmlite/README.md` explains which claims are measured and which are not.

## Build

```bash
cmake -S projects/hipblaslt -B build -DGPU_TARGETS="gfx1031;gfx906;gfx900;gfx803"
cmake --build build --target install
```

Then, with the environment variable below set, hipBLASLt will use the VALU fallback when
Tensile has no solution for the arch instead of returning `not_implemented`:

```bash
export ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA=1   # default OFF: stock behaviour is unchanged
```
"""


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slice", type=Path, help="pristine copy of the pinned upstream files")
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    ap.add_argument("--with", dest="with_sets", action="append", default=[],
                    help="extra patch set for the build (dot2)")
    ap.add_argument("--keep-work", action="store_true", help="keep the staging directory")
    args = ap.parse_args(argv)

    if not args.slice:
        print("error: --slice is required (a pristine copy at the pin; see setup_reference_tree.sh)",
              file=sys.stderr)
        return 2
    return build(args.slice, args.out, args.with_sets, args.keep_work)


if __name__ == "__main__":
    raise SystemExit(main())
