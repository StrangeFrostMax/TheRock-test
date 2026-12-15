#!/usr/bin/env bash
# Fetch the eight LLVM `.td` files the ISA inventory is transcribed from, at the pinned commit.
#
# Why this exists
# ---------------
# `tools/isa_inventory.py --tree <dir>` is the faithful check: it re-reads LLVM's own feature and
# instruction tables and compares the result against `data/isa-transcript.json`. Without a checkout
# it cannot run, and `tests/test_isa_inventory.py` skips it -- so the strongest evidence in this
# repository was the one piece of evidence nobody could reproduce from a clean machine.
# `setup_reference_tree.sh` did this for rocm-libraries; this does it for LLVM, which is the smaller
# fetch by far (the tables are text and eight files is under a megabyte).
#
# No `git clone`: llvm-project is one of the largest repositories there is, and the check needs
# 800 kB of tables. This forms the directory layout `--tree` expects and stops.
#
# Usage: ./setup_llvm_subset.sh [target-dir]
set -euo pipefail

#: The commit `data/isa-transcript.json` is pinned to. Overriding it is allowed -- that is how a
#: future re-pin is checked -- but the transcript will then disagree, which is the point.
LLVM_SHA="${LLVM_SHA:-5141d68050960d83addb945e08b3408fe1f1a1ca}"
URL="${LLVM_URL:-https://github.com/llvm/llvm-project.git}"
target="${1:-$PWD/llvm-subset}"

A="llvm/lib/Target/AMDGPU"
paths=(
  "$A/GCNFeatures.td"
  "$A/VOP1Instructions.td"
  "$A/VOP2Instructions.td"
  "$A/VOP3Instructions.td"
  "$A/VOP3PInstructions.td"
  "$A/DSInstructions.td"
  "$A/SMInstructions.td"
  # Not under AMDGPU: the `__builtin_amdgcn_*` table lives in the IR intrinsics target file.
  "llvm/include/llvm/IR/IntrinsicsAMDGPU.td"
)

mkdir -p "$target"
cd "$target"

if [ ! -d .git ]; then
  echo "== init $target"
  git init -q .
  git remote add origin "$URL" 2>/dev/null || git remote set-url origin "$URL"
else
  echo "== reuse existing repo in $target"
fi

echo "== fetch $LLVM_SHA (trees only)"
git -c gc.auto=0 fetch --depth 1 --filter=blob:none origin "$LLVM_SHA" >/dev/null

total=0
for p in "${paths[@]}"; do
  mkdir -p "$(dirname "$p")"
  if git -c gc.auto=0 show "FETCH_HEAD:$p" > "$p" 2>/dev/null; then
    sz=$(wc -c < "$p")
    total=$((total + sz))
    printf '  %8d  %s\n' "$sz" "$p"
  else
    echo "  MISSING  $p (the commit layout changed; update the path list)"
    rm -f "$p"
  fi
done

echo
echo "fetched ${#paths[@]} files, $((total / 1024)) KiB of content"
echo "working tree: $(git -c gc.auto=0 rev-parse --short FETCH_HEAD 2>/dev/null || echo '?')"
echo
echo "next:"
echo "  python3 tools/isa_inventory.py --tree $target"
echo "  ROCMLITE_LLVM_TREE=$target python3 -m unittest discover -s tests -t tests"
