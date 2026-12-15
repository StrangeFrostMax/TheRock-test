#!/usr/bin/env bash
# Fetch only the files this change set touches, at the exact commit TheRock pins.
#
# Why not `git clone`: rocm-libraries is a multi-gigabyte monorepo (blobless clones still
# materialise its DVC/LFS payload -- measured at 6.3 GB), and the patcher reads five files
# plus one reference YAML. This does `git init` + a treeless-depth-1 fetch of one commit
# and then `git show`s individual blobs, which is tens of megabytes at worst and usually
# a few.
#
# The result is enough to run:
#     tools/apply_patches.py --tree <dir> --check --diff
#     tools/gen_logic_suite.py --reference-yaml <dir>/projects/hipblaslt/.../aldebaran...
# It is NOT a build tree. To build, use TheRock with the rocm-libraries submodule.
#
# For the LLVM side (the ISA inventory's `--tree` check) see `setup_llvm_subset.sh`, which does the
# same thing for eight `.td` files and is the reason that check is no longer unrunnable.
#
# Usage: ./setup_reference_tree.sh [target-dir]
set -euo pipefail

ROCM_LIBRARIES_SHA="${ROCM_LIBRARIES_SHA:-702906f4c0383fb294c4963f63a81b7865a71f35}"
URL="${ROCM_LIBRARIES_URL:-https://github.com/ROCm/rocm-libraries.git}"
target="${1:-$PWD/rocm-libraries-slice}"

H="projects/hipblaslt"
# Plain array on purpose: bash 3 (macOS) has no associative arrays, and this script is
# meant to run anywhere a developer might be.
paths=(
  "$H/tensilelite/tensilelite/Common/Architectures.py"
  "$H/tensilelite/tensilelite/SolutionStructs/Solution.py"
  "$H/tensilelite/tensilelite/Common/ValidParameters.py"
  "$H/tensilelite/include/Tensile/PlaceholderLibrary.hpp"
  "$H/library/src/amd_detail/rocblaslt/src/rocblaslt_mat.cpp"
  "$H/library/src/amd_detail/rocblaslt/src/tensile_host.cpp"
  "$H/library/src/amd_detail/rocblaslt/src/CMakeLists.txt"
  "$H/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/aldebaran/104CU/Equality/aldebaran_Cijk_Ailk_Bjlk_BBS_BH_UserArgs.yaml"
  # The ABI the dispatcher reads (data/rocblaslt-abi.json). These are not files the patcher
  # edits; they are here so `tools/abi_contract.py --tree <dir>` can *check* the recorded
  # sha256 against the pin instead of taking the transcript's word for it. Without them that
  # check reports the four headers missing and proves nothing.
  "$H/library/src/amd_detail/rocblaslt/include/rocblaslt-types.h"
  "$H/library/src/amd_detail/rocblaslt/src/include/handle.h"
  "$H/library/include/hipblaslt/hipblaslt.h"
  # hipblas-common is a sibling project: written out in full, because `git show` will not
  # resolve a `..` inside the path spec and silently reports the file missing.
  "projects/hipblas-common/library/include/hipblas-common/hipblas-common.h"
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

echo "== fetch $ROCM_LIBRARIES_SHA (trees only)"
git -c gc.auto=0 fetch --depth 1 --filter=blob:none origin "$ROCM_LIBRARIES_SHA" >/dev/null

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
echo "fetched $(printf '%d' "${#paths[@]}") files, $((total / 1024)) KiB of content"
echo "working tree: $(git -c gc.auto=0 rev-parse --short FETCH_HEAD 2>/dev/null || echo '?')"
echo
echo "next:"
echo "  python3 tools/apply_patches.py --tree $target --check --diff"
echo "  python3 tools/gen_logic_suite.py --reference-yaml \\"
echo "      $target/$H/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/aldebaran/104CU/Equality/aldebaran_Cijk_Ailk_Bjlk_BBS_BH_UserArgs.yaml \\"
echo "      --out /tmp/rll-logic --dry-run"
