#!/usr/bin/env bash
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
