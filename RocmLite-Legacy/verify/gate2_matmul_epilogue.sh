#!/usr/bin/env bash
# Gate 2 runner: compile and run the standalone matmul+epilogue check.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
prefix="${ROCM_PATH:-${ROCM_HOME:-/opt/rocm}}"

# Which card this gate is for; see gate2_conv.sh for why an explicit target matters here.
arch="${RLL_ARCH:-}"
if [ -n "$arch" ]; then
  case "$arch" in
    gfx1031 | gfx803 | gfx906 | gfx900 | gfx90c | gfx1030)
      ;;
    *)
      echo "gate 2: FAIL (RLL_ARCH=$arch is not a modelled target)"
      exit 2
      ;;
  esac
fi

if ! command -v hipcc >/dev/null 2>&1; then
  echo "gate 2: SKIP (hipcc not on PATH; this gate needs the ROCm toolchain)"
  exit 0
fi
# This gate links hipBLASLt, so it cannot run on an install that does not contain it -- the
# standalone fallback prefix for gfx803 is exactly that.
if [ ! -e "$prefix/lib/libhipblaslt.so" ] && [ ! -e "$prefix/lib/libhipblaslt.so.1" ]; then
  echo "gate 2: SKIP (no hipBLASLt in $prefix/lib; this gate is for a full stack install)"
  exit 0
fi
if command -v rocminfo >/dev/null 2>&1; then
  present="$(rocminfo 2>/dev/null | grep -oE 'gfx[0-9a-zA-Z]+' | sort -u | tr '\n' ' ')"
  if ! printf '%s' "$present" | grep -qE 'gfx(1031|1030|803|900|906|90c)'; then
    echo "gate 2: SKIP (no modelled device on this machine; it has: ${present:-none})"
    exit 0
  fi
  if [ -n "$arch" ] && ! printf '%s' "$present" | grep -qw "$arch"; then
    echo "gate 2: SKIP (asked for $arch, this machine has ${present})"
    exit 0
  fi
fi

bin="${TMPDIR:-/tmp}/rll_gate2"
arch_flag=""
[ -n "$arch" ] && arch_flag="--offload-arch=$arch"
echo "== compiling${arch:+ for $arch} =="
hipcc -O2 -std=c++17 $arch_flag -I"$prefix/include" \
      -o "$bin" "$here/gate2_matmul_epilogue.cpp" \
      -L"$prefix/lib" -lhipblaslt -Wl,-rpath,"$prefix/lib" || {
  echo "gate 2: FAIL (compile)"; exit 1; }

echo "== running =="
HIPBLASLT_LOG_LEVEL=5 "$bin" "$@" 2>&1 | tee "${TMPDIR:-/tmp}/rll_gate2.log"
rc=${PIPESTATUS[0]}
if [ "$rc" -eq 0 ]; then
  echo "gate 2: PASS"
else
  echo "gate 2: FAIL (rc=$rc)"
fi
exit "$rc"
