#!/usr/bin/env bash
# Gate 2 for the convolution: compile and run the launched kernel against a CPU reference.
#
# Same shape as gate2_matmul_epilogue.sh: skip cleanly when the toolchain or the device is missing,
# because "not run" and "failed" are different answers and only one of them is about the code.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
prefix="${ROCM_PATH:-${ROCM_HOME:-/opt/rocm}}"

# Which card this gate is for. Unset means "whatever this machine's device is", which is what a
# developer run wants; set means "the card I am building for", which is what a fleet of two cards
# needs -- and on a host whose device is the *other* card, the answer is SKIP, not a pass.
arch="${RLL_ARCH:-}"
if [ -n "$arch" ]; then
  case "$arch" in
    gfx1031 | gfx803 | gfx906 | gfx900 | gfx90c | gfx1030)
      ;;
    *)
      echo "gate 2 (conv): FAIL (RLL_ARCH=$arch is not a modelled target: gfx1031 gfx803 gfx906 gfx900 gfx90c gfx1030)"
      exit 2
      ;;
  esac
fi

if ! command -v hipcc >/dev/null 2>&1; then
  echo "gate 2 (conv): SKIP (hipcc not on PATH; this gate needs the ROCm toolchain)"
  exit 0
fi
if command -v rocminfo >/dev/null 2>&1; then
  present="$(rocminfo 2>/dev/null | grep -oE 'gfx[0-9a-zA-Z]+' | sort -u | tr '\n' ' ')"
  if ! printf '%s' "$present" | grep -qE 'gfx(1031|1030|803|900|906|90c)'; then
    echo "gate 2 (conv): SKIP (no modelled device on this machine; it has: ${present:-none})"
    exit 0
  fi
  if [ -n "$arch" ] && ! printf '%s' "$present" | grep -qw "$arch"; then
    echo "gate 2 (conv): SKIP (asked for $arch, this machine has ${present})"
    exit 0
  fi
fi

bin="${TMPDIR:-/tmp}/rll_gate2_conv"
# The convolution is not a hipBLASLt entry point, so the launcher is compiled alongside the runner
# rather than linked from the library (see docs/conv.md).
arch_flag=""
[ -n "$arch" ] && arch_flag="--offload-arch=$arch"
echo "== compiling${arch:+ for $arch} =="
hipcc -O2 -std=c++17 $arch_flag -I"$prefix/include" -I"$root/compat" -I"$root/runtime" \
      -o "$bin" "$here/gate2_conv.cpp" "$root/runtime/conv_launch.cpp" || {
  echo "gate 2 (conv): FAIL (compile)"; exit 1; }

echo "== running =="
"$bin" "$@" 2>&1 | tee "${TMPDIR:-/tmp}/rll_gate2_conv.log"
rc=${PIPESTATUS[0]}
if [ "$rc" -eq 0 ]; then
  echo "gate 2 (conv): PASS"
else
  echo "gate 2 (conv): FAIL (rc=$rc)"
fi
exit "$rc"
