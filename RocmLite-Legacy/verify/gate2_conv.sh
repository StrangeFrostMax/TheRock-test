#!/usr/bin/env bash
# Gate 2 for the convolution: compile and run the launched kernel against a CPU reference.
#
# Same shape as gate2_matmul_epilogue.sh: skip cleanly when the toolchain or the device is missing,
# because "not run" and "failed" are different answers and only one of them is about the code.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
prefix="${ROCM_PATH:-${ROCM_HOME:-/opt/rocm}}"

if ! command -v hipcc >/dev/null 2>&1; then
  echo "gate 2 (conv): SKIP (hipcc not on PATH; this gate needs the ROCm toolchain)"
  exit 0
fi
if command -v rocminfo >/dev/null 2>&1 && ! rocminfo 2>/dev/null | grep -qE 'gfx(1031|1030|803|900|906|90c)'; then
  echo "gate 2 (conv): SKIP (no modelled device on this machine)"
  exit 0
fi

bin="${TMPDIR:-/tmp}/rll_gate2_conv"
echo "== compiling =="
# The convolution is not a hipBLASLt entry point, so the launcher is compiled alongside the runner
# rather than linked from the library (see docs/conv.md).
hipcc -O2 -std=c++17 -I"$prefix/include" -I"$root/compat" -I"$root/runtime" \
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
