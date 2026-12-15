#!/usr/bin/env bash
# Gate 2 runner: compile and run the standalone matmul+epilogue check.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
prefix="${ROCM_PATH:-${ROCM_HOME:-/opt/rocm}}"

if ! command -v hipcc >/dev/null 2>&1; then
  echo "gate 2: SKIP (hipcc not on PATH; this gate needs the ROCm toolchain)"
  exit 0
fi
if command -v rocminfo >/dev/null 2>&1 && ! rocminfo 2>/dev/null | grep -qE 'gfx(1031|803|1030)'; then
  echo "gate 2: SKIP (no gfx1031/gfx803 device on this machine)"
  exit 0
fi

bin="${TMPDIR:-/tmp}/rll_gate2"
echo "== compiling =="
hipcc -O2 -std=c++17 -I"$prefix/include" \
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
