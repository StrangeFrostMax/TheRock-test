#!/usr/bin/env bash
# Run every gate in order. Stops at the first hard failure; SKIPs are not failures.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
logic_root="${1:-}"
fail=0
for gate in gate0_environment.sh gate1_codeobjects.sh gate2_matmul_epilogue.sh gate2_conv.sh; do
  echo "=================================================================="
  echo "== $gate"
  echo "=================================================================="
  if [ "$gate" = "gate1_codeobjects.sh" ]; then
    "$here/$gate" "$logic_root" || fail=1
  else
    "$here/$gate" || fail=1
  fi
done
echo "=================================================================="
echo "== gate3_torch_hipblaslt.py"
echo "=================================================================="
TORCH_BLAS_PREFER_HIPBLASLT=1 HIPBLASLT_LOG_LEVEL="${HIPBLASLT_LOG_LEVEL:-5}" \
  python3 "$here/gate3_torch_hipblaslt.py" || fail=1

echo
if [ "$fail" -ne 0 ]; then echo "RESULT: at least one gate failed"; exit 1; fi
echo "RESULT: all runnable gates passed (see per-gate output for SKIPs)"
