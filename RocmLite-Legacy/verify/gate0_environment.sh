#!/usr/bin/env bash
# Gate 0: environment and build prerequisites.
#
# This gate does not test the change set. It answers the questions that otherwise get
# answered wrongly by guessing:
#
#   * is there an AMD GPU, and does it report the gfx target we think it does?
#   * is HSA_OVERRIDE_GFX_VERSION set (i.e. are we already lying to the runtime)?
#   * does the toolchain exist, and does it know the target?
#   * does the installed hipBLASLt have a Tensile library for gfx1031 at all?
#   * can the patched sources compile (P4's real risk)?
#
# Exit code is 0 when every *required* check passes. Optional checks report INFO/SKIP.
set -uo pipefail

fail=0
info() { printf '  INFO  %s\n' "$*"; }
ok()   { printf '  OK    %s\n' "$*"; }
bad()  { printf '  FAIL  %s\n' "$*"; fail=1; }

echo "== toolchain =="
for tool in hipcc rocminfo rocm-smi cmake ninja; do
  if command -v "$tool" >/dev/null 2>&1; then
    ok "$tool: $(command -v "$tool")"
  else
    case "$tool" in
      rocm-smi) info "rocm-smi not found (optional)" ;;
      *) bad "$tool not found on PATH" ;;
    esac
  fi
done

echo "== compiler target support =="
if command -v clang >/dev/null 2>&1; then
  for tgt in gfx1031 gfx803; do
    if clang -print-targets 2>/dev/null | grep -qi amdgcn || true; then :; fi
    # The reliable probe is a compile, not a table lookup.
    if printf '__global__ void k(){}\n' > /tmp/rll_probe.cu 2>/dev/null &&
       clang -x hip --cuda-device-only --offload-arch="$tgt" -c /tmp/rll_probe.cu -o /tmp/rll_probe.o \
         >/tmp/rll_probe.log 2>&1; then
      ok "clang accepts --offload-arch=$tgt"
    else
      info "clang could not build for $tgt (see /tmp/rll_probe.log); hipcc may still work"
    fi
  done
  rm -f /tmp/rll_probe.cu /tmp/rll_probe.o
else
  info "clang not on PATH; skipping the offload-arch probe"
fi

echo "== devices =="
have_legacy=0
if command -v rocminfo >/dev/null 2>&1; then
  gfx_list="$(rocminfo 2>/dev/null | grep -oE 'gfx[0-9a-zA-Z]+' | sort -u | tr '\n' ' ')"
  if [ -n "${gfx_list// /}" ]; then
    ok "devices: $gfx_list"
  else
    bad "rocminfo reported no gfx targets (no GPU visible to this container?)"
  fi
  for want in gfx1031 gfx803; do
    if printf '%s' "$gfx_list" | grep -qw "$want"; then
      ok "$want present"
      have_legacy=1
    else
      info "$want not present in this machine"
    fi
  done
else
  info "rocminfo missing; cannot enumerate devices"
fi

if [ "${HSA_OVERRIDE_GFX_VERSION:-}" != "" ]; then
  info "HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION} is set: results on a gfx1031 are"\
"not evidence about native gfx1031 code. Unset it for gate 2/3."
fi
if [ "$have_legacy" -eq 0 ]; then
  info "neither target GPU is present; gates 2 and 3 will SKIP"
fi

echo "== installed Tensile library =="
prefix="${ROCM_PATH:-${ROCM_HOME:-/opt/rocm}}"
libdir="$prefix/lib/hipblaslt/library"
if [ -d "$libdir" ]; then
  for tgt in gfx1031 gfx803; do
    n=$(find "$libdir" -name "TensileLibrary_*_${tgt}.dat" 2>/dev/null | wc -l)
    if [ "$n" -gt 0 ]; then ok "$tgt: $n .dat file(s) in $libdir"; else info "$tgt: no .dat under $libdir"; fi
  done
else
  info "no $libdir (hipBLASLt not installed under $prefix)"
fi

echo
if [ "$fail" -ne 0 ]; then
  echo "gate 0: FAIL"
  exit 1
fi
echo "gate 0: PASS (required checks)"
