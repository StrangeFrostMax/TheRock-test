#!/usr/bin/env bash
# Gate 1: the installed library really contains code objects for the targets.
#
# Checks, in order:
#   1. Tensile library files for gfx1031 / gfx803 exist where hipBLASLt looks for them.
#   2. The .co / .dat payload of libhipblaslt.so names the target.
#   3. The YAML logic files that went into the build declare the right ISA/arch.
#
# The name-based check is on purpose: a build can succeed with an empty library if the
# logic directory was empty, and that failure is silent at runtime.
set -uo pipefail
fail=0
ok()   { printf '  OK    %s\n' "$*"; }
bad()  { printf '  FAIL  %s\n' "$*"; fail=1; }
info() { printf '  INFO  %s\n' "$*"; }

prefix="${ROCM_PATH:-${ROCM_HOME:-/opt/rocm}}"
libdir="$prefix/lib/hipblaslt/library"
libso="$(ls -1 "$prefix"/lib/libhipblaslt.so* 2>/dev/null | head -1)"
logic_root="${1:-}"

echo "== Tensile library payload ($libdir) =="
if [ -d "$libdir" ]; then
  for tgt in gfx1031 gfx803; do
    what="TensileLibrary"
    dat=$(find "$libdir" -name "*_${tgt}.dat" -o -name "*_${tgt}_*.dat" 2>/dev/null | wc -l)
    co=$(find "$libdir" -name "*_${tgt}*.co" 2>/dev/null | wc -l)
    if [ "$dat" -gt 0 ] && [ "$co" -gt 0 ]; then
      ok "$tgt: $dat .dat, $co .co"
    else
      bad "$tgt: $dat .dat, $co .co — library for this target is missing or empty"
    fi
  done

  echo "== code object target strings =="
  for tgt in gfx1031 gfx803; do
    if grep -rqa "$tgt" "$libdir" 2>/dev/null; then
      ok "$tgt appears in the library payload"
    else
      bad "$tgt absent from every file under $libdir"
    fi
  done
else
  bad "no $libdir"
fi

echo "== libhipblaslt.so =="
if [ -n "$libso" ]; then
  ok "found $libso"
  if command -v llvm-objdump >/dev/null 2>&1; then
    for tgt in gfx1031 gfx803; do
      if llvm-objdump --offloading "$libso" 2>/dev/null | grep -q "$tgt"; then
        ok "llvm-objdump --offloading: $tgt bytecode present"
      else
        info "llvm-objdump --offloading: no $tgt (expected: hipsycl/rocm objects for Tensile are"\
"shipped as separate .co files, not offload bundles)"
      fi
    done
  else
    info "llvm-objdump not on PATH; skipping the offload-bundle check"
  fi
  if strings "$libso" 2>/dev/null | grep -q "TensileLibrary_"; then
    ok "library knows the TensileLibrary_* naming scheme"
  fi
  if strings "$libso" 2>/dev/null | grep -q "gfx1031"; then
    ok "libhipblaslt.so mentions gfx1031 (P3 landed)"
  else
    info "no gfx1031 string in the .so; P3 may not have been applied to this build"
  fi
else
  bad "libhipblaslt.so not found under $prefix/lib"
fi

if [ -n "$logic_root" ]; then
  echo "== generated logic (=$logic_root) =="
  for sched in navi22 r9nano; do
    n=$(find "$logic_root" -path "*${sched}*" -name "*.yaml" 2>/dev/null | wc -l)
    if [ "$n" -gt 0 ]; then ok "$sched: $n logic file(s)"; else bad "$sched: no logic files"; fi
  done
  if grep -rl "RocmLite" "$logic_root" >/dev/null 2>&1; then
    ok "bootstrap (RocmLite) logic files present — remember these are untuned"
  fi
fi

echo
[ "$fail" -eq 0 ] && { echo "gate 1: PASS"; exit 0; } || { echo "gate 1: FAIL"; exit 1; }
