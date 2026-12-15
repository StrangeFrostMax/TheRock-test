#!/usr/bin/env bash
# Build the lean ROCm stack *with this repository as the build system*.
#
# The master plan built a lean stack by cloning six standalone repos and invoking cmake in
# a hand-written order. That produces a HIP runtime that disagrees with the compiler, and
# it is not how ROCm ships any more: TheRock is the build system, the components are pinned
# submodules, and "lean" is a set of feature flags, not a subset of clones.
#
# The component set below is the minimum that can run a hipBLASLt matmul:
#   compiler      -> amd-llvm + device libs (oclc/hip, comgr)
#   core runtime  -> ROCR (HSA) + rocddi
#   hip runtime   -> clr/HIP
#   BLAS          -> hipBLASLt (+ rocBLAS, which hipBLASLt links)
#
# Everything else (RCCL, MIOpen, FFT, profilers, debug tools, CV/media/comm libs, math
# libs you are not using) is switched off, which is the actual meaning of "lean".
#
# Defaults to a dry run: it prints the exact command it would run. Pass --execute to run.
#
#   ./build_lean_stack.sh                                  # show the plan
#   ./build_lean_stack.sh --execute                        # build into ./build-lean
#   ./build_lean_stack.sh --execute --with-legacy-blend    # + hipBLASLt for gfx1031
set -uo pipefail

target="gfx1031"
build_dir="build-lean"
execute=0
legacy=0
install_prefix=""
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"

while [ $# -gt 0 ]; do
  case "$1" in
    --target) target="$2"; shift 2 ;;
    --build-dir) build_dir="$2"; shift 2 ;;
    --install-prefix) install_prefix="$2"; shift 2 ;;
    --with-legacy-blend) legacy=1; shift ;;
    --execute) execute=1; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

say() { printf '%s\n' "$*"; }
run() {
  say ""
  say "+ $*"
  if [ "$execute" -eq 1 ]; then "$@"; fi
}

say "== RocmLite-Legacy lean build =="
say "repository : $repo"
say "target     : $target"
say "build dir  : $repo/$build_dir"

if [ ! -f "$repo/cmake/therock_amdgpu_targets.cmake" ]; then
  say "error: $repo does not look like a TheRock checkout" >&2
  exit 2
fi

# 1. Is this target even buildable here? Fail with the real reason, not a cmake error 200
#    lines into configure.
say ""
say "== target support =="
if ! python3 "$here/../tools/check_target_support.py" --therock "$repo" --target "$target"; then
  say "error: '$target' cannot be built by this tree. See the message above." >&2
  say "       gfx1031 is the supported legacy target; the RocmLite-Legacy patch set and the" >&2
  say "       logic generator target it. gfx803 has no TheRock target at all." >&2
  exit 2
fi

# 2. Dependencies.
say ""
say "== prerequisites =="
missing=0
for tool in cmake ninja git python3; do
  if command -v "$tool" >/dev/null 2>&1; then
    say "  ok      $tool"
  else
    # A dry run is a planning tool: it must work on a laptop that has not installed the
    # toolchain yet. Only --execute treats a missing tool as fatal.
    if [ "$execute" -eq 1 ]; then say "  MISSING $tool"; missing=1; else say "  missing $tool (dry run continues)"; fi
  fi
done
if [ "$missing" -ne 0 ]; then
  say "error: install the missing tools, or run without --execute to see the plan" >&2
  exit 1
fi

# 3. Sources. Submodules + DVC (large files) live here, not in a manual clone.
run python3 "$repo/build_tools/fetch_sources.py"

# 4. Configure: minimal feature set, plus the RocmLite-Legacy opt-ins.
cmake_args=(
  -B "$build_dir" -S "$repo" -GNinja
  -DCMAKE_BUILD_TYPE=Release
  "-DTHEROCK_AMDGPU_TARGETS=$target"
  -DTHEROCK_ENABLE_ALL=OFF
  -DTHEROCK_RESET_FEATURES=ON
  -DTHEROCK_ENABLE_COMPILER=ON
  -DTHEROCK_ENABLE_CORE_RUNTIME=ON
  -DTHEROCK_ENABLE_HIP_RUNTIME=ON
  -DTHEROCK_ENABLE_BLAS=ON
)
if [ -n "$install_prefix" ]; then
  cmake_args+=("-DCMAKE_INSTALL_PREFIX=$install_prefix")
fi
if [ "$legacy" -eq 1 ]; then
  # P5: re-include hipBLASLt for a target the shared table excludes.
  cmake_args+=(-DTHEROCK_ENABLE_ROCM_LITE_LEGACY=ON)
  # P4: compile the non-WMMA dispatcher into hipBLASLt (off by default upstream).
  cmake_args+=('-DhipBLASLt_CMAKE_ARGS=-DROCBLASLT_ENABLE_ROCM_LITE_NONWMMA=ON')
fi

say ""
say "== component set =="
say "  on : compiler, core runtime, hip runtime, BLAS"
say "  off: RCCL, MIOpen, FFT, RAND, SOLVER, SPARSE, profilers, debug tools, CV/media/comm"
if [ "$legacy" -eq 1 ]; then
  say "  +  RocmLite-Legacy: hipBLASLt re-included for $target, non-WMMA dispatcher compiled"
else
  say "  !  hipBLASLt is EXCLUDED for gfx103X by the shared target table; without"
  say "     --with-legacy-blend this build produces no matmul library for a 6700 XT"
fi

run cmake "${cmake_args[@]}"
run ninja -C "$build_dir"

say ""
say "== next =="
if [ "$execute" -eq 1 ]; then
  say "  ROCM_PATH=$repo/$build_dir/dist/rocm $here/run_all.sh $repo/rocm-libraries/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full"
else
  say "  (dry run: nothing was executed; add --execute)"
fi
