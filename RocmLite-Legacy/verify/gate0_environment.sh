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
#   * can the patched sources compile (P4's real risk)?  <-- the `compile` section below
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

# ---------------------------------------------------------------------------------------------
# PCIe atomics, before the device list rather than after it
#
# On a platform whose root complex does not route PCIe atomics, `amdkfd` refuses `gfx803` before
# any library is loaded -- `kfd_device.c`, legacy branch:
#
#     if (asic_type != CHIP_HAWAII && !vf)
#             kfd->device_info.needs_pci_atomics = true;
#     ...
#     if (!kfd->pci_atomic_requested && kfd->device_info.needs_pci_atomics &&
#         (!kfd->device_info.no_atomic_fw_version ||
#          kfd->mec_fw_version < kfd->device_info.no_atomic_fw_version)) {
#             dev_info(kfd_device, "skipped device %x:%x, PCI rejects atomics %d<%d\n", ...);
#             return false;
#     }
#
# Polaris is never given a `no_atomic_fw_version`, which is the firmware escape newer ASICs have
# (145 for Navi1x, 92/14/3 for Navi2x, RS64-dependent for GFX11). So on such a platform the card
# is simply absent from `rocminfo`, and without this section the previous block would report
# "gfx803 not present in this machine" -- true, and the wrong explanation. Nothing in this
# repository can fix that: the fallback replaces hipBLASLt, and hipBLASLt needs a device that
# HIP can open. `HSA_OVERRIDE_GFX_VERSION` does not help either; it lies about the ISA, not the bus.
#
# The flags are decoded from `kfd_crat.h`: ENABLED 1<<0, NON_COHERENT 1<<1,
# NO_ATOMICS_32_BIT 1<<2 (0x4), NO_ATOMICS_64_BIT 1<<3 (0x8), NO_PEER_TO_PEER_DMA 1<<4 (0x10),
# BI_DIRECTIONAL 1<<31. Not 0x200/0x400 -- those bits are in `CRAT_IOLINK_FLAGS_RESERVED_MASK`.
echo "== pcie atomics =="
atomics_blocked=0

decode_iolink_flags() {
  local raw="${1:-0}" f names=""
  f=$((raw))
  (( f & 0x01 )) && names="$names ENABLED"
  (( f & 0x02 )) && names="$names NON_COHERENT"
  (( f & 0x04 )) && names="$names NO_ATOMICS_32"
  (( f & 0x08 )) && names="$names NO_ATOMICS_64"
  (( f & 0x10 )) && names="$names NO_PEER_TO_PEER_DMA"
  (( f & 0x80000000 )) && names="$names BI_DIRECTIONAL"
  if [ -z "$names" ]; then names=" (no known bit set)"; fi
  printf '%s' "${names# }"
}

# 1. Did kfd skip a device for want of atomics? This is the authoritative answer, and the one the
#    hardware session needs before it starts blaming a library.
klog=""
if command -v journalctl >/dev/null 2>&1; then
  klog="$(journalctl -k -b 2>/dev/null | tail -5000 || true)"
fi
if [ -z "$klog" ] && [ -r /var/log/kern.log ]; then klog="$(tail -5000 /var/log/kern.log 2>/dev/null || true)"; fi
if [ -n "$klog" ]; then
  skipped="$(printf '%s\n' "$klog" | grep -i 'rejects atomics' | tail -5 || true)"
  if [ -n "$skipped" ]; then
    atomics_blocked=1
    bad "kfd skipped a device because the platform rejects PCIe atomics:"
    printf '        %s\n' "$skipped"
    info "that card is unusable by HIP/ROCR here, whatever library is loaded; the fallback is not a workaround and HSA_OVERRIDE_GFX_VERSION does not address it"
  else
    kfd_lines="$(printf '%s\n' "$klog" | grep -i 'amdkfd\|kfd:' | grep -i 'skipped\|atomic' | tail -3 || true)"
    if [ -n "$kfd_lines" ]; then
      info "kfd mentions skipping/atomics but not the atomics refusal:"
      printf '        %s\n' "$kfd_lines"
    else
      ok "no 'rejects atomics' line in the kernel log"
    fi
  fi
else
  info "kernel log not readable (needs root or journal access); the topology flags below still answer it"
fi

# 2. The KFD topology, which is the same information without needing the log. 0x4/0x8 set means
#    the platform blocks 32-bit/64-bit atomics on that link.
shopt -s nullglob
io_links=(/sys/class/kfd/kfd/topology/nodes/*/io_links/*/properties)
shopt -u nullglob
if [ ${#io_links[@]} -eq 0 ]; then
  info "no /sys/class/kfd .../io_links properties (no kfd, or no supported GPU)"
else
  for props in "${io_links[@]}"; do
    raw="$(awk '$1=="flags"{print $2; exit}' "$props" 2>/dev/null || true)"
    [ -n "$raw" ] || continue
    names="$(decode_iolink_flags "$raw")"
    node="$(printf '%s' "$props" | sed -E 's#.*/nodes/([0-9]+)/io_links/([0-9]+)/properties#node \1 link \2#')"
    case "$names" in
      *NO_ATOMICS_32*|*NO_ATOMICS_64*)
        atomics_blocked=1
        info "$node: flags=$raw -> $names -- this link blocks PCIe atomics; gfx803 needs them" ;;
      *)
        ok "$node: flags=$raw -> $names" ;;
    esac
  done
fi

# 3. What the PCIe hierarchy advertises, when lspci can see it. DevCap2 routing is required on the
#    upstream bridges and DevCtl2.AtomicOp_Requester_Enable on the endpoint (AMD's "How ROCm uses
#    PCIe atomics"); `lspci -vvv` needs root to print the extended capabilities.
if command -v lspci >/dev/null 2>&1; then
  seen_amd=0
  for bdf in $(lspci -D -nn 2>/dev/null | awk '/\[1002:/ && /(VGA compatible|Display controller|3D controller)/{print $1}'); do
    seen_amd=1
    caps="$(lspci -vvv -s "$bdf" 2>/dev/null | grep -E 'AtomicOpsCap|AtomicOpsCtl' | tr -s ' ' | tr '\n' ';' || true)"
    if [ -z "$caps" ]; then
      info "$bdf: DevCap2/DevCtl2 not readable (lspci -vvv as root prints them)"
      continue
    fi
    case "$caps" in
      *Routing+*ReqEn+*) ok "$bdf: atomic routing advertised and requester enabled" ;;
      *Routing+*)        info "$bdf: upstream advertises atomic routing but the requester is not enabled: $caps" ;;
      *)                 info "$bdf: upstream does not advertise atomic routing: $caps" ;;
    esac
  done
  [ "$seen_amd" -eq 1 ] || info "no AMD display device in lspci"
else
  info "lspci missing; cannot read DevCap2/DevCtl2"
fi

if [ "$atomics_blocked" -eq 1 ]; then
  info "verdict: PCIe atomics are not usable on this platform -- expect gfx803 to be skipped by kfd"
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
  if [ "${atomics_blocked:-0}" -eq 1 ]; then
    info "neither target GPU is present -- and the atomics section above says why: a platform without"
    info "PCIe atomics gets gfx803 skipped by kfd, so \"not present\" here means \"refused before us\""
  else
    info "neither target GPU is present; gates 2 and 3 will SKIP"
  fi
fi

echo "== compile the change set =="
# Gate 0's compile step, and the reason it is a section rather than a sentence: two of this
# repository's translation units -- `runtime/conv_launch.cpp` and `runtime/non_wmma_dispatch.cpp` --
# cannot be built without hipcc and the library's own headers. Everything else in the tree can be,
# which is how they stayed unbuilt. So this either builds them or says, in one line, which stand-in
# it used instead and what that stand-in does NOT prove.
hipcc_bin="$(command -v hipcc || true)"
if [ -n "$hipcc_bin" ]; then
  for tgt in gfx1031 gfx803; do
    for src in runtime/conv_launch.cpp; do
      log="/tmp/gate0_$(basename "$src" .cpp)_$tgt.log"
      if "$hipcc_bin" --offload-arch="$tgt" -std=c++17 -O2 -c "$src" \
           -I compat -I runtime -o /tmp/gate0_$(basename "$src" .cpp)_$tgt.o >"$log" 2>&1; then
        ok "hipcc built $src for $tgt"
      else
        bad "hipcc failed on $src for $tgt (see $log)"
      fi
    done
  done
  # The dispatcher needs the hipBLASLt include tree; when this script is run from inside a build
  # of the patched library, ROCMLITE_LIB_ROOT points at `projects/hipblaslt/library`.
  if [ -n "${ROCMLITE_LIB_ROOT:-}" ] && [ -d "$ROCMLITE_LIB_ROOT" ]; then
    log=/tmp/gate0_dispatch.log
    if "$hipcc_bin" --offload-arch=gfx1031 -std=c++17 -O2 -c runtime/non_wmma_dispatch.cpp \
         -I compat -I runtime \
         -I "$ROCMLITE_LIB_ROOT/include" \
         -I "$ROCMLITE_LIB_ROOT/src/amd_detail/rocblaslt/include" \
         -I "$ROCMLITE_LIB_ROOT/src/amd_detail/rocblaslt/src/include" \
         -o /tmp/gate0_dispatch.o >"$log" 2>&1; then
      ok "hipcc built runtime/non_wmma_dispatch.cpp"
    else
      bad "hipcc failed on runtime/non_wmma_dispatch.cpp (see $log)"
    fi
  else
    info "ROCMLITE_LIB_ROOT unset: the dispatcher needs hipBLASLt's include tree; skipped"
  fi
else
  # No hipcc. The stand-in is real but weaker, and the label says which: the compiler checks the
  # launch argument lists and every descriptor field name against `tests/hip_stub` and the recorded
  # ABI, and nothing at all is produced that a GPU could load.
  stub_cxx="$(command -v g++ || command -v c++ || true)"
  if [ -z "$stub_cxx" ]; then
    info "no hipcc and no host C++ compiler: the compile step cannot run"
  else
    if "$stub_cxx" -std=c++17 -fsyntax-only -D__HIPCC__ -DRLL_CONV_LAUNCH_HOST_CHECK \
         -I tests/hip_stub -I compat -I runtime runtime/conv_launch.cpp >/tmp/gate0_stub.log 2>&1; then
      echo "  STUB  runtime/conv_launch.cpp type-checks against tests/hip_stub (not hipcc)"
    else
      bad "runtime/conv_launch.cpp does not type-check against the stub (see /tmp/gate0_stub.log)"
    fi
    if "$stub_cxx" -std=c++17 -fsyntax-only -D__HIPCC__ -DRLL_HIP_EMULATE \
         -DRLL_HIP_STATIC_SHARED -DRLL_NONWMMA_LAUNCH_HOST_CHECK -Wno-unknown-pragmas \
         -I tests/hip_stub -I tests/rocblaslt_stub -I runtime \
         runtime/non_wmma_dispatch.cpp >/tmp/gate0_stub_dispatch.log 2>&1; then
      echo "  STUB  runtime/non_wmma_dispatch.cpp compiles against the ABI + HIP stubs (not hipcc)"
    else
      bad "runtime/non_wmma_dispatch.cpp does not compile against the stubs (see /tmp/gate0_stub_dispatch.log)"
    fi
    info "hipcc absent: the type-check above is not a build; gate 2 is the run that would prove it"
  fi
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
