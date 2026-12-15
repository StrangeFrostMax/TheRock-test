#!/usr/bin/env bash
# RocmLite environment. Source this, do not install it: it contains no build logic.
export ROCMLITE_PREFIX="@PREFIX@"
export ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA="1"                # runtime gate for the VALU fallback (default OFF upstream)
export ROCBLASLT_TENSILE_LIBPATH="@PREFIX@/lib/hipblaslt"    # where the generated logic lives
export LD_LIBRARY_PATH="@PREFIX@/lib:$LD_LIBRARY_PATH"       # so the loader finds the new libraries first
export PATH="@PREFIX@/bin:$PATH"                             # hipsmi/hipconfig/bench tools
export ROCMLITE_COMPAT_INCLUDE="@PREFIX@/include/rocmlite"   # the soft fallback headers

# Not set on purpose — see docs/sdk.md before enabling any of these:
# export HSA_OVERRIDE_GFX_VERSION="10.3.0"   # only when consuming prebuilt gfx1030 payloads (e.g. a stock MIOpen DB). It makes the runtime report the card as a different stepping; setting it blindly hides real target mismatches.
