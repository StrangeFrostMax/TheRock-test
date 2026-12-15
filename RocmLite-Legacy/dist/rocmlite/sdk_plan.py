#!/usr/bin/env python3
"""Turn RocmLite into an installable ROCm replacement: the build plan and the prefix layout.

The question this answers is "what does a user type to end up with something they can point
their software at instead of ROCm, for a 6700 XT?" It is a plan, not a build: it composes the
TheRock feature flags, the per-target list, the environment, and the version stamp into one
JSON document plus a shell env file, and it marks each piece with what it depends on.

Two rules are enforced rather than documented, because both mistakes are silent:

* a flag that is inert without a patch is recorded with the patch it needs. In particular
  ``THEROCK_ENABLE_ROCM_LITE_LEGACY`` does nothing on an unpatched TheRock tree — hipBLASLt
  simply stays excluded for gfx1031 and the "lean stack" quietly is not RocmLite;
* a target that TheRock does not know (gfx803) is an error here, not a cmake failure later.

    sdk_plan.py                          # the cmake command to run
    sdk_plan.py --json                   # the full plan
    sdk_plan.py --write /opt/rocmlite    # env.sh + .info/version + rocmlite-sdk.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import arch_caps  # noqa: E402
import check_target_support as cts  # noqa: E402

REPO = Path(__file__).resolve().parent.parent.parent

#: Default target set: the card this edition exists for. Others are opt-in.
DEFAULT_TARGETS = ["gfx1031"]

#: Always needed for anything to run at all.
BASE_FLAGS = [
    "-DTHEROCK_ENABLE_ALL=OFF",
    "-DTHEROCK_RESET_FEATURES=ON",
    "-DTHEROCK_ENABLE_COMPILER=ON",
    "-DTHEROCK_ENABLE_CORE_RUNTIME=ON",
    "-DTHEROCK_ENABLE_HIP_RUNTIME=ON",
    "-DTHEROCK_ENABLE_HIP=ON",
]

#: AI/ML/vision surface. Every one of these is a real TheRock feature flag (grep
#: THEROCK_ENABLE_<name> in the tree); skipping one removes a whole library from the prefix.
FEATURES = {
    "BLAS": "rocBLAS, hipBLAS, hipBLASLt (patched here) - the matmuls PyTorch uses",
    "FFT": "rocFFT/hipFFT - spectral layers, FFT-based convolution",
    "RAND": "rocRAND/hipRAND - dropout, initialisation, sampling",
    "PRIM": "rocPRIM/hipCUB/rocThrust - reductions, scans, sorts",
    "SPARSE": "rocSPARSE/hipSPARSE - sparse attention and SpMM",
    "SOLVER": "rocSOLVER - LU/QR/Cholesky",
    "ROCALUTION": "iterative solvers over SPARSE/BLAS",
    "MIOPEN": "convolution, pooling, RNN, batchnorm - the vision stack",
    "HIPDNN": "graph API in front of MIOpen/hipBLASLt providers",
    "RPP": "image augmentation and colour conversion",
    "RCCL": "multi-GPU collectives for training",
    "LIBHIPCXX": "CUDA-shaped C++ standard library",
    "ROCJPEG": "JPEG decode on the GPU (vision pipelines)",
    "ROCDECODE": "video decode (vision pipelines)",
}

#: Hardware-gated libraries: present in ROCm, excluded for gfx1031 by the target table
#: because they are written against MFMA/WMMA. RocmLite replaces them at the API or kernel
#: level instead of building them (see compat/rocmlite and docs/sdk.md).
SKIPPED = {
    "ROCWMMA": "WMMA instructions only; compat/rocmlite/wmma.hpp provides the API over VALU",
    "HIPTENSOR": "contraction kernels generated for matrix cores; route einsum to the VALU GEMM",
    "COMPOSABLE_KERNEL": "MFMA/WMMA schemes; a VALU backend is a separate project",
}

#: Flags that need a patch before they do anything. Recorded so nobody ships an inert build.
FLAG_REQUIRES = {
    "THEROCK_ENABLE_ROCM_LITE_LEGACY": {
        "requires": "patch P5 (apply_patches.py --with therock)",
        "if_absent": "the flag is inert and hipBLASLt stays excluded for gfx103X",
    },
    "hipBLASLt_CMAKE_ARGS": {
        "requires": "patch P4 (apply_patches.py) in rocm-libraries/hipblaslt",
        "if_absent": "the option does not exist; the fallback is never compiled",
    },
}

ENV = {
    "ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA": ("1", "runtime gate for the VALU fallback (default OFF upstream)"),
    "ROCBLASLT_TENSILE_LIBPATH": ("{prefix}/lib/hipblaslt", "where the generated logic lives"),
    "LD_LIBRARY_PATH": ("{prefix}/lib:$LD_LIBRARY_PATH", "so the loader finds the new libraries first"),
    "PATH": ("{prefix}/bin:$PATH", "hipsmi/hipconfig/bench tools"),
    "ROCMLITE_COMPAT_INCLUDE": ("{prefix}/include/rocmlite", "the soft fallback headers"),
}

#: Deliberately not set by default, with the reason, so it is a decision and not a mystery.
ENV_OPTIONAL = {
    "HSA_OVERRIDE_GFX_VERSION": (
        "10.3.0",
        "only when consuming prebuilt gfx1030 payloads (e.g. a stock MIOpen DB). "
        "It makes the runtime report the card as a different stepping; setting it blindly "
        "hides real target mismatches.",
    ),
}


def build_plan(targets: List[str], prefix: str) -> Dict[str, object]:
    table = cts.parse_targets(REPO / "cmake/therock_amdgpu_targets.cmake")

    errors = []
    for t in targets:
        if t not in arch_caps.CAPS:
            errors.append(f"{t}: not a modelled target (see arch_caps.py --list)")
        elif t not in table:
            errors.append(
                f"{t}: not in cmake/therock_amdgpu_targets.cmake - TheRock rejects unknown "
                "targets with a FATAL_ERROR, so this is a bring-up, not a build flag"
            )

    cmake = list(BASE_FLAGS) + [f"-DTHEROCK_ENABLE_{f}=ON" for f in FEATURES]
    cmake += ["-DTHEROCK_ENABLE_ROCM_LITE_LEGACY=ON"]
    cmake += [f"-DTHEROCK_AMDGPU_TARGETS={';'.join(targets)}"]
    cmake += ["-DCMAKE_INSTALL_PREFIX=" + prefix]
    cmake += ["-DhipBLASLt_CMAKE_ARGS=-DROCBLASLT_ENABLE_ROCM_LITE_NONWMMA=ON"]

    excluded_per_target = {}
    for t in targets:
        if t in table:
            excluded_per_target[t] = sorted(table[t].excludes)

    routes = {}
    for f in ("mfma", "wmma", "packed_f16", "dot2_f16", "dot4_i8", "fp8", "sparse24", "fp64_fast"):
        routes[f] = {t: _route(t, f) for t in targets}

    return {
        "edition": "RocmLite",
        "rocm_version": _rocm_version(),
        "prefix": prefix,
        "targets": targets,
        "cmake_args": cmake,
        "components": {
            "enabled": {k: v for k, v in FEATURES.items()},
            "skipped": SKIPPED,
        },
        "flag_requires": FLAG_REQUIRES,
        "env": {k: {"value": v[0], "why": v[1]} for k, v in ENV.items()},
        "env_optional": {k: {"value": v[0], "why": v[1]} for k, v in ENV_OPTIONAL.items()},
        "excluded_by_target_table": excluded_per_target,
        "feature_routes": routes,
        "install_layout": [
            "lib/libhipblaslt.so* + lib/hipblaslt/*.dat (logic)",
            "lib/libmiopen.so* + share/miopen/db (convolution solver DB)",
            "lib/librocblas.so*, librocfft.so*, librocrand.so*, librocsparse.so*, librocsolver.so*",
            "lib/libamdhip64.so (HIP runtime), lib/libhsa-runtime64.so",
            "include/hipblaslt, include/miopen, ... (headers)",
            "include/rocmlite/{limits,numeric,sparse24,wmma}.hpp (fallback layer)",
            "bin/{hipconfig,hipblaslt-bench,hipblaslt-sequence,...}",
            ".info/version (the version stamp tools read)",
        ],
        "errors": errors,
    }


def _route(target: str, feature: str) -> str:
    """native | emulated, mirroring compat/rocmlite/limits.hpp."""
    caps = arch_caps.CAPS.get(target)
    if caps is None:
        return "unknown"
    native = {
        "mfma": caps.mfma,
        "wmma": caps.wmma,
        "packed_f16": caps.packed_f16,
        "dot2_f16": caps.dot2_f16 == "yes",
        "dot4_i8": caps.dot4_i8,
        "fp8": False,          # no legacy target has fp8 arithmetic
        "sparse24": False,     # none of them has structured-sparsity hardware
        "fp64_fast": target.startswith(("gfx90a", "gfx94", "gfx95")),
    }
    return "native" if native.get(feature) else "emulated"


def _rocm_version() -> str:
    try:
        return json.loads((REPO / "version.json").read_text()).get("rocm-version", "?")
    except (OSError, ValueError):
        return "?"


def write_prefix_files(plan: Dict[str, object], out: Path) -> List[Path]:
    """Write env.sh, .info/version and rocmlite-sdk.json into *out*.

    The prefix that goes *inside* the files is the plan's own prefix, not the directory we
    happen to be writing into: the bundle is built on one machine and installed on another,
    where the plan carries a token that the installer substitutes.
    """
    out.mkdir(parents=True, exist_ok=True)
    prefix = str(plan.get("prefix") or out)
    written = []

    env_path = out / "rocmlite-env.sh"
    lines = [
        "#!/usr/bin/env bash",
        "# RocmLite environment. Source this, do not install it: it contains no build logic.",
        f"export ROCMLITE_PREFIX=\"{prefix}\"",
    ]
    for name, spec in plan["env"].items():
        value = spec["value"].replace("{prefix}", prefix)
        note = spec["why"]
        assignment = "export " + name + '="' + value + '"'
        lines.append(f"{assignment:<60} # {note}")
    lines.append("")
    lines.append("# Not set on purpose — see docs/sdk.md before enabling any of these:")
    for name, spec in plan["env_optional"].items():
        lines.append(f"# export {name}=\"{spec['value']}\"   # {spec['why']}")
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    env_path.chmod(0o755)
    written.append(env_path)

    info = out / ".info"
    info.mkdir(exist_ok=True)
    version = info / "version"
    version.write_text(f"{plan['rocm_version']}-rocmlite\n", encoding="utf-8")
    written.append(version)

    sdk = out / "rocmlite-sdk.json"
    sdk.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    written.append(sdk)

    return written


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    ap.add_argument("--prefix", default="/opt/rocmlite")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--write", type=Path, help="write env.sh, .info/version and rocmlite-sdk.json here")
    args = ap.parse_args(argv)

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    plan = build_plan(targets, args.prefix)

    if plan["errors"]:
        for e in plan["errors"]:
            print(f"error: {e}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(plan, indent=2))
    elif args.write:
        for p in write_prefix_files(plan, args.write):
            print(f"wrote {p}")
        print()
        print("build with:")
        print("  cmake -S <TheRock> -B build \\\n    " + " \\\n    ".join(plan["cmake_args"]))
    else:
        print("RocmLite build plan — ROCm " + plan["rocm_version"] + ", targets " + ",".join(targets))
        print("  components: " + ", ".join(plan["components"]["enabled"]))
        print("  skipped   : " + ", ".join(plan["components"]["skipped"]))
        print()
        print("cmake -S <TheRock> -B build \\")
        for f in plan["cmake_args"]:
            print(f"    {f} \\")
        print("    && cmake --build build -j && cmake --install build")
        print()
        for flag, spec in FLAG_REQUIRES.items():
            print(f"  note: {flag} needs {spec['requires']}; without it: {spec['if_absent']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
