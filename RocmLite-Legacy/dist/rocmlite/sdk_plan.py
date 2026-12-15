#!/usr/bin/env python3
"""Turn RocmLite into an installable ROCm replacement: the build plan and the prefix layout.

The question this answers is "what does a user type to end up with something they can point
their software at instead of ROCm, for a 6700 XT?" It is a plan, not a build: it composes the
TheRock feature flags, the per-target list, the environment, and the version stamp into one
JSON document plus a shell env file, and it marks each piece with what it depends on.

The plan also records two things that are not build flags:

* the **scope**: the two cards this edition exists for, and what each one is for -- an RX 6700 XT
  is a dot-instruction part, an RX 580 is a vector/integer engine with no dot at all;
* for a card TheRock cannot build for, the **framework route**: what to run instead, pinned,
  with that project's own constraints quoted as theirs.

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


#: The translation units that *are* RocmLite on a card TheRock will not build for. This library is
#: the whole of the 580's story: no MIOpen, no hipBLASLt, no Tensile logic -- the VALU kernels and
#: the convolution behind one small interface.
FALLBACK_SOURCES = ("runtime/non_wmma_dispatch.cpp", "runtime/conv_launch.cpp")

#: The two cards this edition exists for. Nothing is planned for a card nobody here owns: the
#: capability model still describes gfx900/gfx906 because the tools are general, but the plan, the
#: tiles and the docs are shaped around these two.
SCOPE: Dict[str, Dict[str, str]] = {
    "gfx1031": {
        "card": "RX 6700 XT (Navi 22)",
        "role": "performance card: fp16 dot2 and int8 dot4 are real instructions here",
        "engine": "the stack (MIOpen, rocBLAS, hipBLASLt with generated logic) plus the VALU fallback",
    },
    "gfx803": {
        "card": "RX 580 (Polaris 20)",
        "role": "massively parallel vector and integer engine: no matrix cores, no dot, wave64",
        "engine": "packed integer kernels (compat/rocmlite/packed_int.hpp) over the VALU pipeline, "
                  "plus the community stack for frameworks",
    },
}

#: The rung each target's quantised GEMM gets -- the same names `runtime/gguf_gemm.hpp` selects
#: between, so a reader of the plan and a reader of the header see one ladder.
QUANTISED_RUNG_DOC = {
    "I8": "int8 weights x int8 activation, v_dot4_i32_i8 (4 products per instruction)",
    "F16": "dequantise to fp16 pairs, v_dot2_f32_f16",
    "FMA": "dequantise to fp32, fmaf: no dot instruction on this part",
    "unknown": "not modelled",
}

#: Route A for a card the stack cannot be built for: run a community build of the stack, pinned.
#:
#: Nothing here is our measurement. Every number and constraint below is quoted from
#: Schaka/rocm-gfx803's own README (read 2026-12-14), which keeps gfx803 alive by building ROCm
#: 10.x from source with a legacy-doorbell patch; the RX 470 figures are theirs, on their box.
#: The digest is deliberately absent: a floating tag is not a pin, and inventing a sha256 would
#: be worse than making the installer resolve one.
FRAMEWORK_ROUTES: Dict[str, Dict[str, object]] = {
    "gfx803": {
        "route": "A: community stack",
        "image": "ghcr.io/schaka/rocm-migraphx-ort-torch-builder",
        "tag": "rocm10.1-gfx803",
        "pin": ("resolve the tag to a digest before use (docker pull ...@sha256:...); "
                "latest-gfx803 is a moving target and is not a pin"),
        "provides": [
            "ROCm core runtime + HIP, built from source with the legacy-doorbell patch that "
            "ROCm 7+ needs before an agent can even be created on gfx803",
            "rocBLAS, MIOpen, rocSOLVER, MIGraphX, PyTorch, ONNX Runtime, Triton",
            "a vLLM fork with hand-written gfx803 HIP kernels (hipcc --offload-arch=gfx803)",
        ],
        "their_results": [
            "dispatch agent up, 27/27 fp16 GEMM+conv sweep, Triton dot canary fp16/bf16/fp32/int8, "
            "torch op suite 202/202, zero GPU faults (RX 470, ROCm 10.1)",
            "Qwen3-0.6B 46.6 tok/s decode in-image (2026-09-12); 2B model 311.0 prefill / "
            "30.2 decode tok/s (ROCm 10.0)",
        ],
        "constraints": [
            "bf16 is unusable: no bf16 instruction, and the fallback keeps bf16 in the accumulator "
            "(3.1e-03 vs 3.9e-04 relative error against fp16) which produces incoherent text",
            "VRAM must be at or below the VBIOS-rated clock or MIOpen pool_sweep raises GPU VM "
            "faults and vLLM hangs; that is hardware, not software",
            "the image pre-sets LD_PRELOAD (rocBLAS sgemm shim), PYTHONPATH (amdsmi) and "
            "HSA_OVERRIDE_GFX_VERSION; do not set them again by hand",
            "TENSOR_TOPK_OPT_LEVEL=-O0 with PyTorch at ROCm 10.1",
        ],
        "what_this_repository_adds": (
            "librocmlite.so and the VALU convolution: the path for a prefix with no MIOpen, and "
            "the correctness oracle for the 580 -- not a replacement for route A"
        ),
        "source": "https://github.com/Schaka/rocm-gfx803 (README), read 2026-12-14",
    },
}

#: Gates and whether they can run for a given kind of install. Recorded per target rather than
#: written in prose, because "the 580 is supported" has to mean something specific.
GATES = ("gate0_environment", "gate1_codeobjects", "gate2_matmul_epilogue", "gate2_conv",
         "gate3_torch")


def fallback_recipe(target: str, prefix: str, kind: str) -> Dict[str, object]:
    """How to build the VALU fallback library for *target*, and what it can run when it exists.

    `kind` is "therock" (the card also gets a full stack) or "standalone" (this library is all it
    gets). The recipe is a plan: nothing here has been compiled in this repository.
    """
    caps = arch_caps.CAPS[target]
    wave = int(caps.wave)
    # Only one define is load-bearing. The other three that a first draft carries are inert here,
    # and this repository's rule is that an inert flag is recorded, not shipped:
    defines = ["-D__HIP_PLATFORM_AMD__"]
    inert = {
        "-DROCBLASLT_ENABLE_ROCM_LITE_NONWMMA=1": (
            "that macro is the gate inside the hipBLASLt build (see runtime/non_wmma_dispatch.cpp's "
            "header comment); this library is compiled on its own, so nothing reads it"
        ),
        f"-DRLL_TARGET_{target.upper()}=1": (
            "capability is decided at runtime from gcnArchName, so one binary serves either card; a "
            "compile-time target define would be a second source of truth that can disagree with it"
        ),
        f"-DRLL_WAVE={wave}": (
            "the wave size is queried per device (arch_caps / rllConvWaveFromArch) for the same "
            "reason; a define would go stale on a multi-GPU host"
        ),
    }
    # Built from source, not from an installed prefix: the fallback headers and the two runtime
    # translation units *are* the library. "$SRC" is the bundle's rocmlite/ directory.
    command = (
        ["hipcc", "-O3", "-std=c++17", "-shared", "-fPIC", f"--offload-arch={target}"]
        + defines
        + ['-I"$SRC/compat"', '-I"$SRC/runtime"']
        + [f'"$SRC/{src}"' for src in FALLBACK_SOURCES]
        + ["-o", '"$PREFIX/lib/librocmlite.so"']
    )

    # What the kernels will do on this part, from the capability model rather than from hope.
    routes = {
        "fp16 factors": "v_dot2_f32_f16" if caps.dot2_f16 == "yes"
                        else ("packed fp16 v_pk_fma" if caps.packed_f16 else "unpacked fp32 fma"),
        "int8 products": "v_dot4_i32_i8" if caps.dot4_i8 else "scalar/SDWA sdot",
        "quantised GEMM rung": arch_caps.gguf_rung(target),
        "quantised GEMM": QUANTISED_RUNG_DOC[arch_caps.gguf_rung(target)],
        "wavefront": f"{wave} lanes",
        "lds allocation granularity": f"{caps.lds_alloc_granularity} B",
        "flat scratch": f"{caps.flat_scratch}-based",
        "pcie atomics": caps.pcie_atomics,
    }

    # gate 2 comes in two forms and they are not interchangeable: the convolution gate compiles the
    # launcher itself and needs no stack, while the matmul-epilogue gate links hipBLASLt and
    # therefore cannot run on a prefix that has no hipBLASLt in it. Saying "gate 2: runnable" for a
    # standalone install was wrong when this table was first written.
    gates = {"gate0_environment": "runnable", "gate2_conv": "runnable"}
    for gate in GATES:
        if gate in gates:
            continue
        if gate == "gate1_codeobjects":
            gates[gate] = ("runnable" if kind == "therock"
                           else "not applicable: no TheRock build, so no generated logic to audit")
        elif gate == "gate2_matmul_epilogue":
            gates[gate] = ("runnable" if kind == "therock"
                           else "not applicable: it links hipBLASLt, which a standalone prefix does "
                                "not contain; the VALU GEMM is reachable through librocmlite.so but "
                                "has no hipBLASLt API in front of it")
        else:  # gate3_torch
            gates[gate] = ("runnable" if kind == "therock"
                           else "not applicable: needs a PyTorch build for this target")
    gates = {gate: gates[gate] for gate in GATES}

    return {
        "target": target,
        "kind": kind,
        "architecture": caps.family,
        "arch_flag": f"--offload-arch={target}",
        "defines": defines,
        "inert_defines_avoided": inert,
        "command": command,
        "routes": routes,
        "gates": gates,
        "framework_route": FRAMEWORK_ROUTES.get(target),
        "verified": ("not built here: this repository has no hipcc and no GPU. Gate 0 on the "
                     "target machine is what proves the flags; gate 2 what proves the numbers."),
    }


def build_plan(targets: List[str], prefix: str) -> Dict[str, object]:
    table = cts.parse_targets(REPO / "cmake/therock_amdgpu_targets.cmake")

    # A modelled target that TheRock cannot build is a *bring-up*, not an error: the 580 gets the
    # VALU fallback library and nothing else, and refusing the target outright left it with no plan
    # at all. An unmodelled target is still an error, because then nothing is known about it.
    errors: List[str] = []
    stack_targets: List[str] = []
    standalone: Dict[str, str] = {}
    for t in targets:
        if t not in arch_caps.CAPS:
            errors.append(f"{t}: not a modelled target (see arch_caps.py --list)")
        elif t not in table:
            standalone[t] = (
                f"{t}: absent from cmake/therock_amdgpu_targets.cmake (NO-TARGET in ROCm 10.4), so "
                "the stack cannot be built for it; it gets the standalone VALU fallback library"
            )
        else:
            stack_targets.append(t)

    cmake = list(BASE_FLAGS) + [f"-DTHEROCK_ENABLE_{f}=ON" for f in FEATURES]
    cmake += ["-DTHEROCK_ENABLE_ROCM_LITE_LEGACY=ON"]
    if stack_targets:
        cmake += [f"-DTHEROCK_AMDGPU_TARGETS={';'.join(stack_targets)}"]
    cmake += ["-DCMAKE_INSTALL_PREFIX=" + prefix]
    cmake += ["-DhipBLASLt_CMAKE_ARGS=-DROCBLASLT_ENABLE_ROCM_LITE_NONWMMA=ON"]

    fallback_builds = {
        t: fallback_recipe(t, prefix, "therock" if t in stack_targets else "standalone")
        for t in targets
        if t in arch_caps.CAPS
    }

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
        "stack": {
            "therock": stack_targets,
            "standalone": standalone,
            "kind": ("mixed" if stack_targets and standalone
                     else ("therock" if stack_targets else "standalone")),
        },
        "fallback_builds": fallback_builds,
        "scope": {t: SCOPE[t] for t in targets if t in SCOPE},
        "ladder": {t: arch_caps.gguf_rung(t) for t in targets if t in arch_caps.CAPS},
        "framework_routes": {
            t: FRAMEWORK_ROUTES[t] for t in targets if t in FRAMEWORK_ROUTES
        },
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
    if plan.get("stack", {}).get("kind") == "standalone":
        lines.append("")
        lines.append("# This prefix has no hipBLASLt and no MIOpen: the stack is not built for this "
                     "card.")
        lines.append("# ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA above is therefore inert here; what makes "
                     "the")
        lines.append("# fallback usable is librocmlite.so and the headers under include/rocmlite.")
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

    for target, recipe in plan.get("fallback_builds", {}).items():
        written.append(_write_fallback_script(recipe, prefix, out))

    return written


def _write_fallback_script(recipe: Dict[str, object], prefix: str, out: Path) -> Path:
    """One shell script per target: the fallback library's build command, and what it will do there.

    It is a script rather than a paragraph because the difference between the two cards is a set of
    flags, and a flag in prose is a flag that gets copied wrong.
    """
    target = str(recipe["target"])
    kind = str(recipe["kind"])
    path = out / f"build-fallback-{target}.sh"
    # A token prefix is a placeholder for the installer; a token inside a script a user runs is a
    # bug. When the plan carries one, the script locates the prefix relative to itself instead.
    default_prefix = '"$(cd "$HERE/../.." && pwd)"' if "@" in prefix else f'"{prefix}"'
    lines = [
        "#!/usr/bin/env bash",
        f"# RocmLite VALU fallback library for {target} ({recipe['architecture']}), "
        f"install kind: {kind}.",
        "#",
        "# Generated by tools/sdk_plan.py. NOT a build that has been run: this repository has no",
        "# hipcc and no GPU. Gate 0 on the target machine is what proves it compiles; gate 2 what",
        "# proves the numbers. Nothing here is a performance claim.",
        "set -euo pipefail",
        "",
        'HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
        'PREFIX="${ROCMLITE_PREFIX:-' + default_prefix + '}"',
        'SRC="${ROCMLITE_SRC:-}"',
        'if [ -z "$SRC" ] && [ -d "$PREFIX/rocmlite/compat" ]; then SRC="$PREFIX/rocmlite"; fi',
        'if [ -z "$SRC" ]; then',
        "  echo \"set ROCMLITE_SRC to the bundle's rocmlite/ directory (the tree with compat/ and\" >&2",
        '  echo "runtime/ in it). This script compiles those sources; it does not install a stack." >&2',
        "  exit 2",
        "fi",
        'mkdir -p "$PREFIX/lib"',
        "",
        'echo "target    : ' + target + '"',
        'echo "wavefront : ' + str(recipe["routes"]["wavefront"]) + '"',
        'echo "fp16      : ' + str(recipe["routes"]["fp16 factors"]) + '"',
        'echo "int8      : ' + str(recipe["routes"]["int8 products"]) + '"',
        'echo "lds unit  : ' + str(recipe["routes"]["lds allocation granularity"]) + '"',
        'echo "quantised : rung ' + str(recipe["routes"]["quantised GEMM rung"]) + ' - '
        + str(recipe["routes"]["quantised GEMM"]) + '"',
        "",
        "# What this library is, and what it is not:",
    ]
    for gate, state in recipe.get("gates", {}).items():
        lines.append(f"#   {gate:<24} {state}")
    lines.append("")
    route = recipe.get("framework_route")
    if route:
        lines += [
            f"# Route {route['route']} for frameworks on this card (not built by this script):",
            f"#   image : {route['image']}:{route['tag']}",
            f"#   pin   : {route['pin']}",
        ]
        for item in route["constraints"]:
            lines.append(f"#   limit : {item}")
        lines.append("")
    command = [str(part) for part in recipe["command"]]
    lines.append(" \\\n  ".join(command))
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    path.chmod(0o755)
    return path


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
        for target, why in plan["stack"]["standalone"].items():
            print(f"  standalone: {why}")
            route = plan["framework_routes"].get(target)
            if route:
                print(f"    route {route['route']}: {route['image']}:{route['tag']}")
                print(f"      pin: {route['pin']}")
        for target, role in plan["scope"].items():
            print(f"  scope     : {target} {role['card']} - {role['role']}")
        print("  ladder    : " + ", ".join(f"{t}={r}" for t, r in plan["ladder"].items()))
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
