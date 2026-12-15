#!/usr/bin/env python3
"""Component x target matrix for a RocmLite edition, derived from this repository.

The point of this tool is to stop the "do we have all the AI/ML stuff?" question from
being answered from memory. It joins three real sources:

  1. `BUILD_TOPOLOGY.toml` — every artifact the build can produce (89 of them), including
     which are `target-specific` (i.e. carry per-architecture device code) and which
     subprojects feed each one;
  2. `cmake/therock_amdgpu_targets.cmake` — per-target `EXCLUDE_TARGET_PROJECTS`, i.e.
     what is deliberately not built for a GPU;
  3. `arch_caps.py` — what the hardware can execute, which decides whether a missing
     library can be substituted with VALU kernels or not at all.

Nothing here is a build result. "builds" means the target is not excluded; it does not
mean a tuned kernel exists for that stepping. See docs/rocmLite-10.4.md.

  edition_matrix.py                       # markdown table, default target set
  edition_matrix.py --json                # machine readable
  edition_matrix.py --targets gfx1031,gfx906
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import arch_caps  # noqa: E402
import check_target_support as cts  # noqa: E402

REPO = Path(__file__).resolve().parent.parent.parent

#: Artifacts that matter for inference / training / vision, with what they provide, what
#: kind of device code they carry, and what a VALU-only substitution would have to be.
#: Keys must exist in BUILD_TOPOLOGY.toml (asserted by the tests).
COMPONENTS: Dict[str, Dict[str, str]] = {
    "blas": {
        # Read from rocm-libraries@702906f4: rocBLAS TARGET_LIST_ROCM_5.7 includes gfx803 and
        # TARGET_LIST_ROCM_6.0 does not, so 10.4 ships no gfx803 logic library at all. The VALU
        # fallback in this project is therefore the only BLAS a Polaris card has.
        "gfx803": "no upstream logic library (dropped from rocBLAS targets at 6.0) -> the VALU fallback is the BLAS",
        "provides": "GEMM, LLM prefill/decode, attention matmuls",
        "tags": "inference,training",
        "device": "Tensile assembly (per-arch logic library) + rocBLAS",
        "substitute": "VALU GEMM shipped (patch P4 + generated logic); the rest is tuning",
    },
    "fft": {
        "gfx803": "supported: rocFFT DEFAULT_GPUS lists gfx803 at 10.4",
        "provides": "rope/mixed-radix FFT, conv via FFT, spectral layers",
        "tags": "training,inference",
        "device": "rocFFT stockham kernels per arch + generic fallback",
        "substitute": "generic kernels already exist upstream; validate, no new math needed",
    },
    "rand": {
        "provides": "dropout, init, sampling, Philox/MRG generators",
        "tags": "training",
        "device": "rocRAND generators (mostly arch-agnostic HIP)",
        "substitute": "rebuild from source; no instruction-level port needed",
    },
    "prim": {
        "provides": "reductions, scans, sorts, prefix sums",
        "tags": "training",
        "device": "header-only HIP templates, compiled by the consumer",
        "substitute": "nothing: it is source, the compiler targets it",
    },
    "sparse": {
        "gfx803": "supported: rocSPARSE default GPU targets list gfx803 at 10.4",
        "provides": "SpMM/SDDMM, sparse attention building blocks",
        "tags": "inference",
        "device": "rocSPARSE generic kernels; hipSPARSELt is separate and excluded",
        "substitute": "generic path only; hipSPARSELt has no VALU story",
    },
    "solver": {
        "provides": "LU/QR/Cholesky (training-time linear algebra)",
        "tags": "training",
        "device": "rocSOLVER over rocBLAS",
        "substitute": "inherits the blas status: fixed when blas is fixed",
    },
    "rocalution": {
        "provides": "iterative solvers, preconditioners",
        "tags": "hpc",
        "device": "rocALUTION over rocSPARSE/rocBLAS",
        "substitute": "inherits sparse/blas status",
    },
    "rocwmma": {
        "provides": "WMMA C++ API for hand-written kernels",
        "tags": "inference,training",
        "device": "requires matrix-core instructions",
        "substitute": "none: WMMA by definition; nothing to emulate",
    },
    "composable-kernel": {
        "provides": "fused attention / MoE / layernorm kernels",
        "tags": "inference,training",
        "device": "CK schemes, mostly MFMA/WMMA",
        "substitute": "out of scope: a VALU CK backend is its own project",
    },
    "hiptensor": {
        "provides": "tensor contraction (einsum) API",
        "tags": "training,inference",
        "device": "contraction kernels via CK/hipBLASLt",
        "substitute": "route contractions to the VALU GEMM path",
    },
    "miopen": {
        "gfx803": "not supported: MIOpen ALL_GPU_DATABASES has no gfx803 entry at 10.4, so there are no solvers to run",
        "provides": "convolution, pooling, RNN, batchnorm (vision + CNN inference)",
        "tags": "vision,inference,training",
        "device": "MIOpen kernel DB (per-arch solvers) + HIP kernels",
        "substitute": "NOT written: implicit-GEMM conv on VALU is the largest remaining gap",
    },
    "hipdnn": {
        "provides": "graph API for conv/matmul/norm (inference engines)",
        "tags": "inference",
        "device": "host API; execution delegated to providers",
        "substitute": "inherits miopen/hipblaslt provider status",
    },
    "hipblasltprovider": {
        "provides": "hipDNN -> hipBLASLt provider",
        "tags": "inference,training",
        "device": "host-only glue",
        "substitute": "works as soon as hipBLASLt does",
    },
    "miopenprovider": {
        "provides": "hipDNN -> MIOpen provider",
        "tags": "inference,vision",
        "device": "host-only glue",
        "substitute": "works as soon as MIOpen does",
    },
    "hipkernelprovider": {
        "provides": "hipDNN -> prebuilt HIP kernels",
        "tags": "inference,vision",
        "device": "prebuilt kernel set per arch",
        "substitute": "regenerate for the target",
    },
    "rpp": {
        "provides": "image augmentation, colour conversion, warps (vision pipelines)",
        "tags": "vision",
        "device": "HIP kernels, compiled per arch",
        "substitute": "rebuild from source; the surface is small enough to reimplement if needed",
    },
    "rccl": {
        "gfx803": "not supported: RCCL DEFAULT_GPUS starts at gfx906, and Polaris has no PCIe atomics for cross-device traffic",
        "provides": "all-reduce/all-gather for multi-GPU training",
        "tags": "training",
        "device": "RCCL collectives with per-arch kernels",
        "substitute": "single-GPU training is unaffected; rebuild for multi-GPU",
    },
    "libhipcxx": {
        "provides": "CUDA-compatible C++ standard library (thrust/cub era)",
        "tags": "training",
        "device": "header templates",
        "substitute": "nothing: source-only",
    },
    "hipthreads": {
        "provides": "thread/stream pool utilities",
        "tags": "inference,training",
        "device": "host-only",
        "substitute": "nothing",
    },
}

DEFAULT_TARGETS = ("gfx1031", "gfx906", "gfx900", "gfx803")


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def load_artifacts(path: Path) -> Dict[str, dict]:
    with open(path, "rb") as f:
        return tomllib.load(f).get("artifacts", {})


def component_status(artifact: str, info: dict, target: str, tgts: Dict[str, cts.Target]) -> str:
    """One of: no-target | excluded | partial | builds."""
    t = tgts.get(target)
    if t is None:
        return "no-target"
    excluded = {_norm(x) for x in t.excludes}
    sources = {_norm(p) for p in (info.get("source_paths") or [])}
    hit = excluded & sources
    if not hit:
        # Some artifacts are excluded by *project* name rather than source path.
        if _norm(artifact) in excluded:
            return "excluded"
        return "builds"
    if len(hit) >= len(sources) and sources:
        return "excluded"
    return "partial:" + ",".join(sorted(hit))


def build_matrix(repo: Path, targets: List[str]) -> dict:
    artifacts = load_artifacts(repo / "BUILD_TOPOLOGY.toml")
    tgts = cts.parse_targets(repo / "cmake/therock_amdgpu_targets.cmake")
    missing = [c for c in COMPONENTS if c not in artifacts]
    rows = []
    for name, meta in COMPONENTS.items():
        info = artifacts.get(name, {})
        row = {
            "component": name,
            "provides": meta["provides"],
            "tags": meta["tags"],
            "device_code": info.get("type", "?"),
            "ships_device_code": meta["device"],
            "substitute": meta["substitute"],
            "targets": {t: component_status(name, info, t, tgts) for t in targets},
        }
        rows.append(row)
    return {"targets": targets, "rows": rows, "missing_from_topology": missing}


STATUS_MARK = {"builds": "builds", "excluded": "EXCLUDED", "no-target": "NO-TARGET"}


def to_markdown(matrix: dict) -> str:
    targets = matrix["targets"]
    head = "| component | provides | " + " | ".join(targets) + " | if missing, we write |"
    sep = "| --- | --- | " + " | ".join("---" for _ in targets) + " | --- |"
    lines = [head, sep]
    for r in matrix["rows"]:
        cells = []
        for t in targets:
            st = r["targets"][t]
            cells.append(STATUS_MARK.get(st, st))
        lines.append(
            f"| `{r['component']}` | {r['provides']} | " + " | ".join(cells) + f" | {r['substitute']} |"
        )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--therock", type=Path, default=REPO)
    ap.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    unknown = [t for t in targets if t not in arch_caps.CAPS]
    if unknown:
        print(f"error: unmodelled target(s): {unknown}; known: {list(arch_caps.CAPS)}", file=sys.stderr)
        return 2

    matrix = build_matrix(args.therock, targets)
    if matrix["missing_from_topology"]:
        print(
            f"warning: curated components not present in BUILD_TOPOLOGY.toml: "
            f"{matrix['missing_from_topology']}",
            file=sys.stderr,
        )
    if args.json:
        print(json.dumps(matrix, indent=2))
    else:
        print(to_markdown(matrix))
        print()
        print("`partial:x` = the artifact builds but subproject `x` is excluded for that target.")
        print("`NO-TARGET`= not in TheRock's gpu-targets table at all; the component is the least of its problems.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
