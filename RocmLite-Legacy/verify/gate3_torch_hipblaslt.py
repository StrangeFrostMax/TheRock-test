#!/usr/bin/env python3
"""Gate 3: PyTorch end-to-end through hipBLASLt on a legacy target.

This is the gate that matters to users: the framework picks the BLAS path, and either it
gets a correct answer or it does not. It asserts numerics, not just that a call returned,
because "hipBLASLt returned 0" and "hipBLASLt returned the right matrix" are different
claims and only the second one is worth reporting as a pass.

Run:
    TORCH_BLAS_PREFER_HIPBLASLT=1 HIPBLASLT_LOG_LEVEL=5 python3 gate3_torch_hipblaslt.py
"""

import os
import sys

TOL_FP16 = 2e-2   # fp16 accumulate-free path through gelu; conservative
TOL_FP32 = 2e-3


def fail(msg: str) -> int:
    print(f"gate 3: FAIL - {msg}")
    return 1


def main() -> int:
    try:
        import torch
        import torch.nn.functional as F
    except Exception as exc:  # pragma: no cover
        print(f"gate 3: SKIP (torch not importable: {exc})")
        return 0

    if not torch.cuda.is_available():
        print("gate 3: SKIP (no HIP device visible to torch)")
        return 0

    name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    print(f"gate 3: device {name} ({getattr(props, 'gcnArchName', 'unknown arch')})")

    if "6700" not in name and "580" not in name and "gfx1031" not in str(props) and "gfx803" not in str(props):
        print(f"gate 3: SKIP (not a legacy target: {name})")
        return 0

    torch.manual_seed(0)
    results = []
    for dtype, tol in ((torch.float16, TOL_FP16), (torch.float32, TOL_FP32)):
        m, k, n = 512, 2048, 2048
        x = torch.randn(m, k, device="cuda", dtype=dtype)
        w = torch.randn(n, k, device="cuda", dtype=dtype)
        b = torch.randn(n, device="cuda", dtype=dtype)

        gpu = F.gelu(F.linear(x, w, b))

        # fp64 CPU reference, same inputs, so the comparison isolates the kernel.
        ref = F.gelu(F.linear(x.double().cpu(), w.double().cpu(), b.double().cpu()))
        err = (gpu.double().cpu() - ref).abs()
        max_abs = float(err.max())
        mean_abs = float(err.mean())
        print(f"gate 3: {str(dtype):16s} max={max_abs:.4g} mean={mean_abs:.4g} tol={tol}")
        results.append((str(dtype), max_abs, tol))

        torch.cuda.synchronize()

    bad = [r for r in results if r[1] > r[2]]
    if bad:
        for dtype, max_abs, tol in bad:
            print(f"gate 3: FAIL - {dtype} max abs error {max_abs:.4g} > {tol}")
        return 1

    log_level = os.environ.get("HIPBLASLT_LOG_LEVEL")
    if log_level:
        print(f"gate 3: HIPBLASLT_LOG_LEVEL={log_level} was set; inspect the log for"
              " 'rocmlite-nonwmma-fallback' to see whether the VALU fallback ran.")
    print("gate 3: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
