"""Per-architecture capability model, and what it means for a library port.

Two kinds of fact live here, and they are labelled differently on purpose:

  * **repo facts** — is the gfx target in TheRock's table, is the ISA in TensileLite's
    SUPPORTED_ISA, does a schedule name exist. These are checkable with
    `--verify` against a checkout, and the tool refuses to silently disagree with it.
  * **hardware facts** — wavefront width, packed fp16, dot-product instructions, matrix
    cores. These come from the ISA/LLVM documentation and are recorded with a `source`
    field. They cannot be verified from this repo; they decide what is *possible*.

Everything downstream (the edition matrix, the choice between "build it", "re-target the
bytecode" and "write an equivalent") is derived from these two sets, so an unsupported
claim shows up in one place instead of scattered across prose.

Usage:
    arch_caps.py --list
    arch_caps.py --target gfx1031
    arch_caps.py --target gfx803 --verify --tree <rocm-libraries slice>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# --------------------------------------------------------------------------- model


@dataclass(frozen=True)
class Caps:
    gfx: str
    family: str
    wave: int
    packed_f16: bool          # v_pk_*_f16 family: 2x fp16 math rate
    dot2_f16: str             # "yes" | "no" | "unverified" (LLVM FeatureDot10Insts)
    dot4_i8: bool             # v_dot4_i32_i8 / v_dot4_u32_u8 (Dot1 / Dot7)
    int4_dot8: bool           # v_dot8_i32_i4 / v_dot8_u32_u4 (Dot1 / Dot7)
    mixed_dot_iu: bool        # v_dot4_i32_iu8 (Dot8: gfx11+) -- absent on every RDNA2 part
    mfma: bool                # CDNA matrix cores
    wmma: bool                # RDNA3+ wave-matrix cores
    pcie_atomics: str         # "yes" | "no" | "partial"
    flat_scratch: str         # "absolute" | "offset"
    # Verified per generation from LLVM GCNFeatures.td. None means "not checked", which is
    # deliberately not the same as False: an unverified capability rendered as an absence is
    # exactly how the dot2 claim went wrong in the first place.
    vop3p: Optional[bool] = None      # FeatureVOP3PInsts: packed fp16 math + the dot family
    sdwa: Optional[bool] = None       # sub-dword addressing (VOP1/VOP2 SDWA)
    dpp: Optional[bool] = None        # data-parallel primitives: cross-lane moves without LDS
    lds_alloc_granularity: int = 0    # bytes per LDS allocation step (0 = not checked)
    max_waves_per_eu: int = 0         # waves per CU the ISA allows (0 = not checked)
    fp16_storage: bool = True
    note: str = ""
    source: str = "LLVM GCNFeatures.td FeatureISAVersion* + VOP3PInstructions.td predicates"
    #: capability facts this row does not claim to know
    uncertain: tuple = field(default_factory=tuple)


CAPS: Dict[str, Caps] = {
    # ---- GFX8 / GCN4 (Polaris) ------------------------------------------------------
    "gfx803": Caps(
        gfx="gfx803",
        vop3p=False,
        sdwa=True,
        dpp=True,
        lds_alloc_granularity=512,
        max_waves_per_eu=10,
        family="GCN4",
        wave=64,
        packed_f16=False,
        dot2_f16="no",
        dot4_i8=False,
        int4_dot8=False,
        mixed_dot_iu=False,
        mfma=False,
        wmma=False,
        pcie_atomics="no",
        flat_scratch="offset",
        note=(
            "Polaris. One 32-bit FMA datapath per lane: fp16 math is 1x fp32, not 2x. "
            "No dp2a/dp4a. Offset-based flat scratch and no system-scope atomics, which "
            "is why the modern runtime and several libraries assume things it cannot do."
        ),
    ),
    # ---- GFX9 / GCN5 (Vega) ---------------------------------------------------------
    "gfx900": Caps(
        gfx="gfx900",
        vop3p=True,
        sdwa=True,
        dpp=True,
        lds_alloc_granularity=512,
        max_waves_per_eu=10,
        family="GCN5",
        wave=64,
        packed_f16=True,
        dot2_f16="no",
        dot4_i8=False,
        int4_dot8=False,
        mixed_dot_iu=False,
        mfma=False,
        wmma=False,
        pcie_atomics="yes",
        flat_scratch="absolute",
        note="Vega 10/12 (RX Vega 56/64). Rapid Packed Math, but no dot-product instructions.",
    ),
    "gfx906": Caps(
        gfx="gfx906",
        vop3p=True,
        sdwa=True,
        dpp=True,
        lds_alloc_granularity=512,
        family="GCN5.1",
        wave=64,
        packed_f16=True,
        dot2_f16="yes",
        dot4_i8=True,
        int4_dot8=True,
        mixed_dot_iu=False,
        mfma=False,
        wmma=False,
        pcie_atomics="yes",
        flat_scratch="absolute",
        note=(
            "Vega 20 / Radeon VII / MI50 / MI60. Adds V_DOT2_F32_F16 and V_DOT4_I32_I8: "
            "the best legacy part for inference, and the same allowlist gap as gfx1031."
        ),
    ),
    "gfx90c": Caps(
        gfx="gfx90c",
        vop3p=True,
        sdwa=True,
        dpp=True,
        lds_alloc_granularity=512,
        max_waves_per_eu=10,
        family="GCN5",
        wave=64,
        packed_f16=True,
        dot2_f16="no",
        dot4_i8=False,
        int4_dot8=False,
        mixed_dot_iu=False,
        mfma=False,
        wmma=False,
        pcie_atomics="yes",
        flat_scratch="absolute",
        note="Renoir/Cezanne APU (gfx900-class compute, shared memory bandwidth).",
    ),
    # ---- RDNA1 ----------------------------------------------------------------------
    "gfx1010": Caps(
        gfx="gfx1010",
        vop3p=True,
        sdwa=True,
        dpp=True,
        family="RDNA1",
        wave=32,
        packed_f16=True,
        dot2_f16="unverified",
        dot4_i8=False,
        int4_dot8=False,
        mixed_dot_iu=False,
        mfma=False,
        wmma=False,
        pcie_atomics="yes",
        flat_scratch="absolute",
        note="Wave32. dot2 presence not asserted here; probe the assembler before enabling.",
        uncertain=("dot2_f16",),
    ),
    # ---- RDNA2 ----------------------------------------------------------------------
    "gfx1030": Caps(
        gfx="gfx1030",
        vop3p=True,
        sdwa=True,
        dpp=True,
        lds_alloc_granularity=1024,
        max_waves_per_eu=16,
        family="RDNA2",
        wave=32,
        packed_f16=True,
        dot2_f16="yes",
        dot4_i8=True,
        int4_dot8=True,
        mixed_dot_iu=False,
        mfma=False,
        wmma=False,
        pcie_atomics="yes",
        flat_scratch="absolute",
        note=(
            "Navi 21. The stepping that stock hipBLASLt code objects are compiled for, "
            "which makes gfx1030 -> gfx1031 the one place re-targeting is legitimate."
        ),
    ),
    "gfx1031": Caps(
        gfx="gfx1031",
        vop3p=True,
        sdwa=True,
        dpp=True,
        lds_alloc_granularity=1024,
        max_waves_per_eu=16,
        family="RDNA2",
        wave=32,
        packed_f16=True,
        dot2_f16="yes",
        dot4_i8=True,
        int4_dot8=True,
        mixed_dot_iu=False,
        mfma=False,
        wmma=False,
        pcie_atomics="yes",
        flat_scratch="absolute",
        note=(
            "Navi 22 / RX 6700 XT. ISA 10.3.1 == 10.3.0 instructions, different stepping, so "
            "gfx1030 bytecode is re-targetable. Has dot instructions: LLVM "
            "FeatureISAVersion10_3_0 enables Dot1/Dot2/Dot5/Dot6/Dot7/Dot10 -> "
            "v_dot2_f32_f16 (Dot10) and unsigned v_dot4_u32_u8 (Dot7), signed v_dot4_i32_i8 "
            "(Dot1). No bf16 dot2 (that is Dot9)."
        ),
    ),
    # ---- RDNA3 / RDNA4 ---------------------------------------------------------------
    "gfx1100": Caps(
        gfx="gfx1100",
        vop3p=True,
        dpp=True,
        lds_alloc_granularity=1024,
        max_waves_per_eu=16,
        family="RDNA3",
        wave=32,
        packed_f16=True,
        dot2_f16="yes",
        dot4_i8=True,
        int4_dot8=True,
        mixed_dot_iu=True,     # Dot8: v_dot4_i32_iu8 / v_dot8_i32_iu4 are gfx11 and later
        mfma=False,
        wmma=True,
        pcie_atomics="yes",
        flat_scratch="absolute",
        note="Navi 31. Has WMMA, so it is not a VALU-only target.",
    ),
}

#: Which targets this edition treats as in scope, and why they are grouped that way.
TIERS: Dict[str, Dict[str, str]] = {
    "A": {
        "targets": "gfx1031",
        "why": "TheRock Release-Ready for the core stack; hipBLASLt is the only gap.",
        "effort": "patch + logic library (this repo)",
    },
    "B": {
        "targets": "gfx906, gfx900, gfx90c",
        "why": (
            "Both are TheRock targets and both are excluded from hipBLASLt. GCN5 has "
            "packed fp16, and gfx906 additionally has dp2a/dp4a, so it needs less "
            "software substitution than gfx803."
        ),
        "effort": "same patch set + per-arch logic; gfx906 can reuse the dot2 path",
    },
    "C": {
        "targets": "gfx803",
        "why": (
            "Not a TheRock target at all: no target entry, no CI, and the runtime already "
            "assumes absolute flat scratch and system-scope atomics in places."
        ),
        "effort": "bring-up project, not a patch; see docs/rocmLite-10.4.md",
    },
}


# --------------------------------------------------------------------------- identity

def normalise_arch(name: str) -> Optional[str]:
    """`hipDeviceProp_t::gcnArchName` with the feature suffix stripped (`gfx90a:sramecc+:xnack-`).

    The runtime appends features to the target name, so a table keyed on the bare name misses
    every real device: `gfx90a:sramecc+:xnack-`, `gfx906:sramecc+:xnack-`, `gfx1031` (RDNA2
    boards carry no suffix). Stripping is the documented rule, and the same rule the dispatcher
    follows -- it prefix-matches, so it is already immune, but this tool was not.

    Returns None for anything that is not a gfx target name, deliberately: a guess here would
    pick the wrong ISA and the failure would be a faulted kernel, not an error message.
    """
    if not name:
        return None
    head = name.strip().lower().split(":", 1)[0]
    # `gfx` + a digit + alphanumerics: gfx1031, gfx90a, gfx90c. The clang family names
    # (`gfx9-generic`, `gfx10-3-generic`) are build targets, not devices, so they are not
    # normalised into one; and a name that is not a target is never silently mapped.
    if not re.fullmatch(r"gfx[0-9][0-9a-z]*", head):
        return None
    return head


def lookup(gfx: str) -> Optional["Caps"]:
    """Normalise, then look up. None means unmodelled -- never a fallback guess."""
    key = normalise_arch(gfx)
    return CAPS.get(key) if key else None


def describe_unknown(gfx: str) -> Dict[str, str]:
    return {
        "verdict": "unknown target",
        "how": f"{gfx!r} is not a modelled target; known: {', '.join(CAPS)}",
        "known": ", ".join(CAPS),
    }


# --------------------------------------------------------------------------- strategy


def bytecode_strategy(src: str, dst: str) -> Dict[str, str]:
    """How can device code built for *src* run on *dst*? ('' means: from source only.)

    This is the honest answer to "won't we need to hack the bytecode too". Re-targeting a
    code object is only defensible when the two targets implement the same instructions —
    same major.minor ISA, different stepping. Anything else is recompilation or a rewrite,
    and pretending otherwise produces kernels that fault or, worse, return wrong numbers.
    """
    src, dst = normalise_arch(src) or src, normalise_arch(dst) or dst
    s, d = CAPS.get(src), CAPS.get(dst)
    if s is None or d is None:
        return describe_unknown(src if s is None else dst)
    if src == dst:
        return {"verdict": "native", "how": "same target"}
    if s.gfx[:6] == d.gfx[:6]:
        return {
            "verdict": "re-targetable",
            "how": (
                "same ISA generation (differ only in stepping): the code object can be "
                "re-pointed, e.g. clang-offload-bundler re-bundling or "
                "HSA_OVERRIDE_GFX_VERSION. This is what makes gfx1030 libraries usable on "
                "gfx1031 without recompiling."
            ),
        }
    if s.family != d.family and not (s.wave == d.wave and s.packed_f16 == d.packed_f16):
        return {
            "verdict": "must rebuild from source",
            "how": (
                f"{s.family} -> {d.family} changes the instruction encoding: no bytecode "
                "translation exists. Recompile the library for the target."
            ),
        }
    return {
        "verdict": "must rebuild from source",
        "how": f"{s.gfx} and {d.gfx} differ in ISA ({s.family} vs {d.family})",
    }


def int8_strategy(gfx: str) -> Dict[str, str]:
    """What does an int8 GEMM cost on this target?

    Worth stating explicitly because "int8 is faster" is only true where a dot4 exists. Without
    one the kernel still returns the right int32 result, but it spends four shifts, four masks
    and four multiplies per group of four products - which is slower than the fp32 path that
    does not need the conversion at all.
    """
    c = lookup(gfx)
    if c is None:
        return describe_unknown(gfx)
    if c.dot4_i8:
        return {
            "verdict": "native dot4",
            "how": "v_dot4_i32_i8 / v_dot4_u32_u8: four int8 products per instruction",
        }
    return {
        "verdict": "scalar fallback only: correct, and slower than fp32",
        "how": "no v_dot4 on this part, so the kernel shifts and masks; use fp32 unless the "
               "output really has to be int32",
    }


def conv_strategy(gfx: str) -> Dict[str, str]:
    """What a convolution can use on this target, instruction by instruction.

    MIOpen has no gfx803 and no gfx1031, so on both the convolution is this project's problem:
    `compat/rocmlite/conv.hpp` runs it as an implicit GEMM over the same tiling the GEMM fallback
    uses. What differs between the two targets is exactly the instruction set, and stating it per
    target is the difference between "we wrote a convolution" and "we wrote the convolution this
    piece of silicon can do".

    Nothing here is a speed claim: none of it has run on a GPU (gate 1).
    """
    c = lookup(gfx)
    if c is None:
        return describe_unknown(gfx)

    inner: List[str] = []
    if c.dot4_i8:
        inner.append("v_dot4_i32_i8 for int8 factors (4 products per instruction)")
    # dot2_f16 is tri-state ("yes"/"no"/"unverified"), and a non-empty string is truthy -- reading
    # it as a bool made gfx803 claim v_dot2_f32_f16, an instruction it does not have. Test for the
    # value, never for truthiness.
    if c.dot2_f16 == "yes":
        inner.append("v_dot2_f32_f16 for fp16 factors into an fp32 accumulator")
    elif c.dot2_f16 == "unverified":
        inner.append("no dot for fp16: v_dot2_f32_f16 is unverified on this part and is not claimed")
    elif c.packed_f16:
        inner.append("v_pk_fma_f16 (packed fp16 multiply-add; halves are unpacked for fp32 sum)")
    else:
        inner.append("scalar v_mac_f32 only: no packed fp16 on this part, and no dot")

    notes: List[str] = []
    if c.sdwa:
        notes.append("SDWA reads the gather's bytes in place, saving the shift/mask pair per tap")
    if c.dpp:
        notes.append("DPP permutes per-lane partials across the 4x4 register tile without LDS")
    if c.wave == 64:
        notes.append("wave64: 64 lanes over a 64-row output tile means two rows per lane")
    else:
        notes.append("wave32: 32 lanes over a 64-row output tile means one row per lane, 2 waves")

    packing = (
        "NHWC with C/groups a multiple of 4 puts four reduction steps in four contiguous bytes, "
        "so v_dot4 reads them with one load; NCHW never does (four channels are H*W apart)"
        if c.dot4_i8
        else "no v_dot4 at all, so packing is moot: four scalar multiplies per tap"
    )

    # The fp16 factor path, stated as the code that exists rather than as an intention. A pair of
    # fp16 products is exact in fp32 either way, so *what* gets computed does not vary between
    # targets -- how many instructions it takes does.
    if c.dot2_f16 == "yes":
        fp16_path = (
            "v_dot2_f32_f16: rllConvKernelF16 stages halves and folds two reduction steps per "
            "instruction (rllConvDot2F16 is that arithmetic on the host, rllFdot2 in the runtime "
            "emits it); one instruction per pair of taps"
        )
    elif c.dot2_f16 == "unverified":
        fp16_path = (
            "no dot for fp16 is claimed on this part: halves feed v_pk_fma_f16 (or two scalar "
            "multiplies), and the pair sums separately into the fp32 accumulator"
        )
    elif c.packed_f16:
        fp16_path = (
            "v_pk_fma_f16 packs two halves per VGPR, but there is no dot: a pair of taps costs "
            "two multiply-adds and one add, and the LDS stage is half the fp32 size"
        )
    else:
        fp16_path = (
            "nothing packed: each half is decoded and multiplied by v_mac_f32, so fp16 factors buy "
            "half the LDS footprint and half the bytes gathered, and save nothing in the multiply"
        )

    # The schedule both targets share: two staged K tiles, alternating, so the gather of the next
    # tile overlaps the multiply of the current one. The price is LDS, and this is where it shows.
    lds = (
        "double buffered: 2 x (bm*(bk+1) + bk*(bn+1)) floats against a 32768-byte budget (half of "
        "the 64 kB per CU, so two blocks stay resident); the chooser gives up the K step first "
        "(bk 32 -> 16) because every block re-gathers its own A tile and a smaller bm costs more "
        "traffic than a smaller bk"
    )

    return {
        "verdict": "implicit GEMM on VALU"
                   + (", int8-capable" if c.dot4_i8 else ", fp32/fp16 only"),
        "how": "; ".join(inner + notes),
        "inner_product": inner[0],
        "int8_packing": packing,
        "fp16_path": fp16_path,
        "lds": lds,
        "layouts": "NCHW (KCRS) and NHWC (KRSC)",
        "passes": "forward, dgrad (transposed gather) and wgrad (channel-major reduction)",
        "family": c.family,
        "wave": str(c.wave),
        # Stated because it is the thing people assume: there is no matrix-core convolution here,
        # and there could not be one anyway -- rocWMMA/MFMA are GEMM-shaped instructions.
        "matrix_cores": "none (MFMA/WMMA absent on this part, and GEMM-only where present)",
    }


def matmul_strategy(gfx: str) -> Dict[str, str]:
    """What does a dense GEMM take on this target?"""
    c = lookup(gfx)
    if c is None:
        return describe_unknown(gfx)
    if c.mfma or c.wmma:
        return {"verdict": "native matrix cores", "how": "MFMA/WMMA kernels as shipped"}
    if c.dot2_f16 == "yes":
        return {"verdict": "VALU + dp2a", "how": "tile with v_dot2_f32_f16; dp4a for int8"}
    if c.dot2_f16 == "unverified":
        return {
            "verdict": "VALU (+ dp2a if the assembler accepts it)",
            "how": "v_pk_*_f16 tiling; enable the dot2 allowlist only after probing",
        }
    return {
        "verdict": "VALU, unpacked fp16",
        "how": "v_fma_f32 on unpacked halves: 1x fp32 math rate, bandwidth-bound only",
    }


#: Every primitive in `compat/rocmlite/packed_int.hpp`, with the instruction it becomes per
#: target. The keys are the C++ function names, so a test catches a primitive that was added to
#: the header and never recorded here -- which is the failure this table exists to prevent: code
#: inheriting an instruction assumption the target does not have.
#:
#: `native` is `(instruction, products per instruction)` when the target really has that
#: instruction, and `None` when the function is built from ordinary VALU ops, in which case
#: `substitute` says which. `products` counts multiply-accumulates, so 32 for the binary dot and
#: 4 for an int8 quad: the ratio between a `v_dot4` part and gfx803 is then one number, not prose.
#: None of it is a throughput measurement -- nothing in this repository has been timed.
INT_PRIMITIVES: Dict[str, Dict[str, object]] = {
    "pi_wrap_add_i32": {
        "native": ("v_add_u32", 0),
        "note": "modular accumulation: the wrap the instructions have, and the reason nothing "
                "here saturates",
    },
    "pi_popcount32": {
        "native": ("v_bcnt_u32_b32", 0),
        "note": "a count, not a product; the substrate of the binary dot",
    },
    "pi_xnor32": {
        "native": ("v_xor_b32 + v_not_b32", 0),
        "note": "bitwise agreement, with the sign of a +/-1 product folded out",
    },
    "pi_binary_dot32": {
        "native": ("v_bcnt_u32_b32 after v_not/v_xor", 32),
        "note": "32 binary products per instruction: the fastest dot gfx803 has, and no dot "
                "instruction is involved",
    },
    "pi_and_popcount32": {
        "native": ("v_and_b32 + v_bcnt_u32_b32", 32),
        "note": "the 0/1 set-intersection form, which is a different function from the +/-1 one",
    },
    "pi_binary_dot_row": {
        "native": ("v_bcnt_u32_b32 after v_not/v_xor", 32),
        "note": "a row of the +/-1 dot",
    },
    "pi_unpack_i2x16": {
        "native": ("v_bfe_i32", 0),
        "note": "16 two-bit fields per dword, sign-extended",
    },
    "pi_dot_i2x16": {
        "native": None,
        "substitute": "16 x v_mad_i32_i24 after sign extension",
        "note": "no hardware form on any target in this edition",
    },
    "pi_unpack_i4x8": {
        "native": ("v_bfe_i32, or SDWA in place", 0),
        "note": "8 four-bit fields per dword, sign-extended",
    },
    "pi_dot_i4x8": {
        "cap": "int4_dot8",
        "native": ("v_dot8_i32_i4", 8),
        "substitute": "8 x v_mad_i32_i24 after sign extension",
        "note": "the unpack-first route; the fused alternative is unmeasured",
    },
    "pi_dot_i4x8_i8x8": {
        "native": None,
        "substitute": "8 x v_mad_i32_i24 (both cards)",
        "note": "4-bit weights against int8 activations: no dot instruction computes this on "
                "either card, so it is the one primitive whose cost does not differ between them",
    },
    "pi_unpack_i4x8_to_bytes": {
        "native": ("v_bfe_i32 + shifts/ORs, or SDWA in place", 0),
        "note": "the widening the dot path needs: eight nibbles to eight bytes in two dwords",
    },
    "pi_dot_i4x8_i8x8_best": {
        "cap": "dot4_i8",
        "native": ("2 x v_dot4_i32_i8 after widening the nibbles to bytes", 8),
        "substitute": "8 x v_mad_i32_i24, no widening",
        "note": "the card-dependent choice for the 4-bit-by-int8 dot; both paths asserted equal, "
                "and which is faster is unmeasured",
    },
    "pi_dot_i8x4": {
        "cap": "dot4_i8",
        "native": ("v_dot4_i32_i8", 4),
        "substitute": "4 x v_mul_i32_i24 + 3 v_add_u32",
        "note": "exactly the function v_dot4_i32_i8 computes",
    },
    "pi_dot_i8x4_best": {
        "cap": "dot4_i8",
        "native": ("v_dot4_i32_i8", 4),
        "substitute": "4 x v_mul_i32_i24 + 3 v_add_u32",
        "note": "the same function behind the device guard; gfx803 never takes the instruction",
    },
    "pi_dot_i16x2": {
        "cap": "dot2_i16",
        "native": ("v_dot2_i32_i16", 2),
        "substitute": "2 x v_mul_i32_i16 + 1 v_add_u32",
        "note": "int16 x int16 into a wrapping int32: the rung between int8 dot and fp16, and "
                "the one gfx803 has no instruction for",
    },
    "pi_dot_i16x2_best": {
        "cap": "dot2_i16",
        "native": ("v_dot2_i32_i16", 2),
        "substitute": "pi_dot_i16x2",
        "note": "the instruction where dot2-insts is enabled, the arithmetic where it is not",
    },
    "pi_dot_u16x2": {
        "cap": "dot2_u16",
        "native": ("v_dot2_u32_u16", 2),
        "substitute": "2 x v_mul_u32_u16 + 1 v_add_u32",
        "note": "the unsigned twin, for Q15 activations that are already offset",
    },
    "pi_dot_u16x2_best": {
        "cap": "dot2_u16",
        "native": ("v_dot2_u32_u16", 2),
        "substitute": "pi_dot_u16x2",
        "note": "same switch, unsigned",
    },
    "pi_dot_i16_row": {
        "cap": "dot2_i16",
        "native": ("v_dot2_i32_i16", 2),
        "substitute": "pi_dot_i16x2 per dword",
        "note": "a row of 16-bit dots: the loop a 16-bit GEMV is built from",
    },
    "pi_sad_u8x4": {
        "families": ("GCN4", "GCN5", "GCN5.1"),
        "native": ("v_sad_u8", 0),
        "note": "a distance, not a product: four packed bytes per instruction on gfx8/gfx9",
    },
    "pi_sad_row": {
        "families": ("GCN4", "GCN5", "GCN5.1"),
        "native": ("v_sad_u8", 0),
        "note": "a row of SADs; the retrieval-shaped primitive",
    },
}


def _primitive_form(spec: Dict[str, object], c: Caps) -> Tuple[str, str, int]:
    """(form, instruction, products per instruction) for one primitive on one target."""
    available = True
    cap = spec.get("cap")
    if cap:
        available = bool(getattr(c, str(cap), False))
    families = spec.get("families")
    if families:
        available = available and c.family in families
    if available and spec.get("native"):
        instr, products = spec["native"]          # type: ignore[misc]
        return "native", str(instr), int(products)
    return "emulated", str(spec.get("substitute", "not modelled")), 0


def int_engine(gfx: str) -> Dict[str, Dict[str, object]]:
    """The integer primitives for *gfx*: which are instructions, which are VALU arithmetic.

    This is the answer to "what does the 580 actually have", in the same shape the kernels are
    written in. It is read from the capability model the kernels branch on, so a part that gains
    or loses a capability changes both at once.
    """
    c = lookup(gfx)
    if c is None:
        return {}
    out: Dict[str, Dict[str, object]] = {}
    for name, spec in INT_PRIMITIVES.items():
        form, instr, products = _primitive_form(spec, c)
        out[name] = {
            "form": form,
            "instruction": instr,
            "products_per_instruction": products,
            "note": spec["note"],
        }
    return out


def gguf_rung(gfx: str) -> str:
    """Which inner loop a quantised (GGUF) weight matrix gets on this target.

    Mirrors `rllGgufBestRung()` in `runtime/gguf_gemm.hpp` -- same three names, same order of
    preference -- because a ladder that is decided in two places is a ladder where one of them
    is wrong. The C++ side takes the two capabilities as booleans from the device it is running
    on; this side reads them from the table, so the two can only disagree if the table is wrong.

    `I8` is preferred where it exists, `F16` next, `FMA` last. None of them is a rate claim:
    nothing here has been timed, and `I8` trades activation precision for a wider dot.
    """
    c = lookup(gfx)
    if c is None:
        return "unknown"
    if c.dot4_i8:
        return "I8"
    # dot2_f16 is tri-state; a non-empty string is truthy, which is how gfx803 claimed the
    # instruction once. Test the value.
    if c.dot2_f16 == "yes":
        return "F16"
    return "FMA"


# --------------------------------------------------------------------------- verify


def verify(tree: Path, gfx: str) -> List[str]:
    """Check the repo-derivable half of a row against a rocm-libraries checkout.

    Returns a list of disagreements; empty means the model matches the code.
    """
    problems: List[str] = []
    arch = tree / "projects/hipblaslt/tensilelite/tensilelite/Common/Architectures.py"
    if not arch.is_file():
        return [f"{arch} not found (pass --tree <rocm-libraries or slice>)"]
    text = arch.read_text(encoding="utf-8", errors="replace")
    major, minor, step = _isa_tuple(gfx)
    if not major:
        return problems
    # SUPPORTED_ISA entries are written as IsaVersion(M, m, s). Letter-suffixed targets
    # (gfx90c) have no decimal stepping to look up, so only the map is checked.
    if step is not None:
        for needle in (f"IsaVersion({major}, {minor}, {step})", f"IsaVersion({major},{minor},{step})"):
            if needle in text:
                break
        else:
            problems.append(
                f"{gfx}: IsaVersion({major}, {minor}, {step}) is NOT in SUPPORTED_ISA - "
                "TensileLite cannot build kernels for it (patch P1 adds it for 10.3.1)"
            )
    if f'"{gfx}"' not in text:
        problems.append(f'{gfx}: no "gfx...": "schedule" entry in architectureMap')
    return problems


def _isa_tuple(gfx: str):
    """gfx1031 -> (10, 3, 1), gfx803 -> (8, 0, 3), gfx90c -> (9, 0, None).

    Letter-suffixed names (gfx90a, gfx90c, gfx1031's cousins) do not encode a decimal
    stepping, so the third element is None and callers must not invent one.
    """
    gfx = normalise_arch(gfx) or gfx
    digits = gfx.replace("gfx", "")
    if len(digits) < 3 or not digits[:2].isdigit():
        return (None, None, None)
    if len(digits) >= 4 and digits[:4].isdigit():
        return (int(digits[:2]), int(digits[2]), int(digits[3]))
    third = int(digits[2]) if digits[2].isdigit() else None
    return (int(digits[0]), int(digits[1]), third)


# --------------------------------------------------------------------------- cli


def _int_engine_line(gfx: str) -> str:
    engine = int_engine(gfx)
    if not engine:
        return "not modelled"
    return "; ".join(
        f"{name.replace('pi_', '')}={'native ' if spec['form'] == 'native' else 'emulated '}"
        f"{spec['instruction']}"
        for name, spec in engine.items()
        if name in ("pi_binary_dot32", "pi_dot_i8x4", "pi_dot_i4x8")
    )


def report(gfx: str) -> str:
    key = normalise_arch(gfx)
    if key not in CAPS:
        raise KeyError(f"{gfx!r} is not modelled; known: {', '.join(CAPS)}")
    gfx = key
    c = CAPS[gfx]
    flags = [
        f"wave{c.wave}",
        "packed-fp16" if c.packed_f16 else "no-packed-fp16",
        f"dp2a={c.dot2_f16}",
        "dp4a" if c.dot4_i8 else "no-dp4a",
        "dp4"*0 + ("int4-dot8" if c.int4_dot8 else "no-int4-dot8"),
        "mixed-IU-dot" if c.mixed_dot_iu else "no-mixed-IU-dot",
        *(["vop3p" if c.vop3p else "no-vop3p"] if c.vop3p is not None else []),
        *(["sdwa"] if c.sdwa else []),
        *(["dpp"] if c.dpp else []),
        *([f"lds-alloc={c.lds_alloc_granularity}B"] if c.lds_alloc_granularity else []),
        *([f"max-waves/eu={c.max_waves_per_eu}"] if c.max_waves_per_eu else []),
        "MFMA" if c.mfma else ("WMMA" if c.wmma else "no-matrix-cores"),
        f"pcie-atomics={c.pcie_atomics}",
        f"flat-scratch={c.flat_scratch}",
    ]
    lines = [
        f"{c.gfx}  ({c.family})",
        f"  capabilities : {', '.join(flags)}",
        f"  dense GEMM    : {matmul_strategy(gfx)['verdict']} - {matmul_strategy(gfx)['how']}",
        f"  convolution   : {conv_strategy(gfx)['how']}",
        f"  integer engine: {_int_engine_line(gfx)}",
        f"  quantised GEMM: fused dequant at rung {gguf_rung(gfx)}"
        + (" (v_dot4_i32_i8 on int8 activations)" if gguf_rung(gfx) == "I8"
           else " (v_dot2_f32_f16 on fp16 pairs)" if gguf_rung(gfx) == "F16"
           else " (fp32 fmaf: no dot on this part)"),
        f"  note          : {c.note}" if c.note else "",
        f"  source        : {c.source}",
    ]
    if c.uncertain:
        lines.append(f"  NOT asserted  : {', '.join(c.uncertain)} (probe before relying on it)")
    return "\n".join(l for l in lines if l)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--tiers", action="store_true", help="show the edition's target tiers")
    ap.add_argument("--verify", action="store_true", help="check repo-derived facts against --tree")
    ap.add_argument("--tree", type=Path)
    ap.add_argument("--from-target", help="compute a bytecode re-target verdict")
    ap.add_argument("--conv", action="store_true", help="show the convolution plan for --target")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.tiers:
        for t, info in TIERS.items():
            print(f"tier {t}: {info['targets']}\n  why   : {info['why']}\n  effort: {info['effort']}")
        return 0

    if args.list:
        for gfx in CAPS:
            print(report(gfx).splitlines()[0])
        return 0

    if not args.target:
        print("error: --target, --list or --tiers required", file=sys.stderr)
        return 2
    args.target = normalise_arch(args.target)
    if args.target not in CAPS:
        print(f"error: {args.target} not modelled; known: {', '.join(CAPS)}", file=sys.stderr)
        return 2
    if args.from_target:
        args.from_target = normalise_arch(args.from_target) or args.from_target

    if args.conv:
        plan = conv_strategy(args.target)
        print(f"{args.target}: {plan['verdict']}")
        print(f"  {plan['how']}")
        print(f"  int8 packing: {plan['int8_packing']}")
        print(f"  layouts     : {plan['layouts']}")
        print(f"  passes      : {plan['passes']}")
        print(f"  fp16 path   : {plan['fp16_path']}")
        print(f"  lds         : {plan['lds']}")
        print(f"  matrix cores: {plan['matrix_cores']}")
        return 0

    if args.from_target:
        verdict = bytecode_strategy(args.from_target, args.target)
        print(f"{args.from_target} -> {args.target}: {verdict['verdict']}")
        print(f"  {verdict['how']}")
        return 0

    if args.verify:
        if not args.tree:
            print("error: --verify needs --tree", file=sys.stderr)
            return 2
        problems = verify(args.tree, args.target)
        if problems:
            for p in problems:
                print(f"  MISMATCH {p}")
            return 1
        print(f"  {args.target}: model agrees with {args.tree}")
        return 0

    if args.json:
        c = CAPS[args.target]
        print(json.dumps({**c.__dict__, "matmul": matmul_strategy(args.target)}, indent=2))
        return 0

    print(report(args.target))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
