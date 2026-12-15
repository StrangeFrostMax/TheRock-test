"""Offline tests for the edition tooling: capability model, coverage matrix, payload inventory.

These are the three tools that answer "what do we still need, and can we substitute it?".
They are pure logic over files, so they are testable without a GPU or a ROCm install.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tools"))

import arch_caps  # noqa: E402
import edition_matrix  # noqa: E402
import inspect_sdk  # noqa: E402

THEROCK = ROOT.parent
SLICE_ARCH_REL = "projects/hipblaslt/tensilelite/tensilelite/Common/Architectures.py"

SUPPORTED_ISA_STUB = """
SUPPORTED_ISA = {
    IsaVersion(9, 0, 0): "vega10",
    IsaVersion(9, 0, 6): "vega20",
    IsaVersion(8, 0, 3): "r9nano",
}

architectureMap = {
    "gfx900": "vega10",
    "gfx906": "vega20",
    "gfx803": "r9nano",
}
"""


class ArchCapsTests(unittest.TestCase):
    def test_every_target_has_a_strategy(self):
        for gfx in arch_caps.CAPS:
            self.assertIn("verdict", arch_caps.matmul_strategy(gfx), gfx)
            self.assertTrue(arch_caps.report(gfx).startswith(gfx))

    def test_isa_tuple_shapes(self):
        self.assertEqual(arch_caps._isa_tuple("gfx1031"), (10, 3, 1))
        self.assertEqual(arch_caps._isa_tuple("gfx803"), (8, 0, 3))
        self.assertEqual(arch_caps._isa_tuple("gfx90c"), (9, 0, None))  # not a numeric stepping
        self.assertEqual(arch_caps._isa_tuple("not-a-gfx"), (None, None, None))

    def test_hardware_facts_match_the_documented_references(self):
        g4 = arch_caps.CAPS["gfx803"]
        self.assertFalse(g4.packed_f16, "gfx803 has no packed fp16 math")
        self.assertEqual(g4.dot2_f16, "no")
        self.assertFalse(g4.dot4_i8)
        self.assertEqual(g4.flat_scratch, "offset")
        g5 = arch_caps.CAPS["gfx900"]
        self.assertTrue(g5.packed_f16)
        self.assertEqual(g5.dot2_f16, "no", "gfx900 predates v_dot2_f32_f16")
        g51 = arch_caps.CAPS["gfx906"]
        self.assertEqual(g51.dot2_f16, "yes")
        self.assertTrue(g51.dot4_i8)
        # nothing legacy in scope has matrix cores
        for g in ("gfx803", "gfx900", "gfx906", "gfx1031"):
            self.assertFalse(arch_caps.CAPS[g].mfma or arch_caps.CAPS[g].wmma, g)

    def test_rearget_verdicts(self):
        self.assertEqual(arch_caps.bytecode_strategy("gfx1030", "gfx1031")["verdict"], "re-targetable")
        self.assertEqual(arch_caps.bytecode_strategy("gfx1031", "gfx1031")["verdict"], "native")
        for dst in ("gfx906", "gfx900", "gfx803"):
            self.assertEqual(
                arch_caps.bytecode_strategy("gfx1030", dst)["verdict"],
                "must rebuild from source",
                f"gfx1030 bytecode must not be claimed to run on {dst}",
            )
        self.assertEqual(arch_caps.bytecode_strategy("nope", "gfx1031")["verdict"], "unknown target")

    def test_dot_instructions_follow_the_llvm_feature_table(self):
        """Dot10 (fp16 dot2) and Dot7/Dot1 (int dot4) are in ISA 10.3.0; gfx900 has none."""
        self.assertEqual(arch_caps.CAPS["gfx1031"].dot2_f16, "yes")
        self.assertTrue(arch_caps.CAPS["gfx1031"].dot4_i8)
        self.assertEqual(arch_caps.CAPS["gfx1030"].dot2_f16, "yes")
        self.assertEqual(arch_caps.CAPS["gfx906"].dot2_f16, "yes")
        self.assertEqual(arch_caps.CAPS["gfx900"].dot2_f16, "no")
        self.assertFalse(arch_caps.CAPS["gfx900"].dot4_i8)
        self.assertEqual(arch_caps.CAPS["gfx803"].dot2_f16, "no")

    def test_unverified_capabilities_are_flagged(self):
        # gfx1010 (RDNA1) is not in the fetched LLVM table as a checked ISA revision, so it
        # stays stamped unverified; gfx1031 no longer is.
        self.assertIn("dot2_f16", arch_caps.CAPS["gfx1010"].uncertain)
        self.assertNotIn("dot2_f16", arch_caps.CAPS["gfx1031"].uncertain)
        self.assertIn("NOT asserted", arch_caps.report("gfx1010"))

    def test_verify_against_synthetic_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            arch = Path(tmp) / SLICE_ARCH_REL
            arch.parent.mkdir(parents=True)
            arch.write_text(SUPPORTED_ISA_STUB, encoding="utf-8")
            # gfx900/gfx906/gfx803 are present -> no disagreements
            for gfx in ("gfx900", "gfx906", "gfx803"):
                self.assertEqual(arch_caps.verify(Path(tmp), gfx), [], gfx)
            # gfx1031 needs patch P1: ISA 10.3.1 and an architectureMap entry
            problems = arch_caps.verify(Path(tmp), "gfx1031")
            self.assertEqual(len(problems), 2, problems)
            self.assertTrue(any("SUPPORTED_ISA" in p for p in problems))
            self.assertTrue(any("architectureMap" in p for p in problems))

    def test_verify_missing_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            problems = arch_caps.verify(Path(tmp), "gfx1031")
            self.assertTrue(problems and "not found" in problems[0])

    def test_logic_targets_cover_every_modelled_legacy_arch(self):
        """Every legacy target the edition claims must have a generator entry."""
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            import gen_logic_suite
        except ImportError:
            self.skipTest("PyYAML not installed")
        for gfx in ("gfx803", "gfx900", "gfx906", "gfx1031"):
            self.assertIn(gfx, gen_logic_suite.TARGETS, gfx)
            t = gen_logic_suite.TARGETS[gfx]
            caps = arch_caps.CAPS[gfx]
            self.assertEqual(t["wavefront"], caps.wave, gfx)
            self.assertEqual(tuple(t["isa"]), arch_caps._isa_tuple(gfx), gfx)
            self.assertTrue(t["variants"], gfx)
            # no fp16 variant may be generated for an arch without fp16 storage support
            if not caps.fp16_storage:
                self.assertNotIn("f16", [v[1] for v in t["variants"]], gfx)

    def test_cli(self):
        self.assertEqual(arch_caps.main(["--list"]), 0)
        self.assertEqual(arch_caps.main(["--tiers"]), 0)
        self.assertEqual(arch_caps.main(["--target", "gfx1031"]), 0)
        self.assertEqual(arch_caps.main(["--from-target", "gfx1030", "--target", "gfx1031"]), 0)
        self.assertEqual(arch_caps.main(["--target", "gfx999"]), 2)
        self.assertEqual(arch_caps.main([]), 2)
        self.assertEqual(arch_caps.main(["--target", "gfx1031", "--verify"]), 2)


class EditionMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matrix = edition_matrix.build_matrix(THEROCK, ["gfx1031", "gfx906", "gfx803"])
        cls.rows = {r["component"]: r for r in cls.matrix["rows"]}

    def test_curated_components_exist_in_topology(self):
        self.assertEqual(self.matrix["missing_from_topology"], [])

    def test_repo_facts_reproduce_known_exclusions(self):
        self.assertEqual(self.rows["blas"]["targets"]["gfx1031"], "partial:hipblaslt")
        self.assertEqual(self.rows["rocwmma"]["targets"]["gfx1031"], "excluded")
        self.assertEqual(self.rows["composable-kernel"]["targets"]["gfx1031"], "excluded")
        self.assertEqual(self.rows["hiptensor"]["targets"]["gfx1031"], "excluded")

    def test_gfx803_is_not_a_target_anywhere(self):
        for name, row in self.rows.items():
            self.assertEqual(row["targets"]["gfx803"], "no-target", name)

    def test_every_row_declares_a_substitution(self):
        for name, row in self.rows.items():
            self.assertTrue(row["substitute"], name)
            self.assertTrue(row["provides"], name)
            self.assertIn(row["device_code"], ("target-specific", "target-neutral", "generic", "?"), name)

    def test_markdown_shape(self):
        md = edition_matrix.to_markdown(self.matrix)
        self.assertIn("| component | provides |", md)
        self.assertIn("`miopen`", md)
        self.assertIn("partial:hipblaslt", md)

    def test_cli(self):
        self.assertEqual(edition_matrix.main(["--therock", str(THEROCK), "--targets", "gfx1031"]), 0)
        self.assertEqual(edition_matrix.main(["--therock", str(THEROCK), "--targets", "gfx999"]), 2)


class InspectSdkTests(unittest.TestCase):
    def _payload(self, root: Path) -> None:
        (root / "lib/hipblaslt/library").mkdir(parents=True)
        (root / "lib/hipblaslt/library/TensileLibrary_hipblaslt_gfx1030.dat").write_bytes(b"\x00gfx1030\x00")
        (root / "lib/miopen").mkdir(parents=True)
        (root / "lib/miopen/conv_gfx906.hsaco").write_bytes(b"gfx906 code object")
        # a host library that embeds kernel markers: must still be attributed
        (root / "lib/rocblas").mkdir(parents=True)
        (root / "lib/rocblas/librocblas.so").write_bytes(b"\x7fELF ... gfx1031 ... gfx900 ...")

    def test_inventory_attributes_archs_and_components(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._payload(Path(tmp))
            inv = inspect_sdk.inventory(inspect_sdk.iter_dir(Path(tmp)))
            self.assertIn("hipblaslt", inv)
            self.assertEqual(inv["hipblaslt"]["archs"], ["gfx1030"])
            self.assertEqual(inv["hipblaslt"]["kernels"], 1)
            self.assertEqual(inv["miopen"]["archs"], ["gfx906"])
            self.assertEqual(inv["rocblas"]["archs"], ["gfx1031", "gfx900"])
            self.assertEqual(inv["rocblas"]["host"], 1)

    def test_required_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._payload(Path(tmp))
            inv = inspect_sdk.inventory(inspect_sdk.iter_dir(Path(tmp)))
            gaps = inspect_sdk.required_gaps(inv, ["gfx1031"])
            # hipblaslt and miopen carry device code without gfx1031; rocblas has it
            self.assertTrue(any(g.startswith("hipblaslt:") for g in gaps), gaps)
            self.assertTrue(any(g.startswith("miopen:") for g in gaps), gaps)
            self.assertFalse(any(g.startswith("rocblas:") for g in gaps), gaps)
            self.assertEqual(inspect_sdk.required_gaps(inv, ["gfx1030"]).count("x"), 0)

    def test_wheel_input_without_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            whl = root / "rocm_sdk_devel-10.4.0-py3-none-manylinux.whl"
            with zipfile.ZipFile(whl, "w") as zf:
                zf.writestr("_rocm_sdk_devel/lib/hipblaslt/library/TensileLibrary_hipblaslt_gfx1030.dat", "gfx1030")
                zf.writestr("_rocm_sdk_devel/lib/rocfft/librocfft.so", "gfx1031 gfx906")
            inv = inspect_sdk.inventory(inspect_sdk.iter_wheel(whl))
            self.assertEqual(inv["hipblaslt"]["archs"], ["gfx1030"])
            self.assertEqual(inv["rocfft"]["archs"], ["gfx1031", "gfx906"])
            self.assertEqual(inspect_sdk.main([str(whl), "--require", "gfx1031"]), 1)
            self.assertEqual(inspect_sdk.main([str(whl), "--require", "gfx1030"]), 0)

    def test_cli_errors(self):
        self.assertEqual(inspect_sdk.main(["/nonexistent/path"]), 2)
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty"
            empty.mkdir()
            self.assertEqual(inspect_sdk.main([str(empty)]), 2)
            junk = Path(tmp) / "x.whl"
            junk.write_text("not a zip")
            self.assertEqual(inspect_sdk.main([str(junk)]), 2)

    def test_json_output_is_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._payload(Path(tmp))
            import contextlib, io

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = inspect_sdk.main([tmp, "--json", "--require", "gfx1030"])
            self.assertEqual(rc, 1)  # miopen has gfx906 only, so gfx1030 is missing
            data = json.loads(buf.getvalue())
            self.assertIn("components", data)
            self.assertTrue(data["gaps"])

    def test_skip_dirs_are_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "include/hipblaslt").mkdir(parents=True)
            (root / "include/hipblaslt/x.h").write_text("gfx1031")
            self.assertEqual(inspect_sdk.inventory(inspect_sdk.iter_dir(root)), {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
