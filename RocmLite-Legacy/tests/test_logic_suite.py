"""Offline tests for the logic generator and schema validator."""

from __future__ import annotations

import copy
import importlib
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS))

import logic_schema as ls  # noqa: E402

# PyYAML is TensileLite's own dependency (tensilelite/requirements.txt), so it is always
# present where the generator runs. Where it is not, the tests that need it skip with a
# message rather than failing the suite: a validator/schema test should not need a YAML
# parser, and a red suite on a bare Python install teaches people to ignore the suite.
try:
    import yaml

    import gen_logic_suite as gen  # noqa: E402

    HAVE_YAML = True
    YAML_SKIP = ""
except ModuleNotFoundError:  # pragma: no cover - environment dependent
    yaml = None  # type: ignore
    gen = None  # type: ignore
    HAVE_YAML = False
    YAML_SKIP = "PyYAML not installed (pip install pyyaml) - TensileLite requires it"

SCHEMA = ls.load_schema()


def synthetic_reference() -> dict:
    """A dict-schema-5.0.0 logic document with every required key, dummy values.

    Stands in for a shipped file when no ROCm tree is available. The generator treats
    this as a seed and overrides the keys that define our problem, which is exactly what
    it does with a real shipped file — so a test against this does exercise the override
    logic, not just YAML writing.
    """
    problem_type = {k: None for k in SCHEMA["problem_type_keys"]}
    for k in ("DataType", "DataTypeA", "DataTypeB", "DestDataType", "ComputeDataType",
              "DataTypeE", "ActivationComputeDataType", "F32XdlMathOp", "ActivationType"):
        problem_type[k] = 0
    problem_type["HighPrecisionAccumulate"] = True
    problem_type["TransposeA"] = False
    problem_type["TransposeB"] = True
    problem_type["IndexAssignmentsA"] = [0, 3, 2]
    problem_type["IndexAssignmentsB"] = [1, 3, 2]

    default_solution = {k: False for k in SCHEMA["default_solution_keys"]}

    return {
        "MinimumRequiredVersion": SCHEMA["minimum_required_version"],
        "ScheduleName": "aldebaran",
        "ArchitectureName": "gfx90a",
        "CUCount": 104,
        "DeviceNames": ["Device 0050"],
        "ProblemType": problem_type,
        "DefaultSolution": default_solution,
        "Solutions": [
            {
                "SolutionIndex": 0,
                "ISA": [9, 0, 10],
                "WavefrontSize": 64,
                "EnableMatrixInstruction": True,
                "MatrixInstruction": [32, 32, 8, 1],
                "WorkGroup": [64, 4, 1],
                "ThreadTile": [1, 1],
                "DepthU": 64,
            }
        ],
        "IndexOrder": list(ls.INDEX_ORDER),
        "ExactLogic": [[[256, 512, 1, 122880], [0, 0.0]]],
        "RangeLogic": None,
        "TileSelectionIndices": None,
        "PerfMetric": "DeviceEfficiency",
        "LibraryType": "Equality",
    }


@unittest.skipUnless(HAVE_YAML, YAML_SKIP)
class ReferenceFixture(unittest.TestCase):
    def test_fixture_is_itself_valid(self) -> None:
        self.assertEqual(ls.validate(synthetic_reference()), [])


@unittest.skipUnless(HAVE_YAML, YAML_SKIP)
class Generator(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.ref = self.tmp / "reference.yaml"
        self.ref.write_text(yaml.safe_dump(synthetic_reference(), sort_keys=False), encoding="utf-8")
        self.out = self.tmp / "asm_full"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_gen(self, *extra: str, archs=("gfx1031",)) -> int:
        argv = ["--reference-yaml", str(self.ref), "--out", str(self.out)]
        for a in archs:
            argv += ["--arch", a]
        return gen.main(argv + list(extra))

    def test_writes_schema_valid_files(self) -> None:
        self.assertEqual(self.run_gen(), 0)
        files = sorted(self.out.rglob("*.yaml"))
        self.assertTrue(files)
        for f in files:
            doc = yaml.safe_load(f.read_text(encoding="utf-8"))
            self.assertEqual(ls.validate(doc), [], f"{f} is not schema-valid")
            self.assertEqual(list(doc.keys()), SCHEMA["root_keys"])
            self.assertEqual(doc["ArchitectureName"], "gfx1031")
            self.assertEqual(doc["ScheduleName"], "navi22")
            self.assertEqual(doc["CUCount"], 40)
            self.assertEqual(doc["IndexOrder"], [2, 3, 0, 1])
            self.assertEqual(doc["ProblemType"]["DataType"] in
                             (ls.DTYPE["f16"], ls.DTYPE["bf16"], ls.DTYPE["f32"]), True)

    def test_directory_and_filename_convention(self) -> None:
        self.assertEqual(self.run_gen(), 0)
        path = self.out / "navi22" / "40CU" / "Equality" / "navi22_Cijk_Ailk_Bjlk_HHS_HPA_NN_RocmLite.yaml"
        self.assertTrue(path.is_file(), f"expected {path}")

    def test_all_solutions_are_valu(self) -> None:
        self.assertEqual(self.run_gen(), 0)
        for f in self.out.rglob("*.yaml"):
            doc = yaml.safe_load(f.read_text(encoding="utf-8"))
            for sol in doc["Solutions"]:
                self.assertIs(sol["EnableMatrixInstruction"], False, f"{f.name} has an MI solution")
                self.assertEqual(sol["MatrixInstruction"], [])
                self.assertEqual(sol["ISA"], [10, 3, 1])
                self.assertEqual(sol["WavefrontSize"], 32)
                self.assertEqual(sol["MacroTile0"], sol["WorkGroup"][0] * sol["ThreadTile"][0])

    def test_exact_logic_references_real_solutions(self) -> None:
        self.assertEqual(self.run_gen(), 0)
        for f in self.out.rglob("*.yaml"):
            doc = yaml.safe_load(f.read_text(encoding="utf-8"))
            n = len(doc["Solutions"])
            for sizes, choice in doc["ExactLogic"]:
                self.assertEqual(len(sizes), 4)
                self.assertLess(choice[0], n)

    def test_gfx803_uses_wave64_and_isa_803(self) -> None:
        self.assertEqual(self.run_gen(archs=("gfx803",)), 0)
        files = list(self.out.rglob("*.yaml"))
        self.assertTrue(files)
        doc = yaml.safe_load(files[0].read_text(encoding="utf-8"))
        self.assertEqual(doc["ArchitectureName"], "gfx803")
        self.assertEqual(doc["ScheduleName"], "r9nano")
        self.assertEqual(doc["CUCount"], 36)
        self.assertEqual(doc["Solutions"][0]["ISA"], [8, 0, 3])
        self.assertEqual(doc["Solutions"][0]["WavefrontSize"], 64)

    def test_default_solution_carries_no_per_solution_decisions(self) -> None:
        self.assertEqual(self.run_gen(), 0)
        doc = yaml.safe_load(next(self.out.rglob("*.yaml")).read_text(encoding="utf-8"))
        for key in gen.DEFAULT_SOLUTION_POISON:
            self.assertNotIn(key, doc["DefaultSolution"], f"{key} leaked into DefaultSolution")

    def test_reference_arch_values_do_not_leak(self) -> None:
        """ISA/WavefrontSize/solution naming must come from the target, not from the seed."""
        self.assertEqual(self.run_gen(), 0)
        doc = yaml.safe_load(next(self.out.rglob("*.yaml")).read_text(encoding="utf-8"))
        self.assertNotIn("ISA", doc["DefaultSolution"])
        self.assertNotIn("WavefrontSize", doc["DefaultSolution"])
        self.assertNotIn("MatrixInstruction", doc["DefaultSolution"])
        self.assertNotIn(104, [doc["CUCount"]])

    def test_dry_run_writes_nothing(self) -> None:
        self.assertEqual(self.run_gen("--dry-run"), 0)
        self.assertFalse(self.out.exists() and any(self.out.rglob("*.yaml")))

    def test_missing_reference_is_an_error(self) -> None:
        self.ref.unlink()
        self.assertEqual(self.run_gen(), 2)


class Validator(unittest.TestCase):
    """The validator is the generator's safety net, so it gets its own tests."""

    def doc(self) -> dict:
        doc = copy.deepcopy(synthetic_reference())
        doc.update({
            "ScheduleName": "navi22",
            "ArchitectureName": "gfx1031",
            "CUCount": 40,
            "DeviceNames": ["Device 73df"],
        })
        doc["Solutions"] = [{
            "SolutionIndex": 0, "ISA": [10, 3, 1], "WavefrontSize": 32,
            "EnableMatrixInstruction": False, "MatrixInstruction": [],
            "WorkGroup": [16, 16, 1], "ThreadTile": [4, 4], "DepthU": 16,
        }]
        doc["ExactLogic"] = [[[128, 128, 1, 128], [0, 1.0]]]
        return doc

    def test_baseline_is_valid(self) -> None:
        self.assertEqual(ls.validate(self.doc()), [])

    def test_char_datatypes_rejected(self) -> None:
        doc = self.doc()
        doc["ProblemType"]["DataType"] = "h"  # the old benchmarking-YAML spelling
        self.assertTrue(any("numeric" in e for e in ls.validate(doc)))

    def test_wrong_root_key_rejected(self) -> None:
        doc = self.doc()
        doc["LibraryTypeo"] = doc.pop("LibraryType")
        errs = ls.validate(doc)
        self.assertTrue(any("missing root keys" in e for e in errs))
        self.assertTrue(any("unknown root keys" in e for e in errs))

    def test_dangling_exact_logic_index_rejected(self) -> None:
        doc = self.doc()
        doc["ExactLogic"] = [[[8, 8, 1, 8], [7, 1.0]]]
        self.assertTrue(any("references solution" in e for e in ls.validate(doc)))

    def test_matrix_instruction_with_disabled_flag_rejected(self) -> None:
        doc = self.doc()
        doc["Solutions"][0]["MatrixInstruction"] = [32, 32, 8, 1]
        self.assertTrue(any("EnableMatrixInstruction=false" in e for e in ls.validate(doc)))

    def test_macro_tile_mismatch_rejected(self) -> None:
        doc = self.doc()
        doc["Solutions"][0]["MacroTile0"] = 128
        self.assertTrue(any("MacroTile0" in e for e in ls.validate(doc)))

    def test_unknown_solution_key_rejected(self) -> None:
        doc = self.doc()
        doc["Solutions"][0]["MatrixInstructionEnabled"] = True
        self.assertTrue(any("neither block" in e for e in ls.validate(doc)))

    def test_positional_list_document_rejected(self) -> None:
        """The 9-element list from the master plan is not this release's schema."""
        old_style = [{"MinimumRequiredVersion": "4.33.0"}, "navi22", "gfx1031",
                     ["Device 73df"], {}, [], [2, 3, 0, 1], [], []]
        errs = ls.validate(old_style)
        self.assertTrue(any("must be a mapping" in e for e in errs))


class RealTreeSchemaSnapshot(unittest.TestCase):
    def test_snapshot_is_self_consistent(self) -> None:
        self.assertEqual(SCHEMA["minimum_required_version"], "5.0.0")
        self.assertEqual(SCHEMA["root_keys"][0], "MinimumRequiredVersion")
        self.assertIn("DefaultSolution", SCHEMA["root_keys"])
        self.assertIn("CUCount", SCHEMA["root_keys"])
        self.assertEqual(len(SCHEMA["problem_type_keys"]), 74)
        self.assertEqual(SCHEMA["index_order"], [2, 3, 0, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
