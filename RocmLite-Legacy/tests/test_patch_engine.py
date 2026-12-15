"""Offline tests for the patch engine. No ROCm, no GPU, no compiler needed."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import patch_engine as pe  # noqa: E402


TARGET = Path("pkg/file.cpp")
ORIGINAL = """line one
        else if(deviceString.find("gfx1030") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1030;
        }
        else if(deviceString.find("gfx1100") != std::string::npos)
        {
            return TensileLite::LazyLoadingInit::gfx1100;
        }
last line
"""


class TreeCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.write(TARGET, ORIGINAL)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, rel: Path, text: str) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def read(self, rel: Path) -> str:
        return (self.root / rel).read_text(encoding="utf-8")

    def patch(self, edit: pe.Edit, optional: bool = False, sets=()) -> pe.Patch:
        return pe.Patch(id="T", title="t", rationale="r", edits=(edit,), optional=optional, sets=sets)


class InsertAfterBehaviour(TreeCase):
    anchor = ('        else if(deviceString.find("gfx1030") != std::string::npos)\n'
              "        {\n"
              "            return TensileLite::LazyLoadingInit::gfx1030;\n"
              "        }\n")
    insert = ('        else if(deviceString.find("gfx1031") != std::string::npos)\n'
              "        {\n"
              "            return TensileLite::LazyLoadingInit::gfx1031;\n"
              "        }\n")

    def setUp(self) -> None:
        super().setUp()
        self.edit = pe.Edit(path=str(TARGET), op=pe.Op.INSERT_AFTER, old=self.anchor, new=self.insert)

    def test_pending_then_applied(self) -> None:
        p = self.patch(self.edit)
        self.assertIs(pe.check(self.root, p).state, pe.State.PENDING)
        result = pe.apply(self.root, p)
        self.assertIs(result.state, pe.State.APPLIED)
        self.assertIn("gfx1031", self.read(TARGET))

    def test_second_apply_is_a_no_op(self) -> None:
        """The bug this file exists for: an additive edit must not insert twice."""
        p = self.patch(self.edit)
        pe.apply(self.root, p)
        once = self.read(TARGET)
        results = [pe.apply(self.root, p) for _ in range(3)]
        self.assertTrue(all(r.state is pe.State.APPLIED for r in results))
        self.assertEqual(once, self.read(TARGET))
        # The inserted branch mentions gfx1031 twice inside one block, so count the
        # block, not the substring.
        self.assertEqual(self.read(TARGET).count(self.insert), 1)

    def test_ambiguous_anchor_is_refused(self) -> None:
        self.write(TARGET, ORIGINAL + self.anchor)
        p = self.patch(self.edit)
        result = pe.check(self.root, p)
        self.assertIs(result.state, pe.State.AMBIGUOUS)
        before = self.read(TARGET)
        pe.apply(self.root, p)
        self.assertEqual(before, self.read(TARGET), "ambiguous patch must not modify anything")

    def test_missing_anchor_conflicts(self) -> None:
        self.write(TARGET, "something else entirely\n")
        result = pe.check(self.root, self.patch(self.edit))
        self.assertIs(result.state, pe.State.CONFLICT)

    def test_missing_file(self) -> None:
        (self.root / TARGET).unlink()
        result = pe.check(self.root, self.patch(self.edit))
        self.assertIs(result.state, pe.State.MISSING_FILE)


class ReplaceBehaviour(TreeCase):
    def test_replace_round_trip(self) -> None:
        edit = pe.Edit(path=str(TARGET), op=pe.Op.REPLACE, old="last line\n", new="final line\n")
        p = self.patch(edit)
        self.assertIs(pe.apply(self.root, p).state, pe.State.APPLIED)
        self.assertIn("final line", self.read(TARGET))
        self.assertNotIn("last line", self.read(TARGET))
        # stable under repeated application
        self.assertIs(pe.apply(self.root, p).state, pe.State.APPLIED)

    def test_replacement_containing_anchor_is_rejected(self) -> None:
        """'old + addition' REPLACE re-applies forever; the engine refuses to build it."""
        with self.assertRaises(ValueError) as ctx:
            pe.Edit(path=str(TARGET), op=pe.Op.REPLACE, old="last line\n",
                    new="last line\nand more\n")
        self.assertIn("INSERT_AFTER", str(ctx.exception))

    def test_empty_anchor_rejected(self) -> None:
        with self.assertRaises(ValueError):
            pe.Edit(path=str(TARGET), op=pe.Op.REPLACE, old="", new="x")


class CreateBehaviour(TreeCase):
    def test_create_lifecycle(self) -> None:
        edit = pe.Edit(path="pkg/new.hpp", op=pe.Op.CREATE, new="#pragma once\n")
        p = self.patch(edit)
        self.assertIs(pe.check(self.root, p).state, pe.State.PENDING)
        self.assertIs(pe.apply(self.root, p).state, pe.State.APPLIED)
        self.assertEqual((self.root / "pkg/new.hpp").read_text(), "#pragma once\n")
        self.assertIs(pe.check(self.root, p).state, pe.State.APPLIED)

    def test_create_existing_different_content_is_reported(self) -> None:
        edit = pe.Edit(path="pkg/new.hpp", op=pe.Op.CREATE, new="#pragma once\n")
        self.write(Path("pkg/new.hpp"), "// hand written\n")
        result = pe.check(self.root, self.patch(edit))
        self.assertIs(result.state, pe.State.MODIFIED_FILE)
        self.assertEqual((self.root / "pkg/new.hpp").read_text(), "// hand written\n")


class Atomicity(TreeCase):
    def test_one_conflict_blocks_the_whole_patch(self) -> None:
        good = pe.Edit(path=str(TARGET), op=pe.Op.REPLACE, old="last line\n", new="final\n")
        bad = pe.Edit(path=str(TARGET), op=pe.Op.REPLACE, old="no such anchor\n", new="x\n")
        p = pe.Patch(id="T", title="t", rationale="r", edits=(good, bad))
        result = pe.apply(self.root, p)
        self.assertFalse(result.ok)
        self.assertIn("last line", self.read(TARGET), "no edit may land when one conflicts")


class Diffs(TreeCase):
    def test_diff_before_and_after(self) -> None:
        edit = pe.Edit(path=str(TARGET), op=pe.Op.REPLACE, old="last line\n", new="final\n")
        p = self.patch(edit)
        before = pe.unified_diff(self.root, p)
        self.assertIn("-last line", before)
        self.assertIn("+final", before)
        pe.apply(self.root, p)
        self.assertEqual("", pe.unified_diff(self.root, p))


class Selection(unittest.TestCase):
    def make(self, pid: str, optional: bool, sets=()) -> pe.Patch:
        return pe.Patch(id=pid, title="t", rationale="r",
                        edits=(pe.Edit(path="f", op=pe.Op.CREATE, new="x"),),
                        optional=optional, sets=sets)

    def test_default_excludes_optional(self) -> None:
        patches = [self.make("a", False), self.make("b", True, ("dot2",))]
        self.assertEqual([p.id for p in pe.select(patches)], ["a"])

    def test_set_name_includes_optional(self) -> None:
        patches = [self.make("a", False), self.make("b", True, ("dot2",))]
        self.assertEqual([p.id for p in pe.select(patches, with_sets=["dot2"])], ["a", "b"])

    def test_all_optional(self) -> None:
        patches = [self.make("a", False), self.make("b", True, ("dot2",))]
        self.assertEqual(len(pe.select(patches, include_optional=True)), 2)


class Resolution(unittest.TestCase):
    def test_missing_tree_raises_with_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(pe.ResolutionError) as ctx:
                pe.resolve_hipblaslt_root(tmp)
            self.assertIn("projects/hipblaslt", str(ctx.exception))

    def test_monorepo_layout_resolves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/rocblaslt_mat.cpp"
            probe.parent.mkdir(parents=True)
            probe.write_text("// x\n")
            self.assertEqual(pe.resolve_hipblaslt_root(tmp).name, "hipblaslt")


if __name__ == "__main__":
    unittest.main(verbosity=2)
