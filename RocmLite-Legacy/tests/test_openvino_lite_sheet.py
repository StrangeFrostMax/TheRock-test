"""The OpenVINO-lite task sheet is a prompt, so it is checked like one.

It gets pasted into a session with no memory of the one that wrote it, and its value is entirely in
what it refuses to assert: every option name is a `[probe]`, every budget cell is a dash, and the
distinction it turns on -- source vs third-party vs blob vs driver -- has to be visible in the file
for the reader to act on it.

So the checks are:

  * the tasks exist, in order, and each has an acceptance test, a mutation and a named trap (a guard
    nothing can break is a comment);
  * the four provenance categories are defined as table rows and referred to by the rules;
  * no result tag sits on a number: the sheet has run nothing, so `[device-run]` may only be defined;
  * the lite budget table is empty, because a pre-filled budget is a number that gets quoted;
  * the page says in as many words that nothing from the ROCm/HIP/MIOpen work is used, and says what
    does transfer -- the first reader it was written for had just rejected exactly that;
  * the identifiers a reader cannot guess (NPU PCI id, the SDK floor, `LD_DEBUG`, `available_devices`)
    are present, and the bundle builder and README both list the file.

Every assertion here calls `assertTrue` with a short message on purpose: an `assertIn` failure prints
the whole document, which is the least readable way to report a missing line.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SHEET = ROOT / "docs" / "task-sheet-openvino-lite-arc130t.md"

TAGS = ("[host-run]", "[device-run]", "[vendor-spec]", "[probe]", "[repo-fact]", "[argued]")
RESULT_TAGS = ("[host-run]", "[device-run]")
TASKS = ["L0", "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9"]


class OpenVinoLiteSheetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert SHEET.is_file(), f"{SHEET} is missing"
        cls.text = SHEET.read_text(encoding="utf-8")
        # Prose assertions run against a whitespace-flattened copy: a phrase that wraps across two
        # lines is the same phrase, and a test that says otherwise is testing the margin.
        cls.flat = " ".join(cls.text.split())

    # -- helpers: short failure messages ------------------------------------------------

    def says(self, phrase: str) -> None:
        self.assertTrue(phrase in self.flat, f"the sheet never says {phrase!r}")

    def has(self, needle: str) -> None:
        self.assertTrue(needle in self.text, f"the sheet does not contain {needle!r}")

    # -- the tasks --------------------------------------------------------------------

    def test_every_task_has_an_acceptance_test_a_mutation_and_a_trap(self) -> None:
        seen = []
        for block in re.split(r"^### ", self.text, flags=re.MULTILINE):
            head = block.splitlines()[0] if block.strip() else ""
            m = re.match(r"(L\d) · ", head)
            if not m:
                continue
            task = m.group(1)
            seen.append(task)
            with self.subTest(task=task):
                self.assertTrue("**Accept" in block, f"{task} has no acceptance test")
                self.assertTrue("**Mutation" in block, f"{task} has no mutation")
                self.assertTrue("**Trap" in block, f"{task} names no trap")
        self.assertEqual(seen, TASKS, "the task list is incomplete or out of order")

    def test_the_four_provenance_categories_are_defined_and_used(self) -> None:
        for letter in ("S", "T", "B", "D"):
            with self.subTest(category=letter):
                row = re.search(rf"^\| \*\*{letter}\*\* — (\S.*?) \|", self.text, re.MULTILINE)
                self.assertIsNotNone(row, f"category {letter} has no table row")
                self.assertGreater(len(row.group(1)), 10, f"category {letter} is not described")
        # The rules must use the letters, not just the table.
        self.says("`B` (blob)")
        self.says("`D` (driver)")
        self.has("### L5 · Add the NPU plugin")

    def test_the_budget_table_is_empty(self) -> None:
        section = self.text.split("## §4 The lite budget", 1)[1].split("## §5", 1)[0]
        rows = [ln for ln in section.splitlines() if ln.startswith("| ") and "---" not in ln]
        self.assertGreaterEqual(len(rows), 7, "the budget table lost its rows")
        for row in rows[1:]:  # row 0 names the columns; the cells under it must be empty
            cells = [c.strip() for c in row.strip("|").split("|")]
            self.assertGreaterEqual(len(cells), 6, "a budget row lost a column")
            for cell in cells[1:5]:
                self.assertEqual(cell, "—", f"the budget is pre-filled with {cell!r}")

    # -- honesty ----------------------------------------------------------------------

    def test_the_sheet_carries_no_result_claim(self) -> None:
        """Nothing has run on an Arc 130T, so a result tag may only ever be *defined*."""
        figure = re.compile(r"\d\s*(?:%|GB/s|ms\b|s\b|TOPS|MB|GB)")
        offenders = []
        for line in self.text.splitlines():
            if not any(tag in line for tag in RESULT_TAGS):
                continue
            if figure.search(line) and not line.lstrip().startswith("|"):
                offenders.append(line.strip()[:60])
        self.assertFalse(offenders, f"a result tag sits on a numeric claim: {offenders}")

    def test_the_sheet_uses_only_the_tags_it_defines(self) -> None:
        found = set(re.findall(r"\[[a-z]+(?:-[a-z]+)*\]", self.text))
        unknown = found - set(TAGS)
        self.assertFalse(unknown, f"undefined tags used: {sorted(unknown)}")

    def test_the_vendor_facts_are_tagged(self) -> None:
        section = self.text.split("### §1.1 What the vendor says", 1)[1].split("### §1.2", 1)[0]
        rows = [ln for ln in section.splitlines() if ln.startswith("|") and "---" not in ln]
        self.assertGreaterEqual(len(rows), 5, "the vendor table lost its rows")
        for row in rows[1:]:
            with self.subTest(row=row[:40]):
                self.assertTrue("[vendor-spec]" in row, "an untagged vendor fact")

    def test_the_sheet_excludes_the_rocm_work(self) -> None:
        self.says("Nothing from ROCm, HIP, MIOpen")
        self.assertTrue("not a kernel, not a header" in self.flat.lower(), "the sheet does not exclude the parent project\x27s kernels by name")
        # ...and says what does transfer, or the exclusion reads as "no method at all".
        self.says("a habit of evidence")
        self.says("every guard has a mutation")

    def test_every_decision_rule_has_a_number_that_decides_it(self) -> None:
        section = self.text.split("## §9 Decision rules", 1)[1]
        rows = [ln for ln in section.splitlines() if ln.startswith("| Q")]
        self.assertGreaterEqual(len(rows), 5, "the decision table lost its rows")
        for row in rows:
            cells = [c.strip() for c in row.strip("|").split("|")]
            with self.subTest(question=cells[0]):
                self.assertGreaterEqual(len(cells), 4, "a decision row is missing a column")
                for index, name in ((1, "question"), (2, "number"), (3, "rule")):
                    self.assertTrue(cells[index], f"{cells[0]} has no {name}")

    # -- it is a prompt, and it is shipped --------------------------------------------

    def test_the_operational_identifiers_are_present(self) -> None:
        for needle in (
            "0xAD1D",             # the NPU's PCI id: how it is found, or recorded as missing
            "2025.0",             # the first OpenVINO release listing Core Ultra 200H
            "available_devices",  # how a device is found, or recorded as blocked
            "LD_DEBUG=files",     # how "lite" is measured rather than asserted
            "compile_model",      # cold vs warm, the cache trap
            "THREADING=SEQ",      # the one build option that removes a dependency wholesale
            "grep -rn",           # the tag, not this page, is the authority on option names
        ):
            with self.subTest(needle=needle):
                self.has(needle)

    def test_the_sheet_is_self_contained(self) -> None:
        for phrase in ("as discussed", "as mentioned earlier", "you know", "above conversation"):
            self.assertFalse(phrase in self.flat.lower(), f"the sheet assumes context: {phrase!r}")
        self.says("Paste the whole document as a prompt")
        self.says("no memory of the conversation")

    def test_the_shipped_copy_is_listed(self) -> None:
        """It lives under docs/, so the bundle builder must carry it to dist/, and the README list it."""
        make_dist = (ROOT / "tools" / "make_dist.py").read_text(encoding="utf-8")
        self.assertTrue(SHEET.name in make_dist, "make_dist.py does not ship the new sheet")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertTrue(SHEET.name in readme, "README.md does not list the new sheet")


if __name__ == "__main__":
    unittest.main()
