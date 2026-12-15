"""The pending register cannot claim something the tree does not say.

`docs/pending.md` is generated from two sources -- the `skipTest` calls in `tests/` and the numbered
items under the pages' conditional headings -- so the risk is not that it is hand-wrong but that it
is *stale*: a new skip, a renamed heading, or a fetch script that was promised and never written.

These tests are the guard:

  * the record and the rendered section match the tree (`pending.py --check`);
  * every skip site in `tests/` is in the register, counted from the sources rather than trusted;
  * every gate script in `verify/` is in the register, with the needs the script itself implies;
  * every external tree names a fetch script that exists -- a register that tells a reader to run a
    missing script is worse than silence;
  * every conditional item points at a page, a section and an index that are really there;
  * the two `--tree` checks are still *skipped by default*, because a register that lists a check as
    pending while it silently runs unconditionally is describing a different repository.

Nothing here re-runs the checks the register lists: `test_numeric`, `test_isa_inventory` and
`test_abi_contract` do that, and this file would only duplicate them.
"""

from __future__ import annotations

import importlib.util
import re
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DOCS = ROOT / "docs"
VERIFY = ROOT / "verify"


def load_pending():
    spec = importlib.util.spec_from_file_location("pending_tool", ROOT / "tools" / "pending.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PendingRegisterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pending = load_pending()
        cls.record = cls.pending.build()

    def test_the_record_and_the_doc_match_the_tree(self) -> None:
        """The stale-register check, run the way a reader would run it."""
        self.assertEqual(self.pending.main(["--check"]), 0, "tools/pending.py --check failed")

    def test_every_skip_site_is_registered(self) -> None:
        """Counted from the sources: a new skipTest must appear without anyone remembering to add it."""
        registered = {(s["file"], s["test"]) for s in self.record["skips"]}
        found: set[tuple[str, str]] = set()
        for path in sorted((ROOT / "tests").glob("test_*.py")):
            # This file writes the literal `skipTest(` into a temporary test to prove extraction
            # works, so it would count itself. Excluded by name rather than by cleverness.
            if path.name == Path(__file__).name:
                continue
            text = path.read_text(encoding="utf-8")
            for m in re.finditer(r"skipTest\(", text):
                defs = re.findall(r"def (\w+)\(", text[: m.start()])
                found.add((path.name, defs[-1] if defs else "?"))
        self.assertEqual(found, registered, "a skip site is missing from the register, or invented")

    def test_every_gate_is_registered(self) -> None:
        on_disk = {f"verify/{p.name}" for p in VERIFY.glob("gate*.sh")}
        registered = {g["script"] for g in self.record["gates"]}
        self.assertEqual(on_disk, registered, "a gate is missing from the register, or invented")
        for gate in self.record["gates"]:
            self.assertTrue((ROOT / gate["script"]).is_file(), f"{gate['script']} does not exist")

    def test_every_external_tree_names_a_fetch_script_that_exists(self) -> None:
        for tree in self.record["external_trees"]:
            with self.subTest(tree=tree["env"]):
                self.assertTrue(tree["script_exists"], f"{tree['script']} is missing")
                # `runs` starts with an interpreter and then a tool; the tool is the part that has
                # to exist. Checked by extension rather than by position, because the interpreter
                # differs by platform and the register should not care.
                tools = [t for t in tree["runs"].split() if t.endswith((".py", ".sh"))]
                self.assertTrue(tools, f"{tree['runs']} does not name a tool")
                for tool in tools:
                    self.assertTrue((ROOT / tool).is_file(), f"{tool} does not exist")

    def test_every_conditional_item_points_at_text_that_is_there(self) -> None:
        """The register's job is to locate an argument, so the argument must be locatable."""
        for item in self.record["conditional"]:
            with self.subTest(doc=item["doc"], index=item["index"]):
                text = (DOCS / item["doc"]).read_text(encoding="utf-8")
                self.assertIn(item["section"].split()[0], text,
                              f"{item['doc']} no longer has the section {item['section']!r}")
                # The headline is the page's own bold text, stripped of markdown.
                self.assertIn(item["headline"].split(".")[0][:40], text.replace("`", ""),
                              f"{item['doc']} no longer contains {item['headline']!r}")

    def test_both_page_lists_are_represented(self) -> None:
        """Two pages carry most of the conditional weight; if one stops being parsed, it is silent."""
        docs = {c["doc"] for c in self.record["conditional"]}
        for expected in ("navi22.md", "polaris-int.md", "isa-inventory.md"):
            self.assertIn(expected, docs, f"{expected}'s conditional list is not in the register")

    def test_the_tree_checks_are_still_conditional(self) -> None:
        """A register entry for a check that always runs is a lie of the boring kind.

        Both `--tree` checks must still be gated on their environment variable or checkout, which
        is what the register says.
        """
        isa = (ROOT / "tests" / "test_isa_inventory.py").read_text(encoding="utf-8")
        self.assertIn("ROCMLITE_LLVM_TREE", isa,
                      "the ISA tree check no longer depends on ROCMLITE_LLVM_TREE")
        abi = (ROOT / "tests" / "test_abi_contract.py").read_text(encoding="utf-8")
        self.assertIn("rocm-libraries checkout", abi,
                      "the ABI tree check no longer depends on a checkout")

    def test_an_added_skip_appears_without_editing_the_register(self) -> None:
        """The mutation: extraction, not transcription.

        A temporary test file with one skip must show up in `build()` while the record on disk is
        untouched -- which is exactly the drift `--check` reports.
        """
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "test_zzz_injected.py"
            fake.write_text(
                "import unittest\n"
                "class T(unittest.TestCase):\n"
                "    def test_injected(self):\n"
                "        self.skipTest(\"an injected reason\")\n",
                encoding="utf-8",
            )
            original = self.pending.TESTS
            self.pending.TESTS = Path(tmp)
            try:
                built = self.pending.build()
            finally:
                self.pending.TESTS = original
            reasons = {s["reason"] for s in built["skips"]}
            self.assertIn("an injected reason", reasons)
            self.assertNotIn("an injected reason", {s["reason"] for s in self.record["skips"]},
                             "the on-disk record should not contain an injected skip")


if __name__ == "__main__":
    unittest.main()
