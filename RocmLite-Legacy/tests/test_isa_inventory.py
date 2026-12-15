"""The ISA inventory: facts derived from LLVM's tables, utilisation derived from this repository.

The point of `docs/isa-inventory.md` is that it can be *wrong out loud* — a row that says the 580
lacks an instruction it has, or that something is used when nothing calls it. So the tests here are
mostly about failing: each one breaks something the page claims and asserts the tool notices.

The two claims that started this file were both false in this repository before the inventory
existed, and both were load-bearing:

  * `docs/isa-dot-matrix.md` said `v_dot2_i32_i16` had "no dedicated builtin" — it has two, and the
    rung that needs them was therefore never written;
  * `compat/rocmlite/polaris_gemv.hpp` justified a shift/or chain by saying gfx803 has no
    `v_perm_b32` — it is a VI-era instruction that the card has.

Neither is a typo. Both are the kind of sentence that stops work, which is why the projection from
tables to page is checked rather than remembered.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TOOLS = ROOT / "tools"
TRANSCRIPT = ROOT / "data" / "isa-transcript.json"
INVENTORY = ROOT / "data" / "isa-inventory.json"
DOC = ROOT / "docs" / "isa-inventory.md"
PACKED_INT = ROOT / "compat" / "rocmlite" / "packed_int.hpp"
PACKED_CHECK = HERE / "packed_int_check.cpp"

sys.path.insert(0, str(TOOLS))
import isa_inventory  # noqa: E402


def tool(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOLS / "isa_inventory.py"), *args],
                          capture_output=True, text=True)


class TranscriptTests(unittest.TestCase):
    """The record itself: pinned, hashed, and saying what the ISA says."""

    @classmethod
    def setUpClass(cls):
        cls.transcript = json.loads(TRANSCRIPT.read_text(encoding="utf-8"))
        cls.inventory = json.loads(INVENTORY.read_text(encoding="utf-8"))

    def test_the_record_is_pinned_to_one_commit_with_hashes(self):
        prov = self.transcript["provenance"]
        self.assertRegex(prov["commit"], r"^[0-9a-f]{40}$")
        self.assertEqual(prov["repository"], "llvm/llvm-project")
        self.assertTrue(self.transcript["files"], "no files recorded")
        for entry in self.transcript["files"]:
            self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$", entry["path"])
            self.assertTrue(entry["path"].startswith("llvm/"), entry["path"])

    def test_each_card_has_the_dot_features_it_is_claimed_to_have(self):
        """The one place the two cards differ, asserted from the resolved feature sets."""
        sets = self.transcript["feature_sets"]
        for feature in ("FeatureDot1Insts", "FeatureDot2Insts", "FeatureDot5Insts",
                        "FeatureDot6Insts", "FeatureDot7Insts", "FeatureDot10Insts"):
            self.assertIn(feature, sets["gfx1031"], f"gfx1031 should enable {feature}")
            self.assertNotIn(feature, sets["gfx803"], f"gfx803 must not enable {feature}")
        for feature in ("FeatureDot8Insts", "FeatureDot9Insts",
                        "FeatureDot11Insts", "FeatureDot12Insts"):
            self.assertNotIn(feature, sets["gfx1031"],
                             f"gfx1031 does not have {feature} (that is gfx11+ or gfx12+)")
        # The generation umbrella is why the 580's SAD family reads as present: resolving the
        # per-version list alone would say no, which is the bug this test exists to keep fixed.
        for feature in ("FeatureSadInsts", "FeatureMsadInsts", "FeatureMqsadInsts"):
            self.assertIn(feature, sets["gfx803"], f"gfx803's VI generation implies {feature}")

    def test_the_builtins_that_matter_are_recorded(self):
        builtins = set(self.transcript["builtins"].values())
        for name in ("__builtin_amdgcn_sdot2", "__builtin_amdgcn_udot2",
                     "__builtin_amdgcn_sdot4", "__builtin_amdgcn_udot4",
                     "__builtin_amdgcn_sdot8", "__builtin_amdgcn_fdot2",
                     "__builtin_amdgcn_perm", "__builtin_amdgcn_s_memrealtime"):
            self.assertIn(name, builtins, f"{name} missing from the transcript")
        # ...and the claim in docs/isa-dot-matrix.md that used to be false:
        self.assertIn("__builtin_amdgcn_sdot2", builtins,
                      "the int16 dot has a builtin; the host check builds on that")

    def test_every_row_names_an_instruction_that_exists(self):
        for row in self.inventory["rows"]:
            if row.get("available") == "no":
                continue
            defs = self.transcript["instructions"].get(row["pseudo"], [])
            self.assertTrue(defs, f"{row['id']}: no def recorded for {row['pseudo']}")


class CheckTests(unittest.TestCase):
    """The tool: green here, red when the record or the page is tampered with."""

    def test_the_repository_is_consistent(self):
        run = tool("--check")
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("ISA inventory: OK", run.stdout)

    def test_a_row_that_contradicts_its_evidence_is_caught(self):
        """Claiming the 580 has a dot2 instruction must fail, not pass quietly."""
        with tempfile.TemporaryDirectory() as tmp:
            data = json.loads(INVENTORY.read_text(encoding="utf-8"))
            for row in data["rows"]:
                if row["id"] == "dot2_i16" and row["card"] == "gfx803":
                    row["available"] = "yes"
            bad = Path(tmp) / "isa-inventory.json"
            bad.write_text(json.dumps(data), encoding="utf-8")
            problems = isa_inventory.check(
                json.loads(TRANSCRIPT.read_text(encoding="utf-8")),
                json.loads(bad.read_text(encoding="utf-8")),
            )
        self.assertTrue(any("dot2_i16" in p and "derives" in p for p in problems), problems)

    def test_a_utilisation_claim_that_the_code_does_not_support_is_caught(self):
        """`used` has to mean something ran. This mutates a row the code does not back."""
        with tempfile.TemporaryDirectory() as tmp:
            data = json.loads(INVENTORY.read_text(encoding="utf-8"))
            for row in data["rows"]:
                if row["id"] == "msad_u8":
                    row["repo"] = "used"
            bad = Path(tmp) / "isa-inventory.json"
            bad.write_text(json.dumps(data), encoding="utf-8")
            problems = isa_inventory.check(
                json.loads(TRANSCRIPT.read_text(encoding="utf-8")),
                json.loads(bad.read_text(encoding="utf-8")),
            )
        self.assertTrue(any("msad_u8" in p and "marked used" in p for p in problems), problems)

    def test_a_comment_is_not_a_use(self):
        """The grep strips comments: a note saying a builtin exists is not a call to it."""
        self.assertIn("//", PACKED_INT.read_text(encoding="utf-8"))
        self.assertNotIn("__builtin_amdgcn_perm(", isa_inventory.strip_comments(
            (ROOT / "compat" / "rocmlite" / "polaris_gemv.hpp").read_text(encoding="utf-8")))

    def test_the_page_is_generated_not_hand_edited(self):
        run = tool("--check")
        self.assertNotIn("out of date", run.stdout,
                         "docs/isa-inventory.md drifted from data/isa-inventory.json")

    def test_tree_mode_refuses_a_missing_checkout(self):
        run = tool("--tree", str(ROOT / "no-such-llvm"))
        self.assertEqual(run.returncode, 2, "a missing tree must be an error, not a pass")

    def test_tree_mode_can_fail(self):
        """A checkout whose files are not the ones recorded must be rejected."""
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp)
            for entry in json.loads(TRANSCRIPT.read_text(encoding="utf-8"))["files"]:
                target = tree / entry["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("// not the pinned file\n", encoding="utf-8")
            run = tool("--tree", str(tree))
        self.assertEqual(run.returncode, 1, run.stdout)
        self.assertIn("sha256 differs", run.stdout)

    def test_tree_mode_passes_when_a_checkout_is_present(self):
        """Skipped without one, and it says so -- the same rule as the ABI check."""
        import os
        tree = os.environ.get("ROCMLITE_LLVM_TREE")
        if not tree or not Path(tree).is_dir():
            self.skipTest("no llvm checkout: set ROCMLITE_LLVM_TREE to run the faithful check")
        run = tool("--tree", tree)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


class UtilisationTests(unittest.TestCase):
    """The one capability the inventory found, verified back into the code."""

    def test_the_int16_dot_exists_and_is_exercised_with_the_builtin_faked(self):
        header = PACKED_INT.read_text(encoding="utf-8")
        for token in ("pi_dot_i16x2", "pi_dot_u16x2", "pi_dot_i16_row"):
            self.assertIn(token, header, f"{token} is claimed by the inventory and missing")
        check = PACKED_CHECK.read_text(encoding="utf-8")
        self.assertIn("ROCMLITE_CHECK_WITH_DOT2", check)
        self.assertIn("rocmlite_ref_sdot2", check,
                      "the reference must be written from the definition, not copied")

    def test_the_inventory_and_the_header_agree_about_the_int16_rung(self):
        data = json.loads(INVENTORY.read_text(encoding="utf-8"))
        rows = [r for r in data["rows"] if r["id"] == "dot2_i16"]
        self.assertEqual({r["card"]: r["repo"] for r in rows},
                         {"gfx803": "used", "gfx1031": "used"},
                         "the row is marked used on both cards, which is what the patterns prove")


if __name__ == "__main__":
    unittest.main()
