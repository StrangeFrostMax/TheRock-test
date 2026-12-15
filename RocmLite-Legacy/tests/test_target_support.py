"""Tests for the target-support reporter.

These run against this repository's real `cmake/therock_amdgpu_targets.cmake` and
`SUPPORTED_GPUS.md`, because the whole point of the tool is to report repository facts
rather than opinions. The assertions are structural or narrowly factual, so a routine
table edit does not break them:

  * every parsed target has a product name and a unique name;
  * gfx1031 is excluded from hipBLASLt (the reason this project exists);
  * gfx803 is not a target;
  * the parser ignores comments and handles a nested paren inside one.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent / "tools"
REPO = TOOLS.parent.parent
sys.path.insert(0, str(TOOLS))

import check_target_support as cts  # noqa: E402

TABLE = REPO / "cmake/therock_amdgpu_targets.cmake"


class ParseTable(unittest.TestCase):
    def setUp(self) -> None:
        self.targets = cts.parse_targets(TABLE)

    def test_table_parses(self) -> None:
        self.assertGreater(len(self.targets), 20, "the target table should list many targets")

    def test_every_target_has_a_product(self) -> None:
        unnamed = [t.name for t in self.targets.values() if not t.product]
        self.assertEqual([], unnamed)

    def test_gfx1031_exists_and_excludes_hipblaslt(self) -> None:
        t = self.targets["gfx1031"]
        self.assertIn("6700", t.product)
        self.assertIn("hipBLASLt", t.excludes)
        self.assertIn("gfx103X-all", t.families)

    def test_gfx803_is_not_a_target(self) -> None:
        self.assertNotIn("gfx803", self.targets)

    def test_exclusion_lists_are_plausible(self) -> None:
        for t in self.targets.values():
            self.assertNotIn(t.name, t.excludes, f"{t.name} excludes itself")
            self.assertLess(len(t.excludes), 40, f"{t.name} has an implausible exclusion list")


class ParseSynthetic(unittest.TestCase):
    def parse(self, body: str) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "targets.cmake"
            p.write_text(body, encoding="utf-8")
            return cts.parse_targets(p)

    def test_comments_and_nested_parens(self) -> None:
        body = """
# leading comment
therock_add_amdgpu_target(gfx9999 "Fake Card (test) # not a comment" FAMILY dgpu-all fake-all
  EXCLUDE_TARGET_PROJECTS
    hipBLASLt # https://example.invalid/1
    rocWMMA
)
therock_add_amdgpu_target(gfx1000 "Clean Card" FAMILY dgpu-all)
"""
        targets = self.parse(body)
        self.assertEqual(sorted(targets), ["gfx1000", "gfx9999"])
        fake = targets["gfx9999"]
        # The '#' inside the quoted product name is data, not a comment; the ones outside
        # are comments. Both matter for a parser that has to survive real files.
        self.assertIn("Fake Card", fake.product)
        self.assertEqual(fake.excludes, ["hipBLASLt", "rocWMMA"])
        self.assertEqual(fake.families, ["dgpu-all", "fake-all"])
        self.assertTrue(targets["gfx1000"].is_buildable_everywhere)

    def test_empty_file(self) -> None:
        self.assertEqual(self.parse(""), {})


class SupportedGpus(unittest.TestCase):
    def test_gfx1031_is_release_ready(self) -> None:
        status = cts.parse_supported_gpus(REPO / "SUPPORTED_GPUS.md")
        self.assertEqual("3/3 gates", status.get("gfx1031"))

    def test_missing_file_is_not_an_error(self) -> None:
        self.assertEqual({}, cts.parse_supported_gpus(REPO / "does-not-exist.md"))


class CommandLine(unittest.TestCase):
    def test_known_target_exits_zero(self) -> None:
        self.assertEqual(0, cts.main(["--therock", str(REPO), "--target", "gfx1031"]))

    def test_unknown_target_exits_two_with_explanation(self) -> None:
        import contextlib
        import io

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = cts.main(["--therock", str(REPO), "--target", "gfx803"])
        self.assertEqual(2, rc)
        self.assertIn("not a TheRock target", err.getvalue())

    def test_list_exits_zero(self) -> None:
        self.assertEqual(0, cts.main(["--therock", str(REPO), "--list"]))

    def test_wrong_tree_exits_two(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(2, cts.main(["--therock", tmp, "--target", "gfx1031"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
