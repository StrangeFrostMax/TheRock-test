"""The three pieces the pages called unwritten, and the sentences that called them that.

Each of these was listed as "not here" for a reason that was half about a GPU and half about
not having done the arithmetic. They are written now, and the pages have to say so -- a document
that still lists working code as absent is the same failure as one that claims absent code works,
only in the other direction.

So this file checks three things per piece:
  * the header exists and the check that runs it is registered in `test_numeric`;
  * the page that listed it no longer says it is absent, and does say what replaced the claim;
  * the header states what is *not* claimed (no timing), because "written" is not "faster".

It does not re-check the numbers -- `test_numeric` builds and runs the three programs for that.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COMPAT = ROOT / "compat" / "rocmlite"
DOCS = ROOT / "docs"

#: (header, check program, page, the sentence pattern the page must no longer contain, what it says
#: instead)
PIECES = (
    (
        "polaris_wgtile.hpp",
        "polaris_wgtile_check.cpp",
        "polaris-int.md",
        r"neither is a workgroup-wide reduction for a tile that spans waves",
        "polaris_wgtile.hpp",
    ),
    (
        "attention_tile.hpp",
        "attention_tile_check.cpp",
        "attention.md",
        r"Tiled KV over LDS, warp-level reductions, DPP",
        "attention_tile.hpp",
    ),
)


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", text)


class WrittenGapsTests(unittest.TestCase):
    def test_the_headers_and_their_checks_exist(self) -> None:
        for header, check, _, _, _ in PIECES:
            with self.subTest(header=header):
                self.assertTrue((COMPAT / header).is_file(), f"{header} is missing")
                self.assertTrue((HERE / check).is_file(), f"{check} is missing")

    def test_the_checks_are_registered_with_the_runner(self) -> None:
        """A check program nothing runs is a file, not a test."""
        runner = (HERE / "test_numeric.py").read_text(encoding="utf-8")
        for _, check, _, _, _ in PIECES:
            with self.subTest(check=check):
                self.assertIn(check, runner, f"{check} is not in test_numeric's CASES")

    def test_the_pages_no_longer_call_the_piece_absent(self) -> None:
        for header, _, page, gone, mention in PIECES:
            with self.subTest(page=page):
                text = (DOCS / page).read_text(encoding="utf-8")
                self.assertNotRegex(
                    text,
                    gone,
                    f"{page} still says {gone!r} while {header} exists",
                )
                self.assertIn(mention, text, f"{page} does not name {header}")

    def test_the_two_row_kernel_is_reported_as_the_arithmetic_it_turned_out_to_be(self) -> None:
        """`docs/navi22.md` said a two-row wave would halve the serial span. It does not.

        The page now says so and names the kernels. The claim being checked is narrow: the page must
        mention the written kernel, and must not repeat the halving sentence as if it were true.
        """
        page = (DOCS / "navi22.md").read_text(encoding="utf-8")
        self.assertIn("piNavGemvTwoRowI4_32", page, "navi22.md does not name the two-row kernel")
        self.assertIn("piNavGemvTwoPairHost", page, "navi22.md does not name the paired variant")
        # The page may *quote* the old sentence in order to refute it -- and does. What it must not do
        # is leave it standing, so every occurrence has to be followed by the refutation.
        claim = "would halve the serial span per row and double the register pressure"
        quotes = [m.start() for m in re.finditer(re.escape(claim), page)]
        self.assertTrue(quotes, "navi22.md no longer discusses the span claim at all")
        for at in quotes:
            tail = page[at : at + 400]
            self.assertIn(
                "Neither is true",
                tail,
                "navi22.md states the two-row span claim without refuting it",
            )
        self.assertIn("doubles the blocks", page, "navi22.md does not state the arithmetic it found")

    def test_the_new_work_claims_no_timing(self) -> None:
        """The repository publishes instruction counts, never rates. A new header must say so."""
        for header, _, _, _, _ in PIECES:
            with self.subTest(header=header):
                text = (COMPAT / header).read_text(encoding="utf-8")
                self.assertRegex(
                    text.lower(),
                    r"not timed|nothing here is timed|neither is measured|not a time",
                    f"{header} does not state that nothing in it is timed",
                )

    def test_the_workgroup_tile_keeps_one_accumulator_per_lane(self) -> None:
        """The header's whole reason for existing is 1 float per lane instead of 8.

        That is a source property, so it is read off the source: the per-lane function must return a
        single float and must not declare an accumulator array.
        """
        text = strip_comments((COMPAT / "polaris_wgtile.hpp").read_text(encoding="utf-8"))
        body = re.search(r"float piWgTileLaneQ4_0\((?:[^{]|\n)*?\{.*?\n\}", text, re.DOTALL)
        self.assertIsNotNone(body, "piWgTileLaneQ4_0 not found")
        assert body is not None
        self.assertNotRegex(body.group(0), r"acc\[", "the per-lane function holds an accumulator array")
        self.assertIn("float acc = 0.0f;", body.group(0), "the accumulator is not a single float")

    def test_the_cross_wave_reduction_exists_and_is_used(self) -> None:
        """A workgroup tile whose reduction is never called is a per-wave tile with extra prose."""
        text = (COMPAT / "polaris_wgtile.hpp").read_text(encoding="utf-8")
        self.assertIn("piWgReduceRows", text)
        # It must be reached from every host driver, not just defined.
        self.assertGreaterEqual(
            len(re.findall(r"piWgReduceRowsHost\(", text)), 3,
            "the cross-wave reduction is not used by all three drivers",
        )


if __name__ == "__main__":
    unittest.main()
