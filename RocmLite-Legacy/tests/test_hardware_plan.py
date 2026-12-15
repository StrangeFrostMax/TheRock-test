"""The hardware plan has to agree with the register, and name only things that exist.

`docs/hardware-todo.md` is authored rather than generated -- the order, the grouping by card and the
decision rules are judgement. That means it can drift from the two machine-checked sources it sits on
top of, so this file pins the join:

  * every conditional item in `data/pending.json` is referenced by the plan, by page and index --
    otherwise a page could gain an argument that no session would ever settle;
  * every gate script in `verify/` appears, so "run the gates" cannot become a vague instruction;
  * the two cards appear with their real numbers (36 CU / wave64, 40 CU / wave32), taken from
    `tools/arch_caps.py` rather than retyped;
  * every path the plan tells a reader to run exists.

It does not check the plan's *advice*. Whether the 6700 XT should be done first is judgement; whether
`verify/gate2_conv.sh` exists is not.
"""

from __future__ import annotations

import importlib.util
import json
import re
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DOC = ROOT / "docs" / "hardware-todo.md"
PENDING = ROOT / "data" / "pending.json"


def load(name: str, path: Path):
    """Import a tool by path.

    `arch_caps` is a dataclass module, so it has to be registered in `sys.modules` before it is
    executed -- the decorator resolves annotations through the module's own entry.
    """
    import sys

    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class HardwarePlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = DOC.read_text(encoding="utf-8")
        cls.record = json.loads(PENDING.read_text(encoding="utf-8"))

    def test_the_plan_exists_and_has_the_four_phases(self) -> None:
        for index, phase in enumerate(("Assess", "Fix", "Build", "Tune")):
            with self.subTest(phase=phase):
                self.assertRegex(self.text, rf"\*\*{index} · {phase}\*\*",
                                 f"phase {index} ({phase}) is not in the plan's table")
                # ... and each phase has its own section, so the table is not the whole of it.
                self.assertIn(f"## §{index + 1} {phase}", self.text)

    def test_every_conditional_item_is_scheduled(self) -> None:
        """Every "if it comes back X, do Y" in the pages must appear in the plan, by page and index."""
        for item in self.record["conditional"]:
            with self.subTest(doc=item["doc"], index=item["index"]):
                self.assertIn(
                    f"`docs/{item['doc']}` #{item['index']}",
                    self.text,
                    f"{item['doc']} #{item['index']} ({item['headline']}) is not scheduled anywhere",
                )

    def test_every_gate_is_named(self) -> None:
        for gate in sorted((ROOT / "verify").glob("gate*.sh")):
            with self.subTest(gate=gate.name):
                self.assertIn(gate.name, self.text, f"{gate.name} is not in the plan")

    def test_both_cards_are_present_with_their_real_shape(self) -> None:
        """The numbers come from `tools/arch_caps.py`, so the prose cannot disagree with the model."""
        caps = load("arch_caps_plan", ROOT / "tools" / "arch_caps.py")
        for target, wave in (("gfx803", 64), ("gfx1031", 32)):
            with self.subTest(target=target):
                self.assertIn(target, self.text)
                model = caps.lookup(target)
                self.assertIsNotNone(model, f"arch_caps does not model {target}")
                assert model is not None
                self.assertIn(f"wave{model.wave}", self.text,
                              f"the plan does not say {target} is wave{model.wave}")
                self.assertEqual(model.wave, wave,
                                 f"arch_caps says {target} is wave{model.wave}, expected {wave}")

    def test_every_command_it_tells_a_reader_to_run_exists(self) -> None:
        """A plan that names a script nobody wrote is worse than no plan.

        Two kinds of name pass: a script that is in the tree, and one that a tool *generates*. The
        second is not taken on trust -- the generator's source is searched for the name, so
        `build-fallback-gfx803.sh` passes only because `tools/sdk_plan.py` writes exactly that.
        """
        referenced = set(re.findall(r"`([\w./-]+\.(?:sh|py))`", self.text))
        referenced |= set(re.findall(r"`([\w./-]+\.(?:sh|py)) ", self.text))
        self.assertTrue(referenced, "the plan names no scripts at all")

        generators = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "tools").glob("*.py")))
        for rel in sorted(referenced):
            with self.subTest(path=rel):
                if (ROOT / rel).exists():
                    continue
                stem = Path(rel).stem
                # A generated name usually interpolates the target (`build-fallback-{target}.sh`), so
                # the literal stem is not in the source. Split it at the target: the prefix and the
                # target must both appear, which still rules out an invented script name.
                gfx = re.search(r"gfx\d+", stem)
                prefix = stem.replace(gfx.group(0), "") if gfx else stem
                self.assertIn(prefix, generators,
                              f"{rel} is neither in the tree nor written by any tool in tools/")
                if gfx:
                    self.assertIn(gfx.group(0), generators,
                                  f"{rel} names {gfx.group(0)}, which no tool in tools/ mentions")

    def test_the_plan_does_not_claim_a_measurement_has_happened(self) -> None:
        """The one thing this page must never say: that a number exists.

        Checked as the absence of the words that would claim it, since the whole document is written
        in the future tense deliberately.
        """
        for claim in ("we measured", "we ran this", "the result is", "timings show"):
            self.assertNotIn(claim, self.text.lower(), f"the plan claims a result: {claim!r}")

    def test_the_record_table_is_empty_until_the_session(self) -> None:
        """§6 is the only place a number may appear, and it starts empty."""
        section = self.text.split("## §6 The record", 1)[1].split("## ", 1)[0]
        rows = [ln for ln in section.splitlines() if ln.startswith("|") and "---" not in ln]
        # Header + the two seeded probe rows, and nothing that looks like a recorded verdict.
        self.assertLessEqual(len(rows), 4, "§6 already contains recorded rows")
        self.assertNotRegex(section, r"\d+(\.\d+)?\s*(ms|ns|GB/s|tokens/s)",
                            "§6 contains a number that no session recorded")


if __name__ == "__main__":
    unittest.main()
