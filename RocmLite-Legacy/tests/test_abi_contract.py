"""The rocBLASLt descriptor ABI: transcribed from the pin, checked against the stub, and re-extractable.

`runtime/non_wmma_dispatch.cpp` used to say, of three field and enum names, "gate 0 will find out".
This file is what replaces that: `data/rocblaslt-abi.json` records the declarations and the sha256
of every file they were read from, `tests/rocblaslt_stub/rocblaslt.h` is generated from it (so the
header the tests compile against cannot drift), and `tools/abi_contract.py --tree` re-reads a real
rocm-libraries checkout when one is available.

The tests here are about the *transcript*: that the stub is the emission, that the two epilogue
enums still agree by value across their prefixes, and that the checker can fail. The claim that the
transcript matches reality is the `--tree` mode, which needs the sources; it skips without them and
says so, rather than pretending.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TOOLS = ROOT / "tools"
SNAPSHOT = ROOT / "data" / "rocblaslt-abi.json"
STUB = HERE / "rocblaslt_stub" / "rocblaslt.h"
SETUP = ROOT / "setup_reference_tree.sh"


def find_tree() -> Path | None:
    """The first real rocm-libraries checkout, or None.

    `ROCMLITE_ABI_TREE` first so the faithful check can be run against a slice kept outside the
    tree (that is where `setup_reference_tree.sh` puts one by default, and the slice is not
    something to commit).
    """
    candidates = []
    if os.environ.get("ROCMLITE_ABI_TREE"):
        candidates.append(Path(os.environ["ROCMLITE_ABI_TREE"]))
    candidates += [ROOT / "reference" / "rocm-libraries", ROOT / "reference" / "rocm-libraries-slice"]
    for c in candidates:
        if c.is_dir():
            return c
    return None


def snapshot_paths() -> list[str]:
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    return [f["path"] for f in snap["provenance"]["files"] if "repository" not in f]

sys.path.insert(0, str(TOOLS))
import abi_contract  # noqa: E402


class TranscriptTests(unittest.TestCase):
    def test_the_snapshot_parses_and_names_its_sources(self):
        snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        prov = snap["provenance"]
        self.assertEqual(len(prov["pinned_commit"]), 40, "the pin is a full commit id")
        self.assertGreaterEqual(len(prov["files"]), 5, "every claim has a file behind it")
        for rec in prov["files"]:
            self.assertEqual(len(rec["sha256"]), 64, f"{rec['path']} has no sha256")
            self.assertTrue(rec["why"], f"{rec['path']} does not say what it is for")

    def test_the_stub_is_the_emission(self):
        """The header under `tests/` must be exactly what the transcript generates.

        Two artifacts that are supposed to agree, and a check that they do, is the only way a
        generated file stays generated instead of becoming a second, hand-edited source of truth.
        """
        snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        self.assertTrue(STUB.is_file(), f"{STUB} is missing")
        self.assertEqual(STUB.read_text(encoding="utf-8"), abi_contract.emit_stub(snap),
                         "tests/rocblaslt_stub/rocblaslt.h is stale; run --emit-stub")

    def test_the_two_epilogue_enums_agree_by_value(self):
        """`rocblaslt_epilogue` and `hipblasLtEpilogue_t` are different enums with equal values.

        That is exactly the confusion that produced the original defect: the dispatcher switched
        `HIPBLASLT_EPILOGUE_*` labels on a `rocblaslt_epilogue` field. Names differ, values do not,
        and a value written by hand would have compiled and been luck. So the agreement is a claim
        in the snapshot, and this checks it.
        """
        snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        roc = snap["enums"]["rocblaslt_epilogue"]
        hip = snap["enums"]["hipblasLtEpilogue_t"]
        strip = lambda n: n.split("EPILOGUE_", 1)[1]  # noqa: E731
        a = {strip(k): v for k, v in roc.items()}
        b = {strip(k): v for k, v in hip.items()}
        self.assertTrue(set(a) & set(b), "the two enums share no names, so the claim is vacuous")
        for name in sorted(set(a) & set(b)):
            self.assertEqual(a[name], b[name], f"epilogue {name} differs between the enums")

    def test_the_ghost_labels_are_not_in_the_transcript(self):
        """The old switch used names that exist in neither enum. Neither may creep back."""
        snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        for enum in ("rocblaslt_epilogue", "hipblasLtEpilogue_t"):
            for ghost in ("GELUTANH", "SWISH"):
                self.assertNotIn(f"HIPBLASLT_EPILOGUE_{ghost}", snap["enums"][enum])
                self.assertNotIn(f"ROCBLASLT_EPILOGUE_{ghost}", snap["enums"][enum])
        # ...and the *code* must not name them, in either spelling. Comments are stripped first:
        # the history of this defect is worth a paragraph in the file, and a test that forbade
        # saying what went wrong would be a test that punishes the documentation.
        import re

        for name in ("non_wmma_dispatch.cpp", "non_wmma_policy.hpp"):
            text = (ROOT / "runtime" / name).read_text(encoding="utf-8")
            code = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", text, flags=re.S))
            self.assertNotIn("EPILOGUE_GELUTANH", code,
                             f"{name} still uses a label that exists in neither enum")
            self.assertNotIn("EPILOGUE_SWISH ", code,
                             f"{name} still uses a label that exists in neither enum")

    def test_the_code_switches_on_the_fields_own_enum(self):
        """`ROCBLASLT_EPILOGUE_*` cases, because the field's type is `rocblaslt_epilogue`."""
        policy = (ROOT / "runtime" / "non_wmma_policy.hpp").read_text(encoding="utf-8")
        self.assertIn("ROCBLASLT_EPILOGUE_DEFAULT", policy)
        self.assertNotIn("case HIPBLASLT_EPILOGUE_", policy)
        dispatch = (ROOT / "runtime" / "non_wmma_dispatch.cpp").read_text(encoding="utf-8")
        self.assertNotIn("case HIPBLASLT_EPILOGUE_", dispatch)


class MutationTests(unittest.TestCase):
    """A checker that cannot fail is a comment. Each case breaks one thing and requires a complaint."""

    def _check(self, mutate):
        snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        mutate(snap)
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "rocblaslt.h"
            original = abi_contract.STUB
            abi_contract.STUB = stub  # the emission is compared against this path
            try:
                stub.write_text(abi_contract.emit_stub(snap), encoding="utf-8")
                return abi_contract.check_offline(snap)
            finally:
                abi_contract.STUB = original

    def test_a_moved_enum_value_is_caught(self):
        def mutate(snap):
            snap["enums"]["rocblaslt_epilogue"]["ROCBLASLT_EPILOGUE_BIAS"] = 5

        problems = self._check(mutate)
        self.assertTrue(any("BIAS" in p for p in problems), problems)

    def test_a_stale_stub_is_caught(self):
        snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        # Leave the checked-in stub alone and emit a *different* one: the comparison must notice.
        snap["enums"]["hipblasLtOrder_t"]["HIPBLASLT_ORDER_ROW"] = 2
        problems = abi_contract.check_offline(snap)
        self.assertTrue(any("differs from the emission" in p for p in problems), problems)

    def test_a_reintroduced_ghost_label_is_caught(self):
        def mutate(snap):
            snap["enums"]["rocblaslt_epilogue"]["ROCBLASLT_EPILOGUE_GELUTANH"] = 999

        problems = self._check(mutate)
        self.assertTrue(any("GELUTANH" in p for p in problems), problems)


class ToolTests(unittest.TestCase):
    def test_the_tool_runs_and_reports(self):
        if not shutil.which(sys.executable):
            self.skipTest("no python")
        run = subprocess.run([sys.executable, str(TOOLS / "abi_contract.py"), "--check"],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("ABI contract: OK", run.stdout)

    def test_tree_mode_skips_rather_than_lying(self):
        """Without a checkout the faithful check cannot run, and says so instead of passing quietly.

        A missing tree is a *skip*, not a pass: the transcript's agreement with reality is exactly
        what needs the sources, and this test's job is to make that dependency explicit.
        """
        tree = find_tree()
        if tree is None:
            run = subprocess.run([sys.executable, str(TOOLS / "abi_contract.py"),
                                  "--tree", str(ROOT / "reference" / "does-not-exist")],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 2, "a missing tree must be an error, not a pass")
            self.skipTest("no rocm-libraries checkout: run setup_reference_tree.sh for the faithful check")
        run = subprocess.run([sys.executable, str(TOOLS / "abi_contract.py"), "--tree", str(tree)],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_the_setup_script_fetches_every_file_the_tree_check_reads(self):
        """The faithful check is only faithful if the slice contains the files it hashes.

        This is the bug it exists to prevent: the recorded headers were *not* in
        `setup_reference_tree.sh`'s list, so `--tree` reported them missing and the check that was
        supposed to be the ground truth proved nothing while still exiting 1 for the wrong reason.
        The list is compared after expanding `$H`, because that is how the script spells
        `projects/hipblaslt`.
        """
        text = SETUP.read_text(encoding="utf-8")
        fetched = {p.replace("$H/", "projects/hipblaslt/") for p in re.findall(r'^\s*"([^"]+)"\s*$', text, re.M)}
        self.assertTrue(fetched, "the path list must be parseable, or this test is vacuous")
        missing = [p for p in snapshot_paths() if p not in fetched]
        self.assertEqual(missing, [],
                         "recorded sources that setup_reference_tree.sh does not fetch: "
                         + ", ".join(missing))

    def test_tree_mode_can_fail(self):
        """A tree whose files are not the ones recorded must be rejected, not tolerated."""
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp)
            for rec in json.loads(SNAPSHOT.read_text(encoding="utf-8"))["provenance"]["files"]:
                if "repository" in rec:
                    continue
                target = tree / rec["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("/* not the pinned file */\n", encoding="utf-8")
            run = subprocess.run([sys.executable, str(TOOLS / "abi_contract.py"), "--tree", str(tree)],
                                 capture_output=True, text=True)
            self.assertEqual(run.returncode, 1, run.stdout)
            self.assertIn("sha256 differs", run.stdout)


if __name__ == "__main__":
    unittest.main()
