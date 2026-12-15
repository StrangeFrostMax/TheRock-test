"""The wave-size table: one authority, checked against the other, and a mutation to prove it.

`rllConvWaveFromArch` is the function that decides whether a target gets a wave64 or a wave32
convolution tile. It parses the device's `gcnArchName` string, and its first version got it wrong:
`gfx803` was read as major "80", so Polaris -- the target this project exists for -- came out as
*unknown* and every convolution launch on it was refused with a clean `false`. Nothing crashed;
nothing was computed.

Two things are tested here, and the second is the point:

1. The parser agrees with `tools/arch_caps.py`, which is the project's authoritative per-target
   model -- for every modelled target, with and without the `:sramecc+`/`:xnack-` decorations the
   runtime hands out. A hand-written list inside the C++ test would not have caught the original
   bug, because it would have been written from the same reading of the names.

2. The old implementation, spliced back into a copy of the header, *fails* this comparison. That is
   what makes the first half evidence rather than a tautology: the check demonstrably distinguishes
   the fixed code from the code that shipped.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COMPAT = ROOT / "compat"
CONV = COMPAT / "rocmlite" / "conv.hpp"

sys.path.insert(0, str(ROOT / "tools"))

import arch_caps  # noqa: E402


def compiler() -> str | None:
    return shutil.which("g++") or shutil.which("c++")


def build(include_dir: Path, workdir: Path) -> Path:
    binary = workdir / "wave_table"
    cmd = [compiler(), "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
           f"-I{include_dir}", str(HERE / "wave_table_check.cpp"), "-o", str(binary)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return binary


def parse(binary: Path, names: list[str]) -> dict[str, int]:
    run = subprocess.run([str(binary), *names], check=True, capture_output=True, text=True)
    out: dict[str, int] = {}
    for line in run.stdout.splitlines():
        name, _, wave = line.partition(" ")
        out[name] = int(wave)
    return out


#: The body that shipped. `(buf[3] - '0') * 10 + (buf[4] - '0')` reads "803" as 80, so the major
#: test never matches a gfx8xx or gfx9xx name and every launch on Polaris is refused.
OLD_PARSER = """    const int major = (buf[3] - '0') * 10 + (buf[4] - '0');
    if(major == 8 || major == 9)
        return 64;
    if(major >= 10 && major <= 12)
        return 32;
    return 0;"""


class WaveTableTests(unittest.TestCase):
    def setUp(self):
        if not compiler():
            self.skipTest("no host C++ compiler (g++) available")
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_every_modelled_target_agrees_with_the_capability_model(self):
        """gfx803 -> 64, gfx1031 -> 32, and so on, for every arch `arch_caps` models."""
        binary = build(COMPAT, self.work)
        names = sorted(arch_caps.CAPS)
        got = parse(binary, names)
        for gfx in names:
            expected = int(arch_caps.CAPS[gfx].wave)
            self.assertEqual(
                got[gfx], expected,
                f"{gfx}: the parser says wave{got[gfx]}, the capability model says wave{expected}",
            )

    def test_decorated_names_still_classify(self):
        """`gcnArchName` comes with suffixes; the parser strips them before reading the digits.

        This is not cosmetic: comparing the decorated name directly is a defect the project has hit
        before (`docs/gcn4.md`, the gcnArchName suffix strip).
        """
        binary = build(COMPAT, self.work)
        names = ["gfx1031:sramecc+", "gfx90a:xnack-", "gfx803:sramecc-", "gfx1100:xnack-"]
        got = parse(binary, names)
        self.assertEqual(got["gfx1031:sramecc+"], 32)
        self.assertEqual(got["gfx90a:xnack-"], 64)
        self.assertEqual(got["gfx803:sramecc-"], 64)
        self.assertEqual(got["gfx1100:xnack-"], 32)

    def test_unknown_names_are_refused_not_guessed(self):
        """0 means "do not launch", which is the only safe answer for a part nobody modelled."""
        binary = build(COMPAT, self.work)
        names = ["gfx9999", "gfx", "", "nonsense", "gfx0", "gfx99"]
        got = parse(binary, names)
        for name in names:
            self.assertEqual(got[name], 0, f"{name!r} must be unknown, not guessed")

    def test_the_check_catches_the_implementation_that_shipped(self):
        """Mutation: put the old body back and the comparison above must fail.

        Without this, the agreement test could be passing because both sides are derived from the
        same reading of the names. With it, the test is shown to distinguish the two versions of the
        function rather than merely to run.
        """
        text = CONV.read_text()
        fixed_start = text.index("    // The length is part of the name")
        fixed_end = text.index("    return 0;\n}", fixed_start) + len("    return 0;")
        mutant = text[:fixed_start] + OLD_PARSER + text[fixed_end:]

        compat_mut = self.work / "compat" / "rocmlite"
        compat_mut.mkdir(parents=True)
        (compat_mut / "conv.hpp").write_text(mutant)
        shutil.copy2(COMPAT / "rocmlite" / "numeric.hpp", compat_mut / "numeric.hpp")
        # the shim every header reaches for: `numeric.hpp` includes it, so a copy of one header
        # outside its directory needs a copy of this too
        shutil.copy2(COMPAT / "rocmlite" / "portable.hpp", compat_mut / "portable.hpp")

        binary = build(self.work / "compat", self.work)
        got = parse(binary, ["gfx803", "gfx900", "gfx906", "gfx90c", "gfx1031"])
        self.assertEqual(got["gfx1031"], 32, "the mutant must still classify RDNA2 correctly; "
                                            "otherwise the mutation is not the one that shipped")
        for gcn in ("gfx803", "gfx900", "gfx906", "gfx90c"):
            self.assertEqual(
                got[gcn], 0,
                f"the pre-fix parser should misclassify {gcn} as unknown -- if it does not, this "
                "mutation no longer reproduces the shipped bug and the test above proves less",
            )
        # And the comparison in that test would fail, which is the whole point.
        self.assertNotEqual(got["gfx803"], int(arch_caps.CAPS["gfx803"].wave))


if __name__ == "__main__":
    unittest.main(verbosity=2)
