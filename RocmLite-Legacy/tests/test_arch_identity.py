"""Arch identity: how a device says what it is, and how we must not identify it.

Taken from AMD-Ecosystem/moat (`references/platform-limits.md`, "Device queries and counters"), which
found this twice in the field:

  * HIP's `compute capability` is NOT a hardware identity on AMD -- it is an NVIDIA-shaped number
    that collides. gfx900, gfx906, gfx908 and gfx90a all report 9.0. Selecting a kernel table by
    major.minor therefore hands gfx900 code to a gfx906 in a fat binary, and the failure is
    "device kernel image is invalid", not a clear error at the dispatch point. Three of the four
    architectures this project targets -- gfx900, gfx906, gfx90c -- are exactly those 9.0 parts.
  * `hipDeviceProp_t::gcnArchName` carries feature suffixes (`gfx90a:sramecc+:xnack-`), so a table
    keyed on the bare name misses every real device that has the features enabled.

The runtime already prefix-matches `gcnArchName`, so it never had the first bug. The Python tools
keyed on exact strings, so they had the second one: `--target gfx1031` worked and
`--target gfx1031:sramecc+` said "not modelled". These tests pin both halves.
"""

from __future__ import annotations

import ast
import pathlib
import re
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import arch_caps  # noqa: E402


def _strip_cxx_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


class Normalisation(unittest.TestCase):
    def test_feature_suffix_is_stripped(self) -> None:
        for raw, want in [
            ("gfx90a:sramecc+:xnack-", "gfx90a"),
            ("gfx906:sramecc+:xnack-", "gfx906"),
            ("gfx1031", "gfx1031"),
            ("  GFX1031  ", "gfx1031"),
            ("gfx1031:", "gfx1031"),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(arch_caps.normalise_arch(raw), want)

    def test_non_targets_are_not_normalised_into_a_target(self) -> None:
        for raw in ("", None, "gfx", "gfxXX", "sm_90", "gfx9-generic", "hip:gfx1031"):
            with self.subTest(raw=raw):
                self.assertIsNone(arch_caps.normalise_arch(raw))


class TableKeys(unittest.TestCase):
    def test_every_modelled_target_is_already_normalised(self) -> None:
        for key in arch_caps.CAPS:
            with self.subTest(key=key):
                self.assertEqual(arch_caps.normalise_arch(key), key,
                                 "a suffixed or upper-case key would never match a device")

    def test_suffixed_lookup_equals_plain_lookup(self) -> None:
        for gfx in arch_caps.CAPS:
            suffixed = gfx + ":sramecc+:xnack-"
            with self.subTest(gfx=gfx):
                self.assertIs(arch_caps.lookup(suffixed), arch_caps.CAPS[gfx])
                for fn in (arch_caps.int8_strategy, arch_caps.matmul_strategy):
                    self.assertEqual(fn(suffixed), fn(gfx))

    def test_bytecode_strategy_normalises_both_ends(self) -> None:
        plain = arch_caps.bytecode_strategy("gfx1030", "gfx1031")
        self.assertEqual(arch_caps.bytecode_strategy("gfx1030:sramecc+", "gfx1031:xnack-"), plain)


class NotKeyedOnComputeCapability(unittest.TestCase):
    """The 9.0 collision: three of our four GCN targets are indistinguishable by CC."""

    COLLIDING = ("gfx900", "gfx906", "gfx90c")

    def test_colliding_targets_still_get_different_answers(self) -> None:
        verdicts = {gfx: arch_caps.int8_strategy(gfx)["verdict"] for gfx in self.COLLIDING}
        self.assertEqual(len(set(verdicts.values())), 2, verdicts)
        self.assertNotEqual(verdicts["gfx900"], verdicts["gfx906"],
                            "gfx906 has v_dot4 and gfx900 does not; a CC-keyed table cannot see that")

    def test_a_target_the_table_does_not_know_is_an_error_not_a_guess(self) -> None:
        for gfx in ("gfx1201", "gfx1151"):
            with self.subTest(gfx=gfx):
                v = arch_caps.int8_strategy(gfx)
                self.assertEqual(v["verdict"], "unknown target")
                self.assertIn("gfx1031", v["known"])
                with self.assertRaises(KeyError):
                    arch_caps.report(gfx)

    def test_no_source_identifies_a_device_by_major_or_minor(self) -> None:
        """A device property is read by name, never by NVIDIA's colliding CC number.

        C++ is matched on comment-stripped text; Python through the AST, so that prose about
        "major.minor ISA" in a docstring does not count as a use.
        """
        offenders: list[str] = []
        cxx = re.compile(r"(\.major\b|->major\b|\.minor\b|->minor\b|ComputeCapability|"
                         r"hipDeviceAttributeComputeCapability)")
        for path in sorted(list((ROOT / "runtime").glob("*.cpp"))
                           + list((ROOT / "runtime").glob("*.hpp"))
                           + list((ROOT / "compat").rglob("*.hpp"))):
            for lineno, line in enumerate(_strip_cxx_comments(path.read_text()).splitlines(), 1):
                if cxx.search(line):
                    offenders.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
        for path in sorted((ROOT / "tools").glob("*.py")):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in ("major", "minor"):
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}: .{node.attr}")
        self.assertEqual(offenders, [], "device identity must come from gcnArchName, not CC")

    def test_the_dispatcher_reads_gcnarchname(self) -> None:
        text = (ROOT / "runtime" / "non_wmma_dispatch.cpp").read_text()
        self.assertIn("gcnArchName", text)
        self.assertIn("classifyArch(", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
