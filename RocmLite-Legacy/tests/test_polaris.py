"""The 580's integer engine: executed, gated correctly, and recorded in one place.

Four things are checked here, and each one is a failure mode this edition has already had once:

  * the primitives run and match their references (`tests/packed_int_check.cpp`, on the host);
  * the ledger in `tools/arch_caps.py` names every primitive in the header, so a kernel cannot
    acquire an instruction assumption nothing records;
  * the device guards really exclude gfx803 from the dot instructions -- tested by faking the
    builtin macro, so the check does not depend on having hipcc;
  * two mutations of the shipped header fail the specific check that names what they broke.

The last two are about the other half of the card: `compat/rocmlite/polaris_gemv.hpp` runs the
matvec the wave actually executes (`tests/polaris_gemv_check.cpp`), and the block layout it reads
must be the same 18/34-byte layout the runtime GEMM writes -- asserted against that header's own
structs rather than against a comment.
"""

from __future__ import annotations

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
COMPAT = ROOT / "compat"
RUNTIME = ROOT / "runtime"
HEADER = COMPAT / "rocmlite" / "packed_int.hpp"
SOURCE = HERE / "packed_int_check.cpp"
STUB = HERE / "hip_stub"

sys.path.insert(0, str(ROOT / "tools"))

import arch_caps  # noqa: E402


def compiler() -> str | None:
    return shutil.which("g++") or shutil.which("c++")


def _compile(binary: Path, includes: tuple, extra: tuple = (), source: Path = SOURCE,
             optimize: str = "-O2") -> subprocess.CompletedProcess:
    cmd = [compiler(), "-std=c++17", optimize, "-Wall", "-Wextra", "-Werror",
           *extra, *[f"-I{i}" for i in includes], str(source), "-o", str(binary)]
    return subprocess.run(cmd, capture_output=True, text=True)


class IntegerEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not compiler():
            raise unittest.SkipTest("no host C++ compiler (g++) available")

    def _run(self, include: Path = COMPAT, extra: tuple = ()) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "check"
            build = _compile(binary, (include, COMPAT, RUNTIME), extra)
            self.assertEqual(build.returncode, 0, f"compile failed:\n{build.stderr}")
            return subprocess.run([str(binary)], capture_output=True, text=True,
                                  env={**os.environ, "ROCMLITE_CHECK_NAMES": "1"})

    def test_every_primitive_matches_its_reference(self) -> None:
        run = self._run()
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("PASSED", run.stdout)
        self.assertIn("0 failures", run.stdout)
        names = [l[len("CHECK "):] for l in run.stdout.splitlines() if l.startswith("CHECK ")]
        for needle in ("binary dot over +/-1 bits", "2-bit dot matches", "4-bit dot matches",
                       "int8 quad dot matches", "SAD over four bytes"):
            self.assertTrue(any(n.startswith(needle) for n in names), f"no check for {needle}")

    def test_the_ledger_and_the_header_name_the_same_primitives(self) -> None:
        """A primitive added to the header and not to the ledger is exactly the drift to catch."""
        text = HEADER.read_text(encoding="utf-8")
        declared = set()
        for line in text.splitlines():
            if "ROCMLITE_PI_DEVICE" in line and "(" in line:
                name = line.split("ROCMLITE_PI_DEVICE", 1)[1].strip().split("(", 1)[0].split()[-1]
                if name.startswith("pi_"):
                    declared.add(name)
        self.assertGreaterEqual(len(declared), 12, sorted(declared))
        self.assertEqual(declared, set(arch_caps.INT_PRIMITIVES),
                         "the header and arch_caps.INT_PRIMITIVES disagree")

    def test_the_two_cards_get_different_engines(self) -> None:
        polaris = arch_caps.int_engine("gfx803")
        navi = arch_caps.int_engine("gfx1031")
        # The 580 has no dot: the int8 quad and the int4 octet are VALU arithmetic there.
        self.assertEqual(polaris["pi_dot_i8x4"]["form"], "emulated")
        self.assertEqual(polaris["pi_dot_i8x4"]["products_per_instruction"], 0)
        self.assertEqual(polaris["pi_dot_i4x8"]["form"], "emulated")
        self.assertIn("v_mul_i32_i24", polaris["pi_dot_i8x4"]["instruction"])
        # ... and the popcount dot, which is where it wins, is native on both.
        for engine in (polaris, navi):
            self.assertEqual(engine["pi_binary_dot32"]["form"], "native")
            self.assertEqual(engine["pi_binary_dot32"]["products_per_instruction"], 32)
            self.assertIn("v_bcnt_u32_b32", engine["pi_binary_dot32"]["instruction"])
        # The 6700 XT has the instructions.
        self.assertEqual(navi["pi_dot_i8x4"]["form"], "native")
        self.assertEqual(navi["pi_dot_i8x4"]["products_per_instruction"], 4)
        self.assertEqual(navi["pi_dot_i4x8"]["form"], "native")

    def test_the_dot_guards_exclude_the_580(self) -> None:
        """Fake the builtin macro and check what each arch decides -- no hipcc needed.

        `__has_builtin` is a compiler-level fact: it is true for gfx803 too, which is why the
        headers carry an arch test as well. Defining the intermediate macro directly makes the
        second half of the guard observable on the host.
        """
        cases = (
            # (header, macro to fake, guard to read, extra flags, expected value per arch)
            (RUNTIME / "gguf_gemm.hpp", "RLL_GGUF_BUILTIN_FDOT2", "RLL_GGUF_HAVE_FDOT2",
             (f"-I{STUB}",), {"": 1, "__gfx803__": 0, "__gfx900__": 0, "__gfx1031__": 1}),
            (RUNTIME / "gguf_gemm.hpp", "RLL_GGUF_BUILTIN_SDOT4", "RLL_GGUF_HAVE_SDOT4",
             (f"-I{STUB}",), {"": 1, "__gfx803__": 0, "__gfx900__": 0, "__gfx1031__": 1}),
            (RUNTIME / "non_wmma_fallback.hpp", "RLL_HAVE_AMDGPU_FDOT2", "RLL_HAVE_AMDGPU_FDOT2",
             ("-I" + str(STUB),),
             {"": 1, "__gfx803__": 0, "__gfx900__": 0, "__gfx1031__": 1}),
        )
        for header, fake, guard, extra, expects in cases:
            for arch, want in expects.items():
                with self.subTest(header=header.name, hidden=arch or "unknown part"):
                    with tempfile.TemporaryDirectory() as tmp:
                        src = Path(tmp) / "probe.cpp"
                        # The instruction bodies cannot compile on the host, so the builtins they
                        # call are stubbed out with function-like macros before the include: the
                        # guard value is what is under test, not the body.
                        src.write_text(
                            "#define __builtin_amdgcn_fdot2(a, b, c, d) 0.0f\n"
                            "#define __builtin_amdgcn_sdot4(a, b, c, d) 0\n"
                            f'#include "{header.name}"\n'
                            f"#if {guard} != {want}\n"
                            f'#error "{guard} is not {want} for this target"\n'
                            "#endif\nint main() { return 0; }\n",
                            encoding="utf-8",
                        )
                        cmd = [compiler(), "-std=c++17", "-fsyntax-only", f"-D{fake}=1",
                               *extra, f"-I{header.parent}", f"-I{COMPAT}", f"-I{RUNTIME}"]
                        if arch:
                            cmd.append(f"-D{arch}=1")
                        cmd.append(str(src))
                        run = subprocess.run(cmd, capture_output=True, text=True)
                        self.assertEqual(run.returncode, 0, run.stderr)

    def test_the_int8_builtin_is_the_only_instruction_call(self) -> None:
        text = HEADER.read_text(encoding="utf-8")
        self.assertEqual(text.count("__builtin_amdgcn_sdot4("), 1,
                         "the device instruction must have exactly one call site")
        body = text[text.index("pi_dot_i8x4_best"):]
        self.assertIn("__builtin_amdgcn_sdot4", body[:body.index("}")],
                      "the call must be inside the guarded entry point")
        self.assertNotIn("__builtin_amdgcn_fdot2", text,
                         "gfx803 has no fp16 dot; nothing here may reach for one")

    def test_mutations_of_the_header_are_caught(self) -> None:
        mutations = (
            # (needle, replacement, the check that must fail)
            ("        out[i] = static_cast<signed char>((raw ^ 8) - 8);",
             "        out[i] = static_cast<signed char>(raw);",
             "4-bit"),
            ("    return ~(a ^ b);",
             "    return (a ^ b);",
             "binary dot over +/-1"),
        )
        for needle, replacement, failing in mutations:
            with self.subTest(mutation=needle.strip()[:40]):
                with tempfile.TemporaryDirectory() as tmp:
                    compat = Path(tmp) / "compat"
                    shutil.copytree(COMPAT, compat)
                    target = compat / "rocmlite" / "packed_int.hpp"
                    text = target.read_text(encoding="utf-8")
                    self.assertEqual(text.count(needle), 1, "the mutation site moved")
                    target.write_text(text.replace(needle, replacement), encoding="utf-8")
                    run = self._run(include=compat, extra=("-I", str(ROOT / "tests")))
                    self.assertNotEqual(run.returncode, 0, "the mutant passed")
                    self.assertIn(failing, run.stdout)

    def test_the_580_kernel_parses_on_the_host(self) -> None:
        """Nothing parsed `runtime/non_wmma_fallback.hpp` before this.

        The kernel that runs on the 580 lives inside `#if defined(__HIPCC__)`, so every other test
        in this repository preprocessed it away: a typo there cost a GPU session to find. The stub
        HIP headers now parse it, and `__half2float`/`__align__` are the two names that had to be
        added for it to be possible.
        """
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "parse.cpp"
            src.write_text('#define __HIPCC__ 1\n#include "non_wmma_fallback.hpp"\n'
                           "int main() { return 0; }\n", encoding="utf-8")
            # `-Wno-unknown-pragmas`: `RLL_DOT_UNROLL` is `_Pragma("unroll")`, which the host
            # compiler does not know. That is the stub environment, not the kernel.
            cmd = [compiler(), "-std=c++17", "-fsyntax-only", "-Wall", "-Wextra", "-Werror",
                   "-Wno-unknown-pragmas", f"-I{STUB}", f"-I{COMPAT}", f"-I{RUNTIME}", str(src)]
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)

    def test_the_matvec_and_the_runtime_agree_on_the_block_layout(self) -> None:
        """`piBlockQ4_0` and `rllBlockQ4_0` are the same bytes on disk.

        Two headers describe ggml's formats: the standalone `compat/rocmlite/polaris_gemv.hpp`,
        which is what ships to a machine with no ROCm, and `runtime/gguf_gemm.hpp`, which is what
        the fused-dequant GEMM reads. They were written separately. If they ever disagree by a
        field, the kernel decodes garbage -- and the check is cheap enough to keep.
        """
        probe = r"""
#include <cstddef>
#include "polaris_gemv.hpp"
#include "gguf_gemm.hpp"
static_assert(sizeof(rocmlite::piBlockQ4_0) == sizeof(rocblaslt_nonwmma::rllBlockQ4_0),
              "q4_0 block size differs between the matvec and the runtime");
static_assert(sizeof(rocmlite::piBlockQ8_0) == sizeof(rocblaslt_nonwmma::rllBlockQ8_0),
              "q8_0 block size differs between the matvec and the runtime");
static_assert(offsetof(rocmlite::piBlockQ4_0, qs) == offsetof(rocblaslt_nonwmma::rllBlockQ4_0, qs),
              "the nibble array is not where the runtime puts it");
static_assert(offsetof(rocmlite::piBlockQ8_0, qs) == offsetof(rocblaslt_nonwmma::rllBlockQ8_0, qs),
              "the byte array is not where the runtime puts it");
static_assert(rocmlite::PG_QK == rocblaslt_nonwmma::RLL_QK4_0,
              "the two headers quantise into blocks of different sizes");
int main() { return 0; }
"""
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "layout.cpp"
            src.write_text(probe, encoding="utf-8")
            cmd = [compiler(), "-std=c++17", "-fsyntax-only", f"-I{COMPAT / 'rocmlite'}",
                   f"-I{RUNTIME}", str(src)]
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)

    def test_the_tile_reads_the_activation_once_per_block(self) -> None:
        """The eight-row tile exists to reuse one activation read across eight rows.

        That is a property of the source and not of its output: a tile that re-read the activation
        inside the row loop computes *exactly* the same floats, so no numerical check -- here or in
        `tests/polaris_tile_check.cpp` -- can see the difference. So this reads the two lane
        functions and requires the read to be bound to a local before the row loop, then performs
        the mutation that breaks it and requires the same reading to notice.
        """
        code = "\n".join(line for line in
                         (COMPAT / "rocmlite" / "polaris_tile.hpp").read_text(encoding="utf-8")
                         .splitlines() if not line.strip().startswith("//"))
        self.assertEqual(code.count("act[b]"), 2,
                         "each lane function must read the activation block exactly once")

        def placement(text: str) -> dict:
            """For each lane function: (read before the row loop, read inside it)."""
            found = {}
            for fn in ("piGemmTileLaneQ4_0", "piGemmTileLaneI4_32"):
                body = text[text.index(fn):]
                body = body[:body.index("\n}")]
                head, _, tail = body.partition("for(int r = 0; r < PG_ROWS; ++r)")
                found[fn] = ("act[b]" in head, "act[b]" in tail)
            return found

        good = placement(code)
        for fn, (before, inside) in good.items():
            self.assertTrue(before, f"{fn} does not bind the activation before the row loop")
            self.assertFalse(inside, f"{fn} re-reads the activation inside the row loop")

        # The mutation: drop the local binding and read through the index in the loop. Same
        # numbers, same instruction count per row -- which is exactly the bug this guards.
        mutated = code.replace("const piBlockQ8_0 a  = act[b];", "")
        mutated = mutated.replace(", a));", ", act[b]));")
        self.assertEqual(mutated.count("act[b]"), 2, "the mutation should leave the same read count")
        for fn, (before, inside) in placement(mutated).items():
            self.assertFalse(before, f"the mutation moved {fn}'s read into the loop")
            self.assertTrue(inside, f"the mutation did not put {fn}'s read inside the loop")

    def test_every_reduction_step_is_separated_by_a_barrier(self) -> None:
        """A missing barrier is the one bug the host model cannot see.

        `tests/polaris_lds_check.cpp` runs the tree lane by lane, and sequencing IS the barrier
        there -- so a kernel that forgot one would model perfectly and race on the device. What
        can be checked from here is that the barrier is where it has to be: before each halving,
        and once after the last one before the total is read. Removing one is the mutation at the
        end, and the same reading must fail.
        """
        code = "\n".join(line for line in
                         (COMPAT / "rocmlite" / "polaris_gemv.hpp").read_text(encoding="utf-8")
                         .splitlines() if not line.strip().startswith("//"))

        def barriers_before_each_step(text: str) -> dict:
            out = {}
            for fn in ("piWaveReduceLds(", "piWaveReduceLdsU("):
                body = text[text.index("\n" + fn) if "\n" + fn in text else text.index(fn):]
                body = body[:body.index("\n}")]
                out[fn] = body.count("ROCMLITE_PG_BARRIER()")
            return out

        good = barriers_before_each_step(code)
        for fn, count in good.items():
            self.assertEqual(count, 2, f"{fn} must have a barrier in the loop and one before the read")

        # The barrier is a barrier on the device, and nothing at all on the host.
        self.assertIn("#define ROCMLITE_PG_BARRIER() __syncthreads()", code)
        self.assertIn("#define ROCMLITE_PG_BARRIER() ((void)0)", code)

        # ...and each barrier sits before its step, not after it: the split is the assertion.
        for fn in ("piWaveReduceLds(", "piWaveReduceLdsU("):
            body = code[code.find(fn):]
            body = body[:body.index("\n}")]
            loop = body[body.index("for(int k = 0; k < PG_REDUCE_STEPS"):]
            step = loop.index("piWaveReduceStep")
            self.assertLess(loop.index("ROCMLITE_PG_BARRIER()"), step,
                            f"{fn} runs its step before the barrier")

        # The mutation: dropping the in-loop barrier leaves one occurrence, and the check fails.
        mutated = code.replace("        ROCMLITE_PG_BARRIER();               // the previous halving's writes are visible\n", "")
        self.assertLess(barriers_before_each_step(mutated)["piWaveReduceLds("], 2,
                        "the mutation did not remove a barrier")

    def test_the_doc_names_the_matvec_entry_points(self) -> None:
        """The page that describes the 580's kernels names the functions that exist."""
        text = (ROOT / "docs" / "polaris-int.md").read_text(encoding="utf-8")
        for name in ("piGemvRowQ4_0", "piRepackQ4_0ToI4_32", "piSadRowQ8", "piQuantiseRowQ8_0",
                     "piGemmTileQ4_0", "piWaveReduceWave", "piLdsConflictDegree"):
            self.assertIn(name, text, f"docs/polaris-int.md does not mention {name}")

    def test_the_portable_shim_covers_every_builtin_the_headers_use(self) -> None:
        """The Windows claim is only as good as this: every GCC/Clang builtin the headers use is
        mapped by `compat/rocmlite/portable.hpp`.

        Nobody here has an MSVC. What *can* be checked is the thing that would silently break a
        Windows build months from now -- a fourth `__builtin_*` appearing in a header that the shim
        has never heard of. That is a source property, so it is checked by reading the sources, and
        the synthetic case at the end proves the reading can fail.
        """
        shim = (COMPAT / "rocmlite" / "portable.hpp").read_text(encoding="utf-8")
        used = set()
        for root in (COMPAT, RUNTIME):
            for path in sorted(root.rglob("*.hpp")):
                text = "\n".join(line for line in path.read_text(encoding="utf-8").splitlines()
                                 if not line.strip().startswith("//"))
                used.update(re.findall(r"__builtin_([a-z0-9_]+)\s*\(", text))
        # The device builtins are the compiler's business, not the shim's: they only exist under
        # hipcc, on the branch that never sees a host compiler.
        host_builtins = {name for name in used if not name.startswith("amdgcn")}
        self.assertIn("memcpy", host_builtins)
        missing = sorted(name for name in host_builtins if f"__builtin_{name}" not in shim)
        self.assertEqual(missing, [], f"portable.hpp does not map these: {missing}")

        # ...and the reading can fail: a name the shim does not have must be reported.
        synthetic = "__builtin_clz(x); __builtin_memcpy(&a, &b, 4);"
        found = set(re.findall(r"__builtin_([a-z0-9_]+)\s*\(", synthetic))
        self.assertTrue([n for n in found if f"__builtin_{n}" not in shim],
                        "the shim check cannot fail, which makes it worthless")

        # Every header that uses a builtin must reach the shim, or the mapping is dead code.
        for path in sorted(COMPAT.rglob("*.hpp")):
            text = "\n".join(line for line in path.read_text(encoding="utf-8").splitlines()
                             if not line.strip().startswith("//"))
            uses = [n for n in re.findall(r"__builtin_([a-z0-9_]+)\s*\(", text)
                    if not n.startswith("amdgcn")]
            if not uses:
                continue
            maps_itself = all(f"#define __builtin_{n}" in text for n in uses)
            self.assertTrue("portable.hpp" in text or path.name == "portable.hpp"
                            or '#include "polaris_gemv.hpp"' in text or maps_itself,
                            f"{path.name} uses {sorted(set(uses))} and neither includes "
                            "portable.hpp nor maps them")

    def test_the_readme_counts_match_the_suites(self) -> None:
        """The README quotes check counts. A quote that drifts is a lie that reads as diligence.

        The counts are the ones printed by the check programs, which the test run already executes;
        here they are compared against what the README claims, so bumping a suite means bumping the
        sentence that advertises it.
        """
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for suite, count in (("packed_int_check", 45), ("polaris_gemv_check", 211),
                             ("polaris_tile_check", 1280), ("polaris_lds_check", 271),
                             ("kv_lru_check", 77)):
            self.assertRegex(readme, rf"{count} checks",
                             f"README.md never claims the {suite} count ({count})")

        # ...and the total. This is deliberately a chore: adding a test means editing the sentence
        # that advertises the suite, because a README that quotes a stale count reads as diligence
        # while being wrong.
        self.assertIn(str(self.offline_test_count()), readme,
                      "README.md does not quote the offline test count")
        for card in ("RX 6700 XT", "RX 580", "Linux", "Windows"):
            self.assertIn(card, readme, f"README.md does not name {card}")

    @staticmethod
    def offline_test_count() -> int:
        """The number of tests in this directory, counted rather than remembered."""
        import unittest as _unittest
        suite = _unittest.defaultTestLoader.discover(str(HERE), top_level_dir=str(HERE))
        return suite.countTestCases()

    def test_the_6700_xt_page_agrees_with_the_ledger(self) -> None:
        """The other card's page must not drift from the ledger either.

        `docs/navi22.md` describes what the 6700 XT has and what the same primitives compile to
        there. Four things are checked: every native form the ledger claims for gfx1031 is named on
        the page, the page does not claim bf16 (this part has no bf16 dot -- that is Dot9, later),
        the page points at the wave32 matvec that now exists instead of calling it absent, and the
        header it points at is really there.
        """
        page = (ROOT / "docs" / "navi22.md").read_text(encoding="utf-8")
        # The instruction names, not the prose around them: a page may phrase the form however it
        # likes, but it cannot omit the instruction the ledger says gfx1031 has.
        instructions = set()
        for entry in arch_caps.INT_PRIMITIVES.values():
            if entry.get("cap") and entry.get("native"):
                form, _ = entry["native"]
                instructions.update(re.findall(r"v_[a-z0-9_]+", form))
        self.assertTrue(instructions, "the ledger claims no native form for gfx1031")
        for instruction in sorted(instructions):
            self.assertIn(instruction, page,
                          f"docs/navi22.md does not name {instruction}, which gfx1031 has")

        self.assertIn("absent", page)                     # the things it does not have
        self.assertIn("bf16", page)
        self.assertIn("Dot9", page, "the bf16 dot is attributed to the wrong feature")
        # The page used to say a wave32 matvec was absent. It is not any more, so the page has to
        # name the file and the rung, and the file has to exist -- a page that promises a header
        # nobody can find is worse than one that admits the gap.
        self.assertIn("navi_gemv.hpp", page, "the page must name the wave32 matvec's file")
        self.assertIn("wave32 matvec", page, "the page must say the wave32 matvec exists")
        self.assertNotIn("wave32 matvec** is not written", page)
        self.assertTrue((ROOT / "compat" / "rocmlite" / "navi_gemv.hpp").is_file(),
                        "docs/navi22.md points at compat/rocmlite/navi_gemv.hpp, which is missing")
        self.assertIn("v_dot8_i32_i4", page, "the int4 rung's instruction must be named")
        self.assertIn("piNavBlockErrorBoundI4", page,
                      "the int4 rung's error bound must be stated, not implied")

        # ...and the 580 page points at this one, so the pair is navigable.
        polaris = (ROOT / "docs" / "polaris-int.md").read_text(encoding="utf-8")
        self.assertIn("navi22.md", polaris)

    def test_the_readme_row_does_not_contradict_the_page(self) -> None:
        """The README summarises this page, so its summary has to be true of it.

        This is a defect that had already happened: the row went on saying the page listed
        "a wave32 matvec" as deliberately absent after the file was written and checked, and a
        reader quoting the README (there was one) drew exactly the wrong conclusion about the
        repository. Rather than ban a phrase, every item the row calls "deliberately not" must be
        something the page's own "What is not" section actually says.
        """
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        rows = [l for l in readme.splitlines() if l.startswith("| `docs/navi22.md`")]
        self.assertEqual(len(rows), 1, "README.md must have exactly one row for docs/navi22.md")
        found = re.search(r"deliberately not \(([^)]+)\)", rows[0])
        self.assertIsNotNone(found, "the row must keep naming what this card deliberately lacks")
        page = (ROOT / "docs" / "navi22.md").read_text(encoding="utf-8")
        absence = page.split("## What is not", 1)[1].split("## What would make", 1)[0].lower()
        for item in (i.strip().lower() for i in found.group(1).split(",")):
            self.assertIn(item, absence,
                          f"README.md says docs/navi22.md deliberately lacks {item!r}, but the "
                          "page's 'What is not' section does not say that")

    def test_the_doc_names_every_primitive(self) -> None:
        doc = (ROOT / "docs" / "polaris-int.md").read_text(encoding="utf-8")
        for name in arch_caps.INT_PRIMITIVES:
            if name == "pi_popcount32":
                continue      # mentioned as the substrate, not as a primitive
            self.assertIn(name, doc, f"docs/polaris-int.md does not mention {name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
