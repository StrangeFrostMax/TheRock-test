"""Gate 0's PCIe-atomics section, and the three documents that have to agree with it.

The claim that produced this section came from outside the repository and was checked rather than
believed: `gfx803` is refused by `amdkfd` on a platform that does not route PCIe atomics, so a 580
on such a machine never reaches `rocminfo`, and gate 0 used to report that as "not present" -- true
and useless. The kernel source is specific about it (`kfd_device.c`, the legacy branch, and
`no_atomic_fw_version`, the firmware escape Polaris never gets), and the topology flags are
specific too: `NO_ATOMICS_32_BIT` is `1<<2`, not the `0x200` an outside summary had.

So the tests here are of two kinds:

  * **the decoder is executed**, not grepped. It is pulled out of the script by name and run over
    the flag values that matter, because a check whose branch never runs proves nothing -- and this
    one runs on every machine, with or without a GPU;
  * **the documentation is pinned to it**, which is the rule this repository keeps being bitten by:
    `docs/spec-audit.md` described a `gate0_environment.py` that has never existed and an atomics
    report that was not there. A page that describes a check the tree does not have is the same
    defect as code that has no page.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GATE0 = ROOT / "verify" / "gate0_environment.sh"
SPEC_AUDIT = ROOT / "docs" / "spec-audit.md"
GCN4 = ROOT / "docs" / "gcn4.md"

BASH = shutil.which("bash")


def decode(*values: str) -> dict[str, str]:
    """Run the script's own `decode_iolink_flags` over each value, in a fresh bash."""
    script = (
        'source <(sed -n "/^decode_iolink_flags()/,/^}/p" ' + str(GATE0) + ')\n'
        + "".join(f'printf "%s|%s\\n" "{v}" "$(decode_iolink_flags {v})"\n' for v in values)
    )
    run = subprocess.run([BASH, "-c", script], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    out = {}
    for line in run.stdout.splitlines():
        value, _, names = line.partition("|")
        out[value] = names.strip()
    return out


class Gate0AtomicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert BASH, "bash is required for gate 0"
        cls.script = GATE0.read_text(encoding="utf-8")

    def test_the_decoder_uses_the_kernel_s_own_bits(self) -> None:
        """`kfd_crat.h`: ENABLED 0x1, NON_COHERENT 0x2, NO_ATOMICS_32 0x4, NO_ATOMICS_64 0x8,
        NO_PEER_TO_PEER_DMA 0x10."""
        got = decode("0x0", "0x1", "0x4", "0x8", "0xc", "0x10", "0x11")
        self.assertIn("no known bit", got["0x0"])
        self.assertEqual(got["0x1"], "ENABLED")
        self.assertEqual(got["0x4"], "NO_ATOMICS_32")
        self.assertEqual(got["0x8"], "NO_ATOMICS_64")
        self.assertEqual(got["0xc"], "NO_ATOMICS_32 NO_ATOMICS_64")
        self.assertEqual(got["0x10"], "NO_PEER_TO_PEER_DMA")
        self.assertEqual(got["0x11"], "ENABLED NO_PEER_TO_PEER_DMA")

    def test_the_bits_an_outside_summary_claimed_are_not_used(self) -> None:
        """0x200/0x400 are in CRAT_IOLINK_FLAGS_RESERVED_MASK; decoding them must find nothing."""
        got = decode("0x200", "0x400")
        self.assertIn("no known bit", got["0x200"])
        self.assertIn("no known bit", got["0x400"])

    def test_the_section_precedes_the_device_list(self) -> None:
        """The diagnosis is only useful if it is computed before the symptom is reported."""
        atomics = self.script.index("== pcie atomics ==")
        devices = self.script.index("== devices ==")
        self.assertLess(atomics, devices)
        self.assertIn("atomics_blocked=1", self.script)
        # ...and the device section uses it, rather than merely tolerating it.
        self.assertIn("refused before us", self.script)

    def test_it_looks_in_the_three_places_that_can_answer(self) -> None:
        for needle, why in (
            ("rejects atomics", "the kernel message is the authority"),
            ("io_links", "the topology flags answer without root"),
            ("DevCap2", "lspci shows what the hierarchy advertises"),
            ("AtomicOpsCtl", "the requester-enable field"),
            ("journalctl -k", "the log, on a system with the journal"),
        ):
            with self.subTest(needle=needle, why=why):
                self.assertIn(needle, self.script)

    def test_the_script_is_valid_bash_and_survives_a_machine_with_no_gpu(self) -> None:
        self.assertEqual(subprocess.run([BASH, "-n", str(GATE0)]).returncode, 0)
        run = subprocess.run([BASH, str(GATE0)], capture_output=True, text=True, cwd=ROOT)
        self.assertIn("== pcie atomics ==", run.stdout)
        # On a machine with no kfd and no lspci the section must degrade to INFO, not crash.
        section = run.stdout.split("== pcie atomics ==", 1)[1].split("== devices ==", 1)[0]
        self.assertTrue(section.strip(), "the atomics section printed nothing")
        self.assertNotIn("command not found", run.stderr)

    def test_the_documents_agree_with_the_script(self) -> None:
        spec = SPEC_AUDIT.read_text(encoding="utf-8")
        self.assertIn("verify/gate0_environment.sh", spec)
        self.assertNotIn("gate0_environment.py", spec,
                         "spec-audit still names a script that does not exist")
        self.assertIn("rejects atomics", spec)

        gcn4 = GCN4.read_text(encoding="utf-8")
        for needle, why in (
            ("kfd_device.c", "the refusal is in the driver, and the page cites the file"),
            ("kfd_crat.h", "the flag bits come from the header"),
            ("no_atomic_fw_version", "the firmware escape Polaris never gets"),
            ("0x4", "NO_ATOMICS_32_BIT"),
            ("0x8", "NO_ATOMICS_64_BIT"),
        ):
            with self.subTest(needle=needle, why=why):
                self.assertIn(needle, gcn4)

    def test_a_script_that_drops_the_flags_is_caught(self) -> None:
        """The mutation: point the decoder at the wrong bits and the executed check must disagree."""
        mutated = self.script.replace("(( f & 0x04 ))", "(( f & 0x200 ))", 1)
        self.assertNotEqual(mutated, self.script, "the mutation target moved; update this test")
        with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as handle:
            handle.write(mutated)
            tmp = Path(handle.name)
        try:
            run = subprocess.run(
                [BASH, "-c", f'source <(sed -n "/^decode_iolink_flags()/,/^}}/p" {tmp}); '
                             'decode_iolink_flags 0x4'],
                capture_output=True, text=True)
            self.assertNotIn("NO_ATOMICS_32", run.stdout,
                             "a decoder reading 0x200 for 32-bit atomics would pass a broken check")
        finally:
            tmp.unlink()
            Path(str(tmp) + "d").unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
