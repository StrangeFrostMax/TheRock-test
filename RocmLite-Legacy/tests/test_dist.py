"""End-to-end test of the shipped distribution.

This is the only test that exercises the artifact a user actually receives: the bundle in
`dist/`. It applies the bundle into a scratch directory exactly as a user would, then
checks the result against the recorded final manifest and against markers that prove the
patches really took effect. If this passes, "copy the files, patch them, get a new code
base" is a demonstrated fact rather than a claim.

Skipped if the distribution has not been built (`python3 tools/make_dist.py --slice ...`).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile  # noqa: F401  (kept for parity with the other tests' imports)
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIST = ROOT / "dist"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_manifest(root: Path, manifest: Path) -> list:
    """Return the manifest lines that do not verify."""
    bad = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        target = root / rel
        if not target.is_file() or sha256(target) != digest:
            bad.append(rel)
    return bad


class DistBundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (DIST / "rocmlite.patch").is_file():
            raise unittest.SkipTest("dist/ not built: run tools/make_dist.py --slice <pristine>")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dest = Path(cls.tmp.name) / "base"
        cls.result = subprocess.run(
            ["bash", str(DIST / "build_rocmlite.sh"), str(cls.dest)],
            capture_output=True, text=True,
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def test_bundle_builds(self):
        self.assertEqual(self.result.returncode, 0, self.result.stdout + self.result.stderr)
        self.assertIn("RocmLite code base ready", self.result.stdout)

    def test_payload_is_the_pristine_pin(self):
        self.assertEqual(check_manifest(DIST / "payload", DIST / "MANIFEST.payload.sha256"), [])

    def test_result_matches_the_recorded_final_manifest(self):
        bad = check_manifest(self.dest, DIST / "MANIFEST.final.sha256")
        self.assertEqual(bad, [], f"{len(bad)} files do not match MANIFEST.final.sha256")

    def test_the_bundle_hashes_itself(self):
        """Every file the bundle ships has a hash, including the headers.

        `MANIFEST.final.sha256` covers the SDK tree the patch produces. The headers this bundle
        hands to a user -- `rocmlite/compat/`, `rocmlite/runtime/`, the tools and the docs -- were
        in no manifest at all, so the one claim a user could not check was that the C++ they were
        about to compile is the C++ that was tested. `MANIFEST.bundle.sha256` closes that, and this
        test verifies it the way a user would, from the bundle root.
        """
        manifest = DIST / "MANIFEST.bundle.sha256"
        self.assertTrue(manifest.exists(), "MANIFEST.bundle.sha256 is missing")
        listed = {}
        for line in manifest.read_text(encoding="utf-8").splitlines():
            digest, rel = line.split("  ", 1)
            listed[rel] = digest
        for path in (DIST / "rocmlite" / "compat" / "rocmlite").glob("*.hpp"):
            rel = path.relative_to(DIST).as_posix()
            self.assertIn(rel, listed, f"{rel} is shipped and not hashed")
            self.assertEqual(listed[rel], sha256(path), f"{rel} does not match its hash")
        self.assertIn("rocmlite/docs/polaris-int.md", listed)
        self.assertIn("rocmlite/compat/rocmlite/polaris_gemv.hpp", listed)
        self.assertNotIn("MANIFEST.bundle.sha256", listed, "a manifest cannot hash itself")
        self.assertIn("rocmlite/compat/rocmlite/packed_int.hpp", listed)

    def test_patches_took_effect(self):
        arch = self.dest / "projects/hipblaslt/tensilelite/tensilelite/Common/Architectures.py"
        text = arch.read_text(encoding="utf-8")
        self.assertIn("gfx1031", text)
        self.assertIn("10, 3, 1", text, "ISA 10.3.1 registration missing")

        mat = self.dest / "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/rocblaslt_mat.cpp"
        self.assertIn("ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA", mat.read_text(encoding="utf-8"))

        host = self.dest / "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/tensile_host.cpp"
        self.assertIn("gfx1031", host.read_text(encoding="utf-8"), "lazy loading branch missing")

        runtime = self.dest / "projects/hipblaslt/library/src/amd_detail/rocblaslt/src"
        for name in ("non_wmma_fallback.hpp", "non_wmma_dispatch.hpp", "non_wmma_dispatch.cpp",
                     "dot_scalar.hpp"):
            self.assertTrue((runtime / name).is_file(), f"{name} was not added")

    def test_the_conv_launcher_travels_with_the_bundle_but_stays_out_of_hipblaslt(self):
        """`conv_launch.cpp` has no caller inside hipBLASLt -- it is a GEMM library.

        Shipping it into `target_sources` would compile a translation unit nothing calls, which is
        the kind of "wired up" claim this repository refuses. It travels in `rocmlite/runtime/` and
        is compiled by whatever owns the convolution (and by `verify/gate2_conv.sh`); this test
        pins both halves of that decision so it cannot drift silently.
        """
        shipped = ROOT / "dist" / "rocmlite" / "runtime"
        for name in ("conv_launch.hpp", "conv_launch.cpp"):
            self.assertTrue((shipped / name).is_file(), f"{name} missing from the bundle")
        runtime = self.dest / "projects/hipblaslt/library/src/amd_detail/rocblaslt/src"
        self.assertFalse((runtime / "conv_launch.cpp").exists(),
                         "the conv launcher must not be compiled into the hipBLASLt library")

    def test_logic_libraries_land_where_tensile_looks(self):
        base = self.dest / "projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full"
        docs = sorted(base.rglob("*_RocmLite.yaml"))
        # 24 navi22 + 24 vega20 + 16 vega10 + 8 r9nano: the two dot4 targets also carry an int8
        # variant, four transposes each.
        self.assertEqual(len(docs), 72, "expected 24 navi22 + 24 vega20 + 16 vega10 + 8 r9nano")
        schedules = sorted({p.relative_to(base).parts[0] for p in docs})
        self.assertEqual(schedules, ["navi22", "r9nano", "vega10", "vega20"])
        # asm_full/<schedule>/<N>CU/<LibraryType>/, matching the shipped seed layout
        for p in docs:
            parts = p.relative_to(base).parts
            self.assertEqual(len(parts), 4, p)
            self.assertRegex(parts[1], r"^\d+CU$")
            self.assertEqual(parts[2], "Equality")

    def test_metadata_and_tools_travel_with_the_base(self):
        meta = json.loads((self.dest / "rocmlite/rocmlite.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["edition"], "RocmLite")
        self.assertEqual(meta["logic_documents"], 72)
        self.assertFalse(meta["environment"]["compiled"])
        self.assertFalse(meta["environment"]["ran_on_gpu"])
        self.assertEqual(set(meta["targets"]), {"gfx1031", "gfx906", "gfx900", "gfx803"})
        kinds = {c["kind"] for c in meta["changes"]}
        self.assertEqual(kinds, {"added", "modified"})
        for tool in ("apply_patches.py", "gen_logic_suite.py", "arch_caps.py", "inspect_sdk.py"):
            self.assertTrue((self.dest / "rocmlite" / tool).is_file(), tool)
        self.assertTrue((self.dest / "rocmlite/data/logic_schema_ref.json").is_file())
        self.assertTrue((self.dest / "rocmlite/rocmlite.patch").is_file())

    def test_the_bundle_can_verify_its_own_abi_record_offline(self):
        """The recorded ABI hashes must be checkable from the bundle alone.

        `data/rocblaslt-abi.json` names six files and their sha256; four are in the payload now,
        which means the shipped tool can re-hash the shipped sources with no checkout and no
        network. Without the payload copy this check could only ever report "missing in tree", so
        the test asserts both the answer and that the answer was reached from the bundle.
        """
        run = subprocess.run(
            [sys.executable, str(DIST / "rocmlite" / "abi_contract.py"),
             "--tree", str(DIST / "payload")],
            capture_output=True, text=True,
        )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("ABI contract: OK", run.stdout)
        self.assertNotIn("missing in tree", run.stdout)
        # ... and the stub it compiles the dispatcher against travels too, so the offline half of
        # the tool also answers inside the bundle. Both halves of one record: no network, no
        # checkout, and the answer is the same one the tests get here.
        stub = subprocess.run([sys.executable, str(DIST / "rocmlite" / "abi_contract.py"), "--check"],
                              capture_output=True, text=True)
        self.assertEqual(stub.returncode, 0, stub.stdout + stub.stderr)
        self.assertTrue((DIST / "rocmlite" / "data" / "rocblaslt_stub" / "rocblaslt.h").is_file())

    def test_sdk_pieces_are_installed_in_the_prefix(self):
        env = self.dest / "rocmlite-env.sh"
        self.assertTrue(env.is_file(), "the runner must install the environment script")
        text = env.read_text()
        self.assertIn(str(self.dest), text, "the prefix token was not substituted")
        self.assertNotIn("@PREFIX@", text)
        self.assertIn("ROCBLASLT_ENABLE_ROCM_LITE_NONWMMA", text)
        self.assertEqual((self.dest / ".info/version").read_text().strip(), "10.4.0-rocmlite")
        for header in ("limits", "numeric", "sparse24", "wmma"):
            self.assertTrue((self.dest / "include/rocmlite" / f"{header}.hpp").is_file(), header)
        sdk_text = (self.dest / "rocmlite/rocmlite-sdk.json").read_text()
        self.assertNotIn("@PREFIX@", sdk_text, "the manifest kept a build-time token")
        sdk = json.loads(sdk_text)
        self.assertEqual(sdk["edition"], "RocmLite")
        self.assertEqual(sdk["prefix"], str(self.dest))
        # The bundle is built for the two cards we own, and says which one gets what.
        self.assertEqual(sdk["targets"], ["gfx1031", "gfx803"])
        self.assertEqual(sdk["stack"]["therock"], ["gfx1031"])
        self.assertEqual(sorted(sdk["stack"]["standalone"]), ["gfx803"])

    def test_both_cards_get_a_build_script_and_no_token_leaks_into_it(self):
        """A script the user runs must not carry the installer's placeholder.

        The env file and the manifest are rewritten by `build_rocmlite.sh`; the fallback build
        scripts are copied verbatim, so a `@PREFIX@` in one of them would be a script that tries to
        install into a directory literally named that.
        """
        for target in ("gfx1031", "gfx803"):
            script = self.dest / "rocmlite" / "sdk" / f"build-fallback-{target}.sh"
            self.assertTrue(script.is_file(), f"{target} has no build script in the bundle")
            text = script.read_text()
            self.assertNotIn("@PREFIX@", text, f"{target}'s script kept the build-time token")
            self.assertIn(f"--offload-arch={target}", text)
            if shutil.which("bash"):
                self.assertEqual(subprocess.run(["bash", "-n", str(script)],
                                                capture_output=True, text=True).returncode, 0)

    def test_refuses_to_overwrite_an_existing_build(self):
        again = subprocess.run(
            ["bash", str(DIST / "build_rocmlite.sh"), str(self.dest)],
            capture_output=True, text=True,
        )
        self.assertNotEqual(again.returncode, 0, "a second build must not silently overwrite")
        self.assertIn("not empty", again.stderr)

    def test_patch_is_reviewable(self):
        text = (DIST / "rocmlite.patch").read_text(encoding="utf-8")
        self.assertIn("diff --git a/projects/hipblaslt/tensilelite", text)
        self.assertIn("+++ b/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/non_wmma_dispatch.cpp", text)
        self.assertIn("new file mode 100644", text)
        # no absolute paths, no scratch directories leaking into the deliverable
        for needle in ("/tmp/", "/home/", "rocmlite-dist-"):
            self.assertNotIn(needle, text, f"{needle} leaked into the patch")
        self.assertGreater(len(text.splitlines()), 1000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
