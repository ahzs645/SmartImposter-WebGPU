"""Source-workflow lifecycle tests using isolated local Git fixtures, with no network."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
DIRECTORIES = ["harness", "export", "sitepack", "tools", "pgmaps"]


class CompositionLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="smartimposter-composer-test-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.root = self.directory / "integration"
        self.source = self.directory / "upstream"
        (self.root / "scripts").mkdir(parents=True)
        self.source.mkdir()
        shutil.copyfile(PROJECT / "scripts" / "compose.py", self.root / "scripts" / "compose.py")
        self.git("init", "--quiet")
        self.git("config", "user.name", "Composition Test")
        self.git("config", "user.email", "test@local.invalid")
        (self.source / "harness" / "src").mkdir(parents=True)
        (self.source / "README.md").write_text("Fixture upstream\n")
        (self.source / "LICENSE").write_text("MIT fixture notice\n")
        self.original = "pub fn value() -> u32 { 1 }\n"
        (self.source / "harness" / "src" / "lib.rs").write_text(self.original)
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Fixture upstream")
        self.revision = self.git("rev-parse", "HEAD").strip()
        self.upstream_tree = self.git("rev-parse", "HEAD^{tree}").strip()
        (self.source / "harness" / "src" / "lib.rs").write_text("pub fn value() -> u32 { 2 }\n")
        patch = self.git("diff", "--binary", "--full-index", "--no-renames", "HEAD", "--", "harness/src/lib.rs")
        (self.source / "harness" / "src" / "lib.rs").write_text(self.original)
        (self.root / "patches").mkdir()
        (self.root / "patches" / "0001-hook.patch").write_text(patch)
        (self.root / "overlay" / "pgmaps").mkdir(parents=True)
        (self.root / "overlay" / "pgmaps" / "adapter.mjs").write_text("export const label = 'baseline'\n")
        (self.root / "overlay" / "package.json").write_text('{"name":"composition-fixture","type":"module"}\n')
        (self.root / "LICENSE").write_text("MIT fixture notice\n")
        self.write_lock({
            "schemaVersion": 2,
            "upstream": {"repository": str(self.source), "revision": self.revision, "tree": self.upstream_tree},
            "bootstrapProvenance": {"repository": "https://example.invalid/historical-fork",
                                    "revision": self.revision, "tree": self.upstream_tree},
            "submodules": [],
            "patches": [{"file": "patches/0001-hook.patch", "sha256": "0" * 64,
                         "paths": ["harness/src/lib.rs"], "purpose": "Expose fixture hook",
                         "removeWhen": "Upstream supplies the hook"}],
            "overlay": [],
            "licenses": [{"file": "LICENSE", "sha256": "0" * 64}],
            "materialization": {"mode": "sparse", "directories": DIRECTORIES, "rootFilesIncluded": True},
            "composition": {"expectedTree": "0" * 40, "inputsSha256": "0" * 64,
                            "commitIdentity": {"name": "Integration Builder", "email": "noreply@local.invalid",
                                               "timestamp": "2026-12-06T00:00:00+00:00"}},
        })
        self.cli("refresh", "--source", str(self.source), "--write")

    def git(self, *args):
        env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        env.update({"GIT_AUTHOR_DATE": "2026-12-06T00:00:00+00:00",
                    "GIT_COMMITTER_DATE": "2026-12-06T00:00:00+00:00"})
        result = subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-C", str(self.source), *args],
                                env=env, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def cli(self, *args, expected=0):
        result = subprocess.run([sys.executable, str(self.root / "scripts" / "compose.py"), *args],
                                cwd=self.root, text=True, capture_output=True)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def read_lock(self):
        return json.loads((self.root / "upstream.lock.json").read_text())

    def write_lock(self, lock):
        (self.root / "upstream.lock.json").write_text(json.dumps(lock, indent=2) + "\n")

    def compose(self, name, expected=0):
        out = self.directory / name
        result = self.cli("compose", "--source", str(self.source), "--out", str(out), expected=expected)
        return out, result

    def test_edit_stale_check_refresh_and_new_tree(self):
        initial = self.read_lock()
        self.cli("verify-inputs")
        self.compose("before")
        adapter = self.root / "overlay" / "pgmaps" / "adapter.mjs"
        adapter.write_text("export const label = 'maintained integration'\n")
        self.assertIn("Overlay inputs differ", self.cli("verify-inputs", expected=1).stderr)
        stale, _ = self.compose("stale-must-not-exist", expected=1)
        self.assertFalse(stale.exists())
        self.assertIn("Source lock is stale", self.cli("refresh", "--source", str(self.source), "--check", expected=1).stderr)
        self.cli("refresh", "--source", str(self.source), "--write")
        updated = self.read_lock()
        self.assertNotEqual(initial["composition"]["expectedTree"], updated["composition"]["expectedTree"])
        self.assertNotEqual(initial["composition"]["inputsSha256"], updated["composition"]["inputsSha256"])
        self.assertEqual(initial["bootstrapProvenance"], updated["bootstrapProvenance"])
        out, _ = self.compose("after")
        self.assertEqual((out / "pgmaps" / "adapter.mjs").read_bytes(), adapter.read_bytes())
        receipt = json.loads(out.with_name(out.name + ".receipt.json").read_text())
        self.assertEqual(receipt["compositionTree"], updated["composition"]["expectedTree"])
        self.cli("refresh", "--source", str(self.source), "--check")
        self.assertEqual(self.git("status", "--porcelain"), "")
        self.assertEqual(self.git("rev-parse", "HEAD").strip(), self.revision)

    def test_tampered_patch_fails_before_output_creation(self):
        patch = self.root / "patches" / "0001-hook.patch"
        patch.write_text(patch.read_text() + "\n")
        out, result = self.compose("tampered-patch-output", expected=1)
        self.assertIn("Patch inputs differ", result.stderr)
        self.assertFalse(out.exists())

    def test_patch_conflict_does_not_update_lock_or_provenance(self):
        before_lock = (self.root / "upstream.lock.json").read_bytes()
        before_provenance = (self.root / "source-provenance.json").read_bytes()
        patch = self.root / "patches" / "0001-hook.patch"
        patch.write_text(patch.read_text().replace("-pub fn value() -> u32 { 1 }", "-pub fn value() -> u32 { 99 }"))
        result = self.cli("refresh", "--source", str(self.source), "--write", expected=1)
        self.assertIn("patch does not apply", result.stderr)
        self.assertEqual((self.root / "upstream.lock.json").read_bytes(), before_lock)
        self.assertEqual((self.root / "source-provenance.json").read_bytes(), before_provenance)

    def test_existing_output_and_receipt_are_never_overwritten(self):
        out = self.directory / "existing"
        out.mkdir()
        (out / "sentinel").write_bytes(b"preserve exactly")
        self.compose("existing", expected=1)
        self.assertEqual(list(out.iterdir()), [out / "sentinel"])
        self.assertEqual((out / "sentinel").read_bytes(), b"preserve exactly")
        receipt = self.directory / "future.receipt.json"
        receipt.write_bytes(b"preserve receipt")
        future, result = self.compose("future", expected=1)
        self.assertIn("Receipt already exists", result.stderr)
        self.assertFalse(future.exists())
        self.assertEqual(receipt.read_bytes(), b"preserve receipt")

    def test_new_owned_file_is_added_by_refresh(self):
        added = self.root / "overlay" / "pgmaps" / "second.mjs"
        added.write_text("export const second = true\n")
        self.cli("verify-inputs", expected=1)
        self.cli("refresh", "--source", str(self.source), "--write")
        lock = self.read_lock()
        record = next(item for item in lock["overlay"] if item["target"] == "pgmaps/second.mjs")
        self.assertEqual(record["sha256"], hashlib.sha256(added.read_bytes()).hexdigest())
        self.assertNotIn("bootstrapSourceUrl", record)
        out, _ = self.compose("new-owned-file")
        self.assertEqual((out / "pgmaps" / "second.mjs").read_bytes(), added.read_bytes())

    def test_unapproved_overlay_path_fails_closed(self):
        (self.root / "overlay" / "unapproved.txt").write_text("not an integration input\n")
        out, result = self.compose("bad-path", expected=1)
        self.assertIn("Overlay exceeds the integration allowlist", result.stderr)
        self.assertFalse(out.exists())

    def test_overlay_executable_mode_is_an_input(self):
        adapter = self.root / "overlay" / "pgmaps" / "adapter.mjs"
        adapter.chmod(0o755)
        self.cli("verify-inputs", expected=1)
        self.cli("refresh", "--source", str(self.source), "--write")
        out, _ = self.compose("executable-overlay")
        self.assertTrue((out / "pgmaps" / "adapter.mjs").stat().st_mode & 0o111)

    def test_same_inputs_produce_identical_composition_commits(self):
        first, _ = self.compose("first")
        second, _ = self.compose("second")
        receipts = [json.loads(path.with_name(path.name + ".receipt.json").read_text()) for path in (first, second)]
        self.assertEqual(receipts[0]["compositionCommit"], receipts[1]["compositionCommit"])
        self.assertEqual(receipts[0]["compositionTree"], receipts[1]["compositionTree"])
        self.assertEqual(receipts[0]["inputsSha256"], receipts[1]["inputsSha256"])

    def test_ordered_patches_may_touch_the_same_file(self):
        name = "patches/0002-refine-hook.patch"
        (self.root / name).write_text(
            "diff --git a/harness/src/lib.rs b/harness/src/lib.rs\n"
            "--- a/harness/src/lib.rs\n+++ b/harness/src/lib.rs\n@@ -1 +1 @@\n"
            "-pub fn value() -> u32 { 2 }\n+pub fn value() -> u32 { 3 }\n")
        lock = self.read_lock()
        lock["patches"].append({"file": name, "sha256": "0" * 64, "paths": ["harness/src/lib.rs"],
                                "purpose": "Refine fixture hook", "removeWhen": "First patch subsumes it"})
        self.write_lock(lock)
        self.cli("refresh", "--source", str(self.source), "--write")
        out, _ = self.compose("patch-series")
        self.assertEqual((out / "harness" / "src" / "lib.rs").read_text(), "pub fn value() -> u32 { 3 }\n")


if __name__ == "__main__":
    unittest.main()
