"""Release-audit policy tests using isolated synthetic files, not real secrets."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest


CHECKER = Path(__file__).resolve().parents[1] / "tools/check_public_release.py"
SPEC = importlib.util.spec_from_file_location("public_release_checker", CHECKER)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class PublicReleaseTests(unittest.TestCase):
    def test_license_and_notices_are_mandatory_release_files(self):
        required = {"LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "MANIFEST.in"}
        self.assertTrue(required.issubset(MODULE.REQUIRED))
        root = CHECKER.parent.parent
        license_text = (root / "LICENSE").read_text()
        self.assertIn("Version 2.0, January 2004", license_text)
        self.assertIn("END OF TERMS AND CONDITIONS", license_text)
        self.assertIn("Copyright 2026 Sangwoo Joo", (root / "NOTICE").read_text())
        metadata = (root / "pyproject.toml").read_text()
        self.assertIn('license = {file = "LICENSE"}', metadata)
        self.assertIn('license-files = ["LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"]', metadata)
        manifest = (root / "MANIFEST.in").read_text()
        for name in required - {"MANIFEST.in"}:
            self.assertIn("include " + name, manifest)

    def test_reports_realistic_private_paths_without_printing_contents(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            private_user = "private" + "_person"
            (root / "file.py").write_text('path = "/' + 'home/' + private_user + '/recording"\n')
            result = MODULE.audit(root, ["file.py"], require_layout=False)
            self.assertEqual([r.rule for r in result], ["private-user-absolute-path"])
            self.assertNotIn(private_user, repr(result))

    def test_generic_fixture_markers_and_regex_literals_are_not_false_secrets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "test.py").write_text(
                'path = "/' + 'home/user/example"\n' +
                'pattern = r"/(?:' + 'home|Users)/([^/]+)"\n' +
                'password = "YOUR_EXAMPLE_PASSWORD"\n')
            self.assertEqual(MODULE.audit(root, ["test.py"], require_layout=False), [])

    def test_model_archive_and_ignored_generated_tree_cannot_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "weight.pth").write_text("not a model, synthetic test")
            (root / "copy.zip").write_text("not an archive, synthetic test")
            (root / "local").mkdir()
            (root / "local/runtime.json").write_text("{}")
            result = MODULE.audit(root, ["weight.pth", "copy.zip", "local/runtime.json"], require_layout=False)
            self.assertEqual(sum(r.rule == "model-data-archive-or-runtime-binary" for r in result), 2)
            self.assertTrue(any(r.rule == "generated-private-or-data-tree-in-public-payload" for r in result))

    def test_markdown_link_must_be_public_not_just_existing_ignored_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text('[good](guide.md#anchor)\n[unpublished](local.md)\n[external](https://example.com)\n')
            (root / "guide.md").write_text("# Fine\n")
            (root / "local.md").write_text("Not selected for release\n")
            result = MODULE.audit(root, ["README.md", "guide.md"], require_layout=False)
            self.assertEqual([(r.line, r.rule) for r in result], [(2, "broken-or-unpublished-relative-markdown-link")])

    def test_code_fences_do_not_create_fake_markdown_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text('```markdown\n[example](not-a-file.md)\n```\n`[inline](not-real.md)`\n')
            self.assertEqual(MODULE.audit(root, ["README.md"], require_layout=False), [])

    def test_synthetic_token_is_detected_but_never_returned(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            value = "gh" + "p_" + "A" * 36
            (root / "accidental.py").write_text('value = "' + value + '"\n')
            result = MODULE.audit(root, ["accidental.py"], require_layout=False)
            self.assertEqual([r.rule for r in result], ["github-token"])
            self.assertNotIn(value, repr(result))


if __name__ == "__main__":
    unittest.main()
