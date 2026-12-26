"""kingdonb fork: tools/fork/offers.py says which fixes of the patch catalog still fit upstream."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("fork_offers", REPO / "tools" / "fork" / "offers.py")
offers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(offers)


class Offers(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo, self.page = Path(tmp.name) / "repo", Path(tmp.name) / "PATCHES.md"
        self.repo.mkdir()
        self.git("init", "-q", "-b", "main")
        self.commit(a="one\n", b="one\n", c="one\n")
        for name, files in (("still-good", {"a": "fixed\n"}), ("upstream-has-it", {"b": "fixed\n"}), ("other-lines", {"c": "fixed\n"})):
            self.git("checkout", "-q", "-b", "work", "main")
            self.commit(**files)
            self.git("update-ref", f"refs/remotes/fork/offer/{name}", "HEAD")
            self.git("checkout", "-q", "main")
            self.git("branch", "-q", "-D", "work")
        self.commit(b="fixed\n", c="changed another way\n")
        self.git("tag", "v2")

    def git(self, *args):
        subprocess.run(["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t.invalid", *args], check=True, capture_output=True)

    def commit(self, **files):
        for name, text in files.items():
            (self.repo / name).write_text(text, encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "x")

    def run_it(self, page: str) -> tuple[int, str]:
        self.page.write_text(page, encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = offers.main(["v2", "--repo", str(self.repo), "--page", str(self.page)])
        return code, out.getvalue()

    def test_each_fix_is_judged_against_the_new_upstream(self):
        code, out = self.run_it("`offer/still-good` `offer/upstream-has-it` `offer/other-lines`")
        self.assertEqual(out.splitlines(), ["conflict  other-lines  (c)", "fits      still-good", "taken     upstream-has-it"])
        self.assertEqual(code, 1)

    def test_the_catalog_and_the_branches_name_the_same_fixes(self):
        _, out = self.run_it("`offer/still-good` `offer/other-lines` `offer/gone`")
        self.assertIn("not in the catalog: upstream-has-it", out)
        self.assertIn("in the catalog, but no branch: gone", out)


if __name__ == "__main__":
    unittest.main()
