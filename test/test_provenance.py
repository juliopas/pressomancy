"""``pressomancy.provenance``: the repo context from git, or baked into a package without ``.git``.

Espresso-free (the module is standard library only), so this file also runs under plain pytest.
"""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from pressomancy.provenance import REPO_CONTEXT_FILE, get_repo_context, write_repo_context


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


@unittest.skipUnless(shutil.which("git"), "git not installed")
class RepoContextTest(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.assertEqual(get_repo_context(self.root), (None, "unknown"))   # not inside any checkout
        self.repo = self.root / "repo"
        self.package = self.repo / "pkg"
        (self.package / "sub").mkdir(parents=True)
        (self.package / "__init__.py").write_text("")
        (self.package / "sub" / "mod.py").write_text("x = 1\n")

    def _commit(self):
        _git(self.root, "init", "-q", "-b", "main", str(self.repo))
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-q", "-m", "init")
        return _git(self.repo, "rev-parse", "--short", "HEAD")

    def test_git_path(self):
        commit = self._commit()
        module = self.package / "sub" / "mod.py"
        self.assertEqual(get_repo_context(module), (self.repo, f"main@{commit}"))
        (self.package / "sub" / "mod.py").write_text("x = 2\n")
        self.assertEqual(get_repo_context(module), (self.repo, f"main@{commit}-dirty"))

    def test_baked_path(self):
        (self.package / REPO_CONTEXT_FILE).write_text(json.dumps({"version": "main@abc1234"}))
        self.assertEqual(get_repo_context(self.package / "sub" / "mod.py"), (self.repo, "main@abc1234"))

    def test_baked_file_in_a_checkout_raises(self):
        self._commit()
        (self.package / REPO_CONTEXT_FILE).write_text(json.dumps({"version": "main@abc1234"}))
        with self.assertRaisesRegex(RuntimeError, "inside its own git checkout"):
            get_repo_context(self.package / "sub" / "mod.py")

    def test_baked_package_under_an_unrelated_checkout(self):
        """A venv inside some checkout: only a ``.git`` beside the package refuses the baked file."""
        self._commit()
        site = self.repo / "venv" / "site-packages"
        package = site / "pkg"
        (package / "sub").mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (package / REPO_CONTEXT_FILE).write_text(json.dumps({"version": "main@abc1234"}))
        self.assertEqual(get_repo_context(package / "sub"), (site, "main@abc1234"))

    def test_bake_then_drop_git_keeps_the_version(self):
        """Clean and dirty: the baked ``version`` is the git path's, and is what remains once ``.git`` is gone."""
        commit = self._commit()
        for dirty in (False, True):
            with self.subTest(dirty=dirty):
                if dirty:
                    (self.package / "sub" / "mod.py").write_text("x = 3\n")
                _, git_version = get_repo_context(self.package)
                self.assertEqual(git_version, f"main@{commit}{'-dirty' if dirty else ''}")
                baked = write_repo_context(self.package)
                self.assertEqual(baked, self.package / REPO_CONTEXT_FILE)
                context = json.loads(baked.read_text())
                self.assertEqual((context["version"], context["branch"], context["commit"], context["dirty"]),
                                 (git_version, "main", commit, dirty))
                self.assertEqual(datetime.fromisoformat(context["baked_at"]).utcoffset().total_seconds(), 0)
                os.rename(self.repo / ".git", self.root / "git-aside")
                self.assertEqual(get_repo_context(self.package / "sub" / "mod.py"), (self.repo, git_version))
                os.rename(self.root / "git-aside", self.repo / ".git")
                baked.unlink()

    def test_bake_refuses(self):
        with self.assertRaisesRegex(RuntimeError, "not inside a git checkout"):
            write_repo_context(self.package)
        self._commit()
        with self.assertRaisesRegex(ValueError, "not a package directory"):
            write_repo_context(self.repo)                       # the checkout root, not the package
        write_repo_context(self.package)
        with self.assertRaises(FileExistsError):
            write_repo_context(self.package)


if __name__ == "__main__":
    unittest.main()
