'''
Git provenance: which code wrote a file.

``get_repo_context`` gives ``branch@commit[-dirty]`` for any path, from the enclosing git
checkout, or -- for an installed pressomancy without ``.git`` (the production image) -- from the
``_repo_context.json`` that ``write_repo_context`` baked into the package directory before the
``.git`` was removed. ``get_submission_creator_info`` names the script that drives the run.

Standard library only (no espresso, no numpy): the image build bakes the file by importing this
module before espresso is usable.
'''
import inspect
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

#: the baked repo context, in the package directory; git-ignored, shipped as package data.
REPO_CONTEXT_FILE = "_repo_context.json"


def _nearest(path, name):
    """The first of ``path`` (its directory, for a file) and its parents that holds ``name``, or None."""
    path = Path(path).resolve()
    start = path if path.is_dir() else path.parent
    return next((d for d in (start, *start.parents) if (d / name).exists()), None)


def _git_context(repo_root):
    """Branch, short commit, dirty flag and ``version`` of the checkout at ``repo_root``.

    Raises ``subprocess.CalledProcessError`` (``FileNotFoundError`` without a git binary).
    """
    def git(*args):
        return subprocess.run(["git", "-C", str(repo_root), *args],
                              check=True, capture_output=True, text=True).stdout.strip()
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    commit = git("rev-parse", "--short", "HEAD")
    dirty = bool(git("status", "--porcelain"))
    return {"version": f"{branch}@{commit}{'-dirty' if dirty else ''}",
            "branch": branch, "commit": commit, "dirty": dirty}


def get_repo_context(path):
    """Return ``(repo_root, version)`` for ``path``; ``version`` is ``branch@commit[-dirty]``.

    Walking up from ``path``: a ``_repo_context.json`` (an installed package baked by
    :func:`write_repo_context`) gives the package's parent directory and the baked version --
    unless that parent holds a ``.git``, i.e. the package sits in its own checkout, where the baked
    file would go stale with the next commit: ``RuntimeError``. A ``.git`` elsewhere above (a venv
    inside an unrelated checkout) does not count. Otherwise a ``.git`` gives the checkout root and
    the version from git; nothing gives ``(None, "unknown")``; a failing git query gives
    ``(repo_root, "unknown")``.
    """
    package_dir = _nearest(path, REPO_CONTEXT_FILE)
    if package_dir is not None:
        if (package_dir.parent / ".git").exists():
            raise RuntimeError(
                f"{package_dir / REPO_CONTEXT_FILE} is inside its own git checkout {package_dir.parent}: "
                f"a baked repo context is only for an installed package without .git and would go "
                f"stale here. Delete it; the checkout's version comes from git.")
        return package_dir.parent, json.loads((package_dir / REPO_CONTEXT_FILE).read_text())["version"]
    repo_root = _nearest(path, ".git")
    if repo_root is None:
        return None, "unknown"
    try:
        return repo_root, _git_context(repo_root)["version"]
    except Exception:
        return repo_root, "unknown"


def write_repo_context(package_dir):
    """Bake the git context of the checkout holding ``package_dir`` into
    ``package_dir/_repo_context.json`` and return that path.

    For an image build that removes ``.git`` afterwards (the production Containerfile).
    ``package_dir`` is the package directory itself (it holds ``__init__.py``), not the checkout
    root. Raises if it is not a package, already holds the file, is not in a git checkout, or git
    fails -- a bake never writes ``unknown``.
    """
    package_dir = Path(package_dir).resolve()
    baked = package_dir / REPO_CONTEXT_FILE
    if not (package_dir / "__init__.py").is_file():
        raise ValueError(f"{package_dir} is not a package directory (no __init__.py)")
    if baked.exists():
        raise FileExistsError(f"{baked} already exists")
    repo_root = _nearest(package_dir, ".git")
    if repo_root is None:
        raise RuntimeError(f"{package_dir} is not inside a git checkout: no repo context to bake")
    context = _git_context(repo_root)
    context["baked_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    baked.write_text(json.dumps(context, indent=2) + "\n")
    return baked


def get_submission_creator_info():
    """Return H5MD creator metadata for the active submission script.

    The creator name is reported as ``repo_name/repo_relative_path`` when the
    script belongs to a git repository, and as ``unknown/<script_name>``
    otherwise. The accompanying version string follows :func:`get_repo_context`.
    """
    package_root = Path(__file__).resolve().parent
    current_file = Path(__file__).resolve()
    frame = inspect.currentframe()
    script_path = None
    while frame is not None:
        filename = frame.f_code.co_filename
        if filename:
            candidate = Path(filename).resolve()
            if candidate != current_file and package_root not in candidate.parents:
                script_path = candidate
                break
        frame = frame.f_back

    if script_path is None:
        return "unknown/unknown", "unknown"
    repo_root, version = get_repo_context(script_path)
    if repo_root is None:
        return f"unknown/{script_path.name}", "unknown"
    relpath = script_path.relative_to(repo_root).as_posix()
    return f"{repo_root.name}/{relpath}", version
