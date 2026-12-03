"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from regression_suite.artifacts import storage
from regression_suite.artifacts.storage import PACKAGE_DIR, SOURCE_DIR, SUITE_DIR
from regression_suite.execution import source as source_module
from regression_suite.execution.source import (
    _PROVENANCE_PATHSPECS,
    _PYPROJECT,
    SOURCE_MARKER,
    create_source_snapshot,
    git_provenance,
    source_provenance,
)
from regression_suite.spec.schema import CommandError


def _git(repo, *args):
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture()
def repository(tmp_path):
    repo = tmp_path / "repo"
    module = repo / SOURCE_DIR / "fairchem" / "core" / "module.py"
    module.parent.mkdir(parents=True)
    module.write_text("VALUE = 'committed'\n")
    (repo / SUITE_DIR).mkdir()
    (repo / SUITE_DIR / "check.py").write_text("VALUE = 'committed'\n")
    (repo / _PYPROJECT).write_text("[project]\n")
    (repo / "README.md").write_text("outside the snapshot\n")
    _git(repo, "init", "--quiet")
    _git(repo, "add", ".")
    _git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "--quiet",
        "-m",
        "initial",
    )
    return repo


def test_snapshot_contains_committed_source_and_ignores_later_edits(
    repository, tmp_path
):
    commit, dirty = git_provenance(repository)
    module = repository / SOURCE_DIR / "fairchem" / "core" / "module.py"
    module.write_text("VALUE = 'edited after launch'\n")

    snapshot = create_source_snapshot(repository, commit, tmp_path / "source")

    assert not dirty
    assert git_provenance(repository) == (commit, True)
    assert (snapshot / SOURCE_DIR / "fairchem" / "core" / "module.py").read_text() == (
        "VALUE = 'committed'\n"
    )
    assert (snapshot / SUITE_DIR / "check.py").is_file()
    assert (snapshot / _PYPROJECT).is_file()
    assert not (snapshot / "README.md").exists()
    assert source_provenance(snapshot) == (commit, False)
    assert {path.name for path in tmp_path.iterdir()} == {"repo", "source"}


def test_snapshot_refuses_to_replace_an_existing_directory(repository, tmp_path):
    commit, _dirty = git_provenance(repository)
    (tmp_path / "source").mkdir()

    with pytest.raises(FileExistsError, match="already exists"):
        create_source_snapshot(repository, commit, tmp_path / "source")


def test_failed_snapshot_leaves_no_partial_directory(repository, tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        create_source_snapshot(repository, "0" * 40, tmp_path / "snapshots" / "one")

    assert list((tmp_path / "snapshots").iterdir()) == []


def test_source_provenance_inspects_the_given_checkout(repository, tmp_path):
    commit, _dirty = git_provenance(repository)

    assert source_provenance(repository) == (commit, False)
    (repository / SOURCE_DIR / "fairchem" / "core" / "new.py").write_text("")
    assert source_provenance(repository) == (commit, True)
    (repository / SOURCE_DIR / "fairchem" / "core" / "new.py").unlink()
    (repository / SUITE_DIR / "check.py").write_text("VALUE = 'edited'\n")
    assert source_provenance(repository) == (commit, True)
    assert source_provenance(tmp_path / "not-a-checkout") == (None, None)


def test_source_marker_takes_precedence_over_git(repository):
    (repository / SOURCE_MARKER).write_text('{"git_commit": "snapshot-commit"}\n')

    assert source_provenance(repository) == ("snapshot-commit", False)


def test_an_installed_copy_is_not_taken_for_the_checkout_around_it(
    repository, monkeypatch
):
    """
    A copy installed in a virtual environment inside a checkout is not that
    checkout's code, so it has neither a checkout nor provenance.
    """
    site = repository / ".venv" / "lib" / "python3.12" / "site-packages"
    copy = site / Path(*storage.__name__.split(".")).with_suffix(".py")
    copy.parent.mkdir(parents=True)
    shutil.copy2(storage.__file__, copy)
    spec = importlib.util.spec_from_file_location(storage.__name__, copy)
    installed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installed)
    monkeypatch.setattr(source_module, "repository_root", installed.repository_root)

    assert installed.repository_root() is None
    with pytest.raises(CommandError, match="run it from a checkout"):
        installed.checkout_root()
    assert source_provenance() == (None, None)


# These guards find the real checkout from the test files, not from the imported
# package, which may be installed, so they run whatever the install mode.


def _this_checkout() -> Path:
    return Path(_git(Path(__file__).parent, "rev-parse", "--show-toplevel"))


def _python(code: str, root: Path, cwd: Path, **env: str) -> str:
    """
    Run ``code`` in a fresh interpreter that imports the suite and fairchem
    from the checkout or snapshot ``root``, as a job does, and return its
    standard output.
    """
    path = os.pathsep.join(str(root / entry) for entry in (PACKAGE_DIR, SOURCE_DIR))
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": path, **env},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_this_checkout_is_found_from_its_sources(tmp_path):
    checkout = _this_checkout()
    code = (
        "from regression_suite.artifacts.storage import checkout_root;"
        "print(checkout_root())"
    )

    found = _python(code, checkout, tmp_path)

    assert Path(found) == checkout.resolve()


def test_jobs_import_a_snapshot_of_this_checkout_without_git(tmp_path):
    """
    A launch snapshot holds committed code, so this checks ``HEAD``, which in
    CI is the commit under test.
    """
    checkout = _this_checkout()
    commit = _git(checkout, "rev-parse", "HEAD")
    for pathspec in _PROVENANCE_PATHSPECS:
        # git status ignores a pathspec that matches nothing.
        assert _git(checkout, "ls-files", "--", pathspec), pathspec
    snapshot = create_source_snapshot(checkout, commit, tmp_path / "source")
    code = (
        "import json;"
        "import fairchem.core;"
        "from regression_suite.artifacts import storage;"
        "from regression_suite.execution.source import "
        "source_provenance;"
        "print(json.dumps([storage.__file__, fairchem.core.__file__,"
        " *source_provenance()]))"
    )

    suite, core, *provenance = json.loads(_python(code, snapshot, snapshot, PATH=""))

    assert Path(suite).resolve().is_relative_to(snapshot.resolve() / SUITE_DIR)
    assert Path(core).resolve().is_relative_to(snapshot.resolve() / SOURCE_DIR)
    assert provenance == [commit, False]
