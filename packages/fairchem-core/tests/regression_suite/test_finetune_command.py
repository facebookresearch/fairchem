"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import shlex
import shutil
import sys
import types
from typing import TYPE_CHECKING

import pytest
import torch
from tests.regression_suite.artifact_factories import sealed_baseline
from tests.regression_suite.tiny_model import write_tiny_checkpoint

from fairchem.core.common.checksums import file_md5
from fairchem.core.units.mlip_unit.api.inference import UMANitroNotSupportedError
from regression_suite import cli
from regression_suite.artifacts.storage import (
    load_json,
    write_json_atomic,
)
from regression_suite.suites import STANDARD_SUITES
from regression_suite.suites.prediction_fidelity.suite import TASKS

if TYPE_CHECKING:
    import argparse

pytestmark = pytest.mark.serial

_LOCAL = ["--device", "cpu", "--run-on", "local", "--no-wandb"]
_NITRO_CHECKPOINTS = "fairchem.core.models.uma.uma_nitro._checkpoints"


def _admit(monkeypatch, error: Exception | None = None) -> list:
    """
    Stand in for UMA Nitro's admission check, raising ``error``; return the
    (datasets, path) of each admitted checkpoint.
    """
    admitted = []

    def admit(loaded, path):
        admitted.append((loaded.tasks_config[0]["datasets"], path))
        if error is not None:
            raise error

    module = types.ModuleType(_NITRO_CHECKPOINTS)
    module.admit = admit
    monkeypatch.setitem(sys.modules, _NITRO_CHECKPOINTS, module)
    return admitted


@pytest.fixture()
def root(tmp_path, monkeypatch):
    """
    Point the CLI at a scratch artifact root, which is returned, and launch
    from a stand-in clean checkout.
    """
    monkeypatch.setattr(cli, "artifact_root", lambda: tmp_path / "root")
    monkeypatch.setattr(cli, "checkout_root", lambda: tmp_path / "repo")
    monkeypatch.setattr(cli, "_short_commit", lambda _repo: "abc12345")
    monkeypatch.setattr(
        "regression_suite.execution.source.git_provenance",
        lambda _repo_dir: ("commit", False),
    )
    return tmp_path / "root"


@pytest.mark.parametrize(
    ("datasets", "head", "chosen"),
    [
        (("omol",), [], "omol"),
        (TASKS, ["--head", "omol"], "omol"),
    ],
)
def test_the_head_is_the_only_dataset_or_the_named_one(
    root, tmp_path, capsys, datasets, head, chosen
):
    checkpoint = write_tiny_checkpoint(tmp_path / "ft.pt", datasets=datasets)
    command = ["finetune", str(checkpoint), "--profile", "fp32", *_LOCAL, "--dry-run"]
    earlier = set()
    if head:
        # A submitted launch records its head as the baseline's task mapping, so
        # another head of the checkpoint needs a baseline of its own.
        assert cli.main([*command, "--head", "omat"]) == 0
        (launch,) = earlier = set(root.glob("baselines/*/launches/*/launch.json"))
        write_json_atomic(launch, {**load_json(launch), "status": "submitted"})
        capsys.readouterr()

    assert cli.main([*command, *head]) == 0

    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == f"Head: {chosen}"
    assert f"Tasks mapped to {chosen}" in printed
    (launch,) = set(root.glob("baselines/*/launches/*/launch.json")) - earlier
    assert load_json(launch)["map_tasks_to"] == chosen
    assert all(launch.parents[2] != other.parents[2] for other in earlier)


@pytest.mark.parametrize(
    ("datasets", "head", "error"),
    [
        (
            TASKS,
            [],
            f"the checkpoint has datasets {', '.join(sorted(TASKS))}; choose the "
            "fine-tuned one with --head",
        ),
        (
            ("omat",),
            ["--head", "omol"],
            "--map-tasks-to omol: the checkpoint has no such dataset; choose one "
            "of omat",
        ),
    ],
)
def test_a_missing_or_ambiguous_head_starts_nothing(
    root, tmp_path, capsys, datasets, head, error
):
    checkpoint = write_tiny_checkpoint(tmp_path / "ft.pt", datasets=datasets)
    command = ["finetune", str(checkpoint), *head, "--profile", "fp32", *_LOCAL]

    assert cli.main([*command, "--dry-run"]) == 1

    assert capsys.readouterr().err == f"Error: {error}\n"
    assert not root.exists()


def _steps(printed: list[str]) -> list[argparse.Namespace]:
    """
    Parse the two printed steps, which follow the head, into their arguments.
    """
    steps = []
    for number, line in enumerate(printed[1:3], start=1):
        prefix = f"Step {number}: {cli.COMMAND} "
        assert line.startswith(prefix)
        steps.append(cli._parser().parse_args(shlex.split(line.removeprefix(prefix))))
    return steps


@pytest.mark.parametrize(
    ("options", "run_on", "profile", "device", "wandb"),
    [
        (["--profile", "fp32", *_LOCAL], "local", "fp32", "cpu", False),
        ([], "slurm", "nitro", "auto", None),
    ],
    ids=["local", "default-slurm"],
)
def test_the_dry_run_prints_the_head_and_the_two_steps(
    root, tmp_path, monkeypatch, capsys, options, run_on, profile, device, wandb
):
    which = shutil.which
    monkeypatch.setattr(
        shutil, "which", lambda name: "/bin/sbatch" if name == "sbatch" else which(name)
    )
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    admitted = _admit(monkeypatch)
    checkpoint = write_tiny_checkpoint(tmp_path / "omat.pt", datasets=("omat",))
    identity = f"omat-{file_md5(checkpoint)[:8]}"
    name = f"{identity}-omat-abc12345"

    assert cli.main(["finetune", str(checkpoint), *options, "--dry-run"]) == 0

    assert admitted == ([(["omat"], str(checkpoint))] if profile == "nitro" else [])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Head: omat"
    baseline, full = _steps(lines)
    for step in (baseline, full):
        assert (step.checkpoint, step.checkpoint_id) == (str(checkpoint), identity)
        assert (step.run_on, step.wait, step.wandb) == (
            run_on,
            run_on == "slurm",
            wandb,
        )
    assert (baseline.command, baseline.name, baseline.map_tasks_to) == (
        "baseline",
        name,
        "omat",
    )
    assert baseline.device == device
    assert ("--device" in lines[1]) == (device != "auto")
    assert (full.command, full.profile, full.baseline, full.format) == (
        "full",
        profile,
        name,
        "summary",
    )
    assert f"Suites: {', '.join(STANDARD_SUITES)}" in lines
    (launch,) = root.glob(f"baselines/{name}/launches/*/launch.json")
    manifest = load_json(launch)
    assert (manifest["status"], manifest["map_tasks_to"]) == ("planned", "omat")
    assert not (root / "candidates").exists()


def test_a_symlinked_checkpoint_is_named_after_the_link(root, tmp_path, capsys):
    # A Hugging Face snapshot links each file to a blob named by its hash.
    (tmp_path / "blobs").mkdir()
    (tmp_path / "snapshots").mkdir()
    blob = write_tiny_checkpoint(tmp_path / "blobs" / "0f3c9a", datasets=("omat",))
    link = tmp_path / "snapshots" / "ft.pt"
    link.symlink_to(blob)
    identity = f"ft-{file_md5(blob)[:8]}"
    command = ["finetune", str(link), "--profile", "fp32", *_LOCAL, "--dry-run"]

    assert cli.main(command) == 0

    step = capsys.readouterr().out.splitlines()[1]
    model = f"--checkpoint {blob.resolve()} --checkpoint-id {identity}"
    assert f"{model} --map-tasks-to omat --name {identity}-omat-abc12345" in step


def test_a_failed_extension_of_a_sealed_baseline_stops_finetune(
    root, tmp_path, monkeypatch, capsys
):
    # An earlier launch sealed the baseline without the suites this one adds.
    checkpoint = write_tiny_checkpoint(tmp_path / "omol.pt", datasets=("omol",))
    name = f"omol-{file_md5(checkpoint)[:8]}-omol-abc12345"
    sealed_baseline(root / "baselines", name)
    manifest = {"status": "submitted", "suites": ["inference", "elastic"]}
    monkeypatch.setattr(cli, "launch_baseline", lambda **_config: manifest)
    monkeypatch.setattr(cli, "_wait_for_jobs", lambda _jobs: None)
    monkeypatch.setattr(cli, "_full", lambda *_args: pytest.fail("full started"))
    command = ["finetune", str(checkpoint), "--profile", "fp32", "--run-on", "slurm"]

    assert cli.main([*command, "--no-wandb"]) == 1

    printed = capsys.readouterr().out
    assert "Finalized" not in printed
    assert printed.splitlines()[-1] == (
        f"Not finalized; see the finalize log under {root}/baselines/{name}/launches"
    )


def test_a_failing_full_step_fails_finetune(root, tmp_path, monkeypatch):
    checkpoint = write_tiny_checkpoint(tmp_path / "omat.pt", datasets=("omat",))
    name = f"omat-{file_md5(checkpoint)[:8]}-omat-abc12345"
    sealed_baseline(root / "baselines", name)
    monkeypatch.setattr(
        cli, "launch_baseline", lambda **_config: {"status": "already_complete"}
    )
    graded = []
    monkeypatch.setattr(
        cli, "_full", lambda args, _settings: graded.append(args.baseline) or 1
    )
    command = ["finetune", str(checkpoint), "--profile", "fp32", *_LOCAL]

    assert cli.main(command) == 1

    assert graded == [name]


@pytest.mark.parametrize("run_on", ["local", "slurm"])
def test_nitro_on_the_cpu_or_an_unlisted_checkpoint_starts_nothing(
    root, tmp_path, monkeypatch, capsys, run_on
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    checkpoint = write_tiny_checkpoint(tmp_path / "omat.pt", datasets=("omat",))
    hint = f"{checkpoint} is unlisted; list it: `md5sum {checkpoint} >> list.txt`"
    _admit(monkeypatch, UMANitroNotSupportedError(hint))
    command = ["finetune", str(checkpoint), "--run-on", run_on, "--no-wandb"]

    assert cli.main([*command, "--dry-run"]) == 1

    error = capsys.readouterr().err
    if run_on == "local":
        assert error.startswith("Error: nitro needs CUDA")
    else:
        assert error.startswith("Error: UMA Nitro would not admit this checkpoint")
        assert error.endswith(f"{hint}\n")
    assert not root.exists()
