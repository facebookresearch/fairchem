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
from regression_suite.spec.schema import CommandError
from regression_suite.suites import STANDARD_SUITES
from regression_suite.suites.prediction_fidelity.suite import TASKS

if TYPE_CHECKING:
    import argparse

pytestmark = pytest.mark.serial

_LOCAL = ["--device", "cpu", "--run-on", "local", "--no-wandb"]
_NITRO_CHECKPOINTS = "fairchem.core.models.uma.uma_nitro._checkpoints"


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
            "--head omol: the checkpoint has no such dataset; choose one of omat",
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
    checkpoint = write_tiny_checkpoint(tmp_path / "omat.pt", datasets=("omat",))
    identity = f"omat-{file_md5(checkpoint)[:8]}"
    name = f"{identity}-omat-abc12345"

    assert cli.main(["finetune", str(checkpoint), *options, "--dry-run"]) == 0

    printed = capsys.readouterr()
    lines = printed.out.splitlines()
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
    assert ("Warning" in printed.err) == (profile == "nitro")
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


_FAILURE = (
    "regression_suite.spec.schema.RegressionSchemaError: "
    "independent verification failed 1 check(s):\n"
    "elastic/fp64-eager FP64: shear_modulus_vrh/primary/p95 is 2.64228x its limit"
)


def _failed_extension(baselines, name, executor="slurm", failure=_FAILURE):
    """
    Seal baseline ``name`` without suites and record a launch that extends it
    with inference and elastic and whose finalize failed with ``failure``, as
    the finalize of uma-s-1p2p1-ft-d4rev mapped to omol did; return the
    launch's manifest and finalize log.
    """
    sealed_baseline(baselines, name)
    launch = baselines / name / "launches" / "20261203T033543Z-fd009494"
    run_name = f"regression-baseline-{name}"
    job_id = "3013199" if executor == "slurm" else None
    manifest = {
        "launch_id": launch.name,
        "status": "submitted" if job_id else "submission_failed",
        "campaign": "standard",
        "run_name": run_name,
        "map_tasks_to": "omol",
        "suites": ["inference", "elastic"],
        "phases": {
            "reference": {"array_job_id": "3013196", "dependency": None},
            "finalize": {"job_id": job_id, "dependency": "3013196"},
        },
    }
    log = (
        launch
        / "finalize"
        / (f"{job_id}_0_log.err" if job_id else f"{run_name}-finalize_0.log")
    )
    log.parent.mkdir(parents=True)
    write_json_atomic(launch / "launch.json", manifest)
    if failure:
        log.write_text(
            "submitit ERROR (2026-12-03 03:47:48,390) - Submitted job triggered "
            "an exception\nTraceback (most recent call last):\n"
            '  File "calibration.py", line 454, in finalize_baseline\n'
            "    raise RegressionSchemaError(\n"
            f"{failure}\n"
            "srun: error: g3-152-019: task 0: Exited with exit code 1\n",
            encoding="utf-8",
        )
    return manifest, log.resolve()


def _launch_extension(monkeypatch, manifest, log, executor):
    """
    Make the next baseline launch return ``manifest`` as a SLURM launch does, or
    raise as a local launch with a failed finalizer does.
    """

    def launch_baseline(**_config):
        if executor == "local":
            raise CommandError(
                f"1 of 1 local {manifest['run_name']}-finalize tasks failed; see {log}"
            )
        return manifest

    monkeypatch.setattr(cli, "launch_baseline", launch_baseline)
    monkeypatch.setattr(cli, "_wait_for_jobs", lambda _jobs: None)


@pytest.mark.parametrize("executor", ["slurm", "local"])
def test_a_failed_finalize_fails_though_an_earlier_baseline_is_sealed(
    root, monkeypatch, capsys, executor
):
    name = "uma-s-1p2p1-ft-d4rev-f5facda5"
    manifest, log = _failed_extension(root / "baselines", name, executor)
    _launch_extension(monkeypatch, manifest, log, executor)
    command = ["baseline", "--name", name, "--run-on", executor, "--no-wandb"]

    assert cli.main([*command, *(["--wait"] if executor == "slurm" else [])]) == 1

    printed = capsys.readouterr().out
    assert "Finalized" not in printed
    assert printed.endswith(
        f"Not finalized; the finalize job failed:\n{_FAILURE}\nFinalize log: {log}\n"
    )

    assert cli.main(["status"]) == 0

    printed = capsys.readouterr().out.splitlines()
    row = next(i for i, line in enumerate(printed) if line.startswith("  baseline"))
    assert printed[row].startswith(f"  baseline {name}: finalize failed;")
    assert printed[row + 1 :] == [
        f"    {line}" for line in [*_FAILURE.splitlines(), f"Finalize log: {log}"]
    ]


@pytest.mark.parametrize("failure", [_FAILURE, None])
def test_an_unsealed_baseline_stops_finetune_before_its_full_step(
    root, tmp_path, monkeypatch, capsys, failure
):
    checkpoint = write_tiny_checkpoint(tmp_path / "omol.pt", datasets=("omol",))
    name = f"omol-{file_md5(checkpoint)[:8]}-omol-abc12345"
    manifest, log = _failed_extension(root / "baselines", name, failure=failure)
    _launch_extension(monkeypatch, manifest, log, "slurm")
    monkeypatch.setattr(cli, "_full", lambda *_args: pytest.fail("full started"))
    command = ["finetune", str(checkpoint), "--profile", "fp32", "--run-on", "slurm"]

    assert cli.main([*command, "--no-wandb"]) == 1

    printed = capsys.readouterr().out
    assert printed.splitlines()[-1] == (
        f"Finalize log: {log}"
        if failure
        else f"Not finalized; see the finalize log under {root}/baselines/{name}/launches"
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


@pytest.mark.parametrize("listed", [True, False])
def test_nitro_on_an_unlisted_checkpoint_or_without_a_gpu_warns_up_front(
    root, tmp_path, monkeypatch, capsys, listed
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    checkpoint = write_tiny_checkpoint(tmp_path / "omat.pt", datasets=("omat",))
    hint = f"{checkpoint} is unlisted; list it: `md5sum {checkpoint} >> list.txt`"
    admitted = []

    def admit(loaded, path):
        admitted.append((loaded.tasks_config[0]["datasets"], path))
        if not listed:
            raise UMANitroNotSupportedError(hint)

    module = types.ModuleType(_NITRO_CHECKPOINTS)
    module.admit = admit
    monkeypatch.setitem(sys.modules, _NITRO_CHECKPOINTS, module)
    command = ["finetune", str(checkpoint), "--run-on", "local", "--no-wandb"]

    assert cli.main([*command, "--dry-run"]) == 0

    assert admitted == [(["omat"], str(checkpoint))]
    cpu, *nitro = capsys.readouterr().err.splitlines()
    assert cpu.startswith("Warning: UMA Nitro needs CUDA")
    if listed:
        assert nitro == []
    else:
        assert nitro[0].startswith("Warning: UMA Nitro would not admit")
        assert nitro[0].endswith(hint)
        assert "run it to list the checkpoint" in nitro[1]
