"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import itertools
import shlex
import shutil
import sys
import types

import pytest
import torch
from tests.regression_suite.artifact_factories import sealed_baseline
from tests.regression_suite.test_end_to_end import _cli_sandbox
from tests.regression_suite.tiny_model import write_tiny_checkpoint

from fairchem.core.common.checksums import file_md5
from fairchem.core.units.mlip_unit.api.inference import UMANitroNotSupportedError
from regression_suite import cli
from regression_suite.artifacts.storage import (
    load_json,
    open_artifact,
    write_json_atomic,
)
from regression_suite.reporting.formatting import display_name
from regression_suite.spec.schema import CommandError
from regression_suite.suites import STANDARD_SUITES
from regression_suite.suites.prediction_fidelity.suite import TASKS

pytestmark = pytest.mark.serial

_LOCAL = ["--device", "cpu", "--run-on", "local", "--no-wandb"]
_NITRO_CHECKPOINTS = "fairchem.core.models.uma.uma_nitro._checkpoints"
_CPU_WARNING = (
    "Warning: UMA Nitro needs CUDA, and this baseline and its nitro check run on "
    "the CPU, so the check fails. The baseline still builds; build it on a GPU "
    "with --device cuda, or grade with --profile fp32."
)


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
        (("omat",), [], "omat"),
        (("omol",), [], "omol"),
        (TASKS, ["--head", "omol"], "omol"),
    ],
)
def test_the_head_is_the_only_dataset_or_the_named_one(
    root, tmp_path, capsys, datasets, head, chosen
):
    checkpoint = write_tiny_checkpoint(tmp_path / "ft.pt", datasets=datasets)
    command = ["finetune", str(checkpoint), *head, "--profile", "fp32", *_LOCAL]

    assert cli.main([*command, "--dry-run"]) == 0

    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == f"Head: {chosen}"
    assert f"Tasks mapped to {chosen}" in printed
    (launch,) = root.glob("baselines/*/launches/*/launch.json")
    assert load_json(launch)["map_tasks_to"] == chosen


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


def test_the_dry_run_prints_the_head_and_the_two_steps(root, tmp_path, capsys):
    checkpoint = write_tiny_checkpoint(tmp_path / "omat.pt", datasets=("omat",))
    identity = f"omat-{file_md5(checkpoint)[:8]}"
    name = f"{identity}-omat-abc12345"
    model = ["--checkpoint", str(checkpoint), "--checkpoint-id", identity]
    options = ["--run-on", "local", "--no-wandb"]
    command = ["finetune", str(checkpoint), "--profile", "fp32", *_LOCAL]

    assert cli.main([*command, "--dry-run"]) == 0

    steps = [
        ["baseline", *model, "--map-tasks-to", "omat", "--name", name]
        + ["--device", "cpu", *options],
        ["full", "fp32", "--baseline", name, *model, *options, "--format", "summary"],
    ]
    printed = capsys.readouterr()
    lines = printed.out.splitlines()
    assert lines[:3] == [
        "Head: omat",
        *(
            f"Step {n}: {cli.COMMAND} {shlex.join(step)}"
            for n, step in enumerate(steps, 1)
        ),
    ]
    assert f"Suites: {', '.join(STANDARD_SUITES)}" in lines
    assert "Warning" not in printed.err
    (launch,) = root.glob(f"baselines/{name}/launches/*/launch.json")
    assert load_json(launch)["status"] == "planned"
    assert not (root / "candidates").exists()


def test_each_head_of_a_checkpoint_gets_its_own_default_baseline(root, tmp_path):
    checkpoint = write_tiny_checkpoint(tmp_path / "ft.pt", datasets=TASKS)
    identity = f"ft-{file_md5(checkpoint)[:8]}"
    for head in ("omat", "omol"):
        command = ["finetune", str(checkpoint), "--head", head, "--profile", "fp32"]

        assert cli.main([*command, *_LOCAL, "--dry-run"]) == 0

        (launch,) = root.glob(f"baselines/{identity}-{head}-*/launches/*/launch.json")
        # A submitted launch records the head as the baseline's task mapping.
        write_json_atomic(launch, {**load_json(launch), "status": "submitted"})

    assert sorted(path.name for path in (root / "baselines").iterdir()) == [
        f"{identity}-omat-abc12345",
        f"{identity}-omol-abc12345",
    ]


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


def test_the_default_slurm_steps_both_wait(root, tmp_path, monkeypatch, capsys):
    which = shutil.which
    monkeypatch.setattr(
        shutil, "which", lambda name: "/bin/sbatch" if name == "sbatch" else which(name)
    )
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    checkpoint = write_tiny_checkpoint(tmp_path / "omat.pt", datasets=("omat",))
    identity = f"omat-{file_md5(checkpoint)[:8]}"
    name = f"{identity}-omat-abc12345"
    model = ["--checkpoint", str(checkpoint), "--checkpoint-id", identity]
    options = ["--run-on", "slurm", "--wait"]

    assert cli.main(["finetune", str(checkpoint), "--dry-run"]) == 0

    steps = [
        ["baseline", *model, "--map-tasks-to", "omat", "--name", name, *options],
        ["full", "nitro", "--baseline", name, *model, *options, "--format", "summary"],
    ]
    assert capsys.readouterr().out.splitlines()[1:3] == [
        f"Step {n}: {cli.COMMAND} {shlex.join(step)}" for n, step in enumerate(steps, 1)
    ]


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


def test_nitro_on_a_local_host_without_a_gpu_warns_up_front(
    root, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    checkpoint = write_tiny_checkpoint(tmp_path / "omat.pt", datasets=("omat",))
    command = ["finetune", str(checkpoint), "--run-on", "local", "--no-wandb"]

    assert cli.main([*command, "--dry-run"]) == 0

    assert capsys.readouterr().err.splitlines()[0] == _CPU_WARNING


def test_nitro_without_checkpoint_lists_warns_that_it_admits_only_releases(
    root, tmp_path, monkeypatch, capsys
):
    monkeypatch.setitem(sys.modules, _NITRO_CHECKPOINTS, None)
    checkpoint = write_tiny_checkpoint(tmp_path / "omat.pt", datasets=("omat",))

    assert cli.main(["finetune", str(checkpoint), *_LOCAL, "--dry-run"]) == 0

    assert capsys.readouterr().err.splitlines() == [
        _CPU_WARNING,
        "Warning: UMA Nitro in this checkout admits only the released uma-s-1p2p1 "
        "checkpoints, so nitro runs of any other checkpoint fail. The baseline "
        "still builds, and the nitro check then fails; grade with --profile fp32 "
        "instead.",
    ]
    assert cli._nitro_warning("uma-s-1p2p1-ft-d4rev") is None


@pytest.mark.parametrize("listed", [True, False])
def test_nitro_with_checkpoint_lists_warns_with_their_md5sum_hint(
    root, tmp_path, monkeypatch, capsys, listed
):
    checkpoint = write_tiny_checkpoint(tmp_path / "omat.pt", datasets=("omat",))
    hint = (
        f"{checkpoint} (md5 0123) is not in Nitro's checkpoint lists. If it is a "
        f"fine-tune of uma-s-1p2p1, list it to run it with Nitro: `md5sum "
        f"{checkpoint} >> nitro_compatible_checkpoints.txt`"
    )
    admitted = []

    def admit(loaded, path):
        admitted.append((loaded.tasks_config[0]["datasets"], path))
        if not listed:
            raise UMANitroNotSupportedError(hint)

    module = types.ModuleType(_NITRO_CHECKPOINTS)
    module.admit = admit
    monkeypatch.setitem(sys.modules, _NITRO_CHECKPOINTS, module)

    assert cli.main(["finetune", str(checkpoint), *_LOCAL, "--dry-run"]) == 0

    assert admitted == [(["omat"], str(checkpoint))]
    warning = [
        f"Warning: UMA Nitro would not admit this checkpoint, so its nitro runs "
        f"fail: {hint}",
        "The baseline still builds, and the nitro check then fails. If the "
        "message above shows how to list the checkpoint, list it and rerun; "
        "otherwise grade with --profile fp32.",
    ]
    assert capsys.readouterr().err.splitlines() == [
        _CPU_WARNING,
        *([] if listed else warning),
    ]


def _verdicts(printed: str) -> dict[str, str]:
    """
    Return each suite's status in the last printed suite qualification table.
    """
    lines = printed[printed.rindex("Suite qualification") :].splitlines()[3:]
    rows = (line.split(" | ") for line in itertools.takewhile(bool, lines))
    return {cells[0].strip(): cells[1].strip() for cells in rows}


def test_one_command_seals_a_fine_tune_baseline_and_a_rerun_reuses_it(tmp_path, capsys):
    checkpoint = write_tiny_checkpoint(tmp_path / "omat.pt", datasets=("omat",))
    suites = ["inference", "edge-cases"]
    command = ["finetune", str(checkpoint), "--profile", "fp32", *_LOCAL]
    command += [option for suite in suites for option in ("--suite", suite)]
    passed = {display_name(suite): "PASS@FP32" for suite in suites}
    with _cli_sandbox(tmp_path) as root:
        assert cli.main(command) == 0

        printed = capsys.readouterr().out
        assert printed.startswith("Head: omat\n")
        (sealed,) = root.glob("baselines/*.baseline")
        assert f"Finalized; {sealed} is now the current baseline." in printed
        baseline = load_json(open_artifact(sealed) / "baseline.json")
        assert (baseline["map_tasks_to"], sorted(baseline["suites"])) == (
            "omat",
            sorted(suites),
        )
        assert _verdicts(printed) == passed
        (report,) = root.glob("reports/fp32/full/*/report.json")
        assert f"JSON report: {report}" in printed
        launches = sorted(root.glob("baselines/*/launches/*"))

        assert cli.main(command) == 0

        printed = capsys.readouterr().out
        assert f"Already finalized; {sealed} is now the current baseline." in printed
        assert sorted(root.glob("baselines/*/launches/*")) == launches
        assert _verdicts(printed) == passed
        assert len([*root.glob("reports/fp32/full/*/report.json")]) == 2
