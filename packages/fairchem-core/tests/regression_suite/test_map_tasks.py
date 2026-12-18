"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from tests.regression_suite.tiny_model import write_tiny_checkpoint

from regression_suite import cli
from regression_suite.artifacts.storage import (
    fragment_path,
    load_json,
    write_json_atomic,
)
from regression_suite.evaluation.comparison import summarize_run
from regression_suite.execution.campaign import recorded_suites
from regression_suite.execution.runner import (
    run_suite,
    task_config,
)
from regression_suite.spec.hashing import stable_hash
from regression_suite.spec.schema import (
    BASELINE_SCHEMA_VERSION,
    CALIBRATION_RUNS,
    RegressionSchemaError,
)
from regression_suite.suites import STANDARD_SUITES, load_suite
from regression_suite.suites.prediction_fidelity.suite import TASKS

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial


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


def _model(checkpoint: Path) -> list[str]:
    model = ["--checkpoint", str(checkpoint), "--checkpoint-id", "tiny"]
    return [*model, "--run-on", "local"]


@pytest.mark.parametrize("command", [["baseline", "--dry-run"], ["quick", "fp32"]])
def test_a_mapping_to_a_dataset_the_checkpoint_lacks_starts_nothing(
    root, tmp_path, monkeypatch, capsys, command
):
    checkpoint = write_tiny_checkpoint(tmp_path / "omol.pt", datasets=("omol",))
    monkeypatch.setattr(cli, "run_quick", lambda **_: pytest.fail("quick started"))

    arguments = [*command, *_model(checkpoint), "--map-tasks-to", "omat"]
    assert cli.main([*arguments, "--device", "cpu", "--no-wandb"]) == 1

    assert capsys.readouterr().err == (
        "Error: --map-tasks-to omat: the checkpoint has no such dataset; "
        "choose one of omol\n"
    )
    assert not root.exists()


_OFF_DOMAIN = "skipped: off-domain for omol (use --suite to run it)"
_OFF_DOMAIN_SUITES = ["elastic", "phonon-crystal"]
_ON_OMOL = [suite for suite in STANDARD_SUITES if suite not in _OFF_DOMAIN_SUITES]


@pytest.mark.parametrize(
    ("datasets", "options", "planned", "skipped"),
    [
        (("omol",), ["--map-tasks-to", "omol"], _ON_OMOL, _OFF_DOMAIN_SUITES),
        (("omol",), ["--map-tasks-to", "omol", "--suite", "elastic"], ["elastic"], []),
        # Both suites' cases are omat, so on an omat head they run as usual.
        (("omat",), ["--map-tasks-to", "omat"], STANDARD_SUITES, []),
        (TASKS, [], STANDARD_SUITES, []),
    ],
)
def test_mapped_baselines_skip_suites_off_their_domain_unless_named(
    root, tmp_path, capsys, datasets, options, planned, skipped
):
    checkpoint = write_tiny_checkpoint(tmp_path / "tiny.pt", datasets=datasets)
    command = ["baseline", "--dry-run", *_model(checkpoint), *options]

    assert cli.main([*command, "--device", "cpu", "--no-wandb"]) == 0

    printed = capsys.readouterr().out.splitlines()
    assert f"Suites: {', '.join(planned)}" in printed
    assert [line for line in printed if "skipped" in line] == [
        f"{suite} {_OFF_DOMAIN}" for suite in skipped
    ]
    (launch,) = root.glob("baselines/*/launches/*/launch.json")
    phases = load_json(launch)["phases"].values()
    tasks = {task["suite"] for phase in phases for task in phase.get("tasks", [])}
    assert tasks == set(planned)


def _record_omol_baseline(run: Path, record: str) -> None:
    """
    Record in ``run`` an omol-mapped baseline that opted into ``elastic``, as a
    submitted launch or as a ``baseline.json`` whose launches were removed.
    """
    if record == "launch":
        manifest = {"status": "submitted", "campaign": "standard", "phases": {}}
        manifest |= {"map_tasks_to": "omol", "suites": ["elastic"]}
        write_json_atomic(run / "launches" / "earlier" / "launch.json", manifest)
        return
    payload = {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "checkpoint": "tiny",
        "campaign": "partial",
        "seed": 42,
        "device": "cpu",
        "scope": "full",
        "map_tasks_to": "omol",
        "calibration_policy": {
            "safety_factor": 2.0,
            "calibration_runs": CALIBRATION_RUNS,
        },
        "suites": {"elastic": {}},
    }
    baseline = {**payload, "baseline_id": stable_hash(payload)}
    write_json_atomic(run / "baseline.json", baseline)


@pytest.mark.parametrize("record", ["launch", "baseline"])
def test_a_later_launch_keeps_the_mapping_and_suites_its_baseline_recorded(
    root, tmp_path, capsys, record
):
    checkpoint = write_tiny_checkpoint(tmp_path / "omol.pt", datasets=("omol",))
    _record_omol_baseline(root / "baselines" / "omol", record)
    command = ["baseline", "--dry-run", "--name", "omol", *_model(checkpoint)]
    command += ["--device", "cpu", "--no-wandb"]

    assert cli.main(command) == 0

    printed = capsys.readouterr().out.splitlines()
    assert "Tasks mapped to omol" in printed
    planned = [suite for suite in STANDARD_SUITES if suite != "phonon-crystal"]
    assert f"Suites: {', '.join(planned)}" in printed
    assert [line for line in printed if "skipped" in line] == [
        f"phonon-crystal {_OFF_DOMAIN}"
    ]
    assert cli.main([*command, "--map-tasks-to", "omat"]) == 1
    assert capsys.readouterr().err == (
        "Error: --map-tasks-to omat: baseline omol is mapped to omol; drop the "
        "flag to extend it, or pass another --name\n"
    )


def test_only_launches_that_started_jobs_add_suites_to_a_baseline(tmp_path):
    ran = {"reference": {"array_job_id": "local-reference"}}
    for name, status, phases, suites in [
        ("dry", "planned", {}, ["elastic"]),
        ("failed", "submission_failed", {}, ["nve-md"]),
        # A local launch fails with its finalizer, after its jobs ran.
        ("finalize-failed", "submission_failed", ran, ["edge-cases"]),
        ("ran", "submitted", ran, ["phonon-crystal"]),
        ("ran-later", "submitted", ran, ["inference"]),
    ]:
        manifest = {"status": status, "campaign": "standard", "suites": suites}
        write_json_atomic(
            tmp_path / "launches" / name / "launch.json", manifest | {"phases": phases}
        )

    assert recorded_suites(tmp_path) == ("edge-cases", "inference", "phonon-crystal")


def test_runs_pair_only_with_references_of_the_same_task_mapping(tmp_path):
    checkpoint = write_tiny_checkpoint(tmp_path / "tiny.pt")
    output = tmp_path / "out"

    def run(role: str, profile: str, **values) -> dict:
        model = {"checkpoint": str(checkpoint), "checkpoint_id": "tiny"}
        values |= {"scope": "smoke", "output_dir": str(output), "device": "cpu"}
        config = task_config("autograd-frequencies", role, profile, model | values)
        return run_suite(config)["identity"]

    reference = run("reference", "fp64-eager", map_tasks_to="omat")
    assert reference["map_tasks_to"] == "omat"
    assert reference["inference_settings"]["predict_untrained_hessian"] == ["omat"]
    mapped = run("calibration", "fp32-eager", map_tasks_to="omat")
    unmapped = run("comparison", "fp32-eager")
    assert "map_tasks_to" not in unmapped

    suite = load_suite("autograd-frequencies")
    reference_path = fragment_path(output, suite.name, "fp64-eager", "reference")
    path = fragment_path(output, suite.name, mapped["profile"], "calibration")
    assert summarize_run(path, reference_path, suite)["observables"]
    path = fragment_path(output, suite.name, unmapped["profile"], "comparison")
    with pytest.raises(RegressionSchemaError, match="map_tasks_to differs"):
        summarize_run(path, reference_path, suite)
