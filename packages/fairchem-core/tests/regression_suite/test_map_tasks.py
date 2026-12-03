"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from tests.regression_suite.artifact_factories import sealed_baseline
from tests.regression_suite.tiny_model import write_tiny_checkpoint

from regression_suite import cli
from regression_suite.artifacts.baselines import (
    baseline_provenance,
    check_baseline,
)
from regression_suite.artifacts.storage import (
    fragment_path,
    load_json,
    write_json_atomic,
)
from regression_suite.evaluation.calibration import _campaign_fields
from regression_suite.evaluation.comparison import summarize_run
from regression_suite.evaluation.identity import suite_expectation
from regression_suite.execution import campaign
from regression_suite.execution.campaign import recorded_suites
from regression_suite.execution.runner import (
    check_task_map,
    run_suite,
    task_config,
)
from regression_suite.reporting.formatting import provenance_lines
from regression_suite.spec.hashing import stable_hash
from regression_suite.spec.profiles import profile_config
from regression_suite.spec.schema import (
    BASELINE_SCHEMA_VERSION,
    CommandError,
    RegressionSchemaError,
)
from regression_suite.suites import STANDARD_SUITES, load_suite
from regression_suite.suites.prediction_fidelity.suite import TASKS

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.serial


def test_suite_expectation_moves_untrained_properties_to_the_mapped_head():
    profile = profile_config("fp32_eager")
    plain = suite_expectation("autograd-frequencies", profile)
    mapped = suite_expectation("autograd-frequencies", profile, "omat")

    assert plain["inference_settings"]["predict_untrained_hessian"] == ["omol"]
    assert mapped["inference_settings"]["predict_untrained_hessian"] == ["omat"]
    plain.pop("inference_settings")
    mapped.pop("inference_settings")
    assert mapped == plain
    assert suite_expectation("inference", profile, "omol") == suite_expectation(
        "inference", profile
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


def _model(checkpoint: Path) -> list[str]:
    model = ["--checkpoint", str(checkpoint), "--checkpoint-id", "tiny"]
    return [*model, "--run-on", "local"]


@pytest.mark.parametrize("command", [["baseline", "--dry-run"], ["quick", "fp32"]])
@pytest.mark.parametrize(
    ("mapping", "error"),
    [
        (
            ["--map-tasks-to", "omat"],
            "--map-tasks-to omat: the checkpoint has no such dataset; "
            "choose one of omol",
        ),
        (
            [],
            "the checkpoint has no head for oc20, oc22, oc25, odac, omat, omc, "
            "which the suites' cases use; pass --map-tasks-to with one of omol",
        ),
    ],
)
def test_a_checkpoint_without_a_head_for_every_case_starts_nothing(
    root, tmp_path, monkeypatch, capsys, command, mapping, error
):
    checkpoint = write_tiny_checkpoint(tmp_path / "omol.pt", datasets=("omol",))
    monkeypatch.setattr(cli, "run_quick", lambda **_: pytest.fail("quick started"))

    arguments = [*command, *_model(checkpoint), *mapping]
    assert cli.main([*arguments, "--device", "cpu", "--no-wandb"]) == 1

    assert capsys.readouterr().err == f"Error: {error}\n"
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


def _quick_result(suite: str, map_tasks_to: str) -> dict:
    """
    Return a passing quick result of one suite without observables.
    """
    return {
        "mode": "quick",
        "suite": suite,
        "profile": "fp32-eager",
        "reference": "fp32-eager",
        "checkpoint": "tiny",
        "records_path": "",
        "reference_path": "",
        "summary": {
            "identity": {"map_tasks_to": map_tasks_to},
            "completion": {"completed_cases": 1, "requested_cases": 1},
            "observables": {},
        },
        "status": "OK",
        "passed": True,
        "verdicts": {},
        "qualification": None,
        "elapsed_seconds": 0.0,
    }


@pytest.mark.parametrize(
    ("options", "checked", "skipped"),
    [
        ([], _ON_OMOL, _OFF_DOMAIN_SUITES),
        (["--suite", "elastic", "--suite", "phonon-crystal"], _OFF_DOMAIN_SUITES, []),
    ],
)
def test_quick_checks_mapped_to_omol_skip_suites_off_their_domain_unless_named(
    root, tmp_path, monkeypatch, capsys, options, checked, skipped
):
    checkpoint = write_tiny_checkpoint(tmp_path / "omol.pt", datasets=("omol",))
    runs = []

    def run_quick(*, suites, map_tasks_to, **_options):
        runs.append(list(suites))
        return [_quick_result(suite, map_tasks_to) for suite in suites]

    monkeypatch.setattr(cli, "run_quick", run_quick)
    command = ["quick", "fp32", *_model(checkpoint), "--map-tasks-to", "omol"]

    assert cli.main([*command, *options, "--device", "cpu", "--no-wandb"]) == 0

    assert runs == [checked]
    lines = [f"{suite} {_OFF_DOMAIN}" for suite in skipped]
    printed = capsys.readouterr().out.splitlines()
    assert [line for line in printed if "skipped" in line] == lines
    (report_dir,) = root.glob("reports/fp32/quick/*/")
    report = load_json(report_dir / "report.json")
    assert report["exit_code"] == 0
    assert report.get("skipped_suites", {}) == dict.fromkeys(skipped, _OFF_DOMAIN)
    page = (report_dir / "index.html").read_text()
    assert all(line in page for line in lines)


@pytest.mark.parametrize("command", ["fast", "full"])
def test_checks_grade_every_suite_of_a_mapped_baseline_off_domain_ones_included(
    root, tmp_path, monkeypatch, capsys, command
):
    # Built with `baseline --map-tasks-to omol --suite inference --suite elastic`.
    suites = ["inference", "elastic"]
    profile = profile_config("fp32_eager")
    entries = {
        suite: {
            "git_commit": "commit",
            **{
                field: suite_expectation(suite, profile)[field]
                for field in ("plan_hash", "suite_contract_hash")
            },
        }
        for suite in suites
    }
    baseline = {
        "baseline_id": "mapped",
        "checkpoint": "uma-s-1p2p1",
        "campaign": "partial",
        "scope": "full",
        "device": "cpu",
        "seed": 42,
        "map_tasks_to": "omol",
        "suites": entries,
    }
    resolved = SimpleNamespace(path=tmp_path / "mapped.baseline", source="local")
    monkeypatch.setattr(cli, "_resolved_baseline", lambda *_: (resolved, baseline))
    monkeypatch.setattr(cli, "_print_baseline", lambda *_: None)
    monkeypatch.setattr(campaign, "check_baseline", lambda _path: baseline)
    fast = []

    def run_fast(*, suites, **_options):
        fast.append(list(suites))
        return [_quick_result(suite, "omol") | {"mode": "fast"} for suite in suites]

    monkeypatch.setattr(cli, "run_fast", run_fast)
    options = ["--dry-run"] if command == "full" else []

    assert cli.main([command, "fp32", *options, "--run-on", "local", "--no-wandb"]) == 0

    assert "skipped" not in capsys.readouterr().out
    if command == "fast":
        assert fast == [suites]
        (report,) = root.glob("reports/fp32/fast/*/report.json")
        assert "skipped_suites" not in load_json(report)
    else:
        (launch,) = root.glob("candidates/*/launches/*/launch.json")
        assert load_json(launch)["selected_suites"] == suites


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


def test_only_cases_on_missing_heads_need_a_mapping(tmp_path):
    checkpoint = str(write_tiny_checkpoint(tmp_path / "omol.pt", datasets=("omol",)))
    check_task_map(checkpoint, None, ["autograd-frequencies"])
    with pytest.raises(CommandError, match="no head for omat,"):
        check_task_map(checkpoint, None, ["inference"])

    # Without a mapping, a checkpoint this check cannot read fails in its runs.
    unreadable = tmp_path / "empty.pt"
    unreadable.touch()
    check_task_map(str(unreadable), None, ["inference"])
    with pytest.raises(CommandError, match="cannot read the datasets"):
        check_task_map(str(unreadable), "omol", ["inference"])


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


def test_baselines_without_a_task_mapping_keep_their_fields(tmp_path):
    # Like the published uma-s-1p2p1 baseline, sealed before mappings existed.
    sealed = sealed_baseline(tmp_path, "uma-s-1p2p1-c7730ed6")
    provenance = baseline_provenance(check_baseline(sealed), sealed)

    assert "map_tasks_to" not in provenance
    assert not any("mapped" in line for line in provenance_lines(provenance))
    identity = {"checkpoint": "uma-s-1p2p1", "seed": 42, "device": "cuda"}
    assert _campaign_fields(identity) == {**identity, "scope": "full"}
    mapped = _campaign_fields({**identity, "map_tasks_to": "omol"})
    assert mapped == {**identity, "scope": "full", "map_tasks_to": "omol"}
