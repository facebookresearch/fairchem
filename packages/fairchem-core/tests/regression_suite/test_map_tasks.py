"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import pytest
from tests.regression_suite.artifact_factories import sealed_baseline
from tests.regression_suite.tiny_model import write_tiny_checkpoint

from regression_suite import cli
from regression_suite.artifacts.baselines import (
    baseline_provenance,
    check_baseline,
)
from regression_suite.artifacts.storage import fragment_path
from regression_suite.evaluation.calibration import _campaign_fields
from regression_suite.evaluation.comparison import summarize_run
from regression_suite.evaluation.identity import suite_expectation
from regression_suite.execution.runner import (
    check_task_map,
    run_suite,
    task_config,
)
from regression_suite.reporting.formatting import provenance_lines
from regression_suite.spec.profiles import profile_config
from regression_suite.spec.schema import (
    CommandError,
    RegressionSchemaError,
)
from regression_suite.suites import load_suite

pytestmark = pytest.mark.serial


def test_suite_expectation_moves_untrained_properties_to_the_mapped_head():
    profile = profile_config("fp32_eager")
    plain = suite_expectation("autograd-frequencies", profile)
    mapped = suite_expectation("autograd-frequencies", profile, "omat")

    assert plain["inference_settings"]["predict_untrained_hessian"] == ["omol"]
    assert mapped["inference_settings"]["predict_untrained_hessian"] == ["omat"]
    # Plans keep their tasks, so only the settings change.
    plain.pop("inference_settings")
    mapped.pop("inference_settings")
    assert mapped == plain
    assert suite_expectation("inference", profile, "omol") == suite_expectation(
        "inference", profile
    )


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
    tmp_path, monkeypatch, capsys, command, mapping, error
):
    checkpoint = write_tiny_checkpoint(tmp_path / "omol.pt", datasets=("omol",))
    monkeypatch.setattr(cli, "artifact_root", lambda: tmp_path / "root")
    monkeypatch.setattr(cli, "checkout_root", lambda: tmp_path / "repo")
    monkeypatch.setattr(cli, "_short_commit", lambda _repo: "abc12345")
    monkeypatch.setattr(
        "regression_suite.execution.source.git_provenance",
        lambda _repo_dir: ("commit", False),
    )
    monkeypatch.setattr(cli, "run_quick", lambda **_: pytest.fail("quick started"))
    model = ["--checkpoint", str(checkpoint), "--checkpoint-id", "tiny-omol"]

    arguments = [*command, *model, *mapping, "--run-on", "local"]
    assert cli.main([*arguments, "--device", "cpu", "--no-wandb"]) == 1

    assert capsys.readouterr().err == f"Error: {error}\n"
    assert not (tmp_path / "root").exists()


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
