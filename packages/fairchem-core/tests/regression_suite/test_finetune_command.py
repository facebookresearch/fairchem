"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import itertools
import shlex
import sys
import types

import pytest
from tests.regression_suite.test_end_to_end import _cli_sandbox
from tests.regression_suite.tiny_model import write_tiny_checkpoint

from fairchem.core.common.checksums import file_md5
from fairchem.core.units.mlip_unit.api.inference import UMANitroNotSupportedError
from regression_suite import cli
from regression_suite.artifacts.storage import load_json, open_artifact
from regression_suite.reporting.formatting import display_name
from regression_suite.suites import STANDARD_SUITES
from regression_suite.suites.prediction_fidelity.suite import TASKS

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
    name = f"{identity}-abc12345"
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


def test_nitro_without_checkpoint_lists_warns_that_it_admits_only_releases(
    root, tmp_path, monkeypatch, capsys
):
    monkeypatch.setitem(sys.modules, _NITRO_CHECKPOINTS, None)
    checkpoint = write_tiny_checkpoint(tmp_path / "omat.pt", datasets=("omat",))

    assert cli.main(["finetune", str(checkpoint), *_LOCAL, "--dry-run"]) == 0

    assert capsys.readouterr().err.splitlines() == [
        "Warning: UMA Nitro in this checkout admits only the released uma-s-1p2p1 "
        "checkpoints, so nitro runs of any other checkpoint fail"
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
    warning = (
        f"Warning: UMA Nitro would not admit this checkpoint, so its nitro runs "
        f"fail: {hint}"
    )
    assert capsys.readouterr().err.splitlines() == ([] if listed else [warning])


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
