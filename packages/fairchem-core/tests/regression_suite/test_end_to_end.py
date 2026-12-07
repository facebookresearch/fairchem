"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import shutil
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import huggingface_hub
import pytest
import torch
from tests.regression_suite.tiny_model import write_tiny_checkpoint

import fairchem.core
from fairchem.core.common.checksums import file_md5
from regression_suite import cli
from regression_suite.artifacts import storage
from regression_suite.artifacts.storage import (
    load_json,
    open_artifact,
    write_json_atomic,
)
from regression_suite.execution.source import SOURCE_MARKER
from regression_suite.reporting.formatting import display_name
from regression_suite.spec.hashing import stable_hash
from regression_suite.suites import STANDARD_SUITES

if TYPE_CHECKING:
    from collections.abc import Iterator

# Calibrate a tiny random-weight UMA end to end on CPU. One sealed baseline per
# module grades every candidate of the multi-task model; a single-task
# fine-tune seals its own. On CPU, FP64 reruns are bitwise identical and a TF32
# profile computes in plain FP32, so FP64 candidates must reach the FP64 tier
# and FP32 and TF32 candidates exactly the FP32 tier. The TF32 tier is covered
# by real-model campaigns on the GPU.
pytestmark = pytest.mark.serial

# Workers record this commit only if they read it from the snapshot marker.
_SNAPSHOT_COMMIT = "e2e0" * 10
_REPO_ROOT = Path(__file__).resolve().parents[4]


def _link_farm(source: Path, destination: Path, copied: Path) -> None:
    """
    Mirror ``source`` with symlinks, except for real directories leading to
    ``copied`` and a copy of it.
    """
    destination.mkdir(parents=True)
    for entry in source.iterdir():
        if entry == copied:
            shutil.copy2(entry, destination / entry.name)
        elif copied.is_relative_to(entry):
            _link_farm(entry, destination / entry.name, copied)
        else:
            (destination / entry.name).symlink_to(entry)


def _working_tree_snapshot(_repo_dir, commit, destination) -> Path:
    """
    Stand in for ``git archive`` with the imported suite and ``fairchem.core``,
    so a dirty checkout tests its own code.

    Workers look for the marker at the root above the resolved ``storage.py``,
    which follows symlinks, so that file is copied and the rest is linked.
    """
    root = Path(destination)
    copied = Path(storage.__file__).resolve()
    _link_farm(copied.parents[1], root / storage.SUITE_DIR, copied)
    core = root / storage.SOURCE_DIR / "fairchem" / "core"
    core.parent.mkdir(parents=True)
    core.symlink_to(Path(fairchem.core.__file__).resolve().parent)
    write_json_atomic(root / SOURCE_MARKER, {"git_commit": commit})
    return root


@contextlib.contextmanager
def _cli_sandbox(scratch: Path) -> Iterator[Path]:
    """
    Point the CLI at a scratch artifact root, which is yielded, and launch
    from a clean snapshot of the working tree.
    """
    root = scratch / "root"
    threads = torch.get_num_threads()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli, "artifact_root", lambda: root)
        patch.setattr(
            huggingface_hub,
            "hf_hub_download",
            lambda *_args, **_options: pytest.fail("unexpected Hugging Face download"),
        )
        patch.setattr(
            "regression_suite.execution.source.git_provenance",
            lambda _repo_dir: (_SNAPSHOT_COMMIT, False),
        )
        patch.setattr(
            "regression_suite.execution.campaign.create_source_snapshot",
            _working_tree_snapshot,
        )
        # Keep artifacts out of the real checkout by standing in for it.
        patch.setattr(cli, "checkout_root", lambda: _REPO_ROOT)
        runs = itertools.count()
        patch.setattr(cli, "_timestamp", lambda: f"run{next(runs)}")
        patch.delenv("FAIRCHEM_REGRESSION_CONFIG", raising=False)
        # Launches prepend their snapshot to PYTHONPATH; checks set compile caches.
        patch.setenv("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
        for variable in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
            patch.setenv(variable, str(scratch / variable.lower()))
        torch.set_num_threads(4)
        try:
            yield root
        finally:
            torch.set_num_threads(threads)


_BASELINE = ["baseline", "--device", "cpu", "--no-wandb"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """
    Seal one CPU baseline of a tiny random-weight UMA for the module.
    """
    scratch = tmp_path_factory.mktemp("tiny")
    with _cli_sandbox(scratch) as root:
        checkpoint = write_tiny_checkpoint(scratch / "tiny.pt")
        assert cli.main([*_BASELINE, "--name", "tiny", *_model(checkpoint)]) == 0
        yield SimpleNamespace(
            root=root,
            checkpoint=checkpoint,
            sealed=root / "baselines" / "tiny.baseline",
        )


def _model(checkpoint: Path, checkpoint_id: str = "tiny-uma") -> list[str]:
    model = ["--checkpoint", str(checkpoint), "--checkpoint-id", checkpoint_id]
    return [*model, "--run-on", "local"]


_CHECK_REPORT_KEYS = {
    "mode",
    "profile",
    "reference",
    "checkpoint",
    "created_at",
    "baseline",
    "suites",
    "exit_code",
}


def _check_report(tiny, mode: str, profile: str) -> dict:
    """
    Return the only ``mode`` check's JSON report, filed under the run's
    timestamp beside the other reports, after checking that its HTML report
    names every suite the JSON report holds.
    """
    (results,) = tiny.root.glob(f"{mode}/*/")
    stamp = results.name.removeprefix(f"{profile}-")
    run = tiny.root / "reports" / profile / mode / stamp
    assert [*tiny.root.glob(f"reports/*/{mode}/*/")] == [run]
    report = json.loads((run / "report.json").read_text())
    assert set(report) == _CHECK_REPORT_KEYS
    page = (run / "index.html").read_text()
    assert all(suite["suite"] in page for suite in report["suites"])
    return report


def _full(
    tiny, profile: str, checkpoint: Path, *options: str
) -> tuple[int, Path, Path]:
    """
    Grade ``profile`` against the sealed baseline; return the exit code, the
    candidate directory, and the report directory this run wrote.
    """
    before = set(tiny.root.glob("candidates/*"))
    command = ["full", profile, "--baseline", str(tiny.sealed), "--no-wandb"]
    code = cli.main([*command, *options, *_model(checkpoint)])
    (candidate,) = set(tiny.root.glob("candidates/*")) - before
    run = candidate.name.removeprefix(f"{profile}-")
    assert not (candidate / "report").exists()
    return code, candidate, tiny.root / "reports" / profile / "full" / run


def test_quick_compares_fp32_with_fp64_on_every_standard_suite(tiny, capsys):
    command = ["quick", "fp32", "--reference", "fp64", "--device", "cpu"]
    capsys.readouterr()

    assert cli.main([*command, *_model(tiny.checkpoint)]) == 0

    results = [load_json(path) for path in tiny.root.glob("quick/*/*/result.json")]
    assert sorted(result["suite"] for result in results) == sorted(STANDARD_SUITES)
    assert {result["status"] for result in results} == {"OK"}
    assert any(
        (observable["statistics"]["p95"] or 0.0) > 0.0
        for result in results
        for observable in result["summary"]["observables"].values()
    )
    report = _check_report(tiny, "quick", "fp32")
    assert (report["mode"], report["reference"], report["baseline"]) == (
        "quick",
        "fp64-eager",
        None,
    )
    assert sorted(suite["suite"] for suite in report["suites"]) == sorted(
        STANDARD_SUITES
    )
    # The detailed blocks come first and the overview table ends the output.
    printed = capsys.readouterr().out.splitlines()
    artifact = max(i for i, line in enumerate(printed) if line.startswith("Artifact"))
    separator = next(i for i in range(artifact, len(printed)) if "-+-" in printed[i])
    total = next(i for i, line in enumerate(printed) if line.startswith("Total"))
    rows = [line.split(" | ") for line in printed[separator + 1 : total]]
    assert sorted(tuple(cell.strip() for cell in row[:3]) for row in rows) == sorted(
        (suite["suite"], suite["status"], name)
        for suite in report["suites"]
        for name in suite["verdicts"]
    )


def test_baseline_separates_fp32_limits_from_fp64(tiny):
    baseline = load_json(open_artifact(tiny.sealed) / "baseline.json")

    assert (baseline["scope"], baseline["device"]) == ("full", "cpu")
    assert "map_tasks_to" not in baseline
    assert sorted(baseline["suites"]) == sorted(STANDARD_SUITES)
    runs = [
        run
        for suite in baseline["suites"].values()
        for collection in ("profiles", "verifications")
        for run in suite[collection].values()
    ]
    assert {(run["git_commit"], run["git_dirty"]) for run in runs} == {
        (_SNAPSHOT_COMMIT, False)
    }
    verification = tiny.root / "baselines" / "tiny" / "reports"
    assert {path.parent.name for path in verification.glob("*/index.html")} == {
        f"verification-{profile}-eager" for profile in ("fp64", "fp32", "tf32")
    }
    current = tiny.root / "baselines" / "current"
    assert current.resolve() == tiny.sealed.resolve()

    # Limits never decrease toward lower tiers by construction, so only strict
    # separation shows that FP32 noise was measured above the FP64 floor.
    separated = {}
    for name, suite in baseline["suites"].items():
        separated[name] = [
            fp32[statistic] > limits["FP64"][channel][statistic]
            for observable in suite["observables"].values()
            if (limits := observable["limits"]) is not None
            for channel, fp32 in limits["FP32"].items()
            for statistic in fp32
        ]
    assert all(any(flags) for flags in separated.values()), separated
    flags = list(itertools.chain.from_iterable(separated.values()))
    assert sum(flags) >= 0.8 * len(flags)


def test_baseline_calibrates_on_independent_runs_per_profile(tiny):
    baseline = load_json(open_artifact(tiny.sealed) / "baseline.json")

    assert baseline["calibration_policy"] == {
        "safety_factor": 2.0,
        "calibration_runs": 3,
    }
    for name, suite in baseline["suites"].items():
        count = 5 if name == "edge-cases" else 3
        assert suite["calibration_runs"] == count, name
        for profile, first in suite["profiles"].items():
            runs = [first, *suite["calibration_repeats"][profile]]
            assert len({run["run_id"] for run in runs}) == count
            assert len({run["fragment"] for run in runs}) == count
            assert all(
                len(observable["calibration_repeats"][profile]) == count - 1
                for observable in suite["observables"].values()
            )


def _single_run_baseline(sealed: Path, destination: Path) -> Path:
    """
    Rewrite a sealed baseline as baselines were finalized before repeated
    calibration, at schema version 8 with one calibration run per profile.
    """
    with zipfile.ZipFile(sealed) as source:
        payload = json.loads(source.read("baseline.json"))
        del payload["baseline_id"], payload["calibration_policy"]["calibration_runs"]
        payload["schema_version"] = 8
        for entry in payload["suites"].values():
            del entry["calibration_runs"], entry["calibration_repeats"]
            for observable in entry["observables"].values():
                del observable["calibration_repeats"]
        payload["baseline_id"] = stable_hash(payload)
        with zipfile.ZipFile(destination, "w") as target:
            for member in source.namelist():
                if member == "baseline.json":
                    target.writestr(member, json.dumps(payload))
                elif "/calibration-" not in member:
                    target.writestr(member, source.read(member))
    return destination


def test_baseline_calibrated_on_one_run_still_grades(tiny, tmp_path):
    old = _single_run_baseline(tiny.sealed, tmp_path / "single-run.baseline")
    command = ["full", "fp32", "--baseline", str(old), "--suite", "inference"]
    before = set(tiny.root.glob("reports/fp32/full/*/"))

    assert cli.main([*command, "--no-wandb", *_model(tiny.checkpoint)]) == 0

    (report_dir,) = set(tiny.root.glob("reports/fp32/full/*/")) - before
    report = load_json(report_dir / "report.json")
    assert [(suite["suite"], suite["status"]) for suite in report["suites"]] == [
        ("inference", "PASS@FP32")
    ]


@pytest.mark.parametrize(
    ("profile", "status", "output_format"),
    [
        ("fp64", "PASS", "table"),
        ("fp32", "PASS@FP32", "summary"),
        ("tf32", "PASS@FP32", "table"),
    ],
)
def test_full_candidates_land_on_their_precision_tier(
    tiny, capsys, profile, status, output_format
):
    capsys.readouterr()
    options = ("--format", output_format)
    code, _candidate, report_dir = _full(tiny, profile, tiny.checkpoint, *options)

    assert code == 0
    printed = capsys.readouterr().out
    overview = printed.rindex("Suite qualification")
    details = printed.rfind("observable statistics")
    assert details < 0 if output_format == "summary" else 0 < details < overview
    assert printed[overview:].count(status) >= len(STANDARD_SUITES)
    report = load_json(report_dir / "report.json")
    assert (report_dir / "index.html").is_file()
    assert {suite["suite"]: suite["status"] for suite in report["suites"]} == (
        dict.fromkeys(STANDARD_SUITES, status)
    )


def test_fast_fp32_smoke_passes_at_fp32(tiny, capsys):
    command = ["fast", "fp32", "--baseline", str(tiny.sealed), "--format", "json"]
    capsys.readouterr()

    assert cli.main([*command, *_model(tiny.checkpoint)]) == 0

    results = [load_json(path) for path in tiny.root.glob("fast/*/*/result.json")]
    assert {result["suite"]: result["status"] for result in results} == (
        dict.fromkeys(STANDARD_SUITES, "SMOKE_PASS@FP32")
    )
    report = _check_report(tiny, "fast", "fp32")
    assert (report["mode"], report["exit_code"]) == ("fast", 0)
    assert report["baseline"]["name"] == "tiny"
    assert "map_tasks_to" not in report["baseline"]
    assert json.loads(capsys.readouterr().out) == report
    assert {suite["suite"]: suite["status"] for suite in report["suites"]} == (
        dict.fromkeys(STANDARD_SUITES, "SMOKE_PASS@FP32")
    )


def test_full_fails_a_model_with_different_weights(tiny):
    changed = write_tiny_checkpoint(tiny.checkpoint.with_name("changed.pt"), seed=1)

    code, _candidate, report_dir = _full(tiny, "fp32", changed)

    assert code == 1
    statuses = {
        suite["suite"]: suite["status"]
        for suite in load_json(report_dir / "report.json")["suites"]
    }
    # The other seed's weights crash phonon-crystal on its full plan.
    not_run = {suite for suite, status in statuses.items() if status == "NOT RUN"}
    assert sorted(statuses) == sorted(STANDARD_SUITES)
    assert not_run <= {"phonon-crystal"}
    assert {statuses[suite] for suite in statuses.keys() - not_run} == {"FAIL"}


def test_report_json_output_parses_despite_output_while_building(
    tiny, monkeypatch, capsys, tmp_path
):
    capsys.readouterr()
    code, candidate, report_dir = _full(
        tiny, "fp64", tiny.checkpoint, "--suite", "inference", "--format", "json"
    )
    assert json.loads(capsys.readouterr().out) == load_json(report_dir / "report.json")
    build = cli.candidate_run_report

    def noisy_build(candidate_dir):
        # GPU libraries such as NVIDIA Warp print a banner when first used.
        print("Warp initialized:")
        return build(candidate_dir)

    monkeypatch.setattr(cli, "candidate_run_report", noisy_build)
    capsys.readouterr()

    assert cli.main(["report", "--format", "json", str(candidate)]) == code
    printed = capsys.readouterr()
    assert json.loads(printed.out) == load_json(report_dir / "report.json")
    assert "Warp initialized:" in printed.err

    output = tmp_path / "report.json"
    command = ["report", "--format", "json", "--output", str(output)]
    assert cli.main([*command, str(candidate)]) == code
    assert json.loads(output.read_text()) == load_json(report_dir / "report.json")
    assert capsys.readouterr().out == ""


def _verdicts(printed: str) -> dict[str, str]:
    """
    Return each suite's status in the last printed suite qualification table.
    """
    lines = printed[printed.rindex("Suite qualification") :].splitlines()[3:]
    rows = (line.split(" | ") for line in itertools.takewhile(bool, lines))
    return {cells[0].strip(): cells[1].strip() for cells in rows}


def test_single_task_fine_tune_is_baselined_and_checked_on_its_head(tmp_path, capsys):
    # On an omat-only checkpoint the autograd suite's omol Hessian must move to
    # the omat head, in its runs and in the settings full checks expect.
    checkpoint = write_tiny_checkpoint(tmp_path / "omat.pt", datasets=("omat",))
    model = _model(checkpoint, f"omat-{file_md5(checkpoint)[:8]}")
    finetune = ["finetune", str(checkpoint), "--suite", "autograd-frequencies"]
    finetune += ["--profile", "fp32", "--device", "cpu", "--run-on", "local"]
    finetune.append("--no-wandb")
    with _cli_sandbox(tmp_path) as root:
        assert cli.main(finetune) == 0
        printed = capsys.readouterr().out
        assert "Tasks mapped to omat" in printed
        (sealed,) = root.glob("baselines/*.baseline")
        assert f"Finalized; {sealed} is now the current baseline." in printed
        baseline = load_json(open_artifact(sealed) / "baseline.json")
        assert (baseline["map_tasks_to"], [*baseline["suites"]]) == (
            "omat",
            ["autograd-frequencies"],
        )
        reports = root.glob("baselines/*/reports/verification-*/index.html")
        assert len([*reports]) == 3
        assert _verdicts(printed) == {display_name("autograd-frequencies"): "PASS@FP32"}
        (report_dir,) = root.glob("reports/fp32/full/*/")
        assert f"JSON report: {report_dir / 'report.json'}" in printed
        report = load_json(report_dir / "report.json")
        assert report["baseline"]["map_tasks_to"] == "omat"
        assert {suite["status"] for suite in report["suites"]} == {"PASS@FP32"}
        assert "tasks mapped to omat" in (report_dir / "index.html").read_text()
        launches = sorted(root.glob("baselines/*/launches/*"))

        # A rerun reuses the sealed baseline and starts no launch.
        assert cli.main([*finetune, "--dry-run"]) == 0
        assert "Status: already_complete" in capsys.readouterr().out
        assert sorted(root.glob("baselines/*/launches/*")) == launches

        command = ["quick", "fp32", "--reference", "fp64", "--device", "cpu"]
        command += ["--suite", "autograd-frequencies", "--map-tasks-to", "omat"]
        assert cli.main([*command, *model]) == 0
        assert "Tasks mapped to omat" in capsys.readouterr().out
        _assert_mapped_check_report(root, "quick")

        command = ["fast", "fp32", "--baseline", str(sealed), "--no-wandb"]
        assert cli.main([*command, *model]) == 0
        assert "  tasks mapped to omat" in capsys.readouterr().out
        results = [load_json(path) for path in root.glob("fast/*/*/result.json")]
        assert {result["status"] for result in results} == {"SMOKE_PASS@FP32"}
        fast = _assert_mapped_check_report(root, "fast")
        assert fast["baseline"]["map_tasks_to"] == "omat"


def test_baseline_of_named_suites_grows_and_checks_grade_the_suites_it_holds(
    tmp_path, capsys
):
    # On an omol-only fine-tune every elastic case, all omat, runs off-domain.
    checkpoint = write_tiny_checkpoint(tmp_path / "omol.pt", datasets=("omol",))
    model = _model(checkpoint, "tiny-omol")
    reason = "skipped: off-domain for omol (use --suite to run it)"
    suites = ["autograd-frequencies", "elastic"]
    with _cli_sandbox(tmp_path) as root:
        sealed = root / "baselines" / "omol.baseline"

        def baseline_suites() -> list[str]:
            return sorted(load_json(open_artifact(sealed) / "baseline.json")["suites"])

        command = [*_BASELINE, "--name", "omol"]
        mapped = [*command, "--map-tasks-to", "omol", *model]
        skipped = [f"{suite} {reason}" for suite in ("elastic", "phonon-crystal")]
        quick = ["quick", "fp32", "--reference", "fp64", "--device", "cpu"]
        assert cli.main([*quick, "--map-tasks-to", "omol", *model]) == 0
        printed = capsys.readouterr().out.splitlines()
        assert [line for line in printed if "skipped" in line] == skipped
        assert cli.main([*mapped, "--suite", "autograd-frequencies"]) == 0
        assert baseline_suites() == suites[:1]
        assert cli.main([*command, *model, "--suite", "elastic"]) == 0
        assert baseline_suites() == suites
        assert cli.main([*command, "--finalize"]) == 0
        assert baseline_suites() == suites
        baseline = load_json(open_artifact(sealed) / "baseline.json")
        assert baseline["campaign"] == "partial"
        capsys.readouterr()

        check = ["fp32", "--baseline", str(sealed), "--no-wandb", *model]
        assert cli.main(["fast", *check]) == 0
        assert "skipped" not in capsys.readouterr().out
        fast = _assert_mapped_check_report(root, "fast", "omol")
        statuses = {suite["suite"]: suite["status"] for suite in fast["suites"]}
        assert statuses == dict.fromkeys(suites, "SMOKE_PASS@FP32")
        assert "skipped_suites" not in fast
        assert cli.main(["full", *check]) == 0
        (report_dir,) = root.glob("reports/fp32/full/*/")
        report = load_json(report_dir / "report.json")
        statuses = {suite["suite"]: suite["status"] for suite in report["suites"]}
        assert statuses == dict.fromkeys(suites, "PASS@FP32")


def _assert_mapped_check_report(root: Path, mode: str, dataset: str = "omat") -> dict:
    """
    Check that a check's reports show its mapping to ``dataset`` once, and
    return the JSON report.
    """
    (run,) = root.glob(f"reports/fp32/{mode}/*/")
    report = load_json(run / "report.json")
    assert report["map_tasks_to"] == dataset
    page = (run / "index.html").read_text().lower()
    assert page.count(f"tasks mapped to {dataset}") == 1
    return report
