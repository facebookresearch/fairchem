"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from regression_suite.artifacts.storage import (
    fragment_path,
    write_json_atomic,
    write_reference,
)
from regression_suite.evaluation.calibration import _limits, finalize_baseline
from regression_suite.execution.campaign import baseline_status, baseline_tasks
from regression_suite.spec.hashing import stable_hash
from regression_suite.spec.schema import (
    CALIBRATION_RUNS,
    PROFILE_TIERS,
    MeasurementRecord,
    RegressionSchemaError,
)
from regression_suite.suites import load_suite
from regression_suite.suites.base import (
    suite_calibration_runs,
    suite_contract_hash,
)

_STATISTICS = ("median_absolute", "p95")


def _runs(*draws: tuple[float, float]) -> list[dict]:
    """
    Return one calibration summary per (median, p95) draw.
    """
    return [
        {"statistics": {"median_absolute": median, "p95": p95}} for median, p95 in draws
    ]


def test_limits_are_twice_the_worst_of_three_calibration_runs():
    # Each statistic's worst draw comes from a different run.
    profiles = {
        "fp64-eager": _runs((1e-9, 4e-9), (3e-9, 2e-9), (2e-9, 3e-9)),
        "fp32-eager": _runs((2e-6, 9e-6), (1e-6, 5e-6), (4e-6, 6e-6)),
        "tf32-eager": _runs((3e-3, 5e-3), (1e-3, 8e-3), (2e-3, 2e-3)),
    }

    limits = _limits(profiles, safety_factor=2.0)

    assert limits == {
        tier: {
            "primary": {
                statistic: 2.0
                * max(run["statistics"][statistic] for run in profiles[profile])
                for statistic in _STATISTICS
            }
        }
        for profile, tier in PROFILE_TIERS
    }


def test_a_tier_merges_only_when_the_worst_looser_run_stays_within_its_limit():
    def limits(fp32_draws: tuple[float, ...]) -> dict:
        profiles = {
            "fp64-eager": [{"statistics": {"mean_absolute": v}} for v in (1, 3, 2)],
            "fp32-eager": [{"statistics": {"mean_absolute": v}} for v in fp32_draws],
            "tf32-eager": [{"statistics": {"mean_absolute": 100.0}}],
        }
        result = _limits(
            profiles,
            safety_factor=2.0,
            statistics=("mean_absolute",),
            merge_unresolved=True,
        )
        return {tier: result[tier]["primary"]["mean_absolute"] for tier in result}

    # FP32's first run alone is within the FP64 limit of 6, its worst is not.
    assert limits((1.0, 7.0, 2.0)) == {"FP64": 6.0, "FP32": 14.0, "TF32": 200.0}
    assert limits((1.0, 5.0, 2.0)) == {"FP64": 10.0, "FP32": 10.0, "TF32": 200.0}


@pytest.mark.parametrize(
    ("suite", "runs"), [("nve-md", 1), ("elastic", 3), ("edge-cases", 5)]
)
def test_suites_calibrate_on_their_own_run_count_without_changing_contracts(
    suite, runs
):
    definition = load_suite(suite)

    assert suite_calibration_runs(definition) == runs
    counts = Counter(task.profile for task in baseline_tasks("calibration", [suite]))
    assert counts == {profile: runs for profile, _tier in PROFILE_TIERS}
    # Published baselines pin each suite's contract hash, which candidates
    # must match, so the calibration count stays out of it.
    assert "calibration_runs" not in definition.grading_overrides()


def test_campaign_schedules_three_calibration_runs_per_profile_into_own_directories(
    tmp_path,
):
    suites = ["elastic", "nve-md"]
    calibration = baseline_tasks("calibration", suites)

    counts = Counter((task.suite, task.profile) for task in calibration)
    assert counts == {
        (suite, profile): 3 if suite == "elastic" else 1
        for suite in suites
        for profile, _tier in PROFILE_TIERS
    }
    paths = {
        fragment_path(tmp_path, task.suite, task.profile, task.role, task.repeat)
        for task in calibration
    }
    assert len(paths) == len({task.key for task in calibration}) == len(calibration)
    assert fragment_path(tmp_path, "elastic", "fp32-eager", "calibration", 2) == (
        tmp_path / "fragments/elastic/fp32-eager/calibration-3/records"
    )
    verification = Counter(
        (task.suite, task.profile) for task in baseline_tasks("verification", suites)
    )
    assert set(verification.values()) == {1}


def _write_run(root, suite_name: str, profile: str, repeat: int, **identity) -> None:
    suite = load_suite(suite_name)
    record = MeasurementRecord(
        case_id="case",
        transform_id="identity",
        observable="energy",
        values=np.zeros(1),
        units="eV",
        comparison="absolute",
        floor=0.0,
        cluster_id="case",
        report_only=False,
    )
    write_reference(
        fragment_path(root, suite_name, profile, "calibration", repeat),
        [record],
        identity={
            "suite": suite_name,
            "profile": profile,
            "role": "calibration",
            "plan_hash": suite.plan().plan_hash,
            "suite_contract_hash": suite_contract_hash(suite),
            **identity,
        },
    )


def test_status_resumes_a_single_run_campaign_with_only_its_later_runs(tmp_path):
    # Campaigns started before repeated calibration hold only the first run.
    _write_run(tmp_path, "elastic", "fp32-eager", 0)
    # A run saved without its number in a later run's place is not reused.
    _write_run(tmp_path, "elastic", "tf32-eager", 2)

    states = {
        key: state["state"]
        for key, state in baseline_status(tmp_path, ["elastic"])["fragments"][
            "calibration"
        ].items()
    }

    assert states["elastic/fp32-eager"] == "complete"
    assert states["elastic/fp32-eager/run-2"] == "missing"
    assert states["elastic/fp32-eager/run-3"] == "missing"
    assert states["elastic/tf32-eager/run-3"] == "invalid"
    assert len(states) == 3 * len(PROFILE_TIERS)


def test_finalize_refuses_to_extend_a_baseline_calibrated_on_one_run(tmp_path):
    # As finalized before repeated calibration, at schema version 8.
    payload = {
        "schema_version": 8,
        "checkpoint": "uma-s-1p2p1",
        "campaign": "partial",
        "seed": 42,
        "device": "cuda",
        "scope": "full",
        "calibration_policy": {"safety_factor": 2.0},
        "suites": {"inference": {}},
    }
    write_json_atomic(
        tmp_path / "baseline.json", {**payload, "baseline_id": stable_hash(payload)}
    )

    with pytest.raises(
        RegressionSchemaError,
        match=f"calibrated its limits on 1 run\\(s\\) per profile, but this "
        f"version of the suite calibrates on {CALIBRATION_RUNS}",
    ):
        finalize_baseline(tmp_path, suites=["inference", "elastic"])
