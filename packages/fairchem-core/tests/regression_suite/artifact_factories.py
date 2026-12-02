"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from regression_suite.artifacts.storage import (
    fragment_path,
    pack_baseline,
    sealed_baseline_path,
    write_json_atomic,
    write_reference,
)
from regression_suite.spec.hashing import stable_hash
from regression_suite.spec.schema import (
    BASELINE_SCHEMA_VERSION,
    MeasurementRecord,
)
from regression_suite.suites import STANDARD_SUITES

if TYPE_CHECKING:
    from pathlib import Path


def sealed_baseline(
    directory: Path, name: str, device: str = "cpu", scope: str = "full"
) -> Path:
    """
    Seal a valid baseline without suites and return its file.
    """
    run = directory / name
    run.mkdir(parents=True)
    payload = {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "checkpoint": "uma-s-1p2p1",
        "campaign": "standard",
        "created_at": "2026-11-05T03:25:37+00:00",
        "seed": 42,
        "device": device,
        "scope": scope,
        "suites": {},
    }
    write_json_atomic(
        run / "baseline.json", {**payload, "baseline_id": stable_hash(payload)}
    )
    return pack_baseline(run, sealed_baseline_path(run))


def smoke_campaign(directory: Path, name: str) -> Path:
    """
    Write a smoke-scope campaign as earlier versions of the suite left it, with
    an FP64 reference per standard suite and a sealed baseline, and return its
    run directory.
    """
    sealed_baseline(directory, name, scope="smoke")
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
    for suite in STANDARD_SUITES:
        write_reference(
            fragment_path(directory / name, suite, "fp64-eager", "reference"),
            [record],
            identity={"suite": suite, "scope": "smoke"},
        )
    return directory / name
