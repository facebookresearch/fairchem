"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from fairchem.applications.enzyme_catalysis.common.reus import (
    exchange_pair,
    swap_accept,
    swap_delta,
)


def endpoint(window_id, rc, md_step):
    return {
        "window_id": window_id,
        "rc": rc,
        "md_step": md_step,
        "round": 4,
        "positions": np.full((2, 3), window_id, dtype=float),
        "momenta": np.full((2, 3), window_id + 10, dtype=float),
        "token": f"attempt-{window_id}",
        "seed_spec_json": f"seed-{window_id}",
    }


@pytest.mark.parametrize(
    ("rcs", "uniform", "enabled", "period", "expected"),
    [
        ((1, 0), 0.999, True, None, True),
        ((0, 1), 0.1, True, None, True),
        ((0, 1), 0.2, True, None, False),
        ((1, 0), 0.0, False, None, False),
        ((0.25, 1.0), 0.5, True, 2 * math.pi, False),
    ],
)
def test_exchange_pair_preserves_decision_and_window_metadata(
    rcs, uniform, enabled, period, expected
):
    left, right = endpoint(0, rcs[0], 1000), endpoint(1, rcs[1], 5000)
    wi, wj = {"center": 0, "kappa": 2}, {"center": 1, "kappa": 2}
    snapshots = [
        {
            key: value.copy() if isinstance(value, np.ndarray) else value
            for key, value in result.items()
        }
        for result in (left, right)
    ]
    new_left, new_right, delta, accepted = exchange_pair(
        left,
        right,
        wi,
        wj,
        beta=1.0,
        uniform=uniform,
        exchange=enabled,
        period=period,
    )
    args = (*rcs, 0, 2, 1, 2)
    assert delta == pytest.approx(swap_delta(*args, period=period))
    assert accepted == bool(enabled and swap_accept(*args, 1.0, uniform, period))
    assert accepted == expected
    assert new_left is not left
    assert new_right is not right
    for original, snapshot in zip((left, right), snapshots, strict=True):
        for key in original:
            if isinstance(original[key], np.ndarray):
                np.testing.assert_array_equal(original[key], snapshot[key])
            else:
                assert original[key] == snapshot[key]
    for new, own, selected in (
        (new_left, left, right if accepted else left),
        (new_right, right, left if accepted else right),
    ):
        assert new["positions"] is selected["positions"]
        assert new["momenta"] is selected["momenta"]
        for key in ("window_id", "round", "md_step", "token", "seed_spec_json", "rc"):
            assert new[key] == own[key]


def test_exchange_pair_retains_unequal_springs_and_periodic_difference():
    left, right = endpoint(4, math.pi - 0.01, 2000), endpoint(9, -math.pi + 0.01, 7000)
    wi = {"center": -math.pi + 0.01, "kappa": 4}
    wj = {"center": math.pi - 0.01, "kappa": 7}
    a, b, delta, accepted = exchange_pair(
        left, right, wi, wj, beta=1, uniform=0.99, period=2 * math.pi
    )
    assert delta == pytest.approx(0.0022)
    assert accepted
    assert a["positions"] is right["positions"]
    assert b["momenta"] is left["momenta"]


@pytest.mark.parametrize("enabled", [True, False])
def test_exchange_pair_rejects_mismatched_atom_counts(enabled):
    left, right = endpoint(0, 0, 1000), endpoint(1, 1, 1000)
    right["positions"] = np.zeros((3, 3))
    with pytest.raises(ValueError, match="identical atom ordering and counts"):
        exchange_pair(
            left,
            right,
            {"center": 0, "kappa": 2},
            {"center": 1, "kappa": 2},
            beta=1,
            uniform=0,
            exchange=enabled,
        )
