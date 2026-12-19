"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fairchem.applications.ocx.core.data_handling import compute_comp_stats


def test_wulff_and_boltzmann_fall_back_to_the_mean_energy():
    # no facet fractions and no cleavage energies, so both use the fallback
    entries = pd.DataFrame(
        {
            "slab_comp": ["Cu"] * 3,
            "bulk_id": ["mp-30"] * 3,
            "H_min_sp_e": [-0.3, -0.1, 0.1],
            "cleavage_energy": [np.nan] * 3,
            "facet_fraction_on_wulff_not_normalized": [np.nan] * 3,
        }
    )

    value, stats = compute_comp_stats(entries, ["H"], comp="Cu")

    assert value == "Cu"
    assert stats["H_std_energy"] == pytest.approx(np.std([-0.3, -0.1, 0.1]))
    assert stats["H_wulff_energy"] == pytest.approx(-0.1)
    assert stats["H_boltz_energy"] == pytest.approx(-0.1)
