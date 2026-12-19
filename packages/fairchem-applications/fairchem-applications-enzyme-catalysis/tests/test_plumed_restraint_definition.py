"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import functools

import pytest
from fairchem.applications.enzyme_catalysis.common.reus import plumed_rc_name


@pytest.mark.parametrize(
    "line",
    [
        "bias: RESTRAINT ARG=q AT=0 KAPPA=1 # __CENTER__ __KAPPA__",
        "bias: RESTRAINT ARG=q AT=__CENTER__ KAPPA=2 SLOPE=__KAPPA__",
        "bias: RESTRAINT ARG=q AT=__CENTER__ KAPPA=__KAPPA__ SLOPE=__KAPPA__",
        "bias: RESTRAINT ARG=q ARG=other AT=__CENTER__ KAPPA=__KAPPA__",
        "bias: RESTRAINT ARG=q AT=__CENTER__,0 KAPPA=__KAPPA__",
        "bias: RESTRAINT ARG=q AT=__CENTER__ KAPPA=__KAPPA__,1",
    ],
)
def test_window_parameters_cannot_be_decoys(line):
    with pytest.raises(ValueError):
        plumed_rc_name(functools.partial(dict, input=[line]))


def test_valid_umbrella_ignores_comment_decoys_and_accepts_option_order():
    plumed = functools.partial(
        dict,
        input=[
            "other: RESTRAINT ARG=other AT=0 KAPPA=1 # __CENTER__ __KAPPA__",
            "bias: RESTRAINT KAPPA=__KAPPA__ ARG=rc AT=__CENTER__ # __KAPPA__ is per window",
        ],
    )
    assert plumed_rc_name(plumed) == "rc"
