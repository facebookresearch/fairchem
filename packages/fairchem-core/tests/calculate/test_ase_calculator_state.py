"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Tests:  FAIRChemCalculator result caching: which changes to atoms.info
        make ASE recompute, with a stub predict unit on the CPU.
Models: none (the stub's energy is the system's charge plus spin).
CI:     test-core (main shard) — base CPU job.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
from ase.build import add_adsorbate, fcc100, molecule
from ase.optimize import LBFGS

from fairchem.core import FAIRChemCalculator
from fairchem.core.units.mlip_unit.api.inference import validate_uma_atoms_data


class CountingPredictUnit:
    """
    Predicts energy = charge + spin and zero forces, counting predictions.
    """

    def __init__(self):
        self.dataset_to_tasks = {
            "oc20": [
                SimpleNamespace(property="energy"),
                SimpleNamespace(property="forces"),
            ]
        }
        self.inference_settings = SimpleNamespace(
            external_graph_gen=False, base_precision_dtype=torch.float32
        )
        self.predictions = 0

    def validate_atoms_data(self, atoms, task_name):
        validate_uma_atoms_data(atoms, task_name)

    def predict(self, data):
        self.predictions += 1
        return {
            "energy": (data.charge + data.spin).to(torch.float32),
            "forces": torch.zeros_like(data.pos),
        }


@pytest.fixture()
def slab():
    slab = fcc100("Cu", (3, 3, 3), vacuum=8, periodic=True)
    add_adsorbate(slab, molecule("CO"), 2.0, "bridge")
    slab.calc = FAIRChemCalculator(CountingPredictUnit(), task_name="oc20")
    return slab


def test_lbfgs_on_ase_build_slab(slab):
    # ase.build stores an array in info["adsorbate_info"]; ASE >= 3.30 deep-copies
    # info into the calculator's reference atoms, so the two arrays are distinct.
    # LBFGS asks for the energy after the forces, which compares them.
    assert LBFGS(slab, logfile=None).run(fmax=0.05, steps=5)


def test_equal_info_with_distinct_arrays_reuses_results(slab):
    slab.get_potential_energy()
    # Reproduce ASE >= 3.30's deep copy of info on any ASE version.
    slab.info = copy.deepcopy(slab.info)
    slab.get_forces()
    assert slab.calc.predictor.predictions == 1


@pytest.mark.parametrize("key", ["charge", "spin"])
def test_charge_or_spin_change_recomputes(slab, key):
    assert slab.get_potential_energy() == 0.0
    slab.info[key] = 2
    assert slab.get_potential_energy() == 2.0
    assert slab.calc.predictor.predictions == 2


def test_other_info_change_reuses_results(slab):
    slab.get_potential_energy()
    slab.info["note"] = "relaxed"
    slab.get_potential_energy()
    assert slab.calc.predictor.predictions == 1
