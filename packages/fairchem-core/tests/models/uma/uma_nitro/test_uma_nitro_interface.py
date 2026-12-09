"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

MLIPPredictUnit uses a UMA Nitro predictor only through the predictor
interface (predict, tasks, dataset_to_tasks, validate_atoms_data), so a
variant needs no HydraModel. Runs on any CUDA GPU: the variant is a stand-in.
"""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch
from ase.build import bulk
from tests.models.uma.uma_nitro.nitro_test_utils import (
    checkpoint_path,
    nitro_settings,
)

from fairchem.core import FAIRChemCalculator
from fairchem.core.models.uma import uma_nitro
from fairchem.core.units.mlip_unit import MLIPPredictUnit
from fairchem.core.units.mlip_unit.api.inference import (
    InferenceSettings,
    MergeMoleConsistencyError,
)

pytestmark = [
    pytest.mark.gpu(),
    pytest.mark.pretrained("uma-s-1p2p1"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]


class StandInPredictor:
    """
    A UMA Nitro predictor with the predictor interface and nothing else: no
    HydraModel, like the H200 FP32 variant.
    """

    def __init__(self, tasks: dict, dataset_to_tasks: dict) -> None:
        self.tasks = tasks
        self.dataset_to_tasks = dataset_to_tasks
        self.validated = []
        self.calls = 0

    def validate_atoms_data(self, atoms, task_name: str) -> None:
        self.validated.append(task_name)

    def predict(self, data, undo_element_references: bool = True) -> dict:
        self.calls += 1
        natoms = int(data.natoms.sum())
        return {
            "energy": torch.tensor([-7.0]),
            "forces": torch.zeros(natoms, 3),
            "stress": torch.zeros(1, 9),
        }


def test_a_nitro_predictor_without_a_model_serves(pretrained_model_name, monkeypatch):
    path = checkpoint_path(pretrained_model_name)
    general = MLIPPredictUnit(
        path,
        "cuda",
        inference_settings=InferenceSettings(
            merge_mole=False, compile=False, execution_mode="general"
        ),
    )
    stand_in = StandInPredictor(general.tasks, general.dataset_to_tasks)

    class Variant:
        @staticmethod
        def build_fast(checkpoint, device):
            return stand_in

    monkeypatch.setattr(uma_nitro, "nitro_module", lambda *args: Variant)
    predictor = MLIPPredictUnit(
        path, "cuda", inference_settings=nitro_settings(compile=False)
    )
    assert predictor.inference_settings.nitro is True
    assert predictor.tasks is stand_in.tasks
    assert predictor.dataset_to_tasks is stand_in.dataset_to_tasks

    copper = bulk("Cu", "fcc", a=3.6) * (2, 2, 2)
    copper.calc = FAIRChemCalculator(predictor, task_name="omat")
    assert copper.get_potential_energy() == pytest.approx(-7.0)
    assert stand_in.calls == 1
    assert stand_in.validated == ["omat"]

    # Another composition raises instead of falling back to the HydraModel; the
    # predictor still serves its first system.
    salt = bulk("NaCl", "rocksalt", a=5.6)
    salt.calc = FAIRChemCalculator(predictor, task_name="omat")
    with pytest.raises(MergeMoleConsistencyError, match="same composition"):
        salt.get_potential_energy()
    assert stand_in.calls == 1
    assert predictor.inference_settings.nitro is True
    assert predictor.tasks is stand_in.tasks
    copper.rattle(0.01, seed=1)
    assert copper.get_potential_energy() == pytest.approx(-7.0)
    assert stand_in.calls == 2


def test_a_nitro_build_keeps_the_callers_seed(pretrained_model_name, monkeypatch):
    # A variant builds an inner predict unit, which seeds the global generators.
    class Variant:
        @staticmethod
        def build_fast(checkpoint, device):
            random.seed(41)
            np.random.seed(41)
            torch.manual_seed(41)
            return StandInPredictor({}, {})

    monkeypatch.setattr(uma_nitro, "nitro_module", lambda *args: Variant)
    MLIPPredictUnit(
        checkpoint_path(pretrained_model_name),
        "cuda",
        inference_settings=nitro_settings(compile=False),
        seed=7,
    )
    drawn = (random.random(), np.random.rand(), torch.rand(1).item())
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    assert drawn == (random.random(), np.random.rand(), torch.rand(1).item())
