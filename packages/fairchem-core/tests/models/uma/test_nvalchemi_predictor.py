"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

The nvalchemi-fp32 preset serves UMA through NVIDIA's nvalchemi-models FastF32
UMA behind the nitro seam: it matches FP32 eager where it runs, and a request it
cannot serve falls back to high-precision.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
import torch
from ase.build import add_adsorbate, bulk, fcc111, molecule

from fairchem.core import FAIRChemCalculator, pretrained_mlip
from fairchem.core.models.uma import nvalchemi_predictor
from fairchem.core.units.mlip_unit.api.inference import (
    InferenceSettings,
    guess_inference_settings,
    inference_settings_nitro_fp32,
)
from regression_suite.suites.edge_cases.suite import _neighbor_cap_cluster

FP32_EAGER = InferenceSettings(
    tf32=False,
    compile=False,
    execution_mode="general",
    merge_mole=False,
    activation_checkpointing=False,
)


def test_preset_is_nitro_fp32_on_nvalchemi():
    expected = inference_settings_nitro_fp32()
    expected.nitro_backend = "nvalchemi"
    assert guess_inference_settings("nvalchemi-fp32") == expected
    with pytest.raises(AssertionError, match="nitro_backend"):
        InferenceSettings(nitro_backend="other")


def _runnable() -> str | None:
    """
    Why nvalchemi FastF32 cannot run here, or None.
    """
    if not torch.cuda.is_available():
        return "needs a CUDA GPU"
    if torch.cuda.get_device_capability() not in nvalchemi_predictor.CAPABILITIES:
        return "needs CUDA capability 8.0 or 9.0"
    if importlib.util.find_spec("nvalchemi_models") is None:
        return "needs nvalchemi-models"
    path = pretrained_mlip.pretrained_checkpoint_path_from_name("uma-s-1p2p1")
    if not nvalchemi_predictor.native_checkpoint(path).is_file():
        return "needs the nvalchemi-models conversion of uma-s-1p2p1"
    return None


def _systems():
    copper = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    copper.rattle(0.05, seed=0)
    salt = bulk("NaCl", "rocksalt", a=5.6).repeat((2, 2, 2))
    salt.rattle(0.03, seed=1)
    water = molecule("H2O")
    methyl = molecule("CH3")
    methyl.info.update(charge=0, spin=2)
    hydroxide = molecule("OH")
    hydroxide.info.update(charge=-1, spin=1)
    slab = fcc111("Pt", size=(2, 2, 3), vacuum=8.0)
    add_adsorbate(slab, "O", 1.5, "fcc")
    return {
        "omat-Cu32": (copper, "omat"),
        "omc-NaCl16": (salt, "omc"),
        "omol-H2O": (water, "omol"),
        "omol-CH3-doublet": (methyl, "omol"),
        "omol-OH-anion": (hydroxide, "omol"),
        "oc20-Pt12-O": (slab, "oc20"),
        # The neighbor cap keeps 301 of the central atom's 320 neighbors, which
        # still keep it: 19 one-way edges.
        "omat-H321-neighbor-cap": (_neighbor_cap_cluster(320), "omat"),
    }


def _predict(settings, atoms, task):
    unit = pretrained_mlip.get_predict_unit(
        "uma-s-1p2p1", inference_settings=settings, device="cuda"
    )
    atoms = atoms.copy()
    atoms.calc = FAIRChemCalculator(unit, task_name=task)
    results = {
        "energy": atoms.get_potential_energy(),
        "forces": atoms.get_forces(),
    }
    if task in ("omat", "omc"):
        results["stress"] = atoms.get_stress()
    return unit, results


@pytest.mark.gpu()
@pytest.mark.pretrained("uma-s-1p2p1")
@pytest.mark.parametrize("name", list(_systems()))
def test_nvalchemi_matches_fp32_eager(name):
    reason = _runnable()
    if reason:
        pytest.skip(reason)
    atoms, task = _systems()[name]
    _, expected = _predict(FP32_EAGER, atoms, task)
    unit, actual = _predict("nvalchemi-fp32", atoms, task)

    assert unit.inference_settings.nitro, "nvalchemi-fp32 fell back"
    assert type(unit._nitro) is nvalchemi_predictor.NVAlchemiPredictor
    # FP32 rounding only: measured differences on H200 are below 3e-7 eV/atom,
    # 2e-5 eV/A and 1e-8 eV/A^3.
    assert abs(actual["energy"] - expected["energy"]) / len(atoms) < 1e-5
    np.testing.assert_allclose(actual["forces"], expected["forces"], atol=1e-4)
    if "stress" in expected:
        np.testing.assert_allclose(actual["stress"], expected["stress"], atol=1e-5)


@pytest.mark.gpu()
@pytest.mark.pretrained("uma-s-1p2p1")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_unconverted_checkpoint_falls_back_to_high_precision(tmp_path, monkeypatch):
    monkeypatch.setenv("FAIRCHEM_NVALCHEMI_DIR", str(tmp_path))
    unit = pretrained_mlip.get_predict_unit(
        "uma-s-1p2p1", inference_settings="nvalchemi-fp32", device="cuda"
    )
    assert not unit.inference_settings.nitro
    assert unit._nitro is None
    assert not unit.inference_settings.tf32
