"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

nitro="nvalchemi" serves UMA through NVIDIA's nvalchemi-models FastF32 behind
UMA Nitro's contract: it matches FP32 eager where it runs and raises for a
request it cannot serve.
"""

from __future__ import annotations

import importlib.util
from dataclasses import replace

import numpy as np
import pytest
import torch
from ase.build import add_adsorbate, bulk, fcc111, molecule

from fairchem.core import FAIRChemCalculator, pretrained_mlip
from fairchem.core.models.uma import nvalchemi_predictor
from fairchem.core.units.mlip_unit.api.inference import (
    InferenceSettings,
    UMANitroNotSupportedError,
    guess_inference_settings,
)
from regression_suite.spec.profiles import build_inference_settings, profile_config
from regression_suite.suites.edge_cases.suite import _neighbor_cap_cluster

FP32_EAGER = InferenceSettings(
    tf32=False,
    compile=False,
    execution_mode="general",
    merge_mole=False,
    activation_checkpointing=False,
)


def nvalchemi_settings(mode: str = "md_high_precision") -> InferenceSettings:
    return replace(guess_inference_settings(mode), nitro="nvalchemi")


def test_nitro_takes_nvalchemi_and_the_profile_selects_it():
    with pytest.raises(ValueError, match="nitro must be"):
        InferenceSettings(nitro="other")
    profile = build_inference_settings(profile_config("nvalchemi_fp32"), {})
    assert profile == nvalchemi_settings()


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
    methyl = molecule("CH3")
    methyl.info.update(charge=0, spin=2)
    hydroxide = molecule("OH")
    hydroxide.info.update(charge=-1, spin=1)
    slab = fcc111("Pt", size=(2, 2, 3), vacuum=8.0)
    add_adsorbate(slab, "O", 1.5, "fcc")
    return {
        "omat-Cu32": (copper, "omat"),
        "omc-NaCl16": (salt, "omc"),
        "omol-H2O": (molecule("H2O"), "omol"),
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
    results = {"energy": atoms.get_potential_energy(), "forces": atoms.get_forces()}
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
    unit, actual = _predict(nvalchemi_settings(), atoms, task)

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
@pytest.mark.parametrize(
    ("mode", "convert_dir", "reason"),
    [
        ("md", None, "FP32 only"),
        ("md_high_precision", "empty", "no nvalchemi-models conversion"),
    ],
    ids=["tf32", "unconverted"],
)
def test_requests_nvalchemi_cannot_serve_raise(
    mode, convert_dir, reason, tmp_path, monkeypatch
):
    if convert_dir:
        monkeypatch.setenv("FAIRCHEM_NVALCHEMI_DIR", str(tmp_path))
    if (
        torch.cuda.get_device_capability() not in nvalchemi_predictor.CAPABILITIES
        and mode != "md"
    ):
        reason = "CUDA capability 8.0 and 9.0"
    with pytest.raises(UMANitroNotSupportedError, match=reason):
        pretrained_mlip.get_predict_unit(
            "uma-s-1p2p1", inference_settings=nvalchemi_settings(mode), device="cuda"
        )
