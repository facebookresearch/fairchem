"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from ase.build import molecule
from ase.stress import voigt_6_to_full_3x3_stress
from scipy.spatial.transform import Rotation

from fairchem.core import FAIRChemCalculator
from fairchem.core.units.mlip_unit import MLIPPredictUnit
from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

if TYPE_CHECKING:
    from ase import Atoms

MIRROR_X = np.array([-1.0, 1.0, 1.0])


def make_chiral_predict_unit(
    checkpoint_pt: str, inference_settings: InferenceSettings | None = None
) -> MLIPPredictUnit:
    """
    Load a test model and randomize the m/-m cross weights of its SO(2)
    convolutions, the parameters that make eSCN-family models sensitive to
    reflections, so that a barely trained test model is clearly chiral.
    """
    predict_unit = MLIPPredictUnit(
        checkpoint_pt, device="cpu", inference_settings=inference_settings
    )
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, param in predict_unit.model.named_parameters():
            if ".so2_m_conv." in name and name.endswith((".fc.weight", ".fc.weights")):
                half = param.shape[-2] // 2
                cross = param[..., half:, :]
                noise = torch.randn(cross.shape, generator=generator)
                cross.copy_(noise * param[..., :half, :].std())
        for module in predict_unit.model.modules():
            if getattr(module, "_w_block", None) is not None:
                module._build_w_block()
    return predict_unit


def make_chiral_atoms(pbc: bool) -> Atoms:
    atoms = molecule("CH4")
    atoms.set_chemical_symbols(["C", "H", "F", "Cl", "Br"])
    atoms.positions[1:] *= np.array([1.0, 1.25, 1.6, 1.75])[:, None]
    atoms.info.update({"charge": 0, "spin": 1})
    if pbc:
        atoms.cell = np.diag([12.0, 13.0, 14.0])
        atoms.pbc = True
    return atoms


def predict(calc, atoms: Atoms, positions, properties, cell=None):
    atoms = atoms.copy()
    atoms.positions = positions
    if cell is not None:
        atoms.cell = cell
    atoms.calc = calc
    return {p: np.asarray(calc.get_property(p, atoms)) for p in properties}


def rotation_noise(calc, atoms, properties) -> dict:
    """
    Largest change of each property under proper rotations (of positions and
    cell), which the model respects up to floating point noise.
    """
    r = atoms.positions
    ref = predict(calc, atoms, r, properties)
    if "stress" in ref:
        ref["stress"] = voigt_6_to_full_3x3_stress(ref["stress"])
    noise = dict.fromkeys(properties, 0.0)
    for rot in Rotation.random(2, random_state=0).as_matrix():
        cell = atoms.cell.array @ rot.T if atoms.pbc.any() else None
        out = predict(calc, atoms, r @ rot.T, properties, cell=cell)
        back = {"energy": out["energy"], "forces": out["forces"] @ rot}
        if "stress" in out:
            full = voigt_6_to_full_3x3_stress(out["stress"])
            back["stress"] = rot.T @ full @ rot
        if "hessian" in out:
            big = np.kron(np.eye(len(atoms)), rot)
            back["hessian"] = big.T @ out["hessian"].reshape(big.shape) @ big
        for p in properties:
            if p in back:
                dev = np.abs(back[p] - ref[p].reshape(back[p].shape)).max()
                noise[p] = max(noise[p], float(dev))
    return noise


def check_parity_average(predict_unit, atoms, properties):
    plain = FAIRChemCalculator(predict_unit, task_name="omol")
    averaged = FAIRChemCalculator(
        predict_unit, task_name="omol", parity_average=True
    )
    tol = {
        p: 10 * v + 1e-7
        for p, v in rotation_noise(plain, atoms, properties).items()
    }
    r = atoms.positions

    p = predict(plain, atoms, r, properties)
    p_inv = predict(plain, atoms, -r, properties)
    # The modified model distinguishes the two enantiomers.
    assert abs(p_inv["energy"] - p["energy"]) > 10 * tol["energy"]

    a = predict(averaged, atoms, r, properties)
    a_inv = predict(averaged, atoms, -r, properties)
    a_mir = predict(averaged, atoms, r * MIRROR_X, properties)

    # The averages follow the inversion rules ...
    np.testing.assert_allclose(
        a["energy"], 0.5 * (p["energy"] + p_inv["energy"]), atol=tol["energy"]
    )
    np.testing.assert_allclose(
        a["forces"], 0.5 * (p["forces"] - p_inv["forces"]), atol=tol["forces"]
    )
    # ... and are the same for a structure, its inverse and its mirror image.
    np.testing.assert_allclose(a_inv["energy"], a["energy"], atol=tol["energy"])
    np.testing.assert_allclose(a_mir["energy"], a["energy"], atol=tol["energy"])
    np.testing.assert_allclose(a_inv["forces"], -a["forces"], atol=tol["forces"])
    np.testing.assert_allclose(
        a_mir["forces"], a["forces"] * MIRROR_X, atol=tol["forces"]
    )
    if "stress" in properties:
        np.testing.assert_allclose(
            a["stress"], 0.5 * (p["stress"] + p_inv["stress"]), atol=tol["stress"]
        )
        np.testing.assert_allclose(a_inv["stress"], a["stress"], atol=tol["stress"])
    if "hessian" in properties:
        np.testing.assert_allclose(
            a["hessian"],
            0.5 * (p["hessian"] + p_inv["hessian"]),
            atol=tol["hessian"],
        )
        np.testing.assert_allclose(
            a_inv["hessian"], a["hessian"], atol=tol["hessian"]
        )


@pytest.mark.parametrize("pbc", [False, True])
def test_parity_average(direct_checkpoint, pbc):
    checkpoint_pt, _ = direct_checkpoint
    predict_unit = make_chiral_predict_unit(checkpoint_pt)
    check_parity_average(predict_unit, make_chiral_atoms(pbc), ["energy", "forces"])


def test_parity_average_stress_hessian(conserving_mole_checkpoint):
    checkpoint_pt, _ = conserving_mole_checkpoint
    settings = InferenceSettings(
        predict_untrained_stress={"omol"},
        predict_untrained_hessian={"omol"},
        hessian_vmap=False,
    )
    predict_unit = make_chiral_predict_unit(checkpoint_pt, settings)
    check_parity_average(
        predict_unit,
        make_chiral_atoms(pbc=True),
        ["energy", "forces", "stress", "hessian"],
    )
