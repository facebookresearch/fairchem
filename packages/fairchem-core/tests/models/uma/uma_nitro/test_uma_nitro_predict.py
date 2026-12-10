"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

GPU tests for UMA Nitro serving nitro mode through MLIPPredictUnit and
FAIRChemCalculator on the pinned uma-s-1p2p1 checkpoint and its fine-tunes, on
the GPUs it has variants for.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest
import torch
from ase import Atoms, units
from ase.build import bulk, molecule
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.verlet import VelocityVerlet
from tests.models.uma.uma_nitro.nitro_test_utils import (
    assert_close,
    batch,
    checkpoint_path,
    general_predictor,
    nitro_settings,
)

from fairchem.core import FAIRChemCalculator
from fairchem.core.models.uma.uma_nitro import NITRO_VARIANTS, nitro_gpu
from fairchem.core.units.mlip_unit import MLIPPredictUnit
from fairchem.core.units.mlip_unit.api.inference import (
    MergeMoleConsistencyError,
    UMANitroNotSupportedError,
    inference_settings_help,
)


def _gpu():
    return nitro_gpu(torch.cuda.current_device()) if torch.cuda.is_available() else None


pytestmark = [
    pytest.mark.gpu(),
    pytest.mark.pretrained("uma-s-1p2p1"),
    pytest.mark.skipif(
        _gpu() is None,
        reason="UMA Nitro has no variant for this GPU",
    ),
]

PRECISIONS = [
    pytest.param(True, id="tf32"),
    pytest.param(False, id="fp32"),
]


def _check(output: dict, expected: dict, tf32: bool) -> None:
    """
    Agreement with the reference: at TF32, within the reduced-precision
    tolerance UMA Nitro is held to; at FP32, to FP32 round-off.
    """
    if tf32:
        assert_close(output, expected)
        return
    assert output.keys() == expected.keys()
    natoms = len(expected["forces"])
    for name, value in output.items():
        diff = (value.double() - expected[name].double()).abs().max().item()
        scale = expected[name].abs().max().item()
        limit = 1e-5 * natoms if name == "energy" else 1e-4 + 1e-5 * scale
        assert diff < limit, f"{name}: max diff {diff:.2e} >= {limit:.1e}"


@pytest.fixture(autouse=True)
def _skip_without_variant(request):
    tf32 = (
        request.node.callspec.params.get("tf32")
        if hasattr(request.node, "callspec")
        else None
    )
    if tf32 is not None and _variant(tf32) is None:
        pytest.skip("UMA Nitro has no variant for this GPU at this precision")


def _predictor(pretrained_model_name, tf32: bool) -> MLIPPredictUnit:
    return MLIPPredictUnit(
        checkpoint_path(pretrained_model_name),
        "cuda",
        inference_settings=nitro_settings(tf32=tf32),
    )


def _reference(pretrained_model_name) -> MLIPPredictUnit:
    """
    The reference for what UMA Nitro computes itself: the general backend at
    FP32 at both precisions. At TF32 the general backend at TF32 carries its own
    TF32 error, which adds to Nitro's: on an A100, for H2O+ it sat 0.130 eV/A
    from FP64 where Nitro sat 0.064, and their difference passed the TF32
    tolerance only when the two errors happened to cancel.
    """
    return general_predictor(checkpoint_path(pretrained_model_name), tf32=False)


def _variant(tf32: bool) -> str | None:
    return NITRO_VARIANTS.get((_gpu(), "tf32" if tf32 else "fp32"))


def _served_by_nitro(predictor, tf32: bool) -> bool:
    # The predictor class is in the variant package's root on some GPUs and in a
    # submodule on others.
    return predictor._nitro is not None and (
        f"{_variant(tf32)}_impl" in type(predictor._nitro).__module__.split(".")
    )


@pytest.mark.parametrize("tf32", PRECISIONS)
@pytest.mark.parametrize(
    "system",
    [
        (bulk("Cu", "fcc", a=3.6) * (2, 2, 2), "omat"),
        (bulk("NaCl", "rocksalt", a=5.6) * (2, 2, 2), "omc"),
        (molecule("H2O"), "omol", 0, 1),
        (molecule("H2O"), "omol", 1, 2),
        (Atoms("H", positions=[[0.0, 0.0, 0.0]]), "omol", 0, 2),
        (Atoms("O2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 20.0]]), "omol", 0, 3),
    ],
    ids=["Cu-omat", "NaCl-omc", "H2O-omol", "H2O+-omol", "H-atom", "no-edges"],
)
def test_matches_general(pretrained_model_name, system, tf32):
    """
    UMA Nitro serves nitro mode and agrees with the general backend, including
    isolated atoms and systems without edges.
    """
    predictor = _predictor(pretrained_model_name, tf32)
    general = _reference(pretrained_model_name)
    assert _served_by_nitro(predictor, tf32)
    atoms = system[0]
    for step in range(3):
        moved = atoms.copy()
        moved.positions += 0.01 * step
        moved_system = (moved, *system[1:])
        output = predictor.predict(batch(moved_system))
        assert _served_by_nitro(predictor, tf32)
        _check(output, general.predict(batch(moved_system)), tf32)


# 64 radial Gaussians, no dataset embedding and no charge-balanced channels.
ESEN = "esen-sm-conserving-all-omol"

# Each checkpoint's own task: ft-d4rev keeps uma-s-1p2p1's per-dataset head for omol;
# ft-r2scan has a plain MLP_EFS_Head for omat, whose task names have no dataset prefix;
# eSEN-sm has omol only.
CHECKPOINT_SYSTEMS = {
    "uma-s-1p2p1-ft-d4rev": [
        (molecule("C6H6"), "omol", 0, 1),
        (molecule("H2O"), "omol", 1, 2),
        (molecule("CH3CH2OH"), "omol", 0, 1),
    ],
    "uma-s-1p2p1-ft-r2scan": [
        (bulk("Cu", "fcc", a=3.6) * (2, 2, 2), "omat"),
        (bulk("NaCl", "rocksalt", a=5.6) * (2, 2, 2), "omat"),
        (molecule("H2O"), "omat"),
    ],
    ESEN: [
        (molecule("H2O"), "omol", 1, 2),
        (molecule("CH3CH2OH"), "omol", 0, 1),
        (Atoms("O2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 20.0]]), "omol", 0, 3),
    ],
}


@pytest.mark.pretrained("uma-s-1p2p1-ft-d4rev", "uma-s-1p2p1-ft-r2scan", ESEN)
@pytest.mark.parametrize("tf32", PRECISIONS)
@pytest.mark.parametrize("index", [0, 1, 2])
def test_other_checkpoints_match_general(pretrained_model_name, index, tf32):
    """
    UMA Nitro serves uma-s-1p2p1's fine-tunes and eSEN-sm and agrees with the
    general backend.
    """
    system = CHECKPOINT_SYSTEMS[pretrained_model_name][index]
    predictor = _predictor(pretrained_model_name, tf32)
    general = _reference(pretrained_model_name)
    assert _served_by_nitro(predictor, tf32)
    for step in range(3):
        moved = system[0].copy()
        moved.positions += 0.01 * step
        moved_system = (moved, *system[1:])
        output = predictor.predict(batch(moved_system))
        assert _served_by_nitro(predictor, tf32)
        _check(output, general.predict(batch(moved_system)), tf32)


@pytest.mark.pretrained(ESEN)
@pytest.mark.parametrize("tf32", PRECISIONS)
def test_esen_isolated_atom_takes_its_reference(pretrained_model_name, tf32):
    """
    eSEN-sm has no native single atoms: an isolated atom gets its reference
    energy, as in the other modes, and UMA Nitro serves the next system.
    """
    from fairchem.core import pretrained_mlip

    atom = (Atoms("O", positions=[[0.0, 0.0, 0.0]]), "omol", 0, 3)
    predictor = pretrained_mlip.get_predict_unit(
        pretrained_model_name,
        device="cuda",
        inference_settings="md" if tf32 else "md_high_precision",
    )
    expected = pretrained_mlip.get_predict_unit(
        pretrained_model_name, device="cuda", inference_settings="single_point"
    ).predict(batch(atom))
    output = predictor.predict(batch(atom))
    assert output.keys() == expected.keys()
    for key, value in output.items():
        assert torch.equal(value.cpu(), expected[key].cpu()), key
    water = (molecule("H2O"), "omol", 0, 1)
    _check(
        predictor.predict(batch(water)),
        _reference(pretrained_model_name).predict(batch(water)),
        tf32,
    )
    assert _served_by_nitro(predictor, tf32)


@pytest.mark.pretrained(ESEN)
@pytest.mark.parametrize("tf32", PRECISIONS)
def test_esen_deterministic_algorithms_raise(pretrained_model_name, tf32):
    """
    UMA Nitro's deterministic path reproduces uma-s-1p2p1's reference only: for
    eSEN-sm, torch's deterministic algorithms raise.
    """
    predictor = _predictor(pretrained_model_name, tf32)
    water = (molecule("H2O"), "omol", 0, 1)
    predictor.predict(batch(water))
    torch.use_deterministic_algorithms(True)
    try:
        with pytest.raises(UMANitroNotSupportedError, match="deterministic"):
            predictor.predict(batch(water))
    finally:
        torch.use_deterministic_algorithms(False)


@pytest.mark.parametrize("tf32", PRECISIONS)
def test_matches_general_without_element_references(pretrained_model_name, tf32):
    predictor = _predictor(pretrained_model_name, tf32)
    data = batch((bulk("Cu", "fcc", a=3.6) * (2, 2, 2), "omat"))
    output = predictor.predict(data.clone(), undo_element_references=False)
    expected = _reference(pretrained_model_name).predict(
        data.clone(), undo_element_references=False
    )
    assert _served_by_nitro(predictor, tf32)
    _check(output, expected, tf32)


@pytest.mark.parametrize(
    ("mode", "tf32"),
    [
        ("md", True),
        ("md_high_precision", False),
        # Legacy names select their mode.
        ("nitro-tf32", True),
        ("nitro", True),
        ("nitro-fp32", False),
        ("high-precision", False),
    ],
)
def test_modes_run_nitro(pretrained_model_name, mode, tf32):
    from fairchem.core import pretrained_mlip

    predictor = pretrained_mlip.get_predict_unit(
        pretrained_model_name, device="cuda", inference_settings=mode
    )
    atoms = bulk("Cu", "fcc", a=3.6) * (2, 2, 2)
    atoms.calc = FAIRChemCalculator(predictor, task_name="omat")
    assert np.isfinite(atoms.get_potential_energy())
    assert _served_by_nitro(predictor, tf32)
    assert predictor.inference_settings.nitro is True
    assert predictor.inference_settings.tf32 is tf32


def _mode(tf32: bool) -> str:
    return "'md'" if tf32 else "'md_high_precision'"


def _assert_lists_the_modes(error: pytest.ExceptionInfo, tf32: bool) -> str:
    message = str(error.value)
    assert message.startswith(f"Cannot run with inference_settings={_mode(tf32)}: ")
    assert message.endswith(inference_settings_help())
    return message


@pytest.mark.parametrize("tf32", PRECISIONS)
@pytest.mark.parametrize("change", ["composition", "charge", "task"])
def test_another_system_raises(pretrained_model_name, change, tf32):
    """
    UMA Nitro serves its first call's system; another system raises with the
    modes to choose from, and the predictor still serves the first system.
    """
    predictor = _predictor(pretrained_model_name, tf32)
    first = (molecule("H2O"), "omol", 0, 1)
    predictor.predict(batch(first))
    assert _served_by_nitro(predictor, tf32)
    other = {
        "composition": (molecule("NH3"), "omol", 0, 1),
        "charge": (molecule("H2O"), "omol", 1, 2),
        "task": (bulk("Cu", "fcc", a=3.6) * (2, 2, 2), "omat"),
    }[change]
    with pytest.raises(MergeMoleConsistencyError) as error:
        predictor.predict(batch(other))
    message = _assert_lists_the_modes(error, tf32)
    assert "UMA Nitro requires the same composition, charge, spin, and task" in (
        message
    )
    _check(
        predictor.predict(batch(first)),
        _reference(pretrained_model_name).predict(batch(first)),
        tf32,
    )
    assert _served_by_nitro(predictor, tf32)


@pytest.mark.parametrize("tf32", PRECISIONS)
def test_a_batch_raises(pretrained_model_name, tf32):
    predictor = _predictor(pretrained_model_name, tf32)
    water = (molecule("H2O"), "omol", 0, 1)
    with pytest.raises(MergeMoleConsistencyError) as error:
        predictor.predict(batch(water, water))
    assert "one system per call, got 2" in _assert_lists_the_modes(error, tf32)


@pytest.mark.parametrize("tf32", PRECISIONS)
def test_md_with_a_growing_graph(pretrained_model_name, tf32):
    """
    NVE MD on a hot copper cell, whose edge count changes as atoms move: UMA
    Nitro keeps serving it, conserves energy, and ends where the general
    backend agrees.
    """
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((3, 3, 3))
    predictor = _predictor(pretrained_model_name, tf32)
    atoms.calc = FAIRChemCalculator(predictor, task_name="omat")
    MaxwellBoltzmannDistribution(
        atoms, temperature_K=1500.0, force_temp=True, rng=np.random.RandomState(0)
    )
    start = atoms.get_potential_energy() + atoms.get_kinetic_energy()
    VelocityVerlet(atoms, 1.0 * units.fs).run(60)
    end = atoms.get_potential_energy() + atoms.get_kinetic_energy()
    assert _served_by_nitro(predictor, tf32)
    assert abs(end - start) / len(atoms) < 5e-3
    general = _reference(pretrained_model_name)
    data = batch((atoms, "omat"))
    _check(predictor.predict(data.clone()), general.predict(data.clone()), tf32)


def test_two_predictors_in_one_process(pretrained_model_name):
    """
    Predictors of both precisions alive at once each keep their own results.
    """
    if _variant(False) is None:
        pytest.skip("UMA Nitro has no FP32 variant for this GPU")
    tf32 = _predictor(pretrained_model_name, True)
    fp32 = _predictor(pretrained_model_name, False)
    data = batch((bulk("Cu", "fcc", a=3.6) * (2, 2, 2), "omat"))
    first = {name: value.clone() for name, value in fp32.predict(data.clone()).items()}
    tf32.predict(data.clone())
    again = fp32.predict(data.clone())
    assert_close(again, first, rtol=1e-6)


@pytest.mark.parametrize("tf32", PRECISIONS)
def test_a_failure_on_its_first_call_raises(pretrained_model_name, monkeypatch, tf32):
    """
    A failure before UMA Nitro has served a call (e.g. its kernels fail to
    compile) raises with the actual error and the modes to choose from.
    """
    predictor = _predictor(pretrained_model_name, tf32)

    def broken(*args, **kwargs):
        raise RuntimeError("kernel compilation failed")

    monkeypatch.setattr(predictor._nitro, "predict", broken)
    data = batch((bulk("Cu", "fcc", a=3.6) * (2, 2, 2), "omat"))
    with pytest.raises(UMANitroNotSupportedError) as error:
        predictor.predict(data)
    message = _assert_lists_the_modes(error, tf32)
    assert "failed on its first call (RuntimeError: kernel compilation failed)" in (
        message
    )


@pytest.mark.parametrize("tf32", PRECISIONS)
def test_an_input_the_fast_path_cannot_serve_raises(pretrained_model_name, tf32):
    """
    A variant that would hand a call its fast path cannot serve to ordinary
    FAIRChem raises instead: modes do not fall back.
    """
    predictor = _predictor(pretrained_model_name, tf32)
    data = batch((bulk("Cu", "fcc", a=3.6) * (2, 2, 2), "omat"))
    predictor.predict(data.clone())
    assert predictor._nitro._nitro_variant is True
    with pytest.raises(UMANitroNotSupportedError, match="cannot serve this input"):
        MLIPPredictUnit.predict(predictor._nitro, data.clone())


# The variants whose first call declines a configuration they were not built for.
DECLINING_VARIANTS = {"_inference_sm100_fp32"}


def _declining_predictor(pretrained_model_name, tf32: bool):
    """
    A predictor served by a variant that declines on its first call, and the
    variant's predictor module.
    """
    if _variant(tf32) not in DECLINING_VARIANTS:
        pytest.skip("only the sm100/fp32 variant declines on its first call")
    predictor = MLIPPredictUnit(
        checkpoint_path(pretrained_model_name),
        "cuda",
        inference_settings=nitro_settings(tf32=tf32),
    )
    assert _served_by_nitro(predictor, tf32)
    return predictor, sys.modules[type(predictor._nitro).__module__]


@pytest.mark.parametrize("tf32", PRECISIONS)
@pytest.mark.parametrize(
    ("check", "reason"),
    [
        (
            "configuration",
            "the model is not the configuration UMA Nitro was built for, "
            "which requires forced",
        ),
        ("packing", "does not have exactly energy, forces and stress tasks"),
    ],
)
def test_an_unsupported_configuration_raises(
    pretrained_model_name, monkeypatch, capsys, check, reason, tf32
):
    """
    A configuration the variant was not built for raises on the first call,
    with the reason, the modes to choose from, and no Nitro banner.
    """
    predictor, module = _declining_predictor(pretrained_model_name, tf32)
    if check == "configuration":
        monkeypatch.setattr(module, "_unstitched", lambda unit: ["forced"])
    else:
        monkeypatch.setattr(module.outputs, "packing", lambda params: None)
    with pytest.raises(UMANitroNotSupportedError) as error:
        predictor.predict(batch((molecule("H2O"), "omol", 0, 1)))
    assert reason in _assert_lists_the_modes(error, tf32)
    assert "ENGAGED" not in capsys.readouterr().err
