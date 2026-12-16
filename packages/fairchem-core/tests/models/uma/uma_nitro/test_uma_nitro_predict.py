"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

GPU tests for UMA Nitro serving nitro mode through MLIPPredictUnit and
FAIRChemCalculator on the pinned uma-s-1p2p1 checkpoint and its fine-tunes, on
the GPUs it has variants for.
"""

from __future__ import annotations

import importlib
import logging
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
    list_checkpoint,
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
from fairchem.core.units.mlip_unit.predict import _REDUCED_PRECISION_WARNING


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


@pytest.fixture(scope="module")
def fine_tune_path(tmp_path_factory) -> str:
    """
    uma-s-1p2p1 with each weight scaled by 1 + 1e-3 N(0, 1): a fine-tune with
    its config and a new MD5.
    """
    checkpoint = torch.load(
        checkpoint_path("uma-s-1p2p1"), map_location="cpu", weights_only=False
    )
    generator = torch.Generator().manual_seed(0)
    for value in checkpoint.ema_state_dict.values():
        if torch.is_tensor(value) and value.is_floating_point():
            noise = torch.randn(value.shape, generator=generator, dtype=value.dtype)
            value.mul_(1 + 1e-3 * noise)
    path = tmp_path_factory.mktemp("fine_tune") / "fine_tune.pt"
    torch.save(checkpoint, path)
    return str(path)


@pytest.mark.parametrize("tf32", PRECISIONS)
@pytest.mark.parametrize("activation_checkpointing", [False, True], ids=["", "ac"])
def test_listed_fine_tune_runs_nitro(fine_tune_path, tf32, activation_checkpointing):
    """
    A fine-tune of uma-s-1p2p1 raises with the command that lists it, and once
    listed UMA Nitro serves it and agrees with the general backend.
    """
    settings = nitro_settings(
        tf32=tf32, activation_checkpointing=activation_checkpointing
    )
    with pytest.raises(UMANitroNotSupportedError, match="md5sum"):
        MLIPPredictUnit(fine_tune_path, "cuda", inference_settings=settings)
    list_checkpoint(fine_tune_path)
    general = general_predictor(fine_tune_path, tf32=False)
    copper = bulk("Cu", "fcc", a=3.6) * (2, 2, 2)
    copper.rattle(0.05, seed=0)
    # A Nitro predictor serves the system of its first call. H2O+ is left out:
    # its forces of about 10 eV/A put its FP32 difference at the limit.
    for system in [(copper, "omat"), (molecule("H2O"), "omol", 0, 1)]:
        predictor = MLIPPredictUnit(fine_tune_path, "cuda", inference_settings=settings)
        output = predictor.predict(batch(system))
        assert _served_by_nitro(predictor, tf32)
        _check(output, general.predict(batch(system)), tf32)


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
def test_the_batch_server_raises(pretrained_model_name, tf32):
    from fairchem.core.calculate import InferenceBatcher

    predictor = _predictor(pretrained_model_name, tf32)
    with pytest.raises(UMANitroNotSupportedError) as error:
        InferenceBatcher(predictor)
    assert "does not run behind the batch server" in _assert_lists_the_modes(
        error, tf32
    )


@pytest.mark.parametrize("tf32", PRECISIONS)
def test_reduced_precision_warns_once(pretrained_model_name, tf32, caplog):
    with caplog.at_level(logging.WARNING):
        _predictor(pretrained_model_name, tf32)
    warnings = [
        record
        for record in caplog.records
        if record.getMessage() == _REDUCED_PRECISION_WARNING
    ]
    assert len(warnings) == (1 if tf32 else 0)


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


def test_md_arena_sized_for_running_program(pretrained_model_name):
    """
    md on sm90 TF32 holds GPU memory for the program that runs, not for the
    deterministic program: a call at 2,048 Cu atoms adds under 10 GB.
    """
    if _variant(True) != "_inference_sm90_tf32":
        pytest.skip("only the sm90 TF32 variant plans its arena per program")
    predictor = _predictor(pretrained_model_name, tf32=True)
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True) * (8, 8, 8)
    atoms.calc = FAIRChemCalculator(predictor, task_name="omat")
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    atoms.get_forces()
    added = (torch.cuda.max_memory_allocated() - before) / 1e9
    assert added < 10, f"the call added {added:.1f} GB"


def test_md_arena_keeps_its_size_across_programs(pretrained_model_name):
    """
    An sm90 TF32 md predictor that alternates between 108 and 2,048 Cu atoms
    (two arena programs) reallocates its arena only while it meets each for
    the first time, and gives each system a fresh predictor's energy to within
    0.1 meV/atom (the fast path's sums are not bitwise reproducible).
    """
    if _variant(True) != "_inference_sm90_tf32":
        pytest.skip("only the sm90 TF32 variant plans its arena per program")
    systems = [bulk("Cu", "fcc", a=3.61, cubic=True) * (n, n, n) for n in (3, 8)]
    predictor = _predictor(pretrained_model_name, tf32=True)
    calc = FAIRChemCalculator(predictor, task_name="omat")

    def energy(calculator, atoms):
        atoms = atoms.copy()
        calculator.reset()
        atoms.calc = calculator
        return atoms.get_potential_energy() / len(atoms)

    for atoms in systems * 2:
        energy(calc, atoms)
    arena = predictor._nitro._arena
    growths = arena.growths
    energies = [energy(calc, atoms) for atoms in systems * 2]
    assert arena.growths == growths, "the arena reallocated for a program it had run"
    for atoms, value in zip(systems, energies):
        fresh = _predictor(pretrained_model_name, tf32=True)
        assert (
            abs(energy(FAIRChemCalculator(fresh, task_name="omat"), atoms) - value)
            < 1e-4
        )


def test_eager_memory_matches_arena(pretrained_model_name):
    """
    The sm90 FP32 variant's memory.Eager path (arena_enabled = False) computes
    what its arena path computes, call after call.
    """
    if _variant(False) != "_inference_sm90_fp32":
        pytest.skip("only the sm90 FP32 variant has a memory.Eager path")
    predictor = _predictor(pretrained_model_name, tf32=False)
    calc = FAIRChemCalculator(predictor, task_name="omat")
    base = bulk("Cu", "fcc", a=3.61, cubic=True) * (10, 10, 10)
    rng = np.random.default_rng(0)
    structures = []
    for _ in range(6):
        atoms = base.copy()
        atoms.positions += rng.normal(scale=0.05, size=atoms.positions.shape)
        structures.append(atoms)

    def run():
        results = []
        for structure in structures:
            atoms = structure.copy()
            calc.reset()
            atoms.calc = calc
            results.append((atoms.get_potential_energy(), atoms.get_forces()))
        return results

    arena = run()
    predictor._nitro.arena_enabled = False
    eager = run()
    for i, ((e_arena, f_arena), (e_eager, f_eager)) in enumerate(zip(arena, eager)):
        assert abs(e_eager - e_arena) / len(base) < 1e-7, f"structure {i}: energy"
        assert np.abs(f_eager - f_arena).max() < 1e-5, f"structure {i}: forces"


def _kernels(predictor, system) -> set[str]:
    """The names of the CUDA kernels a predictor's call launches."""
    atoms, task, charge, spin = (*system, 0, 0)[:4]
    atoms = atoms.copy()
    atoms.info.update(charge=charge, spin=spin)
    atoms.calc = FAIRChemCalculator(predictor, task_name=task)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as profile:
        atoms.get_forces()
        torch.cuda.synchronize()
    return {
        event.name
        for event in profile.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    }


def _fused(kernels: set[str]) -> bool:
    return any("RadialWigner" in name for name in kernels)


@pytest.mark.no_sweep()
@pytest.mark.pretrained("uma-s-1p2p1", "uma-s-1p2p1-ft-r2scan", ESEN)
def test_md_high_precision_fuses_radial_wigner_for_uma_s_only():
    """
    On H100 and H200, md_high_precision runs uma-s-1p2p1 on NVIDIA's fused
    radial FC3-Wigner kernels, while a fine-tune, eSEN-sm and an
    activation-checkpointing predictor in the same process run without them.
    """
    if _variant(False) != "_inference_sm90_fp32":
        pytest.skip("only the sm90 FP32 variant has the fused radial-Wigner kernels")
    copper = (bulk("Cu", "fcc", a=3.61, cubic=True) * (3, 3, 3), "omat")
    ethanol = (molecule("CH3CH2OH"), "omol", 0, 1)
    uma = _predictor("uma-s-1p2p1", tf32=False)
    fine_tune = _predictor("uma-s-1p2p1-ft-r2scan", tf32=False)
    esen = _predictor(ESEN, tf32=False)
    chunked = MLIPPredictUnit(
        checkpoint_path("uma-s-1p2p1"),
        "cuda",
        inference_settings=nitro_settings(tf32=False, activation_checkpointing=True),
    )
    assert _fused(_kernels(uma, copper))
    assert not _fused(_kernels(fine_tune, copper))
    assert not _fused(_kernels(esen, ethanol))
    assert not _fused(_kernels(chunked, copper))
    assert _fused(_kernels(_predictor("uma-s-1p2p1", tf32=False), copper))


def _with_and_without_activation_checkpointing(name, atoms, task, tf32, keep):
    """
    One call through the unchunked program and one through the chunked-edge
    program (16,384 edges a chunk) from the same roll-angle draw: their energy,
    forces and stress (None without a cell), and the chunked predictor. The
    chunks keep their edge forward's outputs for the backward ("all"), up to a
    150 MB budget ("some"), or not at all ("none", the full recompute).
    """
    plain = _predictor(name, tf32=tf32)
    ac = MLIPPredictUnit(
        checkpoint_path(name),
        "cuda",
        inference_settings=nitro_settings(tf32=tf32, activation_checkpointing=True),
    )
    ac._nitro.ac_chunk_edges = 16384
    ac._nitro.ac_keep = keep != "none"
    # the variant's activation_checkpointing module (the predictor's class sits in
    # the package's root on some variants and in a submodule on others)
    module = sys.modules[type(ac._nitro).__module__]
    package = module.__name__
    if not hasattr(module, "__path__"):
        package = package.rsplit(".", 1)[0]
    acm = importlib.import_module(package + ".activation_checkpointing")

    def run(predictor):
        torch.cuda.manual_seed(0)  # the same roll-angle draw
        a = atoms.copy()
        a.info.update(atoms.info)
        a.calc = FAIRChemCalculator(predictor, task_name=task)
        stress = a.get_stress() if a.pbc.all() else None
        return a.get_potential_energy(), a.get_forces(), stress

    previous = acm.KEEP_MAX
    # "some": room for one or two of the last block's first parts on every variant (sm100 TF32's, its float32
    # conv2 outputs with them, is ~116 MB here; the others' ~46 .. 92 MB), never for all of them
    acm.KEEP_MAX = 150 << 20 if keep == "some" else None
    try:
        return run(plain), run(ac), ac._nitro
    finally:
        acm.KEEP_MAX = previous


@pytest.mark.parametrize("tf32", PRECISIONS)
@pytest.mark.parametrize("keep", ["all", "some", "none"])
def test_activation_checkpointing_matches_nitro(pretrained_model_name, tf32, keep):
    """
    With activation_checkpointing=True every Nitro variant (GB300, GB200, H200, H100, A100) runs its chunked-edge
    program: at 864 Cu atoms over several chunks of edges it gives the unchunked program's energy (the folds sum each
    atom in one chunk, in the unchunked order) and its forces and stress to the fast path's run-to-run spread (on
    A100, whose fast path is deterministic, to the re-association of conv1's node gradient over the chunks) --
    whether the chunks keep their edge forward's outputs for the backward (all of them fit here), only some do (the
    budget capped: one or two of the last block's chunks, their first part) or none (the full recompute).
    """
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True) * (6, 6, 6)
    atoms.positions += np.random.default_rng(0).normal(
        scale=0.05, size=atoms.positions.shape
    )
    (e0, f0, s0), (e1, f1, s1), nitro = _with_and_without_activation_checkpointing(
        pretrained_model_name, atoms, "omat", tf32, keep
    )
    assert nitro.ac_chunks > 1
    info = nitro.ac_keep_info
    if keep == "none":
        assert info is None
    else:
        kept = sum(sum(block.values()) for block in info["blocks"])
        if keep == "all":  # both parts of every chunk of every block
            assert kept == 2 * len(info["blocks"]) * nitro.ac_chunks
        else:
            assert 0 < kept < nitro.ac_chunks
    assert abs(e1 - e0) / len(atoms) < 1e-7
    assert np.abs(f1 - f0).max() < (1e-3 if tf32 else 1e-4)
    assert np.abs(s1 - s0).max() < 1e-5


def _waters(n_side: int, cell: float | None = None) -> Atoms:
    """n_side**3 randomly oriented waters on a 3.1 A grid, in a periodic cubic cell of this edge when given."""
    rng = np.random.default_rng(0)
    atoms = Atoms()
    for i in range(n_side):
        for j in range(n_side):
            for k in range(n_side):
                water = molecule("H2O")
                water.rotate(rng.uniform(0, 360), "z")
                water.rotate(rng.uniform(0, 360), "x")
                water.translate(np.array([i, j, k]) * 3.1 + rng.normal(0, 0.1, 3))
                atoms += water
    if cell is not None:
        atoms.set_cell([cell] * 3)
        atoms.pbc = True
        atoms.wrap()
    atoms.info.update(charge=0, spin=1)
    return atoms


@pytest.mark.pretrained(ESEN)
@pytest.mark.parametrize("tf32", PRECISIONS)
@pytest.mark.parametrize(
    ("system", "keep"),
    [
        ("cluster", "all"),
        ("cluster", "some"),
        ("cluster", "none"),
        ("large cluster", "none"),
        ("box", "none"),
        ("H2O", "all"),
    ],
)
def test_esen_activation_checkpointing_matches_nitro(
    pretrained_model_name, tf32, system, keep
):
    """
    eSEN-sm with activation_checkpointing=True runs the chunked-edge program and
    agrees with the unchunked one: a 1,029-atom water cluster and a 375-atom
    periodic water box over several chunks of edges, and one water molecule.
    The 5,184-atom cluster is above the A100 FP32 variant's memory program
    gate (4,096 atoms).
    """
    atoms = {
        "cluster": lambda: _waters(7),
        "large cluster": lambda: _waters(12),
        "box": lambda: _waters(5, cell=15.5),
        "H2O": lambda: _waters(1),
    }[system]()
    (e0, f0, s0), (e1, f1, s1), nitro = _with_and_without_activation_checkpointing(
        pretrained_model_name, atoms, "omol", tf32, keep
    )
    if system != "H2O":
        assert nitro.ac_chunks > 1
    assert abs(e1 - e0) / len(atoms) < (1e-5 if tf32 else 1e-7)
    assert np.abs(f1 - f0).max() < (1e-3 if tf32 else 1e-4)
    if s0 is not None:
        assert np.abs(s1 - s0).max() < 1e-5


@pytest.mark.parametrize("tf32", PRECISIONS)
@pytest.mark.parametrize("system", ["H2O", "Cu4"])
def test_activation_checkpointing_small_systems(pretrained_model_name, tf32, system):
    """
    A system too small for the per-atom kernels (a molecule, a four-atom cell)
    still gets Nitro's energy and forces with activation_checkpointing=True
    (the sm90 TF32 predictor runs the unchunked fast program there, eagerly:
    TF32 agreement, not bitwise; the FP32 chunked program's backward takes
    conv1's edge-parallel kernel).
    """
    if system == "H2O":
        atoms, task = molecule("H2O"), "omol"
        atoms.info.update(charge=0, spin=1)
    else:
        atoms, task = bulk("Cu", "fcc", a=3.61, cubic=True), "omat"
        atoms.positions += np.random.default_rng(0).normal(
            scale=0.05, size=atoms.positions.shape
        )

    def run(activation_checkpointing):
        predictor = MLIPPredictUnit(
            checkpoint_path(pretrained_model_name),
            "cuda",
            inference_settings=nitro_settings(
                tf32=tf32, activation_checkpointing=activation_checkpointing
            ),
        )
        torch.cuda.manual_seed(0)  # the same roll-angle draw
        a = atoms.copy()
        a.info.update(atoms.info)
        a.calc = FAIRChemCalculator(predictor, task_name=task)
        return a.get_potential_energy(), a.get_forces()

    (e0, f0), (e1, f1) = run(False), run(True)
    assert abs(e1 - e0) / len(atoms) < (1e-4 if tf32 else 1e-6)
    assert np.abs(f1 - f0).max() < (1e-3 if tf32 else 1e-4)


@pytest.mark.parametrize("tf32", PRECISIONS)
def test_activation_checkpointing_refuses_the_deterministic_path(
    pretrained_model_name, tf32
):
    """
    Activation checkpointing runs on the fast path only: with torch's
    deterministic algorithms on, a call raises with the reason and the fix.
    """
    ac = MLIPPredictUnit(
        checkpoint_path(pretrained_model_name),
        "cuda",
        inference_settings=nitro_settings(tf32=tf32, activation_checkpointing=True),
    )
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True) * (2, 2, 2)
    atoms.calc = FAIRChemCalculator(ac, task_name="omat")
    atoms.get_potential_energy()  # the fast path serves it
    atoms.positions[0, 0] += 0.01
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        with pytest.raises(UMANitroNotSupportedError, match="fast path only"):
            atoms.get_potential_energy()
    finally:
        torch.use_deterministic_algorithms(deterministic)
