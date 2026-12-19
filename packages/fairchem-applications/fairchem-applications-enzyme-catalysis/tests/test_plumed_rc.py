"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import functools
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.plumed import Plumed
from fairchem.applications.enzyme_catalysis.cli.run_sim import (
    _register_resolvers,
)
from fairchem.applications.enzyme_catalysis.common.reus import (
    PlumedRCReader,
    plumed_rc_name,
)
from fairchem.applications.enzyme_catalysis.common.reus.replica_worker import (
    ReplicaWorker,
    _inject_window_restraint,
)
from fairchem.applications.enzyme_catalysis.common.reus.reus_state import _window_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf


class MetadataKernel:
    """
    Emulate only the public native-data registration API, not an RC formula.
    """

    def __init__(self, rank=1, shape=(1,), name="progress"):
        self.rank, self.shape, self.name = rank, shape, name
        self.calls = []
        self.buffer = None

    def cmd(self, command, data):
        self.calls.append(command)
        operation, name = command.split(maxsplit=1)
        if name != self.name:
            raise KeyError(f"unknown native label: {name}")
        if operation == "getDataRank":
            data[0] = self.rank
        elif operation == "getDataShape":
            data[:] = self.shape
        elif operation == "setMemoryForData":
            self.buffer = data
        else:
            raise AssertionError(command)


@pytest.mark.parametrize("rank,shape", [(0, ()), (1, (1,))])
def test_reader_registers_live_float64_scalar_buffer(rank, shape):
    kernel = MetadataKernel(rank=rank, shape=shape, name="named_scalar")
    reader = PlumedRCReader(kernel, "named_scalar")
    assert kernel.buffer is reader.data
    assert reader.data.dtype == np.float64
    assert reader.data.shape == (1,)
    assert reader.data.flags.c_contiguous
    assert reader.data.flags.writeable
    assert kernel.calls[0] == "getDataRank named_scalar"
    assert ("getDataShape named_scalar" in kernel.calls) == bool(rank)
    assert kernel.calls[-1] == "setMemoryForData named_scalar"
    with pytest.raises(ValueError, match="not evaluated|nonfinite"):
        reader.value()
    kernel.buffer[0] = 12.5
    assert reader.value() == 12.5
    kernel.buffer[0] = -3.25
    assert reader.value() == -3.25


@pytest.mark.parametrize(
    "rank,shape", [(2, (1, 1)), (2, (2, 1)), (-1, ()), (1, (2,)), (1, (0,))]
)
def test_reader_rejects_vector_or_invalid_shape_before_registration(rank, shape):
    kernel = MetadataKernel(rank=rank, shape=shape)
    with pytest.raises(ValueError, match="scalar|one value"):
        PlumedRCReader(kernel, "progress")
    assert kernel.buffer is None
    assert not any(call.startswith("setMemoryForData") for call in kernel.calls)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_reader_rejects_nonfinite_live_values(value):
    kernel = MetadataKernel()
    reader = PlumedRCReader(kernel, "progress")
    kernel.buffer[0] = value
    with pytest.raises(ValueError, match="nonfinite"):
        reader.value()


def test_reader_uses_exact_label_and_rejects_unknown_one():
    kernel = MetadataKernel(name="reaction_coordinate")
    with pytest.raises(KeyError, match="unknown native label"):
        PlumedRCReader(kernel, "rc")
    reader = PlumedRCReader(kernel, "reaction_coordinate")
    kernel.buffer[0] = 6.75
    assert reader.name == "reaction_coordinate"
    assert reader.value() == 6.75


def _factory(lines):
    return functools.partial(Plumed, input=lines)


def test_label_is_derived_from_unique_marked_restraint_not_hardcoded():
    lines = [
        "# ignored: RESTRAINT ARG=wrong AT=__CENTER__ KAPPA=__KAPPA__",
        "unrelated: RESTRAINT ARG=other AT=0 KAPPA=1",
        "window: RESTRAINT ARG=custom_name AT=__CENTER__ KAPPA=__KAPPA__",
    ]
    assert plumed_rc_name(_factory(lines)) == "custom_name"
    assert (
        plumed_rc_name(
            _factory(
                [
                    "window: RESTRAINT ARG=measure.component AT=__CENTER__ KAPPA=__KAPPA__"
                ]
            )
        )
        == "measure.component"
    )
    with pytest.raises(TypeError, match="partial"):
        plumed_rc_name(Plumed)


@pytest.mark.parametrize(
    "lines",
    [
        [],
        ["# RESTRAINT ARG=rc AT=__CENTER__ KAPPA=__KAPPA__"],
        ["RESTRAINT ARG=rc AT=__CENTER__ KAPPA=1"],
        ["RESTRAINT ARG=rc AT=0 KAPPA=__KAPPA__"],
        ["RESTRAINT AT=__CENTER__ KAPPA=__KAPPA__"],
        ["RESTRAINT ARG=a,b AT=__CENTER__ KAPPA=__KAPPA__"],
        ["RESTRAINT ARG=* AT=__CENTER__ KAPPA=__KAPPA__"],
        ["UPPER_WALLS ARG=rc AT=__CENTER__ KAPPA=__KAPPA__"],
        ["MOVINGRESTRAINT ARG=rc AT=__CENTER__ KAPPA=__KAPPA__"],
        [
            "one: RESTRAINT ARG=a AT=__CENTER__ KAPPA=__KAPPA__",
            "two: RESTRAINT ARG=b AT=__CENTER__ KAPPA=__KAPPA__",
        ],
    ],
)
def test_label_validation_rejects_missing_ambiguous_nonstatic_or_vector_arg(lines):
    with pytest.raises(ValueError):
        plumed_rc_name(_factory(lines))


def test_window_injection_preserves_template_and_unrelated_actions():
    lines = [
        "d: DISTANCE ATOMS=1,2",
        "window: RESTRAINT ARG=d AT=__CENTER__ KAPPA=__KAPPA__",
        "other: RESTRAINT ARG=d AT=0.25 KAPPA=7",
    ]
    original = functools.partial(Plumed, input=lines, timestep=0.1, kT=0.025)
    first = _inject_window_restraint(original, -0.5, 20)
    second = _inject_window_restraint(original, 1.25, 100)
    assert plumed_rc_name(original) == "d"
    assert first.func is second.func is original.func
    assert original.keywords["input"] == lines
    assert first.keywords["input"] == [
        lines[0],
        "window: RESTRAINT ARG=d AT=-0.5 KAPPA=20.0",
        lines[2],
    ]
    assert second.keywords["input"] == [
        lines[0],
        "window: RESTRAINT ARG=d AT=1.25 KAPPA=100.0",
        lines[2],
    ]
    assert first.keywords["input"] is not original.keywords["input"]
    assert second.keywords["input"] is not first.keywords["input"]
    assert first.keywords["timestep"] == second.keywords["timestep"] == 0.1


class ZeroCalculator(Calculator):
    """
    Synthetic native-integration calculator; no model, neighbors or GPU required.
    """

    implemented_properties = ("energy", "forces")

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {"energy": 0.0, "forces": np.zeros((len(atoms), 3))}


@pytest.fixture()
def native_binding():
    """
    Native checks are optional unless the PLUMED Python runtime extra is present.
    """
    return pytest.importorskip(
        "plumed", reason="PLUMED Python binding is not installed"
    )


def _recipe_factory(reaction):
    root = files("fairchem.applications.enzyme_catalysis")
    path = Path(str(root / f"systems/petase/{reaction}/configs/reus/reus.yaml"))
    cfg = OmegaConf.load(path)
    _register_resolvers()
    # Resolve/instantiate only the PLUMED partial. Never instantiate cfg.function,
    # its predictor settings, input seeds, worker runtime or MD integrator.
    return instantiate(
        OmegaConf.create(OmegaConf.to_container(cfg.worker.plumed, resolve=True))
    )


def _synthetic_recipe_atoms(reaction):
    """
    Populate only the original YAML-selected coordinates, never scientific inputs.
    """
    if reaction == "acylation":
        coordinates = {
            1911: [0, 0, 0],
            1912: [1, 0, 0],
            3833: [4, 1, 0],
            3848: [3, 0, 0],
            3862: [2, 0, 0],
        }
        moved_atom = 1912
    else:
        coordinates = {
            1911: [0, 0, 0],
            16094: [1, 0, 0],
            16092: [3, 0, 0],
            3845: [2, 0, 0],
            2990: [4, 1, 0],
        }
        moved_atom = 16094
    positions = np.zeros((max(coordinates), 3))
    for serial, position in coordinates.items():
        positions[serial - 1] = position
    return Atoms("H" * len(positions), positions=positions, cell=[20] * 3, pbc=True), (
        moved_atom - 1
    )


@pytest.mark.parametrize(
    "reaction,expected_first,expected_second",
    [
        ("acylation", -0.7580387144332889, 0.4019612855667108),
        ("deacylation", 4.95, 4.0925),
    ],
)
def test_native_actual_yaml_rc_updates_without_printed_endpoint(
    tmp_path, native_binding, reaction, expected_first, expected_second
):
    factory = _recipe_factory(reaction)
    name = plumed_rc_name(factory)
    assert name == "rc"
    original_lines = list(factory.keywords["input"])
    injected = _inject_window_restraint(factory, center=0.5, kappa=2)
    assert factory.keywords["input"] == original_lines
    assert "rc_res: RESTRAINT ARG=rc AT=0.5 KAPPA=2.0" in injected.keywords["input"]
    assert any("STRIDE=10" in line for line in original_lines if "PRINT" in line)
    lines = [
        line.replace("OUTPUT_DIR", str(tmp_path)) for line in injected.keywords["input"]
    ]
    atoms, moved = _synthetic_recipe_atoms(reaction)
    calculator = injected(
        calc=ZeroCalculator(),
        atoms=atoms,
        input=lines,
        log=str(tmp_path / "plumed.log"),
    )
    try:
        reader = PlumedRCReader(calculator.plumed, name)
        atoms.calc = calculator
        atoms.get_forces()  # step 0: PRINT writes the initial value.
        assert reader.value() == pytest.approx(expected_first, abs=1e-12)
        # Goldens are established old-recipe regression values, not production
        # Python copies of the YAML RC formula.
        atoms.positions[moved, 0] = 1.25
        atoms.get_forces()  # step 1: PRINT stride10 deliberately does NOT emit.
        assert reader.value() == pytest.approx(expected_second, abs=1e-12)
        assert np.isfinite(atoms.get_forces()).all()
    finally:
        calculator.plumed.finalize()
    header = next(
        line.split()[2:]
        for line in (tmp_path / "COLVAR").read_text().splitlines()
        if line.startswith("#! FIELDS")
    )
    rows = np.loadtxt(tmp_path / "COLVAR", ndmin=2)
    assert rows.shape[0] == 1
    assert rows[-1, header.index(name)] == pytest.approx(expected_first, abs=1e-6)
    assert rows[-1, header.index(name)] != pytest.approx(expected_second, abs=1e-6)


def test_native_reader_exact_label_updates(tmp_path, native_binding):
    atoms = Atoms("HH", positions=[[0, 0, 0], [2, 0, 0]], cell=[20] * 3, pbc=True)
    calculator = Plumed(
        calc=ZeroCalculator(),
        atoms=atoms,
        timestep=0.1,
        log=str(tmp_path / "plumed.log"),
        input=[
            "d: DISTANCE ATOMS=1,2",
            "named_progress: COMBINE ARG=d COEFFICIENTS=10 PERIODIC=NO",
        ],
    )
    try:
        reader = PlumedRCReader(calculator.plumed, "named_progress")
        with pytest.raises(ValueError, match="not evaluated|nonfinite"):
            reader.value()
        atoms.calc = calculator
        atoms.get_forces()
        assert reader.value() == pytest.approx(2.0, abs=1e-12)
        atoms.positions[1, 0] = 3.0
        atoms.get_forces()
        assert reader.value() == pytest.approx(3.0, abs=1e-12)
    finally:
        calculator.plumed.finalize()


@pytest.mark.parametrize("name", ["vector", "unknown_label"])
def test_native_rejected_label_finalizes_without_running_calc(
    tmp_path, native_binding, name
):
    atoms = Atoms("HH", positions=[[0, 0, 0], [2, 0, 0]])
    calculator = Plumed(
        calc=ZeroCalculator(),
        atoms=atoms,
        timestep=0.1,
        log=str(tmp_path / "plumed.log"),
        input=["d: DISTANCE ATOMS=1,2", "vector: CONSTANT VALUES=1,2"],
    )
    try:
        if name == "vector":
            with pytest.raises(ValueError, match="scalar|one value"):
                PlumedRCReader(calculator.plumed, name)
        else:
            with pytest.raises(native_binding.PlumedError):
                PlumedRCReader(calculator.plumed, name)
        # A failed native command may poison its kernel. Match the worker's
        # abort/finalize lifecycle rather than continuing performCalc afterward.
    finally:
        calculator.plumed.finalize()


@pytest.mark.parametrize(
    "reaction,expected_initial,expected_endpoint",
    [
        ("acylation", -0.7580387144332889, 0.4019612855667108),
        ("deacylation", 4.95, 4.0925),
    ],
)
def test_native_worker_publishes_endpoint_not_last_colvar(
    tmp_path, native_binding, monkeypatch, reaction, expected_initial, expected_endpoint
):
    from ase.io import Trajectory
    from fairchem.applications.enzyme_catalysis.common import (
        dynamics as shared_dynamics,
    )

    atoms, moved = _synthetic_recipe_atoms(reaction)
    atoms.set_momenta(np.zeros((len(atoms), 3)))
    seed = tmp_path / "synthetic_seed.traj"
    with Trajectory(seed, "w") as output:
        output.write(atoms)
    monkeypatch.setattr(
        shared_dynamics, "_build_predictor", lambda *a, **k: ZeroCalculator()
    )

    class EndpointDynamics:
        def __init__(self, system, rng):
            self.system = system
            self.nsteps = 0
            assert isinstance(rng, np.random.Generator)

        def attach(self, *args, **kwargs):
            pass

        def run(self, steps):
            self.system.get_forces()  # PRINT the starting state at step0.
            self.system.positions[moved, 0] = 1.25
            self.nsteps += steps  # Deliberately leave endpoint forces unevaluated.

        def get_number_of_steps(self):
            return self.nsteps

    runner = ReplicaWorker(
        output_path=tmp_path,
        dynamics=EndpointDynamics,
        temperature_K=310,
        bias_mode="plumed",
        plumed=_recipe_factory(reaction),
        model_name="unused-synthetic",
        task_name="omol",
        settings=None,
        spin=1,
        charge=0,
        label="endpoint",
        traj_interval=1000,
        base_seed=42,
        device="cpu",
    )
    window = {"id": 0, "center": 0.5, "kappa": 2.0, "seed_index": 0}
    chunk = runner.run_chunk(
        window,
        None,
        0,
        1,
        seed_spec={"kind": "traj", "traj_path": str(seed), "index": 0},
    )
    assert chunk["rc"] == pytest.approx(expected_endpoint, abs=1e-12)
    assert chunk["md_step"] == 1
    assert chunk["positions"][moved, 0] == 1.25
    colvar = Path(_window_dir(tmp_path, "endpoint", window)) / "COLVAR"
    header = next(
        line.split()[2:]
        for line in colvar.read_text().splitlines()
        if line.startswith("#! FIELDS")
    )
    rows = np.loadtxt(colvar, ndmin=2)
    assert rows.shape[0] == 1
    assert rows[-1, header.index(runner.rc_name)] == pytest.approx(
        expected_initial, abs=1e-6
    )
    assert chunk["rc"] != pytest.approx(
        rows[-1, header.index(runner.rc_name)], abs=1e-6
    )
