"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from contextlib import suppress
from pathlib import Path

try:
    import openmm
    from openmm import Platform, Vec3, XmlSerializer, app, unit
except ModuleNotFoundError as exc:
    if exc.name != "openmm":
        raise
    openmm = Platform = Vec3 = XmlSerializer = app = unit = None

_DEFAULT_CONSTRAINTS = object()


def require_openmm():
    """
    Fail at feature execution, not base-package import, without OpenMM.
    """
    if openmm is None:
        raise ImportError(
            "Classical baselines require OpenMM >=8.5.2 and its CUDA platform; "
            "install fairchem-applications-enzyme-catalysis[openmm]."
        )


def local_data_path(relative):
    """
    Resolve a known input name beneath the caller's local data root.
    """
    root = os.environ.get("FAIRCHEM_ENZYME_DATA_ROOT")
    if not root:
        raise ValueError("Set FAIRCHEM_ENZYME_DATA_ROOT or pass --input-pdb explicitly")
    return Path(root).expanduser() / relative


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, values: dict) -> None:
    path.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n")


def physical_positions(input_pdb: Path, input_traj: Path | None, expected_atoms: int):
    """
    Load physical PDB positions or the final frame of an ASE trajectory.
    """
    pdb = app.PDBFile(str(input_pdb))
    if input_traj is None:
        return pdb, pdb.positions
    from ase.io import read

    atoms = read(str(input_traj), index=-1)
    if len(atoms) != expected_atoms:
        raise ValueError(f"expected {expected_atoms} atoms, found {len(atoms)}")
    symbols = [atom.element.symbol for atom in pdb.topology.atoms()]
    if atoms.get_chemical_symbols() != symbols:
        raise ValueError("trajectory elements do not match the input PDB order")
    if not atoms.pbc.all() or abs(atoms.cell.volume) < 1e-8:
        raise ValueError("trajectory must contain a three-dimensional periodic cell")
    pdb.topology.setPeriodicBoxVectors(
        tuple(Vec3(*map(float, vector)) for vector in atoms.cell.array) * unit.angstrom
    )
    positions = [Vec3(*map(float, xyz)) for xyz in atoms.positions] * unit.angstrom
    return pdb, positions


class DistanceReporter:
    """
    Write a minimum-image pair distance in PLUMED COLVAR format.
    """

    def __init__(
        self,
        path: Path,
        interval: int,
        start_step: int,
        atom1: int,
        atom2: int,
        center_a: float,
        kappa: float,
        *,
        timestep_fs: float,
        time_offset_ps: float = 0.0,
    ):
        self._out = path.open("w")
        self._interval = interval
        self._start_step = start_step
        self._atom1 = atom1
        self._atom2 = atom2
        self._center_a = center_a
        self._kappa = kappa
        self._timestep_fs = timestep_fs
        self._time_offset_ps = time_offset_ps
        self._out.write("#! FIELDS time r umbrella_bias\n")

    def describeNextReport(self, simulation):
        steps = self._interval - simulation.currentStep % self._interval
        return {"steps": steps, "periodic": None, "include": ["positions"]}

    def report(self, simulation, state):
        positions = state.getPositions().value_in_unit(unit.nanometer)
        box = state.getPeriodicBoxVectors().value_in_unit(unit.nanometer)
        delta = positions[self._atom2] - positions[self._atom1]
        dx = delta.x - round(delta.x / box[0].x) * box[0].x
        dy = delta.y - round(delta.y / box[1].y) * box[1].y
        dz = delta.z - round(delta.z / box[2].z) * box[2].z
        distance_a = 10.0 * math.sqrt(dx * dx + dy * dy + dz * dz)
        bias = 0.5 * self._kappa * (distance_a - self._center_a) ** 2
        time_ps = self._time_offset_ps + (
            (simulation.currentStep - self._start_step) * self._timestep_fs / 1000.0
        )
        self._out.write(f"{time_ps:.6f} {distance_a:.8f} {bias:.8f}\n")
        self._out.flush()

    def __del__(self):
        with suppress(Exception):
            self._out.close()


class DualTemperatureReporter:
    """
    Report physical and relative Drude-mode temperatures.
    """

    def __init__(self, path: Path, interval: int):
        self._out = path.open("w")
        self._interval = interval
        self._out.write("step,time_ps,physical_temperature_K,drude_temperature_K\n")

    def describeNextReport(self, simulation):
        steps = self._interval - simulation.currentStep % self._interval
        return {"steps": steps, "periodic": None, "include": []}

    def report(self, simulation, state):
        physical = simulation.integrator.computeSystemTemperature().value_in_unit(
            unit.kelvin
        )
        drude = simulation.integrator.computeDrudeTemperature().value_in_unit(
            unit.kelvin
        )
        time_ps = state.getTime().value_in_unit(unit.picosecond)
        self._out.write(
            f"{simulation.currentStep},{time_ps:.6f},{physical:.6f},{drude:.6f}\n"
        )
        self._out.flush()

    def __del__(self):
        with suppress(Exception):
            self._out.close()


def add_distance_restraint(
    system: openmm.System,
    atom1: int,
    atom2: int,
    center_a: float,
    kappa_kj_mol_a2: float,
) -> openmm.CustomBondForce:
    restraint = openmm.CustomBondForce("0.5*k*(r-r0)^2")
    restraint.addGlobalParameter("k", kappa_kj_mol_a2 * 100.0)
    restraint.addGlobalParameter("r0", center_a / 10.0)
    restraint.addBond(atom1, atom2)
    restraint.setUsesPeriodicBoundaryConditions(True)
    system.addForce(restraint)
    return restraint


def validate_distance_restraint(simulation, center_a: float, kappa: float) -> dict:
    parameters = dict(simulation.context.getParameters())
    expected = {"r0": center_a / 10.0, "k": kappa * 100.0}
    for name, value in expected.items():
        if name not in parameters or abs(parameters[name] - value) > 1e-8:
            raise ValueError(
                f"active restraint {name}={parameters.get(name)}; expected {value}"
            )
    return {"r0_nm": parameters["r0"], "k_kJ_mol_nm2": parameters["k"]}


def cuda_simulation(topology, system, integrator, device, precision="mixed"):
    platform = Platform.getPlatformByName("CUDA")
    simulation = app.Simulation(
        topology,
        system,
        integrator,
        platform,
        {"DeviceIndex": str(device), "Precision": precision},
    )
    return simulation, platform.getName()


def create_pme_system(
    force_field,
    topology,
    *,
    cutoff_nm: float,
    switch_nm: float | None = None,
    constraints=_DEFAULT_CONSTRAINTS,
    rigid_water: bool | None = None,
    ewald_tolerance: float = 5e-4,
):
    require_openmm()
    if constraints is _DEFAULT_CONSTRAINTS:
        constraints = app.HBonds
    options = {
        "nonbondedMethod": app.PME,
        "nonbondedCutoff": cutoff_nm * unit.nanometer,
        "constraints": constraints,
        "ewaldErrorTolerance": ewald_tolerance,
    }
    if switch_nm is not None:
        options["switchDistance"] = switch_nm * unit.nanometer
    if rigid_water is not None:
        options["rigidWater"] = rigid_water
    return force_field.createSystem(topology, **options)


def state_summary(state, system) -> dict:
    box = state.getPeriodicBoxVectors().value_in_unit(unit.nanometer)
    a, b, c = box
    volume_nm3 = abs(
        a.x * (b.y * c.z - b.z * c.y)
        - a.y * (b.x * c.z - b.z * c.x)
        + a.z * (b.x * c.y - b.y * c.x)
    )
    mass_da = sum(
        system.getParticleMass(index).value_in_unit(unit.dalton)
        for index in range(system.getNumParticles())
    )
    return {
        "box_vectors_nm": [list(vector) for vector in box],
        "volume_nm3": volume_nm3,
        "density_g_ml": mass_da * 1.66053906660 / (volume_nm3 * 1000.0),
    }


def save_state(simulation, system, output_dir: Path, stem: str):
    state = simulation.context.getState(
        getPositions=True,
        getVelocities=True,
        getParameters=True,
        enforcePeriodicBox=True,
    )
    (output_dir / f"{stem}_state.xml").write_text(XmlSerializer.serialize(state))
    simulation.topology.setPeriodicBoxVectors(state.getPeriodicBoxVectors())
    with (output_dir / f"{stem}.pdb").open("w") as handle:
        app.PDBFile.writeFile(simulation.topology, state.getPositions(), handle)
    simulation.saveCheckpoint(str(output_dir / f"{stem}.chk"))
    return state, state_summary(state, system)


def restore_state(simulation, state_path: Path, restore_parameters: bool = True):
    state = XmlSerializer.deserialize(state_path.read_text())
    simulation.context.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
    simulation.context.setPositions(state.getPositions())
    simulation.context.setVelocities(state.getVelocities())
    simulation.context.setTime(state.getTime())
    simulation.context.setStepCount(state.getStepCount())
    if restore_parameters:
        available = set(simulation.context.getParameters())
        for name, value in state.getParameters().items():
            if name in available:
                simulation.context.setParameter(name, value)
    return state


def state_data_reporter(path: Path, interval: int, *, density: bool = True):
    return app.StateDataReporter(
        str(path),
        interval,
        step=True,
        time=True,
        potentialEnergy=True,
        kineticEnergy=True,
        temperature=True,
        volume=True,
        density=density,
        speed=True,
        separator=",",
    )


def run_umbrella_protocol(
    simulation,
    system,
    output_dir: Path,
    *,
    atom1: int,
    atom2: int,
    center_a: float,
    kappa: float,
    timestep_fs: float,
    equilibration_steps: int,
    production_steps: int,
    sample_interval: int,
    trajectory_interval: int,
    log_interval: int,
    minimize_iterations: int = 0,
    initialize_temperature_k: float | None = None,
    velocity_seed: int | None = None,
    minimize_tolerance_kj_mol_nm: float = 10.0,
    time_offset_ps: float = 0.0,
    extra_reporters=None,
    stepper=None,
):
    """
    Run the common restrained-equilibration and production sequence.
    """
    if minimize_iterations:
        simulation.minimizeEnergy(
            tolerance=minimize_tolerance_kj_mol_nm
            * unit.kilojoule_per_mole
            / unit.nanometer,
            maxIterations=minimize_iterations,
        )
    if initialize_temperature_k is not None:
        simulation.context.setVelocitiesToTemperature(
            initialize_temperature_k * unit.kelvin, velocity_seed
        )
    advance = stepper or (lambda _stage, steps: simulation.step(steps))
    extras = extra_reporters or (lambda _stage: [])
    if equilibration_steps:
        simulation.reporters.extend(
            [state_data_reporter(output_dir / "equilibration.csv", log_interval)]
            + list(extras("equilibration"))
        )
        advance("equilibration", equilibration_steps)
        simulation.reporters.clear()

    production_start = simulation.currentStep
    simulation.reporters.extend(
        [
            DistanceReporter(
                output_dir / "COLVAR",
                sample_interval,
                production_start,
                atom1,
                atom2,
                center_a,
                kappa,
                timestep_fs=timestep_fs,
                time_offset_ps=time_offset_ps,
            ),
            state_data_reporter(output_dir / "production.csv", log_interval),
            app.DCDReporter(
                str(output_dir / "trajectory.dcd"),
                trajectory_interval,
                enforcePeriodicBox=True,
            ),
            app.CheckpointReporter(str(output_dir / "running.chk"), log_interval),
        ]
        + list(extras("production"))
    )
    advance("production", production_steps)
    return save_state(simulation, system, output_dir, "final")


def run_nvt_protocol(
    simulation,
    system,
    output_dir: Path,
    *,
    steps: int,
    log_interval: int,
    temperature_k: float,
    velocity_seed: int,
    minimize_iterations: int = 0,
    minimize_tolerance_kj_mol_nm: float = 10.0,
    trajectory_interval: int | None = None,
    extra_reporters=None,
    stepper=None,
    save_minimized: bool = False,
):
    """
    Minimize, initialize velocities, and run a standard NVT seed stage.
    """
    if minimize_iterations:
        simulation.minimizeEnergy(
            tolerance=minimize_tolerance_kj_mol_nm
            * unit.kilojoule_per_mole
            / unit.nanometer,
            maxIterations=minimize_iterations,
        )
    simulation.context.setVelocitiesToTemperature(
        temperature_k * unit.kelvin, velocity_seed
    )
    minimized = None
    if save_minimized:
        minimized = save_state(simulation, system, output_dir, "minimized")[1]
    reporters = [
        state_data_reporter(output_dir / "nvt.csv", log_interval),
        app.CheckpointReporter(str(output_dir / "nvt_running.chk"), log_interval),
    ]
    if trajectory_interval is not None:
        reporters.append(
            app.DCDReporter(
                str(output_dir / "nvt.dcd"),
                trajectory_interval,
                enforcePeriodicBox=True,
            )
        )
    if extra_reporters is not None:
        reporters.extend(extra_reporters)
    simulation.reporters.extend(reporters)
    (stepper or simulation.step)(steps)
    state, summary = save_state(simulation, system, output_dir, "nvt")
    return state, summary, minimized
