"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import suppress
from pathlib import Path

from fairchem.applications.enzyme_catalysis.common.openmm_utils import (
    DualTemperatureReporter,
    app,
    create_pme_system,
    cuda_simulation,
    openmm,
    physical_positions,
    require_openmm,
    run_nvt_protocol,
    run_umbrella_protocol,
    unit,
)
from fairchem.applications.enzyme_catalysis.common.openmm_utils import (
    add_distance_restraint as _add_restraint,
)
from fairchem.applications.enzyme_catalysis.common.openmm_utils import (
    restore_state as _restore_state,
)
from fairchem.applications.enzyme_catalysis.common.openmm_utils import (
    sha256 as _sha256,
)
from fairchem.applications.enzyme_catalysis.common.openmm_utils import (
    validate_distance_restraint as _validate_restraint_parameters,
)
from fairchem.applications.enzyme_catalysis.common.openmm_utils import (
    write_json as _write_json,
)

FORCE_FIELD = "charmm_polar_2023.xml"
TEMPERATURE_K = 300.0
DRUDE_TEMPERATURE_K = 1.0
FRICTION_PER_PS = 5.0
DRUDE_FRICTION_PER_PS = 20.0
DRUDE_HARDWALL_NM = 0.02
EXPECTED_PHYSICAL_ATOMS = 2702
EXPECTED_WATERS = 900
DEFAULT_TIMESTEP_FS = 0.25
DEFAULT_SCF_TOLERANCE = 0.1
DEFAULT_SCF_REFRESH_STEPS = 4_000


def _create_system(force_field, topology):
    return create_pme_system(force_field, topology, cutoff_nm=1.2, switch_nm=1.0)


class SCFReporter:
    """
    Report physical temperature and SCF Drude convergence diagnostics.
    """

    def __init__(self, path, interval, system, na_index, cl_index):
        # Reporter owns this stream across MD callbacks and closes it in __del__.
        self._out = open(path, "w")  # noqa: SIM115
        self._interval = interval
        self._masses = [
            system.getParticleMass(i).value_in_unit(unit.dalton)
            for i in range(system.getNumParticles())
        ]
        drude_force = next(
            force
            for force in system.getForces()
            if isinstance(force, openmm.DrudeForce)
        )
        self._pairs = [
            tuple(map(int, drude_force.getParticleParameters(i)[:2]))
            for i in range(drude_force.getNumParticles())
        ]
        self._drude_indices = {pair[0] for pair in self._pairs}
        self._paired_indices = {index for pair in self._pairs for index in pair}
        self._pair_indices = {
            "na": next((pair for pair in self._pairs if pair[1] == na_index), None),
            "cl": next((pair for pair in self._pairs if pair[1] == cl_index), None),
        }
        physical_particles = sum(
            mass > 0 and index not in self._drude_indices
            for index, mass in enumerate(self._masses)
        )
        self._physical_dof = 3 * physical_particles - system.getNumConstraints()
        if any(
            isinstance(force, openmm.CMMotionRemover) for force in system.getForces()
        ):
            self._physical_dof -= 3
        self._out.write(
            "step,time_ps,physical_temperature_K,max_drude_force_kJ_mol_nm,"
            "rms_drude_force_kJ_mol_nm,max_drude_displacement_nm,"
            "rms_drude_displacement_nm,na_displacement_nm,cl_displacement_nm\n"
        )

    def describeNextReport(self, simulation):
        steps = self._interval - simulation.currentStep % self._interval
        return {
            "steps": steps,
            "periodic": None,
            "include": ["positions", "velocities", "forces"],
        }

    @staticmethod
    def _norm(vector):
        return (vector.x * vector.x + vector.y * vector.y + vector.z * vector.z) ** 0.5

    def report(self, simulation, state):
        positions = state.getPositions().value_in_unit(unit.nanometer)
        velocities = state.getVelocities().value_in_unit(
            unit.nanometer / unit.picosecond
        )
        forces = state.getForces().value_in_unit(
            unit.kilojoule_per_mole / unit.nanometer
        )

        physical_ke = 0.0
        for index, (mass, velocity) in enumerate(zip(self._masses, velocities)):
            if mass > 0 and index not in self._paired_indices:
                physical_ke += 0.5 * mass * self._norm(velocity) ** 2
        for drude, parent in self._pairs:
            drude_mass = self._masses[drude]
            parent_mass = self._masses[parent]
            total_mass = drude_mass + parent_mass
            velocity = (
                velocities[drude] * drude_mass + velocities[parent] * parent_mass
            ) / total_mass
            physical_ke += 0.5 * total_mass * self._norm(velocity) ** 2
        gas_constant = unit.MOLAR_GAS_CONSTANT_R.value_in_unit(
            unit.kilojoule_per_mole / unit.kelvin
        )
        physical_temperature = 2.0 * physical_ke / (self._physical_dof * gas_constant)

        force_norms = [self._norm(forces[drude]) for drude, _ in self._pairs]
        displacements = {
            pair: self._norm(positions[pair[0]] - positions[pair[1]])
            for pair in self._pairs
        }
        displacement_values = list(displacements.values())
        na_displacement = displacements.get(self._pair_indices["na"], float("nan"))
        cl_displacement = displacements.get(self._pair_indices["cl"], float("nan"))
        time_ps = state.getTime().value_in_unit(unit.picosecond)
        self._out.write(
            f"{simulation.currentStep},{time_ps:.6f},{physical_temperature:.6f},"
            f"{max(force_norms):.8f},"
            f"{(sum(value * value for value in force_norms) / len(force_norms)) ** 0.5:.8f},"
            f"{max(displacement_values):.8f},"
            f"{(sum(value * value for value in displacement_values) / len(displacement_values)) ** 0.5:.8f},"
            f"{na_displacement:.8f},{cl_displacement:.8f}\n"
        )
        self._out.flush()

    def __del__(self):
        with suppress(Exception):
            self._out.close()


def _simulation(
    topology,
    system,
    seed,
    device,
    timestep_fs,
    hardwall_nm,
    integrator_name,
    scf_tolerance,
):
    if integrator_name == "scf":
        if hardwall_nm != 0.0:
            raise ValueError("SCF calculations must use --hardwall-nm 0")
        integrator = openmm.DrudeSCFIntegrator(timestep_fs * unit.femtosecond)
        integrator.setMinimizationErrorTolerance(
            scf_tolerance * unit.kilojoule_per_mole / unit.nanometer
        )
        integrator.setMaxDrudeDistance(0.0 * unit.nanometer)
        integrator.setConstraintTolerance(1e-6)
        return cuda_simulation(topology, system, integrator, device)[0]

    integrator_class = {
        "langevin": openmm.DrudeLangevinIntegrator,
        "nose-hoover": openmm.DrudeNoseHooverIntegrator,
    }[integrator_name]
    integrator = integrator_class(
        TEMPERATURE_K * unit.kelvin,
        FRICTION_PER_PS / unit.picosecond,
        DRUDE_TEMPERATURE_K * unit.kelvin,
        DRUDE_FRICTION_PER_PS / unit.picosecond,
        timestep_fs * unit.femtosecond,
    )
    if integrator_name == "langevin":
        integrator.setRandomNumberSeed(seed)
    integrator.setMaxDrudeDistance(hardwall_nm * unit.nanometer)
    integrator.setConstraintTolerance(1e-6)
    return cuda_simulation(topology, system, integrator, device)[0]


def _temperature_reporter(path, interval, system, integrator_name, na_index, cl_index):
    if integrator_name == "scf":
        return SCFReporter(path, interval, system, na_index, cl_index)
    return DualTemperatureReporter(path, interval)


def _run_steps(simulation, steps, integrator_name, refresh_steps, seed):
    if integrator_name != "scf":
        simulation.step(steps)
        return
    if refresh_steps <= 0:
        raise ValueError("SCF velocity refresh interval must be positive")
    simulation.context.setVelocitiesToTemperature(TEMPERATURE_K * unit.kelvin, seed)
    completed = 0
    refresh_index = 0
    while completed < steps:
        chunk = min(refresh_steps, steps - completed)
        simulation.step(chunk)
        completed += chunk
        if completed < steps:
            refresh_index += 1
            simulation.context.setVelocitiesToTemperature(
                TEMPERATURE_K * unit.kelvin, seed + refresh_index
            )


def _load_model(input_pdb: Path, input_traj: Path | None = None):
    pdb, positions = physical_positions(input_pdb, input_traj, EXPECTED_PHYSICAL_ATOMS)
    residues = list(pdb.topology.residues())
    if len(residues) != EXPECTED_WATERS + 2:
        raise ValueError(f"expected 902 residues, found {len(residues)}")

    ion_specs = ((residues[0], "SOD", "SOD", "Na"), (residues[1], "CLA", "CLA", "Cl"))
    for residue, residue_name, atom_name, element in ion_specs:
        atoms = list(residue.atoms())
        if len(atoms) != 1 or atoms[0].element.symbol != element:
            raise ValueError("first two residues must be monatomic Na and Cl")
        residue.name = residue_name
        atoms[0].name = atom_name

    for residue in residues[2:]:
        atoms = list(residue.atoms())
        if [atom.element.symbol for atom in atoms] != ["O", "H", "H"]:
            raise ValueError(f"unexpected water topology in residue {residue.index}")
        residue.name = "SWM4"
        atoms[0].name = "OH2"
        atoms[1].name = "H1"
        atoms[2].name = "H2"

    force_field = app.ForceField(FORCE_FIELD)
    modeller = app.Modeller(pdb.topology, positions)
    modeller.addExtraParticles(force_field)
    if modeller.topology.getNumAtoms() != 4504:
        raise ValueError(
            f"expected 4504 particles after adding Drudes/sites, found "
            f"{modeller.topology.getNumAtoms()}"
        )
    na_index = next(
        atom.index
        for atom in modeller.topology.atoms()
        if atom.residue.name == "SOD" and atom.name == "SOD"
    )
    cl_index = next(
        atom.index
        for atom in modeller.topology.atoms()
        if atom.residue.name == "CLA" and atom.name == "CLA"
    )
    return modeller, force_field, na_index, cl_index


def _provenance(input_pdb: Path, input_traj: Path | None) -> dict:
    force_field_path = Path(app.forcefield.__file__).parent / "data" / FORCE_FIELD
    runner_path = Path(__file__).resolve()
    values = {
        "openmm_version": openmm.__version__,
        "python_version": sys.version.split()[0],
        "force_field": FORCE_FIELD,
        "force_field_path": str(force_field_path),
        "force_field_sha256": _sha256(force_field_path),
        "input_pdb": str(input_pdb.resolve()),
        "input_pdb_sha256": _sha256(input_pdb),
        "runner_path": str(runner_path),
        "runner_sha256": _sha256(runner_path),
        "cuda_precision": "mixed",
    }
    if input_traj is not None:
        values["input_traj"] = str(input_traj.resolve())
        values["input_traj_sha256"] = _sha256(input_traj)
    return values


def prepare(args) -> None:
    require_openmm()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"prepare output is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    modeller, force_field, na_index, cl_index = _load_model(
        args.input_pdb, args.input_traj
    )
    system = _create_system(force_field, modeller.topology)
    simulation = _simulation(
        modeller.topology,
        system,
        args.seed,
        args.device,
        args.timestep_fs,
        args.hardwall_nm,
        args.integrator,
        args.scf_tolerance,
    )
    simulation.context.setPositions(modeller.positions)
    metadata = {
        "stage": "prepare",
        "status": "running",
        "density": args.density,
        "na_index": na_index,
        "cl_index": cl_index,
        "physical_atoms": EXPECTED_PHYSICAL_ATOMS,
        "waters": EXPECTED_WATERS,
        "system_particles": system.getNumParticles(),
        "temperature_K": TEMPERATURE_K,
        "drude_temperature_K": DRUDE_TEMPERATURE_K,
        "drude_hardwall_nm": args.hardwall_nm,
        "integrator": args.integrator,
        "scf_minimization_tolerance_kJ_mol_nm": (
            args.scf_tolerance if args.integrator == "scf" else None
        ),
        "thermostat": (
            "periodic Maxwell-Boltzmann velocity refresh"
            if args.integrator == "scf"
            else args.integrator
        ),
        "scf_velocity_refresh_steps": (
            args.scf_refresh_steps if args.integrator == "scf" else None
        ),
        "scf_velocity_refresh_ps": (
            args.scf_refresh_steps * args.timestep_fs / 1000.0
            if args.integrator == "scf"
            else None
        ),
        "timestep_fs": args.timestep_fs,
        "nvt_steps": args.nvt_steps,
        "seed": args.seed,
        "device": args.device,
        **_provenance(args.input_pdb, args.input_traj),
    }
    _write_json(output_dir / "metadata.json", metadata)
    _, metadata["nvt_final"], _ = run_nvt_protocol(
        simulation,
        system,
        output_dir,
        steps=args.nvt_steps,
        log_interval=args.log_interval,
        temperature_k=TEMPERATURE_K,
        velocity_seed=args.seed,
        minimize_iterations=args.minimize_iterations,
        extra_reporters=[
            _temperature_reporter(
                output_dir / "nvt_temperatures.csv",
                args.log_interval,
                system,
                args.integrator,
                na_index,
                cl_index,
            )
        ],
        stepper=lambda steps: _run_steps(
            simulation,
            steps,
            args.integrator,
            args.scf_refresh_steps,
            args.seed,
        ),
    )
    metadata["status"] = "complete"
    _write_json(output_dir / "metadata.json", metadata)
    print(f"prepared {args.density} SWM4-NDP seed -> {output_dir}", flush=True)


def umbrella(args) -> None:
    require_openmm()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"umbrella output is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    state_file = args.state_file.resolve()
    modeller, force_field, na_index, cl_index = _load_model(args.input_pdb)
    system = _create_system(force_field, modeller.topology)
    _add_restraint(system, na_index, cl_index, args.center, args.kappa)
    simulation = _simulation(
        modeller.topology,
        system,
        args.seed,
        args.device,
        args.timestep_fs,
        args.hardwall_nm,
        args.integrator,
        args.scf_tolerance,
    )
    restored = _restore_state(simulation, state_file, restore_parameters=False)
    active_restraint = _validate_restraint_parameters(
        simulation, args.center, args.kappa
    )
    metadata = {
        "stage": "umbrella",
        "status": "running",
        "density": args.density,
        "center_A": args.center,
        "kappa_kJ_mol_A2": args.kappa,
        "state_file": str(state_file),
        "state_file_sha256": _sha256(state_file),
        "active_restraint_after_restore": active_restraint,
        "temperature_K": TEMPERATURE_K,
        "drude_temperature_K": DRUDE_TEMPERATURE_K,
        "drude_hardwall_nm": args.hardwall_nm,
        "integrator": args.integrator,
        "scf_minimization_tolerance_kJ_mol_nm": (
            args.scf_tolerance if args.integrator == "scf" else None
        ),
        "thermostat": (
            "periodic Maxwell-Boltzmann velocity refresh"
            if args.integrator == "scf"
            else args.integrator
        ),
        "scf_velocity_refresh_steps": (
            args.scf_refresh_steps if args.integrator == "scf" else None
        ),
        "scf_velocity_refresh_ps": (
            args.scf_refresh_steps * args.timestep_fs / 1000.0
            if args.integrator == "scf"
            else None
        ),
        "timestep_fs": args.timestep_fs,
        "equilibration_steps": args.equilibration_steps,
        "production_steps": args.production_steps,
        "production_time_ps": args.production_steps * args.timestep_fs / 1000.0,
        "sample_interval_steps": args.sample_interval,
        "trajectory_interval_steps": args.trajectory_interval,
        "log_interval_steps": args.log_interval,
        "context_time_seed_ps": restored.getTime().value_in_unit(unit.picosecond),
        "context_step_seed": int(restored.getStepCount()),
        "seed": args.seed,
        "device": args.device,
        **_provenance(args.input_pdb, None),
    }
    _write_json(output_dir / "metadata.json", metadata)
    (output_dir / "config.yaml").write_text(
        f"UMB_LOC_K: [{args.center}, {args.kappa}]\n"
        f"temperature_K: {TEMPERATURE_K}\n"
        f"time_step_fs: {args.timestep_fs}\n"
        f"drude_hardwall_nm: {args.hardwall_nm}\n"
        f"integrator: {args.integrator}\n"
        f"scf_minimization_tolerance_kJ_mol_nm: {args.scf_tolerance}\n"
        f"scf_velocity_refresh_steps: {args.scf_refresh_steps}\n"
        f"force_field: {FORCE_FIELD}\n"
    )
    final_state, metadata["final"] = run_umbrella_protocol(
        simulation,
        system,
        output_dir,
        atom1=na_index,
        atom2=cl_index,
        center_a=args.center,
        kappa=args.kappa,
        timestep_fs=args.timestep_fs,
        equilibration_steps=args.equilibration_steps,
        production_steps=args.production_steps,
        sample_interval=args.sample_interval,
        trajectory_interval=args.trajectory_interval,
        log_interval=args.log_interval,
        minimize_iterations=args.minimize_iterations,
        extra_reporters=lambda stage: [
            _temperature_reporter(
                output_dir / f"{stage}_temperatures.csv",
                args.log_interval,
                system,
                args.integrator,
                na_index,
                cl_index,
            )
        ],
        stepper=lambda stage, steps: _run_steps(
            simulation,
            steps,
            args.integrator,
            args.scf_refresh_steps,
            args.seed + (1_000_000 if stage == "production" else 0),
        ),
    )
    metadata["context_time_end_ps"] = final_state.getTime().value_in_unit(
        unit.picosecond
    )
    metadata["context_step_end"] = int(final_state.getStepCount())
    metadata["status"] = "complete"
    _write_json(output_dir / "metadata.json", metadata)
    print(f"completed {args.density} r={args.center:g} A -> {output_dir}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prep = subparsers.add_parser("prepare")
    prep.add_argument("--input-pdb", type=Path, required=True)
    prep.add_argument("--input-traj", type=Path, required=True)
    prep.add_argument("--density", choices=("normal", "elev"), required=True)
    prep.add_argument("--output-dir", type=Path, required=True)
    prep.add_argument("--nvt-steps", type=int, default=200_000)
    prep.add_argument("--timestep-fs", type=float, default=DEFAULT_TIMESTEP_FS)
    prep.add_argument("--hardwall-nm", type=float, default=DRUDE_HARDWALL_NM)
    prep.add_argument(
        "--integrator", choices=("langevin", "nose-hoover", "scf"), default="langevin"
    )
    prep.add_argument("--scf-tolerance", type=float, default=DEFAULT_SCF_TOLERANCE)
    prep.add_argument(
        "--scf-refresh-steps", type=int, default=DEFAULT_SCF_REFRESH_STEPS
    )
    prep.add_argument("--minimize-iterations", type=int, default=5_000)
    prep.add_argument("--log-interval", type=int, default=5_000)
    prep.add_argument("--seed", type=int, required=True)
    prep.add_argument("--device", default="0")
    prep.set_defaults(func=prepare)

    us = subparsers.add_parser("umbrella")
    us.add_argument("--input-pdb", type=Path, required=True)
    us.add_argument("--state-file", type=Path, required=True)
    us.add_argument("--density", choices=("normal", "elev"), required=True)
    us.add_argument("--output-dir", type=Path, required=True)
    us.add_argument("--center", type=float, required=True)
    us.add_argument("--kappa", type=float, default=20.0)
    us.add_argument("--timestep-fs", type=float, default=DEFAULT_TIMESTEP_FS)
    us.add_argument("--hardwall-nm", type=float, default=DRUDE_HARDWALL_NM)
    us.add_argument(
        "--integrator", choices=("langevin", "nose-hoover", "scf"), default="langevin"
    )
    us.add_argument("--scf-tolerance", type=float, default=DEFAULT_SCF_TOLERANCE)
    us.add_argument("--scf-refresh-steps", type=int, default=DEFAULT_SCF_REFRESH_STEPS)
    us.add_argument("--equilibration-steps", type=int, default=200_000)
    us.add_argument("--production-steps", type=int, default=1_000_000)
    us.add_argument("--minimize-iterations", type=int, default=0)
    us.add_argument("--sample-interval", type=int, default=10)
    us.add_argument("--trajectory-interval", type=int, default=2_000)
    us.add_argument("--log-interval", type=int, default=10_000)
    us.add_argument("--seed", type=int, required=True)
    us.add_argument("--device", default="0")
    us.set_defaults(func=umbrella)
    return parser.parse_args(argv)


def run(
    *,
    output_path: str,
    workers: int = 1,
    local: bool = True,
    stage: str = "umbrella",
    **options,
):
    """
    Run one source baseline stage through run-sim's callable contract.

    Options use the source argparse names with underscores (input_pdb,
    center, production_steps, ...). This runs a single OpenMM CUDA context,
    never schedules a ladder or downloads force-field parameter files.
    """
    require_openmm()
    if workers not in (0, 1):
        raise ValueError("Classical OpenMM stages require workers=0 or 1")
    argv = [stage, "--output-dir", str(Path(output_path) / "openmm")]
    for key, value in options.items():
        if value is not None:
            argv.extend(["--" + key.replace("_", "-"), str(value)])
    args = parse_args(argv)
    args.func(args)


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
