"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fairchem.applications.enzyme_catalysis.common.openmm_utils import (
    add_distance_restraint as _add_restraint,
)
from fairchem.applications.enzyme_catalysis.common.openmm_utils import (
    app,
    cuda_simulation,
    openmm,
    physical_positions,
    require_openmm,
    run_nvt_protocol,
    run_umbrella_protocol,
    unit,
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

FORCE_FIELD = "amoeba2018.xml"
TEMPERATURE_K = 300.0
TIMESTEP_FS = 1.0
THERMOSTAT_FREQUENCY_PER_PS = 1.0
NONBONDED_CUTOFF_NM = 1.2
EWALD_TOLERANCE = 1e-6
MUTUAL_INDUCED_TOLERANCE = 1e-6
MUTUAL_INDUCED_MAX_ITERATIONS = 200
EXPECTED_PHYSICAL_ATOMS = 2702
EXPECTED_WATERS = 900


def _load_model(input_pdb: Path, input_traj: Path | None = None):
    pdb, positions = physical_positions(input_pdb, input_traj, EXPECTED_PHYSICAL_ATOMS)
    residues = list(pdb.topology.residues())
    if len(residues) != EXPECTED_WATERS + 2:
        raise ValueError(f"expected 902 residues, found {len(residues)}")

    ion_specs = ((residues[0], "NA", "NA", "Na"), (residues[1], "Cl", "Cl", "Cl"))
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
        residue.name = "HOH"
        atoms[0].name = "O"
        atoms[1].name = "H1"
        atoms[2].name = "H2"

    force_field = app.ForceField(FORCE_FIELD)
    modeller = app.Modeller(pdb.topology, positions)
    if modeller.topology.getNumAtoms() != EXPECTED_PHYSICAL_ATOMS:
        raise ValueError("AMOEBA model unexpectedly changed the particle count")
    na_index = next(
        atom.index
        for atom in modeller.topology.atoms()
        if atom.residue.name == "NA" and atom.name == "NA"
    )
    cl_index = next(
        atom.index
        for atom in modeller.topology.atoms()
        if atom.residue.name == "Cl" and atom.name == "Cl"
    )
    return modeller, force_field, na_index, cl_index


def _create_system(force_field, topology):
    system = force_field.createSystem(
        topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=NONBONDED_CUTOFF_NM * unit.nanometer,
        constraints=None,
        rigidWater=False,
        removeCMMotion=True,
        ewaldErrorTolerance=EWALD_TOLERANCE,
        polarization="mutual",
        mutualInducedTargetEpsilon=MUTUAL_INDUCED_TOLERANCE,
        mutualInducedMaxIterations=MUTUAL_INDUCED_MAX_ITERATIONS,
    )
    if not any(
        isinstance(force, openmm.AmoebaMultipoleForce) for force in system.getForces()
    ):
        raise RuntimeError("AMOEBA multipole force was not created")
    return system


def _simulation(topology, system, device, timestep_fs, precision):
    integrator = openmm.NoseHooverIntegrator(
        TEMPERATURE_K * unit.kelvin,
        THERMOSTAT_FREQUENCY_PER_PS / unit.picosecond,
        timestep_fs * unit.femtosecond,
        3,
        3,
        7,
    )
    integrator.setConstraintTolerance(1e-6)
    return cuda_simulation(topology, system, integrator, device, precision)[0]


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
    }
    if input_traj is not None:
        values["input_traj"] = str(input_traj.resolve())
        values["input_traj_sha256"] = _sha256(input_traj)
    return values


def _method_metadata(args) -> dict:
    return {
        "temperature_K": TEMPERATURE_K,
        "integrator": "NoseHooverIntegrator",
        "thermostat_frequency_per_ps": THERMOSTAT_FREQUENCY_PER_PS,
        "timestep_fs": args.timestep_fs,
        "nonbonded_method": "PME",
        "nonbonded_cutoff_nm": NONBONDED_CUTOFF_NM,
        "ewald_error_tolerance": EWALD_TOLERANCE,
        "polarization": "mutual",
        "mutual_induced_target_epsilon": MUTUAL_INDUCED_TOLERANCE,
        "mutual_induced_max_iterations": MUTUAL_INDUCED_MAX_ITERATIONS,
        "water": "flexible AMOEBA2018",
        "cuda_precision": args.precision,
    }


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
        modeller.topology, system, args.device, args.timestep_fs, args.precision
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
        "nvt_steps": args.nvt_steps,
        "seed": args.seed,
        "device": args.device,
        **_method_metadata(args),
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
        minimize_tolerance_kj_mol_nm=1.0,
    )
    metadata["status"] = "complete"
    _write_json(output_dir / "metadata.json", metadata)
    print(f"prepared {args.density} AMOEBA2018 seed -> {output_dir}", flush=True)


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
        modeller.topology, system, args.device, args.timestep_fs, args.precision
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
        **_method_metadata(args),
        **_provenance(args.input_pdb, None),
    }
    _write_json(output_dir / "metadata.json", metadata)
    (output_dir / "config.yaml").write_text(
        f"UMB_LOC_K: [{args.center}, {args.kappa}]\n"
        f"temperature_K: {TEMPERATURE_K}\n"
        f"time_step_fs: {args.timestep_fs}\n"
        f"force_field: {FORCE_FIELD}\n"
        f"polarization: mutual\n"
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
        minimize_tolerance_kj_mol_nm=1.0,
    )
    metadata["context_time_end_ps"] = final_state.getTime().value_in_unit(
        unit.picosecond
    )
    metadata["context_step_end"] = int(final_state.getStepCount())
    metadata["status"] = "complete"
    _write_json(output_dir / "metadata.json", metadata)
    print(f"completed {args.density} r={args.center:g} A -> {output_dir}", flush=True)


def resume(args) -> None:
    require_openmm()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"resume output is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint.resolve()
    modeller, force_field, na_index, cl_index = _load_model(args.input_pdb)
    system = _create_system(force_field, modeller.topology)
    _add_restraint(system, na_index, cl_index, args.center, args.kappa)
    simulation = _simulation(
        modeller.topology, system, args.device, args.timestep_fs, args.precision
    )
    simulation.loadCheckpoint(str(checkpoint))
    active_restraint = _validate_restraint_parameters(
        simulation, args.center, args.kappa
    )
    start_state = simulation.context.getState()
    start_time_ps = start_state.getTime().value_in_unit(unit.picosecond)
    remaining_steps = round(
        (args.target_context_time_ps - start_time_ps) * 1000.0 / args.timestep_fs
    )
    if remaining_steps <= 0:
        raise ValueError(
            f"checkpoint time {start_time_ps} ps is not before target "
            f"{args.target_context_time_ps} ps"
        )
    production_offset_ps = start_time_ps - args.production_start_context_time_ps
    if production_offset_ps < 0:
        raise ValueError("checkpoint predates the requested production start")

    metadata = {
        "stage": "umbrella_resume",
        "status": "running",
        "density": args.density,
        "center_A": args.center,
        "kappa_kJ_mol_A2": args.kappa,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "active_restraint_after_checkpoint_load": active_restraint,
        "context_time_start_ps": start_time_ps,
        "context_step_start": int(start_state.getStepCount()),
        "target_context_time_ps": args.target_context_time_ps,
        "production_start_context_time_ps": args.production_start_context_time_ps,
        "production_time_offset_ps": production_offset_ps,
        "remaining_steps": remaining_steps,
        "sample_interval_steps": args.sample_interval,
        "trajectory_interval_steps": args.trajectory_interval,
        "log_interval_steps": args.log_interval,
        "device": args.device,
        **_method_metadata(args),
        **_provenance(args.input_pdb, None),
    }
    _write_json(output_dir / "metadata.json", metadata)
    (output_dir / "config.yaml").write_text(
        f"UMB_LOC_K: [{args.center}, {args.kappa}]\n"
        f"temperature_K: {TEMPERATURE_K}\n"
        f"time_step_fs: {args.timestep_fs}\n"
        f"force_field: {FORCE_FIELD}\n"
        f"polarization: mutual\n"
        f"checkpoint: {checkpoint}\n"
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
        equilibration_steps=0,
        production_steps=remaining_steps,
        sample_interval=args.sample_interval,
        trajectory_interval=args.trajectory_interval,
        log_interval=args.log_interval,
        time_offset_ps=production_offset_ps,
    )
    metadata["context_time_end_ps"] = final_state.getTime().value_in_unit(
        unit.picosecond
    )
    metadata["context_step_end"] = int(final_state.getStepCount())
    metadata["status"] = "complete"
    _write_json(output_dir / "metadata.json", metadata)
    print(
        f"resumed {args.density} r={args.center:g} A from "
        f"{start_time_ps:g} to {metadata['context_time_end_ps']:g} ps -> "
        f"{output_dir}",
        flush=True,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prep = subparsers.add_parser("prepare")
    prep.add_argument("--input-pdb", type=Path, required=True)
    prep.add_argument("--input-traj", type=Path, required=True)
    prep.add_argument("--density", choices=("normal", "elev"), required=True)
    prep.add_argument("--output-dir", type=Path, required=True)
    prep.add_argument("--nvt-steps", type=int, default=100_000)
    prep.add_argument("--timestep-fs", type=float, default=TIMESTEP_FS)
    prep.add_argument("--minimize-iterations", type=int, default=5_000)
    prep.add_argument("--log-interval", type=int, default=1_000)
    prep.add_argument("--precision", choices=("mixed", "double"), default="double")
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
    us.add_argument("--timestep-fs", type=float, default=TIMESTEP_FS)
    us.add_argument("--equilibration-steps", type=int, default=100_000)
    us.add_argument("--production-steps", type=int, default=500_000)
    us.add_argument("--minimize-iterations", type=int, default=0)
    us.add_argument("--sample-interval", type=int, default=5)
    us.add_argument("--trajectory-interval", type=int, default=1_000)
    us.add_argument("--log-interval", type=int, default=5_000)
    us.add_argument("--precision", choices=("mixed", "double"), default="double")
    us.add_argument("--seed", type=int, required=True)
    us.add_argument("--device", default="0")
    us.set_defaults(func=umbrella)

    continuation = subparsers.add_parser("resume")
    continuation.add_argument("--input-pdb", type=Path, required=True)
    continuation.add_argument("--checkpoint", type=Path, required=True)
    continuation.add_argument("--density", choices=("normal", "elev"), required=True)
    continuation.add_argument("--output-dir", type=Path, required=True)
    continuation.add_argument("--center", type=float, required=True)
    continuation.add_argument("--kappa", type=float, default=20.0)
    continuation.add_argument("--timestep-fs", type=float, default=TIMESTEP_FS)
    continuation.add_argument("--target-context-time-ps", type=float, required=True)
    continuation.add_argument(
        "--production-start-context-time-ps", type=float, required=True
    )
    continuation.add_argument("--sample-interval", type=int, default=5)
    continuation.add_argument("--trajectory-interval", type=int, default=1_000)
    continuation.add_argument("--log-interval", type=int, default=5_000)
    continuation.add_argument(
        "--precision", choices=("mixed", "double"), default="double"
    )
    continuation.add_argument("--device", default="0")
    continuation.set_defaults(func=resume)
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
