"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fairchem.applications.enzyme_catalysis.common.openmm_utils import (
    DualTemperatureReporter,
    app,
    create_pme_system,
    cuda_simulation,
    openmm,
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
    save_state as _save_state,
)
from fairchem.applications.enzyme_catalysis.common.openmm_utils import (
    sha256 as _sha256,
)
from fairchem.applications.enzyme_catalysis.common.openmm_utils import (
    state_data_reporter as _state_reporter,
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
TIMESTEP_FS = 0.5
FRICTION_PER_PS = 5.0
DRUDE_FRICTION_PER_PS = 20.0
DRUDE_HARDWALL_NM = 0.02

HEXANE_H_NAMES = (
    "H11",
    "H12",
    "H13",
    "H21",
    "H22",
    "H31",
    "H32",
    "H41",
    "H42",
    "H51",
    "H52",
    "H61",
    "H62",
    "H63",
)
HEXANE_H_BY_CARBON = {
    1: ("H11", "H12", "H13"),
    2: ("H21", "H22"),
    3: ("H31", "H32"),
    4: ("H41", "H42"),
    5: ("H51", "H52"),
    6: ("H61", "H62", "H63"),
}


def _load_model(input_pdb):
    pdb = app.PDBFile(str(input_pdb))
    residues = list(pdb.topology.residues())
    if len(residues) < 3:
        raise ValueError("expected Na, Cl, and at least one hexane residue")

    ion_specs = ((residues[0], "SOD", "SOD", "Na"), (residues[1], "CLA", "CLA", "Cl"))
    for residue, residue_name, atom_name, element in ion_specs:
        atoms = list(residue.atoms())
        if len(atoms) != 1 or atoms[0].element.symbol != element:
            raise ValueError("the first two residues must be monatomic Na and Cl")
        residue.name = residue_name
        atoms[0].name = atom_name

    for residue in residues[2:]:
        atoms = list(residue.atoms())
        if len(atoms) != 20:
            raise ValueError(f"expected 20 atoms in hexane residue {residue.index}")
        if [atom.element.symbol for atom in atoms[:6]] != ["C"] * 6:
            raise ValueError(
                f"hexane residue {residue.index} does not start with C1-C6"
            )
        residue.name = "HEXA"
        for atom, name in zip(atoms[6:], HEXANE_H_NAMES):
            atom.name = name
        by_name = {atom.name: atom for atom in atoms}
        for carbon in range(1, 6):
            pdb.topology.addBond(by_name[f"C{carbon}"], by_name[f"C{carbon + 1}"])
        for carbon, hydrogen_names in HEXANE_H_BY_CARBON.items():
            for name in hydrogen_names:
                pdb.topology.addBond(by_name[f"C{carbon}"], by_name[name])

    force_field = app.ForceField(FORCE_FIELD)
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.addExtraParticles(force_field)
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


def _create_system(force_field, topology, pressure_bar=None, seed=0):
    system = create_pme_system(force_field, topology, cutoff_nm=1.2, switch_nm=1.0)
    if pressure_bar is not None:
        barostat = openmm.MonteCarloBarostat(
            pressure_bar * unit.bar, TEMPERATURE_K * unit.kelvin, 25
        )
        barostat.setRandomNumberSeed(seed)
        system.addForce(barostat)
    return system


def _simulation(topology, system, seed, device):
    integrator = openmm.DrudeLangevinIntegrator(
        TEMPERATURE_K * unit.kelvin,
        FRICTION_PER_PS / unit.picosecond,
        DRUDE_TEMPERATURE_K * unit.kelvin,
        DRUDE_FRICTION_PER_PS / unit.picosecond,
        TIMESTEP_FS * unit.femtosecond,
    )
    integrator.setRandomNumberSeed(seed)
    integrator.setMaxDrudeDistance(DRUDE_HARDWALL_NM * unit.nanometer)
    integrator.setConstraintTolerance(1e-6)
    return cuda_simulation(topology, system, integrator, device)[0]


def _provenance(input_pdb):
    force_field_path = Path(app.forcefield.__file__).parent / "data" / FORCE_FIELD
    runner_path = Path(__file__).resolve()
    return {
        "openmm_version": openmm.__version__,
        "python_version": sys.version.split()[0],
        "force_field": FORCE_FIELD,
        "force_field_path": str(force_field_path),
        "force_field_sha256": _sha256(force_field_path),
        "input_pdb_sha256": _sha256(input_pdb),
        "runner_path": str(runner_path),
        "runner_sha256": _sha256(runner_path),
        "cuda_precision": "mixed",
    }


def equilibrate(args):
    require_openmm()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    modeller, force_field, na_index, cl_index = _load_model(args.input_pdb)
    system = _create_system(force_field, modeller.topology)
    simulation = _simulation(modeller.topology, system, args.seed, args.device)
    simulation.context.setPositions(modeller.positions)
    metadata = {
        "stage": "equilibrate",
        "status": "running",
        "force_field": FORCE_FIELD,
        "input_pdb": str(args.input_pdb.resolve()),
        "physical_atoms": app.PDBFile(str(args.input_pdb)).topology.getNumAtoms(),
        "system_particles": system.getNumParticles(),
        "hexane_molecules": app.PDBFile(str(args.input_pdb)).topology.getNumResidues()
        - 2,
        "na_index": na_index,
        "cl_index": cl_index,
        "temperature_K": TEMPERATURE_K,
        "drude_temperature_K": DRUDE_TEMPERATURE_K,
        "timestep_fs": TIMESTEP_FS,
        "nvt_steps": args.nvt_steps,
        "npt_steps": args.npt_steps,
        "pressure_bar": args.pressure_bar,
        "seed": args.seed,
        "device": args.device,
        **_provenance(args.input_pdb),
    }
    _write_json(output_dir / "metadata.json", metadata)

    nvt_state, metadata["nvt_final"], _ = run_nvt_protocol(
        simulation,
        system,
        output_dir,
        steps=args.nvt_steps,
        log_interval=args.log_interval,
        temperature_k=TEMPERATURE_K,
        velocity_seed=args.seed,
        minimize_iterations=args.minimize_iterations,
        extra_reporters=[
            DualTemperatureReporter(
                output_dir / "nvt_temperatures.csv", args.log_interval
            )
        ],
    )

    if args.npt_steps:
        npt_system = _create_system(
            force_field, modeller.topology, args.pressure_bar, args.seed + 1
        )
        npt_simulation = _simulation(
            modeller.topology, npt_system, args.seed + 1, args.device
        )
        npt_simulation.context.setPeriodicBoxVectors(*nvt_state.getPeriodicBoxVectors())
        npt_simulation.context.setPositions(nvt_state.getPositions())
        npt_simulation.context.setVelocities(nvt_state.getVelocities())
        npt_simulation.reporters.extend(
            [
                _state_reporter(output_dir / "npt.csv", args.log_interval),
                DualTemperatureReporter(
                    output_dir / "npt_temperatures.csv", args.log_interval
                ),
                app.CheckpointReporter(
                    str(output_dir / "npt_running.chk"), args.log_interval
                ),
            ]
        )
        npt_simulation.step(args.npt_steps)
        _, metadata["npt_final"] = _save_state(
            npt_simulation, npt_system, output_dir, "npt"
        )
    metadata["status"] = "complete"
    _write_json(output_dir / "metadata.json", metadata)
    print(f"completed equilibration -> {output_dir}", flush=True)


def umbrella(args):
    require_openmm()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"umbrella output is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    state_file = args.state_file.resolve()
    modeller, force_field, na_index, cl_index = _load_model(args.input_pdb)
    system = _create_system(force_field, modeller.topology)
    _add_restraint(system, na_index, cl_index, args.center, args.kappa)
    simulation = _simulation(modeller.topology, system, args.seed, args.device)
    # The seed may come from a differently centered umbrella.  Positions,
    # velocities, time, and box are transferable, but its global r0/k values
    # must not overwrite the new restraint added above.
    restored_state = _restore_state(simulation, state_file, restore_parameters=False)
    active_restraint = _validate_restraint_parameters(
        simulation, args.center, args.kappa
    )
    metadata = {
        "stage": "umbrella",
        "status": "running",
        "input_pdb": str(args.input_pdb.resolve()),
        "state_file": str(state_file),
        "state_file_sha256": _sha256(state_file),
        "seed_label": args.seed_label,
        "center_A": args.center,
        "kappa_kJ_mol_A2": args.kappa,
        "temperature_K": TEMPERATURE_K,
        "drude_temperature_K": DRUDE_TEMPERATURE_K,
        "timestep_fs": TIMESTEP_FS,
        "equilibration_steps": args.equilibration_steps,
        "production_steps": args.production_steps,
        "production_time_start_ps": 0.0,
        "production_time_end_ps": args.production_steps * TIMESTEP_FS / 1000.0,
        "sample_interval_steps": args.sample_interval,
        "trajectory_interval_steps": args.trajectory_interval,
        "log_interval_steps": args.log_interval,
        "context_time_seed_ps": restored_state.getTime().value_in_unit(unit.picosecond),
        "context_step_seed": int(restored_state.getStepCount()),
        "seed": args.seed,
        "device": args.device,
        "active_restraint_after_restore": active_restraint,
        **_provenance(args.input_pdb),
    }
    parent_metadata = state_file.parent / "metadata.json"
    if parent_metadata.exists():
        metadata["state_metadata"] = str(parent_metadata)
        metadata["state_metadata_sha256"] = _sha256(parent_metadata)
    _write_json(output_dir / "metadata.json", metadata)
    (output_dir / "config.yaml").write_text(
        f"UMB_LOC_K: [{args.center}, {args.kappa}]\n"
        f"temperature_K: {TEMPERATURE_K}\n"
        f"time_step_fs: {TIMESTEP_FS}\nforce_field: {FORCE_FIELD}\n"
        f"seed_label: {args.seed_label}\n"
        f"state_file: {state_file}\n"
    )

    final_state, metadata["final"] = run_umbrella_protocol(
        simulation,
        system,
        output_dir,
        atom1=na_index,
        atom2=cl_index,
        center_a=args.center,
        kappa=args.kappa,
        timestep_fs=TIMESTEP_FS,
        equilibration_steps=args.equilibration_steps,
        production_steps=args.production_steps,
        sample_interval=args.sample_interval,
        trajectory_interval=args.trajectory_interval,
        log_interval=args.log_interval,
        minimize_iterations=args.minimize_iterations,
        extra_reporters=lambda stage: [
            DualTemperatureReporter(
                output_dir / f"{stage}_temperatures.csv", args.log_interval
            )
        ],
    )
    metadata["context_time_end_ps"] = final_state.getTime().value_in_unit(
        unit.picosecond
    )
    metadata["context_step_end"] = int(final_state.getStepCount())
    metadata["status"] = "complete"
    _write_json(output_dir / "metadata.json", metadata)
    print(f"completed r={args.center:g} A -> {output_dir}", flush=True)


def continue_umbrella(args):
    """
    Continue one completed umbrella into a new immutable segment directory.
    """
    require_openmm()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"continuation output is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    parent_state = args.parent_state.resolve()
    parent_metadata_path = (
        args.parent_metadata.resolve()
        if args.parent_metadata is not None
        else parent_state.parent / "metadata.json"
    )
    parent_metadata = json.loads(parent_metadata_path.read_text())
    if parent_metadata.get("status") != "complete":
        raise ValueError(f"parent is not complete: {parent_metadata_path}")
    if abs(float(parent_metadata["center_A"]) - args.center) > 1e-8:
        raise ValueError("continuation center does not match parent metadata")
    if abs(float(parent_metadata["kappa_kJ_mol_A2"]) - args.kappa) > 1e-8:
        raise ValueError("continuation kappa does not match parent metadata")

    if "production_time_end_ps" in parent_metadata:
        production_start_ps = float(parent_metadata["production_time_end_ps"])
    else:
        production_start_ps = (
            float(parent_metadata["production_steps"])
            * float(parent_metadata["timestep_fs"])
            / 1000.0
        )
    production_duration_ps = args.production_steps * TIMESTEP_FS / 1000.0

    modeller, force_field, na_index, cl_index = _load_model(args.input_pdb)
    system = _create_system(force_field, modeller.topology)
    _add_restraint(system, na_index, cl_index, args.center, args.kappa)
    simulation = _simulation(modeller.topology, system, args.seed, args.device)
    restored_state = _restore_state(simulation, parent_state)
    active_restraint = _validate_restraint_parameters(
        simulation, args.center, args.kappa
    )
    start_context_time_ps = restored_state.getTime().value_in_unit(unit.picosecond)
    start_context_step = int(restored_state.getStepCount())

    metadata = {
        "stage": "umbrella_continuation",
        "status": "running",
        "segment_index": args.segment_index,
        "input_pdb": str(args.input_pdb.resolve()),
        "parent_state": str(parent_state),
        "parent_state_sha256": _sha256(parent_state),
        "parent_metadata": str(parent_metadata_path),
        "parent_metadata_sha256": _sha256(parent_metadata_path),
        "center_A": args.center,
        "kappa_kJ_mol_A2": args.kappa,
        "temperature_K": TEMPERATURE_K,
        "drude_temperature_K": DRUDE_TEMPERATURE_K,
        "timestep_fs": TIMESTEP_FS,
        "production_steps": args.production_steps,
        "production_time_start_ps": production_start_ps,
        "production_time_end_ps": production_start_ps + production_duration_ps,
        "context_time_start_ps": start_context_time_ps,
        "context_step_start": start_context_step,
        "sample_interval_steps": args.sample_interval,
        "trajectory_interval_steps": args.trajectory_interval,
        "log_interval_steps": args.log_interval,
        "seed": args.seed,
        "device": args.device,
        "active_restraint_after_restore": active_restraint,
        **_provenance(args.input_pdb),
    }
    _write_json(output_dir / "metadata.json", metadata)
    (output_dir / "config.yaml").write_text(
        f"UMB_LOC_K: [{args.center}, {args.kappa}]\n"
        f"temperature_K: {TEMPERATURE_K}\n"
        f"time_step_fs: {TIMESTEP_FS}\n"
        f"force_field: {FORCE_FIELD}\n"
        f"segment_index: {args.segment_index}\n"
        f"parent_state: {parent_state}\n"
    )

    final_state, metadata["final"] = run_umbrella_protocol(
        simulation,
        system,
        output_dir,
        atom1=na_index,
        atom2=cl_index,
        center_a=args.center,
        kappa=args.kappa,
        timestep_fs=TIMESTEP_FS,
        equilibration_steps=0,
        production_steps=args.production_steps,
        sample_interval=args.sample_interval,
        trajectory_interval=args.trajectory_interval,
        log_interval=args.log_interval,
        time_offset_ps=production_start_ps,
        extra_reporters=lambda stage: [
            DualTemperatureReporter(
                output_dir / f"{stage}_temperatures.csv", args.log_interval
            )
        ],
    )
    metadata["context_time_end_ps"] = final_state.getTime().value_in_unit(
        unit.picosecond
    )
    metadata["context_step_end"] = int(final_state.getStepCount())
    metadata["status"] = "complete"
    _write_json(output_dir / "metadata.json", metadata)
    print(
        f"continued r={args.center:g} A to {metadata['production_time_end_ps']:g} ps"
        f" -> {output_dir}",
        flush=True,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    eq = subparsers.add_parser("equilibrate")
    eq.add_argument("--input-pdb", type=Path, required=True)
    eq.add_argument("--output-dir", type=Path, required=True)
    eq.add_argument("--nvt-steps", type=int, default=200_000)
    eq.add_argument("--npt-steps", type=int, default=1_000_000)
    eq.add_argument("--pressure-bar", type=float, default=1.0)
    eq.add_argument("--minimize-iterations", type=int, default=5_000)
    eq.add_argument("--log-interval", type=int, default=5_000)
    eq.add_argument("--seed", type=int, default=20260811)
    eq.add_argument("--device", default="0")
    eq.set_defaults(func=equilibrate)

    us = subparsers.add_parser("umbrella")
    us.add_argument("--input-pdb", type=Path, required=True)
    us.add_argument("--state-file", type=Path, required=True)
    us.add_argument("--output-dir", type=Path, required=True)
    us.add_argument("--center", type=float, required=True)
    us.add_argument("--kappa", type=float, required=True)
    us.add_argument("--equilibration-steps", type=int, default=50_000)
    us.add_argument("--production-steps", type=int, default=150_000)
    us.add_argument("--minimize-iterations", type=int, default=1_000)
    us.add_argument("--sample-interval", type=int, default=10)
    us.add_argument("--trajectory-interval", type=int, default=1_000)
    us.add_argument("--log-interval", type=int, default=10_000)
    us.add_argument("--seed", type=int, default=20260811)
    us.add_argument("--seed-label", default="unspecified")
    us.add_argument("--device", default="0")
    us.set_defaults(func=umbrella)

    continuation = subparsers.add_parser("continue-umbrella")
    continuation.add_argument("--input-pdb", type=Path, required=True)
    continuation.add_argument("--parent-state", type=Path, required=True)
    continuation.add_argument("--parent-metadata", type=Path, default=None)
    continuation.add_argument("--output-dir", type=Path, required=True)
    continuation.add_argument("--center", type=float, required=True)
    continuation.add_argument("--kappa", type=float, required=True)
    continuation.add_argument("--segment-index", type=int, required=True)
    continuation.add_argument("--production-steps", type=int, default=150_000)
    continuation.add_argument("--sample-interval", type=int, default=10)
    continuation.add_argument("--trajectory-interval", type=int, default=1_000)
    continuation.add_argument("--log-interval", type=int, default=10_000)
    continuation.add_argument("--seed", type=int, required=True)
    continuation.add_argument("--device", default="0")
    continuation.set_defaults(func=continue_umbrella)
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


def main():
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
