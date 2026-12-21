"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fairchem.applications.enzyme_catalysis.common.openmm_utils import (
    Vec3,
    XmlSerializer,
    add_distance_restraint,
    app,
    cuda_simulation,
    local_data_path,
    openmm,
    require_openmm,
    run_umbrella_protocol,
    unit,
    validate_distance_restraint,
)
from fairchem.applications.enzyme_catalysis.common.openmm_utils import (
    sha256 as _sha256,
)
from fairchem.applications.enzyme_catalysis.common.openmm_utils import (
    write_json as _write_json,
)

INPUT_PDB = Path("water_nacl/starting_structures/reference_water_nacl.pdb")
FORCE_FIELD = "amber14/tip3p.xml"
TEMPERATURE_K = 300.0
FRICTION_PER_PS = 1.0
TIMESTEP_FS = 2.0
NORMAL_EDGE_A = 30.0
ELEVATED_EDGE_A = 28.690647  # 900 waters at 1.14 g/cm^3


def _validate_topology(topology):
    atoms = list(topology.atoms())
    if len(atoms) != 2702:
        raise ValueError(f"expected 2702 atoms, found {len(atoms)}")
    if atoms[0].element.symbol != "Na" or atoms[1].element.symbol != "Cl":
        raise ValueError("the first two atoms must be Na and Cl")


def _load_pdb(path, target_edge_a=None):
    pdb = app.PDBFile(str(path))
    _validate_topology(pdb.topology)
    positions = pdb.positions
    if target_edge_a is not None:
        vectors = pdb.topology.getPeriodicBoxVectors()
        if vectors is None:
            raise ValueError("input PDB has no periodic box")
        old_edge_a = vectors[0][0].value_in_unit(unit.angstrom)
        scale = target_edge_a / old_edge_a
        positions = [p * scale for p in positions]
        edge_nm = target_edge_a / 10.0
        pdb.topology.setPeriodicBoxVectors(
            (
                Vec3(edge_nm, 0, 0),
                Vec3(0, edge_nm, 0),
                Vec3(0, 0, edge_nm),
            )
            * unit.nanometer
        )
    return pdb.topology, positions


def _load_ase_traj(topology_pdb, traj_path):
    try:
        from ase.io import read
    except ImportError as exc:
        raise RuntimeError(
            "reading --input-traj requires ASE in the active environment"
        ) from exc

    pdb = app.PDBFile(str(topology_pdb))
    _validate_topology(pdb.topology)
    atoms = read(str(traj_path), index=-1)
    if len(atoms) != 2702:
        raise ValueError(f"expected 2702 trajectory atoms, found {len(atoms)}")
    topology_symbols = [atom.element.symbol for atom in pdb.topology.atoms()]
    if atoms.get_chemical_symbols() != topology_symbols:
        raise ValueError("trajectory elements do not match the original PDB atom order")
    positions = [Vec3(*map(float, xyz)) for xyz in atoms.positions] * unit.angstrom
    cell = atoms.cell.array
    if not atoms.pbc.all() or abs(atoms.cell.volume) < 1e-8:
        raise ValueError("trajectory must contain a three-dimensional periodic cell")
    pdb.topology.setPeriodicBoxVectors(
        tuple(Vec3(*map(float, vector)) for vector in cell) * unit.angstrom
    )
    return pdb.topology, positions


def _create_system(topology):
    force_field = app.ForceField(FORCE_FIELD)
    return force_field.createSystem(
        topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=1.0 * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
        ewaldErrorTolerance=5e-4,
    )


def _simulation(topology, system, seed, device):
    integrator = openmm.LangevinMiddleIntegrator(
        TEMPERATURE_K * unit.kelvin,
        FRICTION_PER_PS / unit.picosecond,
        TIMESTEP_FS * unit.femtosecond,
    )
    integrator.setRandomNumberSeed(seed)
    return cuda_simulation(topology, system, integrator, device)


def _box_vectors_a(topology):
    vectors = topology.getPeriodicBoxVectors()
    return [list(vector.value_in_unit(unit.angstrom)) for vector in vectors]


def _write_final(simulation, output_dir, filename="final.pdb"):
    state = simulation.context.getState(
        getPositions=True,
        getVelocities=True,
        getParameters=True,
        enforcePeriodicBox=True,
    )
    simulation.topology.setPeriodicBoxVectors(state.getPeriodicBoxVectors())
    with (output_dir / filename).open("w") as handle:
        app.PDBFile.writeFile(simulation.topology, state.getPositions(), handle)
    (output_dir / "state.xml").write_text(XmlSerializer.serialize(state))
    simulation.saveCheckpoint(str(output_dir / "checkpoint.chk"))


def prepare(args):
    require_openmm()
    if args.input_pdb is None:
        args.input_pdb = local_data_path(INPUT_PDB)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.input_traj is None:
        edge_a = NORMAL_EDGE_A if args.density == "normal" else ELEVATED_EDGE_A
        topology, positions = _load_pdb(args.input_pdb, edge_a)
    else:
        topology, positions = _load_ase_traj(args.input_pdb, args.input_traj)
        edge_a = None
    system = _create_system(topology)
    simulation, platform = _simulation(topology, system, args.seed, args.device)
    simulation.context.setPositions(positions)

    metadata = {
        "stage": "prepare",
        "status": "running",
        "density": args.density,
        "box_edge_A": edge_a,
        "box_vectors_A": _box_vectors_a(topology),
        "temperature_K": TEMPERATURE_K,
        "timestep_fs": TIMESTEP_FS,
        "equilibration_steps": args.steps,
        "force_field": FORCE_FIELD,
        "platform": platform,
        "device": args.device,
        "seed": args.seed,
        "input_pdb": str(args.input_pdb),
        "input_traj": str(args.input_traj) if args.input_traj else None,
    }
    _write_json(output_dir / "metadata.json", metadata)

    simulation.minimizeEnergy(
        tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer,
        maxIterations=args.minimize_iterations,
    )
    simulation.context.setVelocitiesToTemperature(
        TEMPERATURE_K * unit.kelvin, args.seed
    )
    simulation.reporters.append(
        app.StateDataReporter(
            str(output_dir / "equilibration.csv"),
            args.log_interval,
            step=True,
            time=True,
            potentialEnergy=True,
            kineticEnergy=True,
            temperature=True,
            volume=True,
            density=True,
            speed=True,
            separator=",",
        )
    )
    simulation.reporters.append(
        app.CheckpointReporter(str(output_dir / "checkpoint.chk"), args.log_interval)
    )
    simulation.step(args.steps)
    _write_final(simulation, output_dir, "seed.pdb")
    metadata["status"] = "complete"
    _write_json(output_dir / "metadata.json", metadata)
    print(f"prepared {args.density} seed -> {output_dir / 'seed.pdb'}", flush=True)


def umbrella(args):
    require_openmm()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    topology, positions = _load_pdb(args.input_pdb)
    system = _create_system(topology)

    add_distance_restraint(system, 0, 1, args.center, args.kappa)

    simulation, platform = _simulation(topology, system, args.seed, args.device)
    simulation.context.setPositions(positions)
    metadata = {
        "stage": "umbrella",
        "status": "running",
        "center_A": args.center,
        "kappa_kJ_mol_A2": args.kappa,
        "temperature_K": TEMPERATURE_K,
        "timestep_fs": TIMESTEP_FS,
        "equilibration_steps": args.equilibration_steps,
        "production_steps": args.production_steps,
        "sample_interval_steps": args.sample_interval,
        "trajectory_interval_steps": args.trajectory_interval,
        "force_field": FORCE_FIELD,
        "platform": platform,
        "device": args.device,
        "seed": args.seed,
        "input_pdb": str(args.input_pdb),
    }
    _write_json(output_dir / "metadata.json", metadata)
    (output_dir / "config.yaml").write_text(
        f"UMB_LOC_K: [{args.center}, {args.kappa}]\n"
        f"temperature_K: {TEMPERATURE_K}\n"
        f"time_step_fs: {TIMESTEP_FS}\n"
        f"force_field: {FORCE_FIELD}\n"
    )

    _, metadata["final"] = run_umbrella_protocol(
        simulation,
        system,
        output_dir,
        atom1=0,
        atom2=1,
        center_a=args.center,
        kappa=args.kappa,
        timestep_fs=TIMESTEP_FS,
        equilibration_steps=args.equilibration_steps,
        production_steps=args.production_steps,
        sample_interval=args.sample_interval,
        trajectory_interval=args.trajectory_interval,
        log_interval=args.log_interval,
        minimize_iterations=args.minimize_iterations,
        initialize_temperature_k=TEMPERATURE_K,
        velocity_seed=args.seed,
    )
    metadata["status"] = "complete"
    _write_json(output_dir / "metadata.json", metadata)
    print(f"completed r={args.center:g} A -> {output_dir}", flush=True)


def resume(args):
    require_openmm()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"resume output is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint.resolve()
    topology, _ = _load_pdb(args.input_pdb)
    system = _create_system(topology)

    add_distance_restraint(system, 0, 1, args.center, args.kappa)

    simulation, platform = _simulation(topology, system, args.seed, args.device)
    simulation.loadCheckpoint(str(checkpoint))
    active_restraint = validate_distance_restraint(simulation, args.center, args.kappa)
    start_state = simulation.context.getState()
    start_time_ps = start_state.getTime().value_in_unit(unit.picosecond)
    remaining_steps = round(
        (args.target_context_time_ps - start_time_ps) * 1000.0 / TIMESTEP_FS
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
        "center_A": args.center,
        "kappa_kJ_mol_A2": args.kappa,
        "temperature_K": TEMPERATURE_K,
        "timestep_fs": TIMESTEP_FS,
        "force_field": FORCE_FIELD,
        "platform": platform,
        "device": args.device,
        "seed": args.seed,
        "input_pdb": str(args.input_pdb.resolve()),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "context_time_start_ps": start_time_ps,
        "context_step_start": int(start_state.getStepCount()),
        "production_start_context_time_ps": args.production_start_context_time_ps,
        "production_time_offset_ps": production_offset_ps,
        "target_context_time_ps": args.target_context_time_ps,
        "remaining_steps": remaining_steps,
        "sample_interval_steps": args.sample_interval,
        "trajectory_interval_steps": args.trajectory_interval,
        "log_interval_steps": args.log_interval,
        "active_restraint": active_restraint,
    }
    _write_json(output_dir / "metadata.json", metadata)
    (output_dir / "config.yaml").write_text(
        f"UMB_LOC_K: [{args.center}, {args.kappa}]\n"
        f"temperature_K: {TEMPERATURE_K}\n"
        f"time_step_fs: {TIMESTEP_FS}\n"
        f"force_field: {FORCE_FIELD}\n"
        f"checkpoint: {checkpoint}\n"
    )

    final_state, metadata["final"] = run_umbrella_protocol(
        simulation,
        system,
        output_dir,
        atom1=0,
        atom2=1,
        center_a=args.center,
        kappa=args.kappa,
        timestep_fs=TIMESTEP_FS,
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
        f"resumed r={args.center:g} A from {start_time_ps:g} to "
        f"{metadata['context_time_end_ps']:g} ps -> {output_dir}",
        flush=True,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prep = subparsers.add_parser(
        "prepare", help="minimize and equilibrate a density seed"
    )
    prep.add_argument("--density", choices=("normal", "elev"), required=True)
    prep.add_argument("--input-pdb", type=Path, default=None)
    prep.add_argument(
        "--input-traj",
        type=Path,
        default=None,
        help="last frame supplies positions/cell",
    )
    prep.add_argument("--output-dir", type=Path, required=True)
    prep.add_argument("--steps", type=int, default=50_000, help="100 ps at 2 fs")
    prep.add_argument("--minimize-iterations", type=int, default=5_000)
    prep.add_argument("--log-interval", type=int, default=1_000)
    prep.add_argument("--seed", type=int, default=20260811)
    prep.add_argument("--device", default="0")
    prep.set_defaults(func=prepare)

    us = subparsers.add_parser("umbrella", help="run one restrained production window")
    us.add_argument("--input-pdb", type=Path, required=True)
    us.add_argument("--output-dir", type=Path, required=True)
    us.add_argument("--center", type=float, required=True, help="Angstrom")
    us.add_argument("--kappa", type=float, default=20.0, help="kJ/mol/A^2")
    us.add_argument("--equilibration-steps", type=int, default=50_000)
    us.add_argument("--production-steps", type=int, default=500_000)
    us.add_argument("--minimize-iterations", type=int, default=1_000)
    us.add_argument("--sample-interval", type=int, default=10)
    us.add_argument("--trajectory-interval", type=int, default=500)
    us.add_argument("--log-interval", type=int, default=5_000)
    us.add_argument("--seed", type=int, default=20260811)
    us.add_argument("--device", default="0")
    us.set_defaults(func=umbrella)

    continuation = subparsers.add_parser(
        "resume", help="continue one restrained window from a checkpoint"
    )
    continuation.add_argument("--input-pdb", type=Path, required=True)
    continuation.add_argument("--checkpoint", type=Path, required=True)
    continuation.add_argument("--output-dir", type=Path, required=True)
    continuation.add_argument("--center", type=float, required=True)
    continuation.add_argument("--kappa", type=float, default=20.0)
    continuation.add_argument("--target-context-time-ps", type=float, required=True)
    continuation.add_argument(
        "--production-start-context-time-ps", type=float, required=True
    )
    continuation.add_argument("--sample-interval", type=int, default=10)
    continuation.add_argument("--trajectory-interval", type=int, default=500)
    continuation.add_argument("--log-interval", type=int, default=5_000)
    continuation.add_argument("--seed", type=int, required=True)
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


def main():
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
