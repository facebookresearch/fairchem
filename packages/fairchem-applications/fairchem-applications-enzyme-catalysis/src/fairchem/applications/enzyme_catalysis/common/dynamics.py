"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import functools
import json
import re
import time
from pathlib import Path

import numpy as np
from ase import units
from ase.io import Trajectory, iread
from ase.md import MDLogger
from ase.optimize import LBFGS
from fairchem.applications.enzyme_catalysis.common.atom_mapper import (
    AtomMapper,
    read_structure,
    write_structure,
)
from omegaconf import OmegaConf

_PLUMED_ATOM_LIST_RE = re.compile(r"\b(ATOMS?|GROUP[AB]?)\s*=\s*([^\s]+)")
_MOLINFO_STRUCTURE_RE = re.compile(r"\bSTRUCTURE\s*=\s*(\S+)")


def _build_predictor(
    model_name,
    workers,
    settings,
    task_name,
    device="cuda",
    gp_config=None,
    workers_per_node=None,
):
    """
    Load through core's name-or-path resolver; never copy model implementations.
    """
    from fairchem.core import FAIRChemCalculator
    from fairchem.core.calculate import pretrained_mlip
    from fairchem.core.common.gp_utils import GraphParallelConfig

    if workers_per_node is not None:
        # Core owns worker placement; this old application option cannot change it.
        raise ValueError(
            "workers_per_node is not supported by this core API; configure worker "
            "placement through the compatible core launcher instead"
        )
    config = None
    if gp_config is not None:
        native = (
            OmegaConf.to_container(gp_config, resolve=True)
            if OmegaConf.is_config(gp_config)
            else dict(gp_config)
        )
        config = GraphParallelConfig(**native)
    predictor = pretrained_mlip.get_predict_unit(
        model_name,
        inference_settings=settings or "multigpu",
        device=device,
        workers=workers or 1,
        gp_config=config,
    )
    return FAIRChemCalculator(predict_unit=predictor, task_name=task_name)


def _write_traj_with_metadata(trajectory, dyn, system):
    system.info.update(md_step=dyn.get_number_of_steps(), wall_time=time.time())
    trajectory.write(system)


def _translate_plumed_atoms(line, serial_to_reduced):
    def replace(match):
        translated = []
        for token in match.group(2).split(","):
            if token.isdecimal():
                serials = [int(token)]
            elif interval := re.fullmatch(r"(\d+)-(\d+)(?::(\d+))?", token):
                first, last = int(interval[1]), int(interval[2])
                stride = int(interval[3] or 1)
                if stride <= 0 or last < first:
                    raise ValueError(f"Invalid PLUMED atom range {token}")
                serials = range(first, last + 1, stride)
            elif token and token[0].isdigit():
                raise ValueError(f"Unsupported PLUMED atom specification {token}")
            else:
                translated.append(token)  # named atom groups/virtual atoms
                continue
            translated.extend(str(serial_to_reduced[s] + 1) for s in serials)
        return f"{match.group(1)}={','.join(translated)}"

    return _PLUMED_ATOM_LIST_RE.sub(replace, line)


def _resolve_plumed_setup(plumed, output_path, is_resuming=False):
    """
    Resolve local paths, serial atom lists and output/restart directives.
    """
    if not isinstance(plumed, functools.partial):
        raise TypeError("plumed must be a Hydra _partial_ calculator factory")
    output_path = Path(output_path).resolve()
    native = {
        k: OmegaConf.to_container(v, resolve=True) if OmegaConf.is_config(v) else v
        for k, v in plumed.keywords.items()
    }
    lines = [line.replace("OUTPUT_DIR", str(output_path)) for line in native["input"]]
    mapper = None
    for line in lines:
        if "MOLINFO" in line and (match := _MOLINFO_STRUCTURE_RE.search(line)):
            mapper = AtomMapper(match.group(1))
            break
    if mapper is not None:
        lines = [
            _translate_plumed_atoms(line, mapper.serial_to_reduced) for line in lines
        ]
    if is_resuming:
        if not any(line.strip() == "RESTART" for line in lines):
            lines.insert(0, "RESTART")
        resume_files = {
            Path(value).resolve()
            for line in lines
            for value in re.findall(r"\bSTATE_[WR]FILE=([^\s]+)", line)
        }
        for index, line in enumerate(lines):
            if not re.search(r"(?<!\w)OPES_", line) or "STATE_RFILE=" in line:
                continue
            match = re.search(r"\bSTATE_WFILE=([^\s]+)", line)
            # Explicit relative paths follow PLUMED's current working directory.
            state = (
                Path(match.group(1)).resolve() if match else Path(output_path) / "STATE"
            )
            if not state.exists():
                continue
            contents = None
            with state.open() as handle:
                for state_line in handle:
                    if state_line.startswith("#! FIELDS time"):
                        contents = [state_line]
                    elif contents is not None:
                        contents.append(state_line)
            if contents is None:
                raise ValueError(
                    f"Existing OPES state {state.name} has no restart block"
                )
            resume = Path(output_path) / f"RESUME_{state.name}"
            suffix = 1
            while resume in resume_files:
                resume = Path(output_path) / f"RESUME_{suffix}_{state.name}"
                suffix += 1
            resume_files.add(resume)
            resume.write_text("".join(contents))
            lines[index] = line + f" STATE_RFILE={resume}"
    native["input"] = lines
    return functools.partial(plumed.func, *plumed.args, **native)


class PlumedMDLogger(MDLogger):
    """
    Accept scalar or shape-(1,) energies returned by ASE's PLUMED wrapper.
    """

    def __call__(self):
        epot = float(np.asarray(self.atoms.get_potential_energy()).item())
        ekin = self.atoms.get_kinetic_energy()
        if self.peratom:
            n = self.atoms.get_global_number_of_atoms()
            epot, ekin = epot / n, ekin / n
        values = (
            (self.dyn.get_time() / (1000 * units.fs),) if self.dyn is not None else ()
        )
        values += (epot + ekin, epot, ekin, self.atoms.get_temperature())
        if self.stress:
            values += tuple(self.atoms.get_stress(include_ideal_gas=True) / units.GPa)
        self.logfile.write(self.fmt % values)
        self.logfile.flush()


def _record_run(output, system, model_name, task_name, settings):
    """
    Record scientific state without credentials, remote URLs or machine metadata.
    """
    from importlib.metadata import version

    payload = {
        "model": model_name,
        "task": task_name,
        "fairchem_core": version("fairchem-core"),
        "ase": version("ase"),
        "natoms": len(system),
        "cell_A": system.cell.tolist(),
        "pbc": system.pbc.tolist(),
        "charge": system.info["charge"],
        "spin_multiplicity": system.info["spin"],
        "settings": settings.to_omegaconf()
        if hasattr(settings, "to_omegaconf")
        else str(settings),
    }
    (Path(output) / "run_metadata.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )


def _report(dyn, system):
    energy = float(np.asarray(system.get_potential_energy()).item())
    forces = system.get_forces()
    if not np.isfinite(energy) or not np.isfinite(forces).all():
        raise RuntimeError("Nonfinite energy or forces; refusing to continue dynamics")
    print(
        json.dumps(
            {
                "step": dyn.get_number_of_steps(),
                "potential_eV": energy,
                "kinetic_eV": float(system.get_kinetic_energy()),
                "temperature_K": float(system.get_temperature()),
                "fmax_eV_per_A": float(np.linalg.norm(forces, axis=1).max()),
            }
        ),
        flush=True,
    )


def run_em(
    input_struct_path,
    output_path,
    workers,
    settings,
    model_name="esen-sm-conserving-all-omol",
    task_name="omol",
    fmax=0.05,
    steps=1000,
    spin=1,
    charge=0,
    print_interval=10,
    cell=None,
    pbc=True,
    label="system",
    device="cuda",
    local=False,
    gp_config=None,
):
    """
    Minimize a prepared structure and write its topology-preserving final state.
    """
    Path(output_path).mkdir(parents=True, exist_ok=True)
    system = read_structure(input_struct_path)
    if cell is not None:
        system.set_cell(cell)
    system.set_pbc(pbc)
    system.info.update(charge=charge, spin=spin)
    system.calc = _build_predictor(
        model_name, workers, settings, task_name, device, gp_config
    )
    _record_run(output_path, system, model_name, task_name, settings)
    dyn = LBFGS(
        system,
        trajectory=str(Path(output_path) / f"{label}.traj"),
        logfile=str(Path(output_path) / f"{label}.log"),
    )
    dyn.attach(lambda: _report(dyn, system), interval=print_interval)
    dyn.run(fmax=fmax, steps=steps)
    reference = input_struct_path if str(input_struct_path).endswith(".pdb") else None
    write_structure(str(Path(output_path) / f"{label}_final.pdb"), system, reference)


def _run_md(
    input_struct_path,
    output_path,
    workers,
    settings,
    dynamics,
    steps,
    model_name,
    task_name,
    spin,
    charge,
    traj_interval,
    log_interval,
    print_interval,
    starting_traj_index,
    label,
    device,
    gp_config,
    reference_pdb_path,
    cell=None,
    pbc=None,
    initialize_velocities=None,
    plumed=None,
    workers_per_node=None,
):
    if min(traj_interval, log_interval, print_interval) <= 0 or steps < 0:
        raise ValueError("steps must be nonnegative and output intervals positive")
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / f"{label}.traj"
    resume = checkpoint.exists()
    reference = reference_pdb_path
    if resume or str(input_struct_path).endswith(".traj"):
        with Trajectory(str(checkpoint if resume else input_struct_path)) as traj:
            system = traj[-1 if resume else starting_traj_index].copy()
    else:
        system = read_structure(input_struct_path)
        reference = reference or (
            input_struct_path if str(input_struct_path).endswith(".pdb") else None
        )
    start = int(system.info.get("md_step", 0)) if resume else 0
    if not resume:
        if cell is not None:
            system.set_cell(cell)
        if pbc is not None:
            system.set_pbc(pbc)
        if initialize_velocities is not None:
            initialize_velocities(system)
    if not system.has("momenta"):
        raise ValueError(
            "Provide an equilibrated state with momenta or initialize_velocities"
        )
    if resume and any(
        system.info.get(k) != v for k, v in (("charge", charge), ("spin", spin))
    ):
        raise ValueError("Checkpoint charge/spin differs from requested run")
    if start >= steps:
        return
    system.info.update(charge=charge, spin=spin)
    calc = _build_predictor(
        model_name,
        workers,
        settings,
        task_name,
        device,
        gp_config=gp_config,
        workers_per_node=workers_per_node,
    )
    _record_run(output, system, model_name, task_name, settings)
    if plumed is not None:
        calc = _resolve_plumed_setup(plumed, output, is_resuming=resume)(
            calc=calc, atoms=system
        )
        calc.istep = start
    system.calc = calc
    try:
        dyn = dynamics(system)
        dyn.nsteps = start
        with Trajectory(str(checkpoint), "a", system) as traj:
            last_written = [-1]

            def checkpoint_frame():
                step = dyn.get_number_of_steps()
                if step != last_written[0] and (not resume or step != start):
                    _write_traj_with_metadata(traj, dyn, system)
                    last_written[0] = step

            dyn.attach(checkpoint_frame, interval=traj_interval)
            logger = PlumedMDLogger if plumed is not None else MDLogger
            with logger(
                dyn, system, str(output / f"{label}.log"), mode="a", peratom=True
            ) as log:
                dyn.attach(log, interval=log_interval)
                dyn.attach(lambda: _report(dyn, system), interval=print_interval)
                try:
                    dyn.run(steps=steps - start)
                finally:
                    checkpoint_frame()
        write_structure(str(output / f"{label}_final.pdb"), system, reference)
    finally:
        if plumed is not None:
            system.calc.plumed.finalize()


def run_dynamics(
    input_struct_path,
    output_path,
    workers,
    settings,
    dynamics,
    steps=100000,
    model_name="esen-sm-conserving-all-omol",
    task_name="omol",
    spin=1,
    charge=0,
    traj_interval=1000,
    log_interval=1000,
    print_interval=1000,
    cell=None,
    pbc=True,
    initialize_velocities=None,
    starting_traj_index=-1,
    local=False,
    label="system",
    device="cuda",
    reference_pdb_path=None,
    gp_config=None,
):
    """
    Run prepared-state MD; steps is the absolute target including resumed steps.

    Coordinates/momenta and cumulative steps are checkpointed. Langevin RNG and
    NPT thermostat/barostat extended state are not restored bit-for-bit by ASE
    trajectory restarts; this is the source application's restart contract.
    """
    return _run_md(
        input_struct_path,
        output_path,
        workers,
        settings,
        dynamics,
        steps,
        model_name,
        task_name,
        spin,
        charge,
        traj_interval,
        log_interval,
        print_interval,
        starting_traj_index,
        label,
        device,
        gp_config,
        reference_pdb_path,
        cell=cell,
        pbc=pbc,
        initialize_velocities=initialize_velocities,
    )


def run_plumed(
    input_struct_path,
    output_path,
    workers,
    settings,
    dynamics,
    plumed,
    steps=1000000,
    model_name="esen-sm-conserving-all-omol",
    task_name="omol",
    spin=1,
    charge=0,
    traj_interval=1000,
    log_interval=1000,
    print_interval=1000,
    starting_traj_index=-1,
    local=False,
    label="system",
    device="cuda",
    reference_pdb_path=None,
    gp_config=None,
    workers_per_node=None,
):
    """
    Run PLUMED-biased dynamics from a prepared state; write raw bias/CV outputs.
    """
    return _run_md(
        input_struct_path,
        output_path,
        workers,
        settings,
        dynamics,
        steps,
        model_name,
        task_name,
        spin,
        charge,
        traj_interval,
        log_interval,
        print_interval,
        starting_traj_index,
        label,
        device,
        gp_config,
        reference_pdb_path,
        plumed=plumed,
        workers_per_node=workers_per_node,
    )


def run_single_point(
    input_struct_path,
    output_path,
    workers=1,
    settings=None,
    model_name="esen-sm-conserving-all-omol",
    task_name="omol",
    spin=1,
    charge=0,
    index=":",
    device="cuda",
    local=False,
    gp_config=None,
    workers_per_node=None,
):
    """
    Evaluate raw energies/forces of supplied structures, without parity analysis.
    """
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=True)
    calc = _build_predictor(
        model_name,
        workers,
        settings,
        task_name,
        device,
        gp_config=gp_config,
        workers_per_node=workers_per_node,
    )
    with Trajectory(str(output / "single_points.traj"), "w") as evaluated:
        for frame, system in enumerate(iread(input_struct_path, index=index)):
            system.info.update(charge=charge, spin=spin, source_frame=frame)
            system.calc = calc
            energy = float(np.asarray(system.get_potential_energy()).item())
            forces = system.get_forces()
            if not np.isfinite(energy) or not np.isfinite(forces).all():
                raise RuntimeError(f"Nonfinite single-point result at frame {frame}")
            print(json.dumps({"frame": frame, "energy_eV": energy}), flush=True)
            evaluated.write(system)
            if frame == 0:
                _record_run(output, system, model_name, task_name, settings)
