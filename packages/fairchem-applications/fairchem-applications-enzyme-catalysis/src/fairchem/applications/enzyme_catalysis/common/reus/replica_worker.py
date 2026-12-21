"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

PLUMED/ASE replica execution and the persistent MD worker service.
"""

from __future__ import annotations

import functools
import math
import re
import shutil
import time
from pathlib import Path

import numpy as np
from fairchem.applications.enzyme_catalysis.common.reus.reus_core import (
    _normalize_seed_spec,
    _seed_identity,
    resolve_seed_spec,
)
from fairchem.applications.enzyme_catalysis.common.reus.reus_state import (
    LeaseLost,
    _assignment_path,
    _assignment_seed_spec,
    _campaign_marker,
    _check_assignment,
    _completed_result_paths,
    _load_json,
    _load_restart,
    _load_seed_source,
    _process_lock,
    _publish_result,
    _running_heartbeat,
    _sample_attempt,
    _seal_sample_attempt,
    _window_dir,
    _write_worker_status,
)


def plumed_rc_name(plumed):
    """
    Find the single scalar ARG of the window's marked static PLUMED restraint.
    The RC formula remains solely in the PLUMED input, not in this module.
    """
    if not isinstance(plumed, functools.partial):
        raise TypeError("plumed must be a partial calculator factory")
    names = []
    for input_line in plumed.keywords.get("input", []):
        line = input_line.split("#", 1)[0].strip()
        if not ("__CENTER__" in line or "__KAPPA__" in line):
            continue
        if not re.search(r"(?<!\w)RESTRAINT\s", line):
            raise ValueError("REUS window bias must be a static PLUMED RESTRAINT")
        if (
            re.findall(r"\bAT=([^\s]+)", line) != ["__CENTER__"]
            or re.findall(r"\bKAPPA=([^\s]+)", line) != ["__KAPPA__"]
            or line.count("__CENTER__") != 1
            or line.count("__KAPPA__") != 1
        ):
            raise ValueError("REUS requires scalar AT=__CENTER__ and KAPPA=__KAPPA__")
        arguments = re.findall(r"\bARG=([^\s]+)", line)
        if len(arguments) != 1 or any(character in arguments[0] for character in ",*"):
            raise ValueError("REUS requires one scalar PLUMED restraint ARG")
        names.append(arguments[0])
    if len(names) != 1:
        raise ValueError("REUS requires exactly one __CENTER__/__KAPPA__ restraint")
    return names[0]


class PlumedRCReader:
    """
    Register a live single-value buffer through PLUMED's public data API.
    Keep this object alive until the PLUMED calculator has been finalized.
    """

    def __init__(self, kernel, name):
        rank = np.zeros(1, dtype=np.int_)
        kernel.cmd(f"getDataRank {name}", rank)
        if int(rank[0]) not in (0, 1):
            raise ValueError(f"PLUMED RC {name!r} is not scalar")
        shape = np.zeros(int(rank[0]), dtype=np.int_)
        if rank[0]:
            kernel.cmd(f"getDataShape {name}", shape)
        if int(np.prod(shape)) != 1:
            raise ValueError(f"PLUMED RC {name!r} must have exactly one value")
        self.name = name
        self.data = np.full(tuple(shape) if rank[0] else (1,), np.nan, dtype=np.float64)
        kernel.cmd(f"setMemoryForData {name}", self.data)

    def value(self):
        value = float(self.data.ravel()[0])
        if not math.isfinite(value):
            raise ValueError(
                f"PLUMED RC {self.name!r} was not evaluated or is nonfinite"
            )
        return value


def _inject_window_restraint(plumed_partial, center, kappa):
    keywords = dict(plumed_partial.keywords)
    keywords["input"] = [
        line.replace("__CENTER__", repr(float(center))).replace(
            "__KAPPA__", repr(float(kappa))
        )
        for line in keywords["input"]
    ]
    return functools.partial(plumed_partial.func, *plumed_partial.args, **keywords)


def _seed_atoms(seed_spec):
    """
    Read only the concrete seed selected by the coordinator, with strict bounds.
    """
    seed_spec = _normalize_seed_spec(seed_spec, concrete=True)
    if seed_spec["kind"] == "traj":
        from ase.io import Trajectory

        with Trajectory(seed_spec["traj_path"]) as trajectory:
            index = seed_spec["index"]
            if index >= len(trajectory):
                raise ValueError(f"seed index {index} is outside trajectory bounds")
            return trajectory[index].copy()
    from ase.io import read

    return read(seed_spec["pdb_path"]).copy()


class ReplicaWorker:
    """
    Reuse one predictor across logical PLUMED umbrella chunks.
    """

    def __init__(
        self,
        *,
        output_path,
        dynamics,
        temperature_K,
        bias_mode,
        plumed,
        model_name,
        task_name,
        settings,
        spin,
        charge,
        label,
        traj_interval,
        base_seed,
        group_size=1,
        gp_config=None,
        workers_per_node=None,
        device="cuda",
    ):
        if bias_mode != "plumed" or plumed is None:
            raise ValueError(
                "REUS workers require bias_mode=plumed and a PLUMED partial"
            )
        from fairchem.applications.enzyme_catalysis.common.dynamics import (
            _build_predictor,
        )

        self.output_path = str(output_path)
        self.template_seeds = {}
        self.rc_name, self.dynamics = plumed_rc_name(plumed), dynamics
        self.temperature_K, self.plumed = temperature_K, plumed
        self.spin, self.charge, self.label = spin, charge, label
        self.traj_interval = int(traj_interval)
        self.base_seed, self.templates = int(base_seed), {}
        self.calc = _build_predictor(
            model_name,
            int(group_size),
            settings,
            task_name,
            device,
            gp_config=gp_config,
            workers_per_node=workers_per_node,
        )

    def run_chunk(
        self,
        window,
        state,
        round_idx,
        tau,
        check_lease=None,
        *,
        seed_spec,
        sample_dir=None,
    ):
        from ase.io import Trajectory
        from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
        from fairchem.applications.enzyme_catalysis.common.dynamics import (
            _resolve_plumed_setup,
            _write_traj_with_metadata,
        )

        if check_lease is not None:
            check_lease()
        window_id = int(window["id"])
        seed_spec = _normalize_seed_spec(seed_spec, concrete=True)
        source = {k: v for k, v in seed_spec.items() if k != "index"}
        if seed_spec != resolve_seed_spec(source, window):
            raise ValueError("assignment seed index does not match window seed_index")
        identity = _seed_identity(seed_spec)
        if (
            window_id in self.templates
            and self.template_seeds.get(window_id) != identity
        ):
            raise ValueError(f"window {window_id} changed immutable seed identity")
        if check_lease is not None and sample_dir is None:
            raise ValueError("Managed REUS chunks require a private sample directory")
        directory = (
            Path(sample_dir)
            if sample_dir is not None
            else Path(_window_dir(self.output_path, self.label, window))
        )
        directory.mkdir(parents=True, exist_ok=True)
        if sample_dir is not None:
            for line in self.plumed.keywords["input"]:
                directive = line.split("#", 1)[0].split()
                if directive and (
                    directive[1:] if directive[0].endswith(":") else directive
                )[:1] == ["PRINT"]:
                    files = [part for part in directive if part.startswith("FILE=")]
                    if files != ["FILE=OUTPUT_DIR/COLVAR"]:
                        raise ValueError(
                            "Managed REUS PRINT must use FILE=OUTPUT_DIR/COLVAR"
                        )
        if window_id not in self.templates:
            self.templates[window_id] = _seed_atoms(seed_spec)
            self.template_seeds[window_id] = identity
        system = self.templates[window_id].copy()
        current_step = 0
        if state is None:
            if not system.has("momenta"):
                MaxwellBoltzmannDistribution(
                    system,
                    temperature_K=self.temperature_K,
                    rng=np.random.default_rng(self.base_seed + window_id),
                )
        else:
            system.set_positions(state["positions"], apply_constraint=False)
            system.set_momenta(state["momenta"], apply_constraint=False)
            current_step = int(state["md_step"])
        system.info.update(spin=self.spin, charge=self.charge)
        plumed = _resolve_plumed_setup(
            _inject_window_restraint(self.plumed, window["center"], window["kappa"]),
            directory,
            is_resuming=current_step > 0 or Path(directory, "COLVAR").exists(),
        )
        calculator = plumed(calc=self.calc, atoms=system)
        try:
            # Own the entire wrapper lifetime, including dynamics/output setup.
            system.calc = calculator
            calculator.istep = current_step
            rc_reader = PlumedRCReader(calculator.plumed, self.rc_name)
            rng = np.random.default_rng(
                np.random.SeedSequence([self.base_seed, window_id, int(round_idx)])
            )
            try:
                dyn = self.dynamics(system, rng=rng)
            except TypeError as exc:
                if "rng" not in str(exc):
                    raise
                dyn = self.dynamics(system)
            dyn.nsteps = current_step
            if check_lease is not None:
                dyn.attach(check_lease, interval=1)
            with Trajectory(
                Path(directory, f"{self.label}.traj"), "a", system
            ) as trajectory:
                dyn.attach(
                    _write_traj_with_metadata,
                    interval=self.traj_interval,
                    trajectory=trajectory,
                    dyn=dyn,
                    system=system,
                )
                dyn.run(steps=int(tau))
                if check_lease is not None:
                    check_lease()
                # Ensure the registered PLUMED value belongs to the final coordinates,
                # even for an integrator that has not requested endpoint forces yet.
                system.get_forces()
                if check_lease is not None:
                    check_lease()
                return {
                    "window_id": window_id,
                    "round": int(round_idx),
                    "positions": system.get_positions(),
                    "momenta": system.get_momenta(),
                    "rc": rc_reader.value(),
                    "md_step": int(dyn.get_number_of_steps()),
                }
        finally:
            calculator.plumed.finalize()


def run_reus_worker(
    output_path,
    workers,
    *,
    worker_id,
    simulation_output_path,
    dynamics,
    temperature_K,
    plumed,
    model_name,
    task_name,
    settings,
    spin,
    charge,
    traj_interval,
    base_seed,
    bias_mode="plumed",
    label="async-reus-gp",
    group_size=1,
    workers_per_node=None,
    gp_config=None,
    device="cuda",
    control_dir=None,
    campaign_id="default",
    poll_s=5.0,
    heartbeat_s=30.0,
    local=False,
    **_,
):
    del output_path, local
    if "colvar_stride" in _:
        raise ValueError(
            "Set the sample stride in the PLUMED PRINT line, not colvar_stride"
        )
    if "seed_spec" in _:
        raise ValueError(
            "worker seed_spec is obsolete; seeds are coordinator-owned assignments"
        )
    if "rc_spec" in _:
        raise ValueError(
            "rc_spec is obsolete: define the RC only in the PLUMED YAML input"
        )
    if int(group_size) < 1 or int(workers) < int(group_size) or int(worker_id) < 0:
        raise ValueError("invalid worker ID or allocation smaller than group_size")
    if poll_s <= 0 or heartbeat_s <= 0 or traj_interval < 1:
        raise ValueError("poll, heartbeat and trajectory intervals must be positive")
    control_dir = str(control_dir or Path(simulation_output_path, "async_gp_control"))
    complete = _campaign_marker(control_dir, "completed", campaign_id)
    stopped = _campaign_marker(control_dir, "stopped", campaign_id)
    for directory in ("workers", "assignments", "results", "locks"):
        Path(control_dir, directory).mkdir(parents=True, exist_ok=True)
    with _process_lock(Path(control_dir, "locks", f"worker-{worker_id}.lock")):
        if complete.exists() or stopped.exists():
            return
        runner = ReplicaWorker(
            output_path=simulation_output_path,
            dynamics=dynamics,
            temperature_K=temperature_K,
            bias_mode=bias_mode,
            plumed=plumed,
            model_name=model_name,
            task_name=task_name,
            settings=settings,
            spin=spin,
            charge=charge,
            label=label,
            traj_interval=traj_interval,
            base_seed=base_seed,
            group_size=group_size,
            workers_per_node=workers_per_node,
            gp_config=gp_config,
            device=device,
        )
        path = _assignment_path(control_dir, worker_id)
        last_token = None
        while not complete.exists() and not stopped.exists():
            _write_worker_status(
                control_dir,
                worker_id,
                "idle",
                campaign_id=campaign_id,
                token=last_token,
            )
            if not Path(path).exists():
                time.sleep(poll_s)
                continue
            assignment = _load_json(path)
            token = assignment.get("token")
            if (
                assignment.get("campaign_id") != campaign_id
                or assignment.get("cancelled")
                or token == last_token
            ):
                time.sleep(poll_s)
                continue
            if int(assignment.get("worker_id", -1)) != int(worker_id):
                raise ValueError("assignment worker ID mismatch")
            seed_spec = _assignment_seed_spec(
                assignment, source=_load_seed_source(control_dir, campaign_id)
            )
            if _completed_result_paths(control_dir, token, worker_id, campaign_id):
                last_token = token
                continue
            window_id, round_idx = (
                int(assignment["window"]["id"]),
                int(assignment["round"]),
            )

            def check_lease(token=token, seed_spec=seed_spec):
                _check_assignment(
                    path, token, campaign_id, stopped, seed_spec=seed_spec
                )

            try:
                with (
                    _running_heartbeat(
                        control_dir,
                        worker_id,
                        token,
                        window_id,
                        round_idx,
                        heartbeat_s,
                        campaign_id,
                    ),
                    _process_lock(
                        Path(control_dir, "locks", f"window-{window_id}.lock")
                    ),
                ):
                    check_lease()
                    state_path = assignment.get("state_path")
                    state = _load_restart(state_path) if state_path else None
                    if state_path and (
                        state is None or state["next_round"] != round_idx
                    ):
                        raise LeaseLost("assignment checkpoint no longer matches round")
                    attempt = _sample_attempt(
                        _window_dir(
                            simulation_output_path, label, assignment["window"]
                        ),
                        token,
                    )
                    # A dead worker may have left a partial directory for this
                    # same assignment. No completed mailbox receipt exists here.
                    if attempt.exists():
                        shutil.rmtree(attempt)
                    attempt.mkdir(parents=True)
                    result = runner.run_chunk(
                        assignment["window"],
                        state,
                        round_idx,
                        int(assignment["tau"]),
                        seed_spec=seed_spec,
                        check_lease=check_lease,
                        sample_dir=attempt,
                    )
                    _seal_sample_attempt(attempt, round_idx, result["md_step"])
                    _publish_result(control_dir, worker_id, assignment, result, stopped)
            except LeaseLost:
                # A busy window can be retried; a revoked token will be skipped above.
                time.sleep(poll_s)
                continue
            except Exception:
                _write_worker_status(
                    control_dir,
                    worker_id,
                    "error",
                    campaign_id=campaign_id,
                    token=token,
                    window_id=window_id,
                    round_idx=round_idx,
                )
                raise
            last_token = token
        _write_worker_status(
            control_dir,
            worker_id,
            "complete" if complete.exists() else "stopped",
            campaign_id=campaign_id,
        )
