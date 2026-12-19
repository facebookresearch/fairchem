"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from fairchem.applications.enzyme_catalysis.common.reus.reus_state import (
    _atomic_write_json,
    _campaign_marker,
    _load_json,
    _registry_lock,
)
from omegaconf import OmegaConf

CAMPAIGN_FILENAME = "reus_campaign.json"
ACTIVE_SLURM_STATES = {"CONFIGURING", "COMPLETING", "PENDING", "RUNNING", "SUSPENDED"}
PERSISTED_ENVIRONMENT_KEYS = {
    "FAIRCHEM_CACHE_DIR",
    "FAIRCHEM_ENZYME_DATA_ROOT",
    "FAIRCHEM_PARALLEL_MLIP_TIMEOUT_SECONDS",
    "HF_HUB_OFFLINE",
    "LD_LIBRARY_PATH",
    "PLUMED_KERNEL",
}


def _config_args(path):
    path = Path(path).resolve()
    if not path.is_file() or path.suffix not in {".yaml", ".yml"}:
        raise ValueError(f"REUS config must be an existing YAML file: {path}")
    return ["--config-path", str(path.parent), "--config-name", path.stem]


def _submitted_job_ids(path):
    # Only submission metadata: do not walk window trajectories or result trees.
    artifacts = [
        *path.glob("*_submitted.pkl"),
        *path.glob("*/*_submitted.pkl"),
        *path.glob("*/*/*_submitted.pkl"),
    ]
    return {
        int(match.group(1))
        for artifact in artifacts
        if (match := re.fullmatch(r"(\d+)_submitted\.pkl", artifact.name))
    }


def _submit(config, checkpoint_path, overrides, environment):
    checkpoint_path.mkdir(parents=True, exist_ok=True)
    before = _submitted_job_ids(checkpoint_path)
    executable = Path(sys.executable).with_name("run-sim")
    if not executable.is_file():
        raise FileNotFoundError(
            f"run-sim entry point missing beside Python: {executable}"
        )
    command = [
        str(executable),
        *_config_args(config),
        f"+checkpoint_path={checkpoint_path}",
        *overrides,
        "++reus=false",  # Child role jobs must not recursively launch a campaign.
    ]
    env = os.environ.copy()
    env.update(environment)
    result = subprocess.run(
        command, env=env, text=True, capture_output=True, check=True, timeout=180
    )
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    submitted = _submitted_job_ids(checkpoint_path) - before
    if len(submitted) > 1:
        raise RuntimeError(
            "ambiguous submitted job IDs; inspect submission before retrying"
        )
    return next(iter(submitted), None), command


def _load_campaign(run_root):
    return _load_json(Path(run_root, CAMPAIGN_FILENAME))


def _save_campaign(campaign):
    _atomic_write_json(Path(campaign["run_root"], CAMPAIGN_FILENAME), campaign)


def _validate_snapshots(campaign):
    for role in ("coordinator", "worker"):
        expected = campaign.get("config_hashes", {}).get(role)
        path = Path(campaign[f"{role}_config"])
        if (
            not expected
            or not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise RuntimeError(
                f"Frozen {role} config is missing or changed; refusing resubmission"
            )


def _launch_role(campaign, role, worker_id=None):
    _validate_snapshots(campaign)
    run_root = Path(campaign["run_root"])
    campaign_id = campaign["campaign_id"]
    checkpoint = (
        run_root if role == "coordinator" else run_root / "jobs" / f"worker-{worker_id}"
    )
    overrides = [
        f"simulation_output_path={run_root}",
        f"campaign_id={campaign_id}",
        f"output={campaign['results_root']}",
        "cluster=true",
        f"name=reus-{campaign_id}-{role}",
    ]
    overrides += (
        ["function.worker_ids=null"]
        if role == "coordinator"
        else [f"worker_id={worker_id}", f"function.worker_id={worker_id}"]
    )
    job = {
        "role": role,
        "worker_id": worker_id,
        "job_id": None,
        "checkpoint_path": str(checkpoint),
        "submission_state": "unknown",
        "submitted_time": time.time(),
    }
    campaign["jobs"].append(job)
    # A failed or timed-out submission may still have created a job. Never
    # automatically retry a record without a reconciled ID.
    _save_campaign(campaign)
    job_id, command = _submit(
        Path(campaign[f"{role}_config"]), checkpoint, overrides, campaign["environment"]
    )
    job.update(
        job_id=job_id,
        command=command,
        submission_state="submitted" if job_id is not None else "unknown",
    )
    _save_campaign(campaign)
    print(f"{role} worker={worker_id} job={job_id}; campaign: {run_root}")


def build_role_config(cfg, role, worker_id=0):
    """
    Build one fully resolved role payload from the authoritative campaign YAML.
    No external component file or worker-side seed mapping is accepted.
    """
    import inspect

    from hydra.utils import get_object

    if role not in {"coordinator", "worker"}:
        raise ValueError("reus_role must be coordinator or worker")
    prepared = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    prepared.data_root = str(Path(str(prepared.data_root)).expanduser().resolve())
    resolved = OmegaConf.to_container(prepared, resolve=True, throw_on_missing=True)
    if any(
        key in resolved["campaign"]
        for key in (
            "coordinator_config",
            "worker_config",
            "coordinator_overrides",
            "worker_overrides",
        )
    ):
        raise ValueError(
            "Use inline coordinator/worker sections, not separate component configs"
        )
    protected = {
        "reus",
        "cluster",
        "campaign_id",
        "worker_id",
        "simulation_output_path",
        "data_root",
        "output",
        "temperature_K",
        "time_step",
        "base_seed",
        "label",
        "checkpoint_path",
    }
    if protected.intersection(resolved[role]):
        raise ValueError(f"{role} must not override shared campaign fields")
    if isinstance(worker_id, bool) or not isinstance(worker_id, int) or worker_id < 0:
        raise ValueError("worker_id must be a nonnegative integer")
    shared = {
        key: value
        for key, value in resolved.items()
        if key not in {"campaign", "coordinator", "worker", "reus_role"}
    }
    if "workers" in resolved[role]:
        raise ValueError(f"Use {role}.ranks_per_worker instead of {role}.workers")
    count = resolved[role].get("ranks_per_worker")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"{role}.ranks_per_worker must be a positive integer")
    component = OmegaConf.merge(
        OmegaConf.create(shared), OmegaConf.create(resolved[role])
    )
    component.workers = (
        count  # Translate the public role field to the core launcher API.
    )
    del component.ranks_per_worker
    component.reus = False
    component.simulation_output_path = str(
        Path(resolved["campaign"]["run_root"]).expanduser().resolve()
    )
    component.name = f"reus-{resolved['campaign_id']}-{role}"
    function = component.function
    module = "replica_worker" if role == "worker" else "reus_coordinator"
    expected_target = (
        f"fairchem.applications.enzyme_catalysis.common.reus.{module}.run_reus_{role}"
    )
    if (
        function.get("_target_") != expected_target
        or function.get("_partial_") is not True
    ):
        raise ValueError(
            f"{role}.function must be the deferred {expected_target} target"
        )
    if function.get("_args_", []) != []:
        raise ValueError("REUS role functions cannot have positional _args_")
    if function.get("_recursive_", True) is not True:
        raise ValueError("REUS role functions require recursive factory instantiation")
    if function.get("_convert_", "none") not in {"none", "partial", "object", "all"}:
        raise ValueError("invalid Hydra _convert_ setting")
    metadata = {key for key in function if key.startswith("_")}
    if metadata - {"_target_", "_partial_", "_args_", "_recursive_", "_convert_"}:
        raise ValueError("unsupported Hydra role-function metadata")
    function.campaign_id = component.campaign_id
    function.simulation_output_path = component.simulation_output_path
    if role == "worker":
        if "seed_spec" in function or "seed_spec" in resolved[role]:
            raise ValueError("Seeds belong to the coordinator, not the worker section")
        function.worker_id = int(worker_id)
    else:
        from fairchem.applications.enzyme_catalysis.common.reus.reus_core import (
            _normalize_seed_spec,
        )

        function.worker_ids = None
        function.seed_spec = _normalize_seed_spec(
            OmegaConf.to_container(function.seed_spec, resolve=True)
        )
    for key in ("temperature_K", "base_seed", "label"):
        if function.get(key) != resolved[key]:
            raise ValueError(f"{role}.function.{key} must use the shared {key}")
    if role == "worker" and count < int(function.get("group_size", 1)):
        raise ValueError("worker.ranks_per_worker cannot be smaller than group_size")
    target = get_object(expected_target)
    kwargs = OmegaConf.to_container(function, resolve=True, throw_on_missing=True)
    inspect.signature(target).bind(
        output_path="unused",
        workers=count,
        local=True,
        **{key: value for key, value in kwargs.items() if not key.startswith("_")},
    )
    # Reject unknown options despite runtime **kwargs used for launcher compatibility.
    allowed = set(inspect.signature(target).parameters)
    unknown = {key for key in kwargs if not key.startswith("_")} - allowed
    if unknown:
        raise ValueError(f"Unknown {role} options: {sorted(unknown)}")
    return component


def launch_from_config(cfg):
    """
    Validate both roles and freeze their resolved payloads before any submission.
    The user maintains one YAML; generated role snapshots are internal artifacts.
    """
    from fairchem.applications.enzyme_catalysis.common.reus.replica_worker import (
        plumed_rc_name,
    )
    from fairchem.applications.enzyme_catalysis.common.reus.reus_core import (
        normalize_window_registry,
    )
    from hydra.utils import instantiate

    if cfg.get("cluster") is not True:
        raise ValueError("REUS campaign launch submits Slurm jobs: set cluster=true")
    if "checkpoint_path" in cfg:
        raise ValueError(
            "Managed REUS launch uses campaign.run_root, not checkpoint_path; use resume for existing campaigns"
        )
    resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    count = resolved["campaign"]["worker_count"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("campaign.worker_count must be a positive integer")
    root = Path(resolved["campaign"]["run_root"]).expanduser().resolve()
    campaign_id = resolved["campaign_id"]
    _campaign_marker(root / "async_gp_control", "completed", campaign_id)
    components = {
        role: build_role_config(cfg, role) for role in ("coordinator", "worker")
    }
    coor = components["coordinator"].function
    worker = components["worker"].function
    # Validate seed descriptors without opening scientific inputs or loading a model.
    raw_registry = OmegaConf.to_container(coor.window_registry, resolve=True)
    seed = OmegaConf.to_container(coor.seed_spec, resolve=True)
    if seed.get("kind") == "traj":
        for window in raw_registry["windows"]:
            index = window.get("seed_index")
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise ValueError(
                    "Every trajectory window needs a nonnegative seed_index"
                )
    registry = normalize_window_registry(raw_registry)
    if "indices" in seed:
        raise ValueError(
            "Put seed_index on each coordinator window, not an indices list"
        )
    if seed.get("kind") == "traj":
        if not isinstance(seed.get("traj_path"), str) or not seed["traj_path"]:
            raise ValueError("coordinator seed_spec requires traj_path")
        for window in registry["windows"]:
            index = window.get("seed_index")
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise ValueError(
                    "Every trajectory window needs a nonnegative seed_index"
                )
    elif seed.get("kind") == "pdb":
        if not isinstance(seed.get("pdb_path"), str) or not seed["pdb_path"]:
            raise ValueError("coordinator seed_spec requires pdb_path")
    else:
        raise ValueError("coordinator seed_spec kind must be traj or pdb")
    plumed_rc_name(instantiate(worker.plumed, _recursive_=False))
    environment = {
        key: os.environ[key] for key in PERSISTED_ENVIRONMENT_KEYS if key in os.environ
    }
    environment["FAIRCHEM_ENZYME_DATA_ROOT"] = str(
        Path(resolved["data_root"]).expanduser().resolve()
    )
    with _registry_lock(root / CAMPAIGN_FILENAME):
        if (root / CAMPAIGN_FILENAME).exists():
            raise FileExistsError("campaign already exists; use resume")
        snapshot_dir = root / "launch_configs"
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        paths = {}
        for role, component in components.items():
            paths[role] = snapshot_dir / f"{role}.yaml"
            OmegaConf.save(component, paths[role], resolve=True)
        OmegaConf.save(cfg, root / "campaign_config.yaml", resolve=True)
        campaign = {
            "version": 2,
            "seed_protocol": 2,
            "backend": "async-gp",
            "campaign_id": campaign_id,
            "system": resolved["campaign"]["system"],
            "run_root": str(root),
            "results_root": str(Path(resolved["output"]).expanduser().resolve()),
            "environment": environment,
            "coordinator_config": str(paths["coordinator"]),
            "worker_config": str(paths["worker"]),
            "config_hashes": {
                role: hashlib.sha256(path.read_bytes()).hexdigest()
                for role, path in paths.items()
            },
            "jobs": [],
            "created_time": time.time(),
            "initial_workers": count,
        }
        _save_campaign(campaign)
        _launch_role(campaign, "coordinator")
        for worker_id in range(count):
            _launch_role(campaign, "worker", worker_id)


def _query_slurm(job_ids):
    """Reconcile persisted REUS role IDs before resubmission.

    Each role is launched through run-sim's RayCluster adapter. RayCluster owns
    one cluster's lifecycle; it does not query scheduler and accounting state
    for the independent submissions recorded by a REUS campaign.
    """
    if not job_ids:
        return {}
    states = {}
    ids = ",".join(map(str, sorted(set(job_ids))))
    try:
        queue = subprocess.run(
            ["squeue", "-h", "-j", ids, "-o", "%i|%T"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        for line in queue.stdout.splitlines():
            fields = line.strip().split("|")
            if len(fields) == 2 and fields[0].isdigit():
                states[int(fields[0])] = {"state": fields[1]}
        missing = sorted(set(job_ids) - states.keys())
        if missing:
            accounting = subprocess.run(
                [
                    "sacct",
                    "-n",
                    "-X",
                    "-j",
                    ",".join(map(str, missing)),
                    "--format=JobIDRaw,State",
                    "-P",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            for line in accounting.stdout.splitlines():
                fields = line.strip().split("|")
                if len(fields) >= 2 and fields[0].isdigit():
                    states[int(fields[0])] = {"state": fields[1].split()[0].rstrip("+")}
    except (OSError, subprocess.SubprocessError):
        # UNKNOWN is conservative: resume must not duplicate a possibly-live job.
        pass
    return states


def _status_payload(run_root):
    campaign = _load_campaign(run_root)
    jobs = [dict(job) for job in campaign["jobs"]]
    states = _query_slurm(
        [int(job["job_id"]) for job in jobs if job.get("job_id") is not None]
    )
    for job in jobs:
        job["slurm"] = states.get(job.get("job_id"), {"state": "UNKNOWN"})
    payload = {"run_root": str(run_root), "campaign": campaign, "jobs": jobs}
    for filename, key in (
        ("async_windows.json", "registry"),
        ("async_gp_status.json", "reus_status"),
    ):
        path = Path(run_root, filename)
        payload[key] = _load_json(path) if path.exists() else None
    return payload


def command_status(args):
    import json

    print(
        json.dumps(_status_payload(args.run_root.resolve()), indent=2, sort_keys=True)
    )


def command_resume(args):
    run_root = args.run_root.resolve()
    with _registry_lock(run_root / CAMPAIGN_FILENAME):
        campaign = _load_campaign(run_root)
        if campaign.get("version") != 2 or campaign.get("seed_protocol") != 2:
            raise RuntimeError(
                "Legacy campaigns require their original software/configs; do not resume with the new seed protocol"
            )
        _validate_snapshots(campaign)
        control_dir = run_root / "async_gp_control"
        if _campaign_marker(control_dir, "completed", campaign["campaign_id"]).exists():
            raise RuntimeError(
                "campaign is complete; use a new campaign ID for an extension"
            )
        payload = _status_payload(run_root)
        latest = {(job["role"], job.get("worker_id")): job for job in payload["jobs"]}
        stopped = _campaign_marker(control_dir, "stopped", campaign["campaign_id"])
        if stopped.exists():
            if any(
                job["slurm"]["state"] in ACTIVE_SLURM_STATES for job in latest.values()
            ):
                raise RuntimeError(
                    "stopped campaign still has active jobs; wait before resuming"
                )
            if not args.force_unknown and any(
                job["slurm"]["state"] == "UNKNOWN" for job in latest.values()
            ):
                raise RuntimeError(
                    "stopped campaign has UNKNOWN jobs; reconcile before resuming"
                )
            stopped.unlink()
        for (role, worker_id), job in latest.items():
            if args.coordinator_only and role != "coordinator":
                continue
            state = job["slurm"]["state"]
            if state in ACTIVE_SLURM_STATES or (
                state == "UNKNOWN" and not args.force_unknown
            ):
                continue
            _launch_role(campaign, role, worker_id)
        # Recover a launch interrupted before all desired roles were recorded.
        if ("coordinator", None) not in latest:
            _launch_role(campaign, "coordinator")
        if not args.coordinator_only:
            for worker_id in range(campaign.get("initial_workers", 0)):
                if ("worker", worker_id) not in latest:
                    _launch_role(campaign, "worker", worker_id)


def command_stop(args):
    if not args.yes:
        raise RuntimeError("refusing to stop jobs without --yes")
    run_root = args.run_root.resolve()
    with _registry_lock(run_root / CAMPAIGN_FILENAME):
        campaign = _load_campaign(run_root)
        _atomic_write_json(
            _campaign_marker(
                run_root / "async_gp_control", "stopped", campaign["campaign_id"]
            ),
            {"campaign_id": campaign["campaign_id"], "stopped_time": time.time()},
        )
        payload = _status_payload(run_root)
        ids = sorted(
            {
                int(job["job_id"])
                for job in payload["jobs"]
                if job.get("job_id") is not None
                and job["slurm"]["state"] in ACTIVE_SLURM_STATES
            }
        )
        if ids:
            subprocess.run(["scancel", *map(str, ids)], check=True, timeout=30)
        print(
            f"stopped campaign {campaign['campaign_id']}; cancelled exact active jobs: {ids}"
        )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Minimal asynchronous REUS campaign management"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    status = commands.add_parser("status")
    status.add_argument("run_root", type=Path)
    status.add_argument("--json", action="store_true", help="status is always JSON")
    status.set_defaults(func=command_status)
    resume = commands.add_parser("resume")
    resume.add_argument("run_root", type=Path)
    resume.add_argument("--coordinator-only", action="store_true")
    resume.add_argument(
        "--force-unknown",
        action="store_true",
        help="only after manually reconciling unknown submissions",
    )
    resume.set_defaults(func=command_resume)
    stop = commands.add_parser("stop")
    stop.add_argument("run_root", type=Path)
    stop.add_argument("--yes", action="store_true")
    stop.set_defaults(func=command_stop)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
