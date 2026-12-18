"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import datetime
import importlib
import math
import os
import sys
from pathlib import Path
from uuid import uuid4

import hydra
from omegaconf import DictConfig, OmegaConf, open_dict


def _register_resolvers() -> None:
    if not OmegaConf.has_resolver("get_const"):
        OmegaConf.register_new_resolver(
            "get_const",
            lambda module, name: getattr(importlib.import_module(module), name),
        )


def main_ray(
    job_name: str,
    output_dir: str,
    workers: int,
    main_func,
    qos: str | None = None,
    account: str | None = None,
    partition: str | None = None,
    timeout_min: int = 1440,
    gpus_per_task: int = 1,
    cpus_per_task: int = 8,
    nodes: int | None = None,
) -> None:
    """
    Submit through FAIRChem's Ray/Slurm adapter without site-specific defaults.
    """
    from fairchem.core.launchers.cluster.ray_cluster import RayCluster

    nodes = nodes or max(1, math.ceil(workers / gpus_per_task))
    requirements = {
        "timeout_min": timeout_min,
        "nodes": nodes,
        "gpus_per_task": gpus_per_task,
        "cpus_per_task": cpus_per_task,
        "tasks_per_node": 1,
    }
    requirements.update(
        {
            key: value
            for key, value in (
                ("slurm_account", account),
                ("slurm_qos", qos),
                ("slurm_partition", partition),
            )
            if value
        }
    )
    cluster = RayCluster(log_dir=Path(output_dir))
    cluster.start_head_and_workers(
        name=job_name,
        requirements=requirements,
        payload=main_func,
        output_path=output_dir,
        workers=workers,
    )
    # Current core's launcher owns its fire-and-forget allocation lifetime.


@hydra.main(version_base=None, config_path=None, config_name="config")
def main(cfg: DictConfig) -> None:
    """
    Compose a run config, record it, and execute locally or submit to Slurm.
    """
    _register_resolvers()
    if not isinstance(cfg.get("reus", False), bool):
        raise ValueError("reus must be a YAML boolean")
    if cfg.get("reus", False):
        from fairchem.applications.enzyme_catalysis.cli.reus_manager import (
            build_role_config,
            launch_from_config,
        )

        if cfg.get("reus_role") is None:
            launch_from_config(cfg)
            return
        cfg = build_role_config(cfg, cfg.reus_role, cfg.get("worker_id", 0))
    workers = int(cfg.get("workers", 1))
    if workers < 0:
        raise ValueError(
            "workers must be nonnegative (0/1 for single-device execution)"
        )
    if cfg.get("checkpoint_path"):
        root = Path(cfg.checkpoint_path).expanduser().resolve()
    else:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        root = Path(cfg.get("output", "./results")).expanduser().resolve()
        root /= f"{cfg.name}_{stamp}_{str(uuid4())[:8]}"
    root.mkdir(parents=True, exist_ok=True)
    with open_dict(cfg):
        cfg.checkpoint_path = str(root)
    # Resolve before instantiation; fail on missing data-root/settings, not after
    # creating a calculator or submitting an expensive allocation.
    OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    OmegaConf.save(cfg, root / "config.yaml", resolve=True)
    run = hydra.utils.instantiate(cfg.function)
    if cfg.get("cluster", False):
        main_ray(
            job_name=cfg.name,
            output_dir=str(root),
            workers=workers,
            main_func=run,
            qos=cfg.get("qos"),
            account=cfg.get("account"),
            partition=cfg.get("partition"),
            timeout_min=int(cfg.get("timeout_min", 1440)),
            gpus_per_task=int(cfg.get("gpus_per_node", cfg.get("gpus_per_task", 1))),
            cpus_per_task=int(cfg.get("cpus_per_node", cfg.get("cpus_per_task", 8))),
            nodes=cfg.get("nodes"),
        )
    else:
        run(output_path=str(root), workers=workers, local=True)


def cli() -> None:
    """
    Preserve Hydra's --config-path/--config-name interface for installed scripts.
    """
    _register_resolvers()
    if len(sys.argv) == 2 and sys.argv[1] in {"-h", "--help"}:
        print(
            "run-sim --config-path DIR --config-name NAME [key=value ...]\n"
            "  reus: false (default): ordinary local/cluster simulation\n"
            "  reus: true: unified REUS YAML (cluster=true required for launch)\n"
            "  reus_role=coordinator|worker: execute one role from that YAML\n"
            "run-sim status RUN_ROOT [--json]\n"
            "run-sim resume RUN_ROOT [--coordinator-only] [--force-unknown]\n"
            "run-sim stop RUN_ROOT --yes\n"
            "Use --help with a config to inspect its Hydra options."
        )
        return
    if len(sys.argv) > 1 and sys.argv[1] in {"status", "resume", "stop"}:
        from fairchem.applications.enzyme_catalysis.cli.reus_manager import (
            main as manage,
        )

        manage(sys.argv[1:])
        return
    for i, arg in enumerate(sys.argv[1:], 1):
        if arg.startswith("--config-path="):
            sys.argv[i] = "--config-path=" + os.path.abspath(arg.split("=", 1)[1])
        elif arg == "--config-path" and i + 1 < len(sys.argv):
            sys.argv[i + 1] = os.path.abspath(sys.argv[i + 1])
    main()


if __name__ == "__main__":
    cli()
