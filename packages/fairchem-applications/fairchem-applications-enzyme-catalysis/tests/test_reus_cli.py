"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fairchem.applications.enzyme_catalysis.cli import reus_manager
from fairchem.applications.enzyme_catalysis.common.reus.reus_state import (
    _atomic_write_json,
    _campaign_marker,
)


def launch_args(tmp_path, reaction="acylation", workers=2):
    from fairchem.applications.enzyme_catalysis.cli.run_sim import (
        _register_resolvers,
    )
    from omegaconf import OmegaConf

    _register_resolvers()
    root = Path(reus_manager.__file__).resolve().parents[1] / "systems/petase"
    cfg = OmegaConf.load(root / reaction / "configs/reus/reus.yaml")
    cfg.campaign_id = "test"
    cfg.campaign.worker_count = workers
    cfg.campaign.run_root = str(tmp_path / "run")
    cfg.output = str(tmp_path / "results")
    cfg.data_root = os.environ.get(
        "FAIRCHEM_ENZYME_DATA_ROOT", str(tmp_path / "prepared-inputs")
    )
    return cfg


@pytest.fixture()
def fake_submit(monkeypatch):
    calls = []

    def submit(config, checkpoint_path, overrides, environment):
        calls.append((config, checkpoint_path, overrides, environment))
        return 100 + len(calls), ["run-sim", *overrides]

    monkeypatch.setattr(reus_manager, "_submit", submit)
    return calls


@pytest.mark.parametrize(
    "field",
    [
        "base_seed",
        "charge",
        "model_name",
        "plumed",
        "settings",
        "spin",
        "task_name",
        "traj_interval",
    ],
)
def test_launch_requires_explicit_worker_settings(tmp_path, fake_submit, field):
    cfg = launch_args(tmp_path)
    del cfg.worker.function[field]
    error, message = (
        (ValueError, "worker.function.base_seed must use the shared base_seed")
        if field == "base_seed"
        else (TypeError, f"missing a required argument: '{field}'")
    )
    with pytest.raises(error, match=message):
        reus_manager.launch_from_config(cfg)
    assert fake_submit == []
    assert not (tmp_path / "run").exists()


def test_launch_records_and_propagates_local_root(tmp_path, fake_submit, monkeypatch):
    for key in reus_manager.PERSISTED_ENVIRONMENT_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PLUMED_KERNEL", "/local/plumed.so")
    reus_manager.launch_from_config(launch_args(tmp_path))
    campaign = reus_manager._load_campaign(tmp_path / "run")
    assert [job["job_id"] for job in campaign["jobs"]] == [101, 102, 103]
    assert [job["role"] for job in campaign["jobs"]] == [
        "coordinator",
        "worker",
        "worker",
    ]
    assert "function.worker_ids=null" in fake_submit[0][2]
    assert "worker_id=0" in fake_submit[1][2]
    assert "worker_id=1" in fake_submit[2][2]
    assert f"output={tmp_path / 'results'}" in fake_submit[0][2]
    assert not any(value.startswith("results_root=") for value in fake_submit[0][2])
    assert campaign["environment"] == {
        "PLUMED_KERNEL": "/local/plumed.so",
        "FAIRCHEM_ENZYME_DATA_ROOT": str(tmp_path / "prepared-inputs"),
    }
    assert campaign["initial_workers"] == 2
    with pytest.raises(FileExistsError):
        reus_manager.launch_from_config(launch_args(tmp_path))


def test_submit_uses_new_cli_and_preserves_environment(tmp_path, monkeypatch):
    executable = tmp_path / "python"
    (tmp_path / "run-sim").touch()
    config = tmp_path / "worker.yaml"
    config.write_text("description: test\n")
    monkeypatch.setattr(sys, "executable", str(executable))
    monkeypatch.setenv("HTTPS_PROXY", "configured-proxy")
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        (tmp_path / "123_submitted.pkl").touch()
        return subprocess.CompletedProcess(command, 0, "submitted\n", "")

    monkeypatch.setattr(reus_manager.subprocess, "run", run)
    job_id, command = reus_manager._submit(
        config, tmp_path, ["worker_id=7"], {"PLUMED_KERNEL": "/local/kernel"}
    )
    assert job_id == 123
    assert command[:5] == [
        str(tmp_path / "run-sim"),
        "--config-path",
        str(tmp_path),
        "--config-name",
        "worker",
    ]
    assert "run" not in command
    assert not any("srun" in arg or "sbatch" in arg for arg in command)
    assert calls[0][1]["env"]["HTTPS_PROXY"] == "configured-proxy"
    assert calls[0][1]["env"]["PLUMED_KERNEL"] == "/local/kernel"


def test_resume_uses_frozen_role_snapshot_not_user_config(
    tmp_path, fake_submit, monkeypatch
):
    from omegaconf import OmegaConf

    cfg = launch_args(tmp_path)
    reus_manager.launch_from_config(cfg)
    campaign = reus_manager._load_campaign(tmp_path / "run")
    worker_path = Path(campaign["worker_config"])
    original = worker_path.read_bytes()
    cfg.worker.function.charge = 42
    monkeypatch.setattr(
        reus_manager,
        "_query_slurm",
        lambda _: {
            101: {"state": "RUNNING"},
            102: {"state": "FAILED"},
            103: {"state": "RUNNING"},
        },
    )
    reus_manager.main(["resume", str(tmp_path / "run")])
    assert fake_submit[-1][0] == worker_path
    assert worker_path.read_bytes() == original
    assert OmegaConf.load(worker_path).function.charge == 0


def test_submission_timeout_leaves_unknown_record(tmp_path, monkeypatch):
    calls = []

    def submit(*args):
        calls.append(args)
        raise subprocess.TimeoutExpired("run-sim", 180)

    monkeypatch.setattr(reus_manager, "_submit", submit)
    with pytest.raises(subprocess.TimeoutExpired):
        reus_manager.launch_from_config(launch_args(tmp_path))
    campaign = reus_manager._load_campaign(tmp_path / "run")
    assert campaign["jobs"][0]["submission_state"] == "unknown"
    assert campaign["jobs"][0]["job_id"] is None
    # UNKNOWN coordinator is not retried; roles never attempted are safe to add.
    monkeypatch.setattr(reus_manager, "_submit", lambda *args: (456, ["run-sim"]))
    monkeypatch.setattr(reus_manager, "_query_slurm", lambda _: {})
    reus_manager.main(["resume", str(tmp_path / "run")])
    campaign = reus_manager._load_campaign(tmp_path / "run")
    assert len(campaign["jobs"]) == 3
    assert campaign["jobs"][0]["job_id"] is None


def test_resume_only_failed_roles_not_active_or_unknown(
    tmp_path, fake_submit, monkeypatch
):
    reus_manager.launch_from_config(launch_args(tmp_path))
    monkeypatch.setattr(
        reus_manager,
        "_query_slurm",
        lambda _: {101: {"state": "FAILED"}, 102: {"state": "RUNNING"}},
    )
    reus_manager.main(["resume", str(tmp_path / "run")])
    assert len(fake_submit) == 4
    assert "function.worker_ids=null" in fake_submit[-1][2]
    campaign = reus_manager._load_campaign(tmp_path / "run")
    assert campaign["jobs"][-1]["role"] == "coordinator"


def test_stop_requires_yes_and_targets_exact_recorded_active_jobs(
    tmp_path, fake_submit, monkeypatch
):
    reus_manager.launch_from_config(launch_args(tmp_path))
    with pytest.raises(RuntimeError, match="--yes"):
        reus_manager.main(["stop", str(tmp_path / "run")])
    monkeypatch.setattr(
        reus_manager,
        "_query_slurm",
        lambda _: {
            101: {"state": "RUNNING"},
            102: {"state": "COMPLETED"},
            103: {"state": "PENDING"},
        },
    )
    cancelled = []
    monkeypatch.setattr(
        reus_manager.subprocess,
        "run",
        lambda command, **kwargs: cancelled.append(command),
    )
    reus_manager.main(["stop", str(tmp_path / "run"), "--yes"])
    assert cancelled == [["scancel", "101", "103"]]
    assert _campaign_marker(
        tmp_path / "run/async_gp_control", "stopped", "test"
    ).exists()
    with pytest.raises(RuntimeError, match="active jobs"):
        reus_manager.main(["resume", str(tmp_path / "run")])


def test_status_is_read_only_json(tmp_path, fake_submit, monkeypatch, capsys):
    reus_manager.launch_from_config(launch_args(tmp_path))
    capsys.readouterr()
    status_file = tmp_path / "run/async_gp_status.json"
    _atomic_write_json(status_file, {"rounds": {"7": 2}, "attempts": 1, "accepts": 0})
    before = status_file.read_bytes()
    monkeypatch.setattr(
        reus_manager, "_query_slurm", lambda _: {101: {"state": "RUNNING"}}
    )
    reus_manager.main(["status", str(tmp_path / "run"), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["reus_status"]["rounds"] == {"7": 2}
    assert data["jobs"][0]["slurm"]["state"] == "RUNNING"
    assert status_file.read_bytes() == before


def test_cli_has_no_analysis_or_watchdog():
    parser = reus_manager.build_parser()
    for command in ("analyze", "watchdog"):
        with pytest.raises(SystemExit):
            parser.parse_args([command, "/tmp/unused"])


def test_stop_marker_rejects_path_traversal(tmp_path):
    for campaign_id in ("", "..", "../outside", "/absolute"):
        with pytest.raises(ValueError):
            _campaign_marker(tmp_path, "stopped", campaign_id)


def test_resume_persists_prepared_data_root(tmp_path, fake_submit, monkeypatch):
    data_root = str(tmp_path / "prepared-inputs")
    monkeypatch.setenv("FAIRCHEM_ENZYME_DATA_ROOT", data_root)
    reus_manager.launch_from_config(launch_args(tmp_path))
    monkeypatch.delenv("FAIRCHEM_ENZYME_DATA_ROOT")
    monkeypatch.setattr(
        reus_manager,
        "_query_slurm",
        lambda _: {job_id: {"state": "FAILED"} for job_id in (101, 102, 103)},
    )
    reus_manager.main(["resume", str(tmp_path / "run")])
    assert len(fake_submit) == 6
    assert all(
        call[3]["FAIRCHEM_ENZYME_DATA_ROOT"] == data_root for call in fake_submit
    )


@pytest.mark.parametrize("reaction", ["acylation", "deacylation"])
def test_launch_overrides_compose_actual_curated_reus_configs(
    tmp_path, monkeypatch, reaction
):
    import importlib

    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    if not OmegaConf.has_resolver("get_const"):
        OmegaConf.register_new_resolver(
            "get_const",
            lambda module, name: getattr(importlib.import_module(module), name),
        )
    data_root = tmp_path / "prepared-inputs"
    monkeypatch.setenv("FAIRCHEM_ENZYME_DATA_ROOT", str(data_root))
    configs = []

    def compose_submit(config, checkpoint_path, overrides, environment):
        assert environment["FAIRCHEM_ENZYME_DATA_ROOT"] == str(data_root)
        with initialize_config_dir(version_base=None, config_dir=str(config.parent)):
            cfg = compose(
                config_name=config.stem,
                overrides=[
                    f"+checkpoint_path={checkpoint_path}",
                    *overrides,
                ],
            )
        resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
        assert "results_root" not in resolved
        assert resolved["output"] == str(tmp_path / "results")
        assert resolved["function"]["simulation_output_path"] == str(tmp_path / "run")
        if "seed_spec" in resolved["function"]:
            assert resolved["function"]["seed_spec"]["traj_path"].startswith(
                str(data_root)
            )
        else:
            assert resolved["function"]["worker_id"] == 0
        configs.append(resolved)
        return 100 + len(configs), ["run-sim", *overrides]

    monkeypatch.setattr(reus_manager, "_submit", compose_submit)
    reus_manager.launch_from_config(launch_args(tmp_path, reaction, workers=1))
    assert len(configs) == 2
    assert configs[0]["function"]["worker_ids"] is None
    assert configs[1]["function"]["worker_id"] == 0
    assert "rc_spec" not in configs[0]["function"]
    assert "rc_spec" not in configs[1]["function"]
    assert configs[0]["function"]["rc_period"] is None


def test_legacy_campaign_resume_fails_without_submission(
    tmp_path, fake_submit, monkeypatch
):
    reus_manager.launch_from_config(launch_args(tmp_path))
    campaign = reus_manager._load_campaign(tmp_path / "run")
    campaign["version"] = 1
    reus_manager._save_campaign(campaign)
    count = len(fake_submit)
    with pytest.raises(RuntimeError, match="Legacy campaigns"):
        reus_manager.main(["resume", str(tmp_path / "run")])
    assert len(fake_submit) == count


def test_modified_frozen_snapshot_blocks_resume_before_any_submission(
    tmp_path, fake_submit, monkeypatch
):
    reus_manager.launch_from_config(launch_args(tmp_path))
    campaign = reus_manager._load_campaign(tmp_path / "run")
    snapshot = Path(campaign["worker_config"])
    snapshot.write_text(snapshot.read_text() + "# edited after launch\n")
    count = len(fake_submit)
    monkeypatch.setattr(
        reus_manager,
        "_query_slurm",
        lambda _: {i: {"state": "FAILED"} for i in (101, 102, 103)},
    )
    with pytest.raises(RuntimeError, match="config is missing or changed"):
        reus_manager.main(["resume", str(tmp_path / "run")])
    assert len(fake_submit) == count
