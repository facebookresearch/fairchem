"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import tomllib
from fairchem.applications.enzyme_catalysis.cli import reus_manager, run_sim
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict
from omegaconf.errors import MissingMandatoryValue

SYSTEMS = Path(run_sim.__file__).resolve().parents[1] / "systems"


def campaign_config(reaction, tmp_path):
    run_sim._register_resolvers()
    with initialize_config_dir(
        version_base=None, config_dir=str(SYSTEMS / f"petase/{reaction}/configs/reus")
    ):
        return compose(
            config_name="reus",
            overrides=[
                "campaign_id=unified-test",
                "campaign.worker_count=2",
                f"data_root={tmp_path / 'data'}",
                f"output={tmp_path / 'output'}",
            ],
        )


@pytest.mark.parametrize("reaction", ["acylation", "deacylation"])
def test_yaml_campaign_route_submits_roles_not_recursive_campaigns(
    tmp_path, monkeypatch, reaction
):
    cfg = campaign_config(reaction, tmp_path)
    cfg.worker.ranks_per_worker = 8
    cfg.worker.function.group_size = 8
    cfg.worker.function.gp_config = {
        "group_size": 8,
        "mode": "all_to_all",
        "partition": "spatial",
    }
    with open_dict(cfg.worker):
        cfg.worker.gpus_per_node = 8
    calls = []

    def submit(config, checkpoint_path, overrides, environment):
        with initialize_config_dir(version_base=None, config_dir=str(config.parent)):
            child = compose(
                config_name=config.stem, overrides=[*overrides, "++reus=false"]
            )
        child = OmegaConf.to_container(child, resolve=True, throw_on_missing=True)
        assert child["reus"] is False
        assert child["cluster"] is True
        assert child["data_root"] == str(tmp_path / "data")
        assert environment["FAIRCHEM_ENZYME_DATA_ROOT"] == str(tmp_path / "data")
        calls.append((child, checkpoint_path))
        return 100 + len(calls), ["run-sim", *overrides]

    monkeypatch.setattr(reus_manager, "_submit", submit)
    run_sim.main.__wrapped__(cfg)
    root = tmp_path / "output/petase/results/unified-test"
    campaign = json.loads((root / "reus_campaign.json").read_text())
    assert [job["role"] for job in campaign["jobs"]] == [
        "coordinator",
        "worker",
        "worker",
    ]
    assert len(calls) == 3
    assert calls[1][0]["function"]["worker_id"] == 0
    assert calls[2][0]["function"]["worker_id"] == 1
    assert calls[1][0]["workers"] == 8
    assert calls[1][0]["function"]["group_size"] == 8
    assert calls[1][0]["function"]["gp_config"] == {
        "group_size": 8,
        "mode": "all_to_all",
        "partition": "spatial",
    }
    assert all(
        child["function"]["simulation_output_path"] == str(root) for child, _ in calls
    )
    assert "seed_spec" not in calls[1][0]["function"]
    assert "indices" not in calls[0][0]["function"]["seed_spec"]
    assert all(
        "seed_index" in window
        for window in calls[0][0]["function"]["window_registry"]["windows"]
    )
    assert calls[0][0]["function"]["rc_period"] is None
    recorded = OmegaConf.load(root / "campaign_config.yaml")
    assert recorded.reus is True
    assert recorded.campaign.worker_count == 2
    assert (root / "launch_configs/coordinator.yaml").exists()
    assert (root / "launch_configs/worker.yaml").exists()


@pytest.mark.parametrize("flag", [False, None])
def test_ordinary_yaml_route_is_unchanged(tmp_path, monkeypatch, flag):
    cfg = OmegaConf.create(
        {
            "name": "ordinary",
            "output": str(tmp_path),
            "cluster": False,
            "workers": 1,
            "function": {"_target_": "unused", "_partial_": True},
        }
    )
    if flag is not None:
        cfg.reus = flag
    calls = []
    monkeypatch.setattr(
        run_sim.hydra.utils,
        "instantiate",
        lambda _: lambda **kwargs: calls.append(kwargs),
    )
    monkeypatch.setattr(
        reus_manager,
        "launch_from_config",
        lambda _: pytest.fail("ordinary simulation routed to REUS"),
    )
    run_sim.main.__wrapped__(cfg)
    assert len(calls) == 1
    assert calls[0]["local"] is True
    assert (Path(calls[0]["output_path"]) / "config.yaml").is_file()


def test_reus_boolean_and_cluster_requirements(tmp_path, monkeypatch):
    monkeypatch.setattr(
        reus_manager,
        "_submit",
        lambda *args: pytest.fail("should fail before submission"),
    )
    with pytest.raises(ValueError, match="boolean"):
        run_sim.main.__wrapped__(OmegaConf.create({"reus": "true"}))
    cfg = campaign_config("acylation", tmp_path)
    cfg.cluster = False
    with pytest.raises(ValueError, match="cluster=true"):
        run_sim.main.__wrapped__(cfg)
    cfg.cluster = True
    cfg.campaign.worker_count = 0
    with pytest.raises(ValueError, match="positive integer"):
        run_sim.main.__wrapped__(cfg)


def test_invalid_worker_or_shared_values_fail_before_any_submission(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        reus_manager, "_submit", lambda *args: pytest.fail("invalid campaign submitted")
    )
    cfg = campaign_config("acylation", tmp_path)
    cfg.campaign.worker_count = "???"
    with pytest.raises(MissingMandatoryValue):
        reus_manager.launch_from_config(cfg)
    cfg.campaign.worker_count = 2
    with open_dict(cfg.worker.function):
        cfg.worker.function.nonexistent_option = 123
    with pytest.raises(ValueError, match="Unknown worker"):
        reus_manager.launch_from_config(cfg)
    del cfg.worker.function.nonexistent_option
    cfg.worker.function.temperature_K = 300
    with pytest.raises(ValueError, match="shared temperature"):
        reus_manager.launch_from_config(cfg)
    cfg.worker.function.temperature_K = "${temperature_K}"
    with open_dict(cfg.worker.function):
        cfg.worker.function.seed_spec = {"kind": "pdb", "pdb_path": "unused"}
    with pytest.raises(ValueError, match="coordinator"):
        reus_manager.launch_from_config(cfg)
    del cfg.worker.function.seed_spec
    with open_dict(cfg.coordinator.function.window_registry.windows[0]):
        del cfg.coordinator.function.window_registry.windows[0].seed_index
    with pytest.raises(ValueError, match="seed_index"):
        reus_manager.launch_from_config(cfg)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("_partial_", "true"),
        ("_partial_", False),
        ("_args_", [123]),
        ("_recursive_", False),
        ("_convert_", "invalid"),
        ("_not_hydra", True),
    ],
)
def test_bad_role_instantiation_flags_fail_before_launch(
    tmp_path, monkeypatch, key, value
):
    cfg = campaign_config("acylation", tmp_path)
    with open_dict(cfg.worker.function):
        cfg.worker.function[key] = value
    monkeypatch.setattr(
        reus_manager, "_submit", lambda *args: pytest.fail("invalid role submitted")
    )
    with pytest.raises(ValueError):
        reus_manager.launch_from_config(cfg)
    assert not (
        tmp_path / "output/petase/results/unified-test/reus_campaign.json"
    ).exists()


def test_managed_launch_rejects_checkpoint_path_and_role_cluster_override(
    tmp_path, monkeypatch
):
    cfg = campaign_config("acylation", tmp_path)
    monkeypatch.setattr(
        reus_manager, "_submit", lambda *args: pytest.fail("invalid config submitted")
    )
    with open_dict(cfg):
        cfg.checkpoint_path = str(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="campaign.run_root"):
        reus_manager.launch_from_config(cfg)
    del cfg.checkpoint_path
    with open_dict(cfg.worker):
        cfg.worker.cluster = False
    with pytest.raises(ValueError, match="shared campaign fields"):
        reus_manager.launch_from_config(cfg)
    del cfg.worker.cluster
    with open_dict(cfg.worker):
        cfg.worker.checkpoint_path = str(tmp_path / "invalid-worker-root")
    with pytest.raises(ValueError, match="shared campaign fields"):
        reus_manager.launch_from_config(cfg)


def test_relative_data_root_is_resolved_before_child_snapshots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = campaign_config("acylation", tmp_path)
    cfg.data_root = "./data"
    role = reus_manager.build_role_config(cfg, "coordinator")
    assert role.data_root == str(tmp_path / "data")
    assert role.function.seed_spec.traj_path.startswith(str(tmp_path / "data"))
    cfg.coordinator.function.seed_spec.traj_path = "./explicit-seed.traj"
    role = reus_manager.build_role_config(cfg, "coordinator")
    assert role.function.seed_spec.traj_path == str(tmp_path / "explicit-seed.traj")


@pytest.mark.parametrize("role", ["worker", "coordinator"])
@pytest.mark.parametrize("count", [0, -1, True, 1.5, "1"])
def test_invalid_ranks_per_worker_rejected(tmp_path, role, count):
    cfg = campaign_config("acylation", tmp_path)
    cfg[role].ranks_per_worker = count
    with pytest.raises(ValueError, match="ranks_per_worker must be a positive integer"):
        reus_manager.build_role_config(cfg, role)


def test_rank_name_translates_to_internal_workers_and_rejects_legacy_alias(tmp_path):
    cfg = campaign_config("acylation", tmp_path)
    cfg.worker.ranks_per_worker = 8
    role = reus_manager.build_role_config(cfg, "worker")
    assert role.workers == 8
    assert "ranks_per_worker" not in role
    assert reus_manager.build_role_config(cfg, "coordinator").workers == 1
    cfg.worker.function.group_size = 16
    with pytest.raises(ValueError, match="smaller than group_size"):
        reus_manager.build_role_config(cfg, "worker")
    cfg.worker.function.group_size = 1
    with open_dict(cfg.worker):
        cfg.worker.workers = 8
    with pytest.raises(ValueError, match="Use worker.ranks_per_worker"):
        reus_manager.build_role_config(cfg, "worker")


@pytest.mark.parametrize("key", ["colvar_stride", "time_step_fs"])
def test_removed_noop_options_rejected_by_unified_launcher(tmp_path, monkeypatch, key):
    cfg = campaign_config("acylation", tmp_path)
    role = "worker" if key == "colvar_stride" else "coordinator"
    with open_dict(cfg[role].function):
        cfg[role].function[key] = 10
    monkeypatch.setattr(
        reus_manager, "_submit", lambda *args: pytest.fail("obsolete option submitted")
    )
    with pytest.raises(ValueError, match=f"Unknown {role} options"):
        reus_manager.launch_from_config(cfg)


def test_direct_role_selection_uses_same_yaml(tmp_path, monkeypatch):
    cfg = campaign_config("acylation", tmp_path)
    cfg.reus_role = "worker"
    cfg.worker_id = 7
    cfg.cluster = False
    monkeypatch.setattr(
        reus_manager,
        "launch_from_config",
        lambda _: pytest.fail("must execute one role"),
    )
    calls = []
    monkeypatch.setattr(
        run_sim.hydra.utils,
        "instantiate",
        lambda fn: lambda **kwargs: calls.append((fn.worker_id, kwargs)),
    )
    run_sim.main.__wrapped__(cfg)
    assert len(calls) == 1
    assert calls[0][0] == 7
    assert calls[0][1]["local"] is True


@pytest.mark.parametrize("verb", ["status", "resume", "stop"])
def test_management_uses_same_executable(tmp_path, monkeypatch, verb):
    args = [verb, str(tmp_path)] + (["--yes"] if verb == "stop" else [])
    monkeypatch.setattr(sys, "argv", ["run-sim", *args])
    calls = []
    monkeypatch.setattr(reus_manager, "main", lambda argv: calls.append(argv))
    run_sim.cli()
    assert calls == [args]


def test_only_one_entry_point_and_help_lists_yaml_switch(monkeypatch, capsys):
    package = Path(run_sim.__file__).resolve().parents[5]
    while not (package / "pyproject.toml").is_file():
        package = package.parent
    assert tomllib.loads((package / "pyproject.toml").read_text())["project"][
        "scripts"
    ] == {"run-sim": "fairchem.applications.enzyme_catalysis.cli.run_sim:cli"}
    monkeypatch.setattr(sys, "argv", ["run-sim", "--help"])
    run_sim.cli()
    help_text = capsys.readouterr().out
    assert "reus: true" in help_text
    assert "run-sim status" in help_text


def test_cli_package_uses_requested_module_names():
    root = Path(run_sim.__file__).resolve().parents[1]
    assert Path(run_sim.__file__).name == "run_sim.py"
    assert Path(reus_manager.__file__).name == "reus_manager.py"
    assert Path(run_sim.__file__).parent == root / "cli"
    assert not (root / "cluster").exists()
    assert not (root / "cli/run_cluster.py").exists()
    assert not (root / "cli/reus.py").exists()


def test_real_cli_dry_run_composes_campaign_without_submission(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "fairchem.applications.enzyme_catalysis.cli.run_sim",
            "--config-path",
            str(SYSTEMS / "petase/acylation/configs/reus"),
            "--config-name",
            "reus",
            "--cfg",
            "job",
            "--resolve",
            "campaign_id=dry-run",
            "campaign.worker_count=2",
            f"data_root={tmp_path}",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    resolved = OmegaConf.create(result.stdout)
    assert resolved.reus is True
    assert resolved.campaign.worker_count == 2
    assert "seed_spec" not in resolved.worker.function
    assert resolved.data_root == str(tmp_path)
    assert not (tmp_path / "reus_campaign.json").exists()
