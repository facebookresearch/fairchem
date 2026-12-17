"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

from unittest.mock import Mock

from omegaconf import OmegaConf

from fairchem.core.components.train.train_runner import TrainEvalRunner
from fairchem.core.launchers import slurm_launch
from fairchem.core.launchers.api import (
    DeviceType,
    JobConfig,
    RunType,
    SchedulerConfig,
    SchedulerType,
    SlurmEnv,
)


def test_environment_report_follows_distributed_setup(tmp_path, monkeypatch) -> None:
    events = []
    runner = Mock()
    config = OmegaConf.create(
        {
            "job": {
                "metadata": {
                    "log_dir": str(tmp_path),
                    "commit": "abc123",
                    "slurm_env": {},
                },
                "timestamp_id": "timestamp",
                "scheduler": {"mode": "local"},
                "graph_parallel": {"group_size": 1},
                "logger": None,
                "debug": False,
                "seed": 0,
                "deterministic": False,
                "runner_state_path": None,
            },
            "runner": {},
        }
    )
    slurm_environment = SlurmEnv(
        job_id="123_4",
        array_job_id="123",
        array_task_id="4",
        restart_count="1",
    )

    monkeypatch.setattr(slurm_launch, "_get_slurm_env", lambda: slurm_environment)
    monkeypatch.setattr(slurm_launch, "setup_env_vars", lambda: None)
    monkeypatch.setattr(slurm_launch, "setup_logging", lambda: None)
    monkeypatch.setattr(slurm_launch, "map_job_config_to_dist_config", lambda _: {})
    monkeypatch.setattr(
        slurm_launch.distutils, "setup", lambda _: events.append("setup")
    )
    monkeypatch.setattr(
        slurm_launch.distutils, "synchronize", lambda: events.append("synchronize")
    )
    monkeypatch.setattr(slurm_launch.distutils, "is_master", lambda: False)
    monkeypatch.setattr(
        slurm_launch.distutils, "cleanup", lambda: events.append("cleanup")
    )

    def record_environment_report(**kwargs):
        events.append("environment")
        assert kwargs == {
            "log_dir": str(tmp_path),
            "run_type": "run",
            "timestamp_id": "timestamp",
            "submission_commit": "abc123",
        }

    monkeypatch.setattr(
        slurm_launch, "write_environment_report", record_environment_report
    )
    monkeypatch.setattr(slurm_launch, "_set_seeds", lambda _: None)
    monkeypatch.setattr(slurm_launch.hydra.utils, "instantiate", lambda _: runner)
    monkeypatch.setattr(slurm_launch.SlurmSPMDProgram, "_init_logger", lambda _: None)

    slurm_launch.SlurmSPMDProgram()(config, RunType.RUN)

    assert events == ["setup", "synchronize", "environment", "cleanup"]
    runner.load_state.assert_called_once_with(None)
    runner.run.assert_called_once_with()


def test_training_node_failure_requeue_uses_newest_checkpoint(tmp_path, monkeypatch):
    """
    A stale preemption symlink must not override newer training progress.
    """
    config = OmegaConf.create(
        {
            "job": OmegaConf.structured(
                JobConfig(
                    run_dir=str(tmp_path),
                    timestamp_id="training-resume",
                    device_type=DeviceType.CPU,
                    scheduler=SchedulerConfig(mode=SchedulerType.SLURM),
                )
            ),
            "runner": {},
        }
    )
    unit = Mock()
    runner = TrainEvalRunner([], [], unit)
    runner.job_config = config.job
    checkpoint_dir = tmp_path / "training-resume" / "checkpoints"
    preemption_state = config.job.metadata.preemption_checkpoint_dir

    step_10 = checkpoint_dir / "step_10"
    step_10.mkdir(parents=True)
    (step_10 / ".metadata").touch()
    assert runner.save_state(preemption_state, is_preemption=True)

    # Resumed training writes newer checkpoints without updating the symlink.
    step_100 = checkpoint_dir / "step_100"
    step_100.mkdir()
    (step_100 / ".metadata").touch()

    # An abrupt node failure skips the checkpoint callback. The launcher must
    # preserve training's newest-checkpoint discovery when the payload has None.
    assert config.job.runner_state_path is None
    monkeypatch.setattr(slurm_launch, "setup_env_vars", Mock())
    monkeypatch.setattr(slurm_launch, "setup_logging", Mock())
    monkeypatch.setattr(slurm_launch, "write_environment_report", Mock())
    monkeypatch.setattr(
        slurm_launch,
        "_get_slurm_env",
        lambda: SlurmEnv(job_id="123", restart_count="1"),
    )
    monkeypatch.setattr(slurm_launch.distutils, "setup", Mock())
    monkeypatch.setattr(slurm_launch.distutils, "synchronize", Mock())
    monkeypatch.setattr(slurm_launch.distutils, "cleanup", Mock())
    monkeypatch.setattr(slurm_launch.hydra.utils, "instantiate", lambda _: runner)
    monkeypatch.setattr(runner, "run", Mock())

    slurm_launch.SlurmSPMDProgram()(config)

    unit.load_state.assert_called_once_with(str(step_100))
