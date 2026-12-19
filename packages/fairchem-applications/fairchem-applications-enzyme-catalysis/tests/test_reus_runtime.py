"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import functools
import math
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.io import Trajectory
from fairchem.applications.enzyme_catalysis.common.reus import (
    bias_energy,
    swap_accept,
    swap_delta,
)
from fairchem.applications.enzyme_catalysis.common.reus import replica_worker as replica
from fairchem.applications.enzyme_catalysis.common.reus import (
    reus_coordinator as scheduler,
)
from fairchem.applications.enzyme_catalysis.common.reus import reus_core as core
from fairchem.applications.enzyme_catalysis.common.reus import reus_state as state_io


def test_metropolis_sign_and_periodic_bias():
    assert swap_delta(0, 1, 0, 2, 1, 2) == -2
    assert not swap_accept(0, 1, 0, 2, 1, 2, 1, 0.2)
    assert swap_accept(0, 1, 0, 2, 1, 2, 1, 0.1)
    assert swap_accept(1, 0, 0, 2, 1, 2, 1, 0.999)
    assert bias_energy(
        math.pi - 0.01, -math.pi + 0.01, 2, 2 * math.pi
    ) == pytest.approx(0.0004)
    assert swap_delta(0.2, 0.8, 0, 2, 1, 9) == pytest.approx(
        -swap_delta(0.8, 0.2, 0, 2, 1, 9)
    )


def test_pair_rng_is_independent_of_worker_completion_order():
    expected = np.random.default_rng(123 + 6).random(3)
    assert [core.pair_uniform(123, 6, i) for i in range(3)] == pytest.approx(expected)


def registry():
    return core.normalize_window_registry(
        {
            "version": 3,
            "windows": [
                {"id": 0, "center": 0, "kappa": 20},
                {"id": 2, "center": 1, "kappa": 20},
                {
                    "id": 7,
                    "center": 0.5,
                    "kappa": 80,
                    "active_from": 4,
                    "seed_index": 0,
                },
            ],
        }
    )


def test_stable_ids_activation_deactivation_and_terminal_round():
    windows = {w["id"]: w for w in registry()["windows"]}
    assert core.active_neighbor_pairs(windows, 2) == [(0, 2)]
    assert core.active_neighbor_pairs(windows, 4) == [(0, 7)]
    assert core.active_neighbor_pairs(windows, 5) == [(7, 2)]
    assert core._terminal_round(windows, 20) == 24
    windows[7]["inactive_from"] = 6
    assert core.active_neighbor_pairs(windows, 6) == [(0, 2)]
    assert core.window_target_round(windows[7], 100) == 6


def test_append_and_round_safe_registry_updates(tmp_path):
    path = tmp_path / "windows.json"
    initial = core.registry_from_ladder([[0, 20], [1, 20]])
    state_io._atomic_write_json(path, initial)
    addition = state_io.append_window_registry(
        path, center=0.5, kappa=80, window_id=9, seed_index=3
    )
    assert addition["id"] == 9
    current = {w["id"]: w for w in initial["windows"]}
    requested = state_io._load_json(path)
    merged, additions, _ = core.merge_registry_updates(
        current, requested, first_safe_round=7
    )
    assert merged[9]["active_from"] == 7
    assert additions == [merged[9]]
    requested["windows"] = [dict(window) for window in merged.values()]
    requested["windows"][0]["inactive_from"] = 4
    merged, _, deactivations = core.merge_registry_updates(
        merged, requested, first_safe_round=8
    )
    assert deactivations[0]["inactive_from"] == 8
    assert not core.window_is_active(merged[0], 8)
    requested["windows"] = [dict(window) for window in merged.values()]
    requested["windows"][0].pop("inactive_from")
    with pytest.raises(ValueError, match="immutable field inactive_from"):
        core.merge_registry_updates(merged, requested, first_safe_round=9)
    with pytest.raises(ValueError, match="append-only"):
        core.merge_registry_updates(merged, initial, first_safe_round=9)


@pytest.mark.parametrize(
    "change",
    [
        {"center": float("nan")},
        {"kappa": -1},
        {"active_from": -1},
        {"active_from": 3, "inactive_from": 2},
    ],
)
def test_registry_rejects_invalid_scientific_parameters(change):
    with pytest.raises(ValueError):
        core.normalize_window_registry(
            {"windows": [{"id": 0, "center": 0, "kappa": 1, **change}]}
        )


def test_registry_rejects_duplicate_ids_and_biases():
    for windows in [
        [{"id": 0, "center": 0, "kappa": 1}] * 2,
        [{"id": 0, "center": 0, "kappa": 1}, {"id": 1, "center": 0, "kappa": 1}],
    ]:
        with pytest.raises(ValueError):
            core.normalize_window_registry({"windows": windows})
    assert (
        len(
            core.normalize_window_registry(
                {
                    "windows": [
                        {"id": 0, "center": 0, "kappa": 1},
                        {"id": 1, "center": 0, "kappa": 2},
                    ]
                }
            )["windows"]
        )
        == 2
    )


def test_atomic_write_failure_preserves_previous_file(tmp_path):
    path = tmp_path / "state.json"
    state_io._atomic_write_json(path, {"value": 1})
    with pytest.raises(RuntimeError), state_io._atomic_file(path) as handle:
        handle.write("incomplete")
        raise RuntimeError("interrupted")
    assert state_io._load_json(path) == {"value": 1}
    assert list(tmp_path.glob(".state.json.*")) == []


@pytest.mark.parametrize("interruption", ["checkpoint", "publication"])
def test_interrupted_two_window_transaction_replays_once(
    tmp_path, monkeypatch, interruption
):
    windows = {
        w["id"]: w for w in core.registry_from_ladder([[0, 2], [1, 2]])["windows"]
    }
    directories = [
        Path(state_io._window_dir(tmp_path, "test", w)) for w in windows.values()
    ]
    for i, directory in enumerate(directories):
        attempt = state_io._sample_attempt(directory, f"chosen-{i}")
        attempt.mkdir(parents=True)
        (attempt / "COLVAR").write_text(f"committed for window {i}\n")
        state_io._seal_sample_attempt(attempt, 3, 400 - 10 * i)
    transaction = tmp_path / "async_pair_transaction.npz"
    state_io._atomic_save_npz(
        transaction,
        committed=0,
        next_round=4,
        left_id=0,
        left_pos=np.ones((1, 3)),
        left_mom=np.full((1, 3), 2),
        left_md_step=400,
        left_token="chosen-0",
        right_id=1,
        right_pos=np.full((1, 3), 3),
        right_mom=np.full((1, 3), 4),
        right_md_step=390,
        right_token="chosen-1",
        exchange_line="3 1 0 1 0.0 1.0 -2 0",
    )
    save = state_io._save_restart

    def interrupted(path, state, next_round):
        if "w01" in str(path):
            raise RuntimeError("crash after first restart")
        save(path, state, next_round)

    if interruption == "checkpoint":
        with monkeypatch.context() as patch:
            patch.setattr(state_io, "_save_restart", interrupted)
            with pytest.raises(RuntimeError, match="crash after first restart"):
                state_io._recover_pair_transaction(
                    transaction, tmp_path, "test", windows
                )
        assert not any((directory / "samples").exists() for directory in directories)
        # A crash during log append must not leave a truncated receipt.
        (tmp_path / "exchange.log").write_text(
            "# round parity i j rc_i rc_j delta accepted\n3 1 0"
        )
    else:
        rename = state_io.os.rename

        def interrupt_publication(src, dst):
            if Path(dst).parent.parent == directories[1]:
                raise RuntimeError("crash after first sample publication")
            rename(src, dst)

        with monkeypatch.context() as patch:
            patch.setattr(state_io.os, "rename", interrupt_publication)
            with pytest.raises(
                RuntimeError, match="crash after first sample publication"
            ):
                state_io._recover_pair_transaction(
                    transaction, tmp_path, "test", windows
                )
        assert (directories[0] / "samples/round-00000003/COLVAR").is_file()
        assert not (directories[1] / "samples/round-00000003").exists()
        assert all((d / "async_reus_restart.npz").is_file() for d in directories)
    assert state_io._recover_pair_transaction(transaction, tmp_path, "test", windows)
    for i, directory in enumerate(directories):
        visible = list((directory / "samples").iterdir())
        assert len(visible) == 1
        assert (visible[0] / "COLVAR").read_text() == f"committed for window {i}\n"
    assert not state_io._recover_pair_transaction(
        transaction, tmp_path, "test", windows
    )
    assert state_io._read_exchange_counts(tmp_path / "exchange.log") == (1, 0)
    for window_id, position, momentum, step in [(0, 1, 2, 400), (1, 3, 4, 390)]:
        restart = state_io._load_restart(
            Path(
                state_io._window_dir(tmp_path, "test", windows[window_id]),
                "async_reus_restart.npz",
            )
        )
        assert restart["next_round"] == 4
        assert restart["md_step"] == step
        assert np.all(restart["positions"] == position)
        assert np.all(restart["momenta"] == momentum)


def test_assignment_lease_heartbeat_and_token_checks(tmp_path):
    metadata = {"worker_id": 4, "assigned_time": 100}
    live = {
        "4": {
            "campaign_id": "test",
            "status": "running",
            "token": "token",
            "heartbeat_age_s": 1,
        }
    }
    assert (
        state_io._assignment_expiration_reason(
            "token", metadata, live, 500, 300, 3600, "test"
        )
        is None
    )
    assert (
        state_io._assignment_expiration_reason(
            "other", metadata, live, 500, 300, 3600, "test"
        )
        == "worker_abandoned_assignment"
    )
    assert (
        state_io._assignment_expiration_reason(
            "token", metadata, live, 3701, 300, 3600, "test"
        )
        == "task_timeout"
    )
    live["4"]["heartbeat_age_s"] = 301
    assert (
        state_io._assignment_expiration_reason(
            "token", metadata, live, 500, 300, 3600, "test"
        )
        == "worker_heartbeat_timeout"
    )
    control = str(tmp_path)
    path = state_io._assignment_path(control, 4)
    state_io._atomic_write_json(path, {"token": "new", "campaign_id": "test"})
    state_io._cancel_assignment(control, metadata, "old")
    assert not state_io._load_json(path).get("cancelled")
    state_io._cancel_assignment(control, metadata, "new")
    assert state_io._load_json(path)["cancelled"]


def result(window_id=0, round_idx=0, token="token", step=2):
    return {
        "window_id": window_id,
        "round": round_idx,
        "positions": np.full((1, 3), float(window_id)),
        "momenta": np.full((1, 3), float(window_id + 1)),
        "rc": float(window_id),
        "md_step": step,
        "token": token,
        "campaign_id": "test",
        "result_protocol": state_io._WORKER_MAILBOX_PROTOCOL,
        "seed_spec_json": core._seed_identity({"kind": "pdb", "pdb_path": "unused"}),
    }


def test_result_publication_is_token_fenced(tmp_path):
    assignment = {
        "token": "token",
        "campaign_id": "test",
        "result_protocol": state_io._WORKER_MAILBOX_PROTOCOL,
        "seed_spec": core._normalize_seed_spec({"kind": "pdb", "pdb_path": "unused"}),
        "window": {"id": 0, "center": 0.0, "kappa": 1.0},
    }
    path = state_io._assignment_path(str(tmp_path), 7)
    stopped = state_io._campaign_marker(tmp_path, "stopped", "test")
    state_io._atomic_write_json(path, assignment)
    data = result()
    data.pop("token")
    data.pop("campaign_id")
    state_io._publish_result(str(tmp_path), 7, assignment, data, stopped)
    assert state_io._completed_result_paths(str(tmp_path), "other", 7, "test") is None
    assert state_io._completed_result_paths(str(tmp_path), "token", 7, "other") is None
    paths = state_io._completed_result_paths(str(tmp_path), "token", 7, "test")
    assert state_io._load_result(paths[0])["token"] == "token"
    state_io._atomic_write_json(path, {"token": "new", "campaign_id": "test"})
    with pytest.raises(state_io.LeaseLost):
        state_io._publish_result(str(tmp_path), 7, assignment, data, stopped)
    assert len(list((tmp_path / "results").glob("*.npz"))) == 1


@pytest.fixture()
def fake_engine(monkeypatch):
    calls = []

    class Engine:
        def __init__(self, **kwargs):
            pass

        def run_chunk(
            self,
            window,
            state,
            round_idx,
            tau,
            check_lease=None,
            *,
            seed_spec,
            sample_dir,
        ):
            assert core._normalize_seed_spec(seed_spec, concrete=True) == seed_spec
            check_lease()
            calls.append((window["id"], round_idx))
            data = result(
                window["id"], round_idx, step=(state["md_step"] if state else 0) + tau
            )
            if state is not None:
                data["positions"] = state["positions"].copy()
                data["momenta"] = state["momenta"].copy()
            data.pop("token")
            data.pop("campaign_id")
            check_lease()
            return data

    monkeypatch.setattr(replica, "ReplicaWorker", Engine)
    return calls


def run_pool(
    tmp_path,
    *,
    windows=None,
    n_rounds=3,
    running_workers=1,
    distinct_metadata=False,
    rc_period=None,
    seed_spec=None,
    worker_options=None,
    exchange_units="eV",
    chunk_steps=2,
    join_timeout=5,
):
    errors, output = [], {}
    common = {
        "campaign_id": "test",
        "label": "test",
        "temperature_K": 300,
    }

    def invoke(function, **kwargs):
        try:
            value = function(**kwargs)
            if isinstance(value, dict):
                output.update(value)
        except Exception as exc:
            errors.append(exc)

    threads = [
        threading.Thread(
            target=invoke,
            args=(replica.run_reus_worker,),
            daemon=True,
            kwargs={
                "output_path": str(
                    tmp_path / f"worker-{i}-metadata" if distinct_metadata else tmp_path
                ),
                "simulation_output_path": str(tmp_path),
                "workers": 1,
                "worker_id": i,
                "dynamics": None,
                "plumed": None,
                "model_name": "unused",
                "task_name": "omol",
                "settings": None,
                "charge": 0,
                "spin": 1,
                "traj_interval": 1000,
                "base_seed": 20260822,
                "poll_s": 0.005,
                "heartbeat_s": 0.01,
                **common,
                **(worker_options or {}),
            },
        )
        for i in range(running_workers)
    ]
    coordinator = threading.Thread(
        target=invoke,
        args=(scheduler.run_reus_coordinator,),
        daemon=True,
        kwargs={
            "output_path": str(
                tmp_path / "coordinator-metadata" if distinct_metadata else tmp_path
            ),
            "simulation_output_path": str(tmp_path) if distinct_metadata else None,
            "workers": 1,
            "tau": chunk_steps,
            "n_rounds": n_rounds,
            "ladder": [[0, 0], [1, 0], [2, 0], [3, 0]],
            "window_registry": windows,
            "seed_spec": seed_spec or {"kind": "pdb", "pdb_path": "unused"},
            "units": exchange_units,
            "rc_period": rc_period,
            "poll_s": 0.005,
            "registry_poll_s": 0.005,
            "worker_timeout_s": 2,
            "task_timeout_s": 10,
            **common,
        },
    )
    for thread in [*threads, coordinator]:
        thread.start()
    try:
        coordinator.join(join_timeout)
        assert not coordinator.is_alive(), f"coordinator hung: {errors}"
        assert not errors
    finally:
        state_io._atomic_write_json(
            state_io._campaign_marker(tmp_path / "async_gp_control", "stopped", "test"),
            {},
        )
        for thread in [*threads, coordinator]:
            thread.join(2)
    assert not any(thread.is_alive() for thread in [*threads, coordinator])
    assert not errors
    return output, state_io._load_json(tmp_path / "async_gp_status.json")


def _harmonic_us_steps(x, center, spring, steps, rng):
    """Exact correlated transition for reduced U(x) = x²/2 + spring*(x-center)²/2."""
    mean = spring * center / (1.0 + spring)
    variance = 1.0 / (1.0 + spring)
    rho = 0.8
    samples = rng.normal(scale=math.sqrt(variance * (1.0 - rho**2)), size=steps)
    for i in range(steps):
        x = mean + rho * (x - mean) + samples[i]
        samples[i] = x
    return samples


@pytest.fixture(scope="module")
def harmonic_samples(tmp_path_factory):
    with pytest.MonkeyPatch.context() as monkeypatch:
        return _collect_harmonic_samples(
            tmp_path_factory.mktemp("harmonic-reus"), monkeypatch
        )


def _collect_harmonic_samples(tmp_path, monkeypatch):
    thermal_energy = 0.008314462618 * 300  # kJ/mol, independent of the REUS constant
    centers = np.array([-2.0, -0.65, 0.65, 2.0])
    springs = np.array([2.0, 3.0, 2.5, 1.75])  # kBT per x²
    windows = [
        {
            "id": i,
            "center": float(center),
            "kappa": float(k * thermal_energy),
            "active_from": 0,
        }
        for i, (center, k) in enumerate(zip(centers, springs, strict=True))
    ]
    rounds, steps, discard = 48, 128, 4

    class HarmonicWorker:
        # Substitute only the MD propagator. Keep real worker dispatch, swaps,
        # restart states and commit-gated publication of samples.
        def __init__(self, **kwargs):
            pass

        def run_chunk(
            self,
            window,
            state,
            round_idx,
            tau,
            check_lease=None,
            *,
            seed_spec,
            sample_dir,
        ):
            check_lease()
            wid, center = window["id"], window["center"]
            x = center if state is None else state["positions"][0, 0]
            rng = np.random.default_rng(np.random.SeedSequence([3811, wid, round_idx]))
            samples = _harmonic_us_steps(
                x, center, window["kappa"] / thermal_energy, tau, rng
            )
            np.save(sample_dir / "rc.npy", samples, allow_pickle=False)
            check_lease()
            return {
                "window_id": wid,
                "round": round_idx,
                "positions": np.array([[samples[-1], 0.0, 0.0]]),
                "momenta": np.zeros((1, 3)),
                "rc": float(samples[-1]),
                "md_step": (0 if state is None else state["md_step"]) + tau,
            }

    monkeypatch.setattr(replica, "ReplicaWorker", HarmonicWorker)
    result, status = run_pool(
        tmp_path,
        windows={"windows": windows},
        n_rounds=rounds,
        chunk_steps=steps,
        exchange_units="kJ",
        running_workers=2,
        join_timeout=20,
    )
    assert status["rounds"] == {str(w["id"]): rounds for w in windows}
    assert result["attempts"] == (rounds // 2) * 3
    assert 0 < result["accepts"] < result["attempts"]

    reus, standard = [], []
    for w, spring in zip(windows, springs, strict=True):
        wid, center = w["id"], w["center"]
        samples = Path(state_io._window_dir(tmp_path, "test", w), "samples")
        segments = sorted(samples.glob("round-*/rc.npy"))
        assert len(segments) == rounds
        assert [f.parent.name for f in segments] == [
            f"round-{r:08d}" for r in range(rounds)
        ]
        values = [np.load(f, allow_pickle=False) for f in segments[discard:]]
        assert all(v.shape == (steps,) for v in values)
        reus.append(np.concatenate(values))
        # Standard US is a separate chain for each fixed restraint. It does
        # not use the REUS runtime with exchange turned off.
        rng = np.random.default_rng(np.random.SeedSequence([1703, wid]))
        independent = _harmonic_us_steps(center, center, spring, rounds * steps, rng)
        standard.append(independent[discard * steps :])
    return centers, springs, thermal_energy, reus, standard


def test_reus_and_independent_us_match_analytic_window_marginals(harmonic_samples):
    centers, springs, _, reus, standard = harmonic_samples
    expected_mean = springs * centers / (1.0 + springs)
    expected_variance = 1.0 / (1.0 + springs)
    for samples in (reus, standard):
        np.testing.assert_allclose(
            np.mean(samples, axis=1), expected_mean, atol=0.08, rtol=0
        )
        np.testing.assert_allclose(
            np.var(samples, axis=1), expected_variance, atol=0.05, rtol=0
        )


def _run_upstream_bayeswham(directory, series, centers, kappas, edges):
    """Write the upstream input format and read its reduced MAP free energy."""
    import yaml

    hist_dir = directory / "histograms"
    hist_dir.mkdir(parents=True)
    np.savetxt(
        directory / "umbrellas.txt",
        np.column_stack((np.arange(1, len(centers) + 1), centers, kappas)),
    )
    np.savetxt(directory / "edges.txt", edges[None, :])
    for i, samples in enumerate(series, start=1):
        counts, _ = np.histogram(samples, bins=edges)
        np.savetxt(hist_dir / f"hist_{i}.txt", counts[None, :], fmt="%d")
    config = {
        "umbrella_sampling": {"dim": 1, "periodicity": [0], "temperature": 300},
        "input_files": {
            "harmonic_biases": "umbrellas.txt",
            "hist_bin_edges": "edges.txt",
            "hist_dir": "histograms",
        },
        "wham": {"tolerance": 1e-12, "max_iterations": 10000},
        # Only the MAP profile is compared, not the posterior samples.
        "metropolis_hastings": {
            "steps": 1,
            "save_modulus": 1,
            "print_modulus": 1,
            "max_step_size": 0.0001,
            "random_seed": 17,
        },
        "prior": {"type": "Dirichlet", "alpha": 2.0},
    }
    (directory / "config.yaml").write_text(yaml.safe_dump(config))
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "from bayeswham.core import bayeswham; bayeswham.main()",
            "--config",
            "config.yaml",
        ],
        cwd=directory,
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    grid = np.loadtxt(directory / "hist_binCenters.txt")
    np.testing.assert_allclose(
        grid, (edges[:-1] + edges[1:]) / 2, rtol=1e-5, atol=1e-10
    )
    profile = np.loadtxt(directory / "betaF_MAP.txt")
    assert profile.shape == grid.shape
    return profile


def test_independent_us_bayeswham_recovers_harmonic_fes(tmp_path):
    """Check the estimator independently of REUS or the toy transition kernel."""
    pytest.importorskip(
        "bayeswham", reason="Install upstream BayesWHAM to check the FES"
    )
    thermal_energy = 0.008314462618 * 300  # kJ/mol
    unbiased_kappa, umbrella_kappa = 2.0, 20.0  # kJ/mol per x²
    centers = np.linspace(-2.0, 2.0, 9)
    total_kappa = unbiased_kappa + umbrella_kappa
    rng = np.random.default_rng(20260901)
    series = rng.normal(
        loc=(umbrella_kappa * centers / total_kappa)[:, None],
        scale=math.sqrt(thermal_energy / total_kappa),
        size=(len(centers), 6000),
    )
    edges = np.linspace(-2.5, 2.5, 41)
    grid = (edges[:-1] + edges[1:]) / 2
    calculated = thermal_energy * _run_upstream_bayeswham(
        tmp_path, series, centers, np.full_like(centers, umbrella_kappa), edges
    )
    analytic = 0.5 * unbiased_kappa * grid**2
    reference = np.abs(grid) <= 0.2
    interior = np.abs(grid) <= 1.75
    calculated -= calculated[reference].mean()
    analytic -= analytic[reference].mean()
    error = calculated[interior] - analytic[interior]
    assert np.sqrt(np.mean(error**2)) < 0.5  # kJ/mol


def test_reus_and_independent_us_recover_the_bayeswham_fes(tmp_path, harmonic_samples):
    pytest.importorskip(
        "bayeswham", reason="Install upstream BayesWHAM to check the FES"
    )
    centers, springs, thermal_energy, reus, standard = harmonic_samples
    edges = np.linspace(-4.0, 4.0, 33)
    interior = (edges[:-1] >= -2) & (edges[1:] <= 2)

    def aligned_fes(profile):
        f = profile[interior]
        assert np.isfinite(f).all()
        return f - f[len(f) // 2 - 1 : len(f) // 2 + 1].mean()

    gaussian_mass = np.diff([math.erf(edge / math.sqrt(2.0)) for edge in edges])
    analytic = aligned_fes(-np.log(gaussian_mass))
    kappas = springs * thermal_energy
    reus_fes = aligned_fes(
        _run_upstream_bayeswham(tmp_path / "reus", reus, centers, kappas, edges)
    )
    us_fes = aligned_fes(
        _run_upstream_bayeswham(
            tmp_path / "standard-us", standard, centers, kappas, edges
        )
    )
    # Compare each profile to the known FES as well as to each other: two
    # calculations agreeing alone could share an incorrect reweighting.
    for name, a, b in (
        ("REUS vs analytic", reus_fes, analytic),
        ("US vs analytic", us_fes, analytic),
        ("REUS vs US", reus_fes, us_fes),
    ):
        np.testing.assert_allclose(a, b, atol=0.27, rtol=0, err_msg=name)


@pytest.mark.parametrize("running_workers", [1, 2])
def test_pool_more_windows_than_workers_and_bounded_mailboxes(
    tmp_path, fake_engine, running_workers
):
    output, status = run_pool(tmp_path, running_workers=running_workers)
    assert output == {"attempts": 5, "accepts": 5, "accept_rate": 1.0}
    assert status["rounds"] == {str(i): 3 for i in range(4)}
    assert status["status"] == "complete"
    assert (
        len(list((tmp_path / "async_gp_control/results").glob("*.npz")))
        <= running_workers
    )
    assert list(tmp_path.glob("test-w*/async_reus_offer.npz")) == []
    # Exchanges move configurations and momenta, not per-window MD clocks.
    restarts = [
        state_io._load_restart(
            next(tmp_path.glob(f"test-w{i:02d}*/async_reus_restart.npz"))
        )
        for i in range(4)
    ]
    assert [state["positions"][0, 0] for state in restarts] == [3, 1, 2, 0]
    assert [state["momenta"][0, 0] for state in restarts] == [4, 2, 3, 1]
    assert all(state["md_step"] == 6 for state in restarts)


def test_predeclared_stable_id_activation_replay(tmp_path, fake_engine):
    windows = {
        "version": 4,
        "windows": [
            {"id": 0, "center": 0, "kappa": 0, "active_from": 0, "inactive_from": 2},
            {"id": 7, "center": 1, "kappa": 0, "active_from": 2, "seed_index": 0},
        ],
    }
    output, status = run_pool(tmp_path, windows=windows, n_rounds=2)
    assert output["attempts"] == 0
    assert fake_engine == [(0, 0), (0, 1), (7, 2), (7, 3)]
    assert status["rounds"] == {"0": 2, "7": 4}
    assert status["inactive_window_ids"] == [0]
    assert status["pending_activation_window_ids"] == []
    assert state_io._load_json(
        tmp_path / "async_windows.json"
    ) == core.normalize_window_registry(windows)


def test_durable_ready_offer_survives_coordinator_restart(tmp_path, fake_engine):
    state_io._freeze_seed_source(
        tmp_path / "async_gp_control", "test", {"kind": "pdb", "pdb_path": "unused"}
    )
    windows = core.registry_from_ladder([[0, 0], [1, 0]])
    offer_path = Path(
        state_io._window_dir(tmp_path, "test", windows["windows"][0]),
        "async_reus_offer.npz",
    )
    offer = result()
    attempt = state_io._sample_attempt(offer_path.parent, offer["token"])
    attempt.mkdir(parents=True)
    state_io._seal_sample_attempt(attempt, offer["round"], offer["md_step"])
    state_io._atomic_save_npz(offer_path, **offer)
    output, status = run_pool(tmp_path, windows=windows, n_rounds=1)
    assert fake_engine == [(1, 0)]
    assert status["rounds"] == {"0": 1, "1": 1}
    assert output["attempts"] == 1


def test_stale_assignment_requeued_not_accepted(tmp_path, fake_engine):
    control = tmp_path / "async_gp_control"
    source = state_io._freeze_seed_source(
        control, "test", {"kind": "pdb", "pdb_path": "unused"}
    )
    window = core.registry_from_ladder([[0, 0]])["windows"][0]
    assignment = {
        "result_protocol": state_io._WORKER_MAILBOX_PROTOCOL,
        "seed_spec": source,
        "campaign_id": "test",
        "token": "stale",
        "worker_id": 9,
        "window": window,
        "round": 0,
        "tau": 2,
        "state_path": None,
        "assigned_time": time.time() - 100,
    }
    state_io._atomic_write_json(state_io._assignment_path(str(control), 9), assignment)
    output, status = run_pool(tmp_path, windows={"windows": [window]}, n_rounds=1)
    assert output["attempts"] == 0
    assert status["requeued_assignments"] == 1
    assert state_io._load_json(state_io._assignment_path(str(control), 9))["cancelled"]
    assert fake_engine == [(0, 0)]


def test_process_locks_and_cooperative_stop(tmp_path, fake_engine):
    with (
        state_io._process_lock(tmp_path / "lock"),
        pytest.raises(state_io.LeaseLost),
        state_io._process_lock(tmp_path / "lock"),
    ):
        pass
    state_io._atomic_write_json(
        state_io._campaign_marker(tmp_path / "async_gp_control", "stopped", "test"), {}
    )
    scheduler.run_reus_coordinator(
        tmp_path,
        1,
        ladder=[[0, 0]],
        tau=2,
        n_rounds=1,
        rc_period=None,
        seed_spec={"kind": "pdb", "pdb_path": "unused"},
        temperature_K=300,
        campaign_id="test",
        label="test",
    )
    assert state_io._load_json(tmp_path / "async_gp_status.json")["status"] == "stopped"
    assert not state_io._campaign_marker(
        tmp_path / "async_gp_control", "completed", "test"
    ).exists()
    assert fake_engine == []


@pytest.mark.parametrize("paired", [False, True], ids=["unpaired", "exchange"])
def test_revoked_chunk_does_not_publish_samples(tmp_path, monkeypatch, paired):
    pytest.importorskip("plumed", reason="PLUMED Python binding is not installed")
    from ase import units
    from ase.calculators.morse import MorsePotential
    from ase.calculators.plumed import Plumed
    from ase.md.langevin import Langevin
    from fairchem.applications.enzyme_catalysis.common import dynamics

    seed = tmp_path / "seed.traj"
    atoms = Atoms("HH", positions=[[0, 0, 0], [1.1, 0, 0]], cell=[20] * 3, pbc=True)
    atoms.set_momenta([[0, 0, 0], [0.1, 0, 0]])
    with Trajectory(seed, "w") as trajectory:
        trajectory.write(atoms)
        atoms.positions[1, 0] += 0.2
        trajectory.write(atoms)
    monkeypatch.setattr(dynamics, "_build_predictor", lambda *a, **k: MorsePotential())
    clean, retry = tmp_path / "clean", tmp_path / "retry"
    timestep = units.fs
    options = {
        "dynamics": functools.partial(
            Langevin,
            timestep=timestep,
            temperature_K=300,
            friction=0.01 / units.fs,
            fixcm=False,
        ),
        "plumed": functools.partial(
            Plumed,
            input=[
                "d: DISTANCE ATOMS=1,2",
                "umbrella: RESTRAINT ARG=d AT=__CENTER__ KAPPA=__KAPPA__",
                "PRINT ARG=d FILE=OUTPUT_DIR/COLVAR STRIDE=1",
                "FLUSH STRIDE=1",
            ],
            timestep=timestep,
            kT=300 * units.kB,
        ),
        "device": "cpu",
        "traj_interval": 1,
    }
    window = {"id": 0, "center": 0.11, "kappa": 200, "active_from": 0, "seed_index": 0}
    windows = [window]
    if paired:
        windows.append(dict(window, id=1, center=0.111, seed_index=1))
    revoked = []
    publish = replica._publish_result

    def revoke_first_attempt(control_dir, worker_id, assignment, result, stop_path):
        if Path(control_dir).parent == retry and not revoked:
            # Lose the actual lease after integration but before the mailbox publish.
            revoked.append(assignment["token"])
            state_io._cancel_assignment(
                control_dir, {"worker_id": worker_id}, revoked[0]
            )
        return publish(control_dir, worker_id, assignment, result, stop_path)

    monkeypatch.setattr(replica, "_publish_result", revoke_first_attempt)
    for root, requeues in [(clean, 0), (retry, 1)]:
        summary, status = run_pool(
            root,
            windows={"windows": windows},
            n_rounds=1,
            seed_spec={"kind": "traj", "traj_path": str(seed)},
            worker_options=options,
            exchange_units="kJ",
        )
        assert status["status"] == "complete"
        assert status["rounds"] == {str(w["id"]): 1 for w in windows}
        assert status["requeued_assignments"] == requeues
        assert summary["attempts"] == summary["accepts"] == int(paired)
    assert len(revoked) == 1

    endpoints = []
    for w in windows:
        directories = [
            Path(state_io._window_dir(root, "test", w)) for root in (clean, retry)
        ]
        reference, retried = (
            state_io._load_restart(d / "async_reus_restart.npz") for d in directories
        )
        assert reference["md_step"] == retried["md_step"] == 2
        for key in ("positions", "momenta"):
            np.testing.assert_array_equal(reference[key], retried[key])

        segments = [d / "samples/round-00000000" for d in directories]
        for directory, segment in zip(directories, segments, strict=True):
            assert list((directory / "samples").iterdir()) == [segment]
            assert not (directory / "COLVAR").exists()
            assert not (directory / "test.traj").exists()
        first = segments[0]
        second = segments[1]
        if w["id"] == 0:
            discarded = state_io._sample_attempt(directories[1], revoked[0])
            assert (discarded / "COLVAR").is_file()
            assert (discarded / "test.traj").is_file()
            assert (
                state_io._load_json(second / "receipt.json")["attempt"]
                != discarded.name
            )
        clean_colvar, retry_colvar = (
            np.loadtxt(segment / "COLVAR", ndmin=2) for segment in segments
        )
        np.testing.assert_allclose(clean_colvar[:, 0], [0, 0.001, 0.002])
        np.testing.assert_array_equal(clean_colvar, retry_colvar)
        with Trajectory(first / "test.traj") as a, Trajectory(
            second / "test.traj"
        ) as b:
            assert [frame.info["md_step"] for frame in a] == [0, 1, 2]
            assert [frame.info["md_step"] for frame in b] == [0, 1, 2]
            for frame_a, frame_b in zip(a, b, strict=True):
                np.testing.assert_array_equal(frame_a.positions, frame_b.positions)
            endpoints.append((a[-1].positions, reference["positions"]))
    for i, (pre_swap, _) in enumerate(endpoints):
        destination = 1 - i if paired else i
        np.testing.assert_array_equal(pre_swap, endpoints[destination][1])


@pytest.mark.parametrize(
    "failure_stage",
    [None, "reader", "dynamics", "trajectory", "attach", "run", "forces", "nonfinite"],
)
def test_real_worker_seed_restart_plumed_and_metadata_interfaces(
    tmp_path, monkeypatch, failure_stage
):
    module = types.ModuleType("fairchem.applications.enzyme_catalysis.common.dynamics")
    built, plumed_calls, metadata, finalized = [], [], [], []
    module._build_predictor = (
        lambda *args, **kwargs: built.append((args, kwargs)) or "predictor"
    )
    module._resolve_plumed_setup = (
        lambda partial, output_path, is_resuming: plumed_calls.append(
            (partial, output_path, is_resuming)
        )
        or partial
    )

    def write_metadata(trajectory, dyn, system):
        metadata.append(dyn.nsteps)
        system.info["md_step"] = dyn.nsteps
        trajectory.write(system)

    module._write_traj_with_metadata = write_metadata
    monkeypatch.setitem(sys.modules, module.__name__, module)
    seed_path = tmp_path / "seed.traj"
    atoms = Atoms("H", positions=[[0, 0, 0]], momenta=[[1, 2, 3]])
    with Trajectory(seed_path, "w") as trajectory:
        trajectory.write(atoms)

    class Kernel:
        def __init__(self):
            self.data = None

        def cmd(self, command, data):
            if failure_stage == "reader":
                raise RuntimeError("reader failure")
            if command == "getDataRank progress" or command == "getDataShape progress":
                data[0] = 1
            elif command == "setMemoryForData progress":
                assert data.dtype == np.float64
                assert data.shape == (1,)
                self.data = data
            else:
                raise AssertionError(f"Unexpected native API command: {command}")

        def finalize(self):
            finalized.append(True)

    class Plumed(Calculator):
        implemented_properties = ("energy", "forces")

        def __init__(self, calc, atoms, input):
            super().__init__()
            assert calc == "predictor"
            assert input == ["umbrella: RESTRAINT ARG=progress AT=0.5 KAPPA=2.0"]
            self.plumed = Kernel()

        def calculate(self, atoms=None, properties=None, system_changes=None):
            if failure_stage == "forces":
                raise RuntimeError("forces failure")
            super().calculate(atoms, properties, system_changes)
            self.results = {"energy": 0.0, "forces": np.zeros((len(atoms), 3))}
            self.plumed.data[0] = (
                np.nan if failure_stage == "nonfinite" else atoms.positions[0, 0]
            )

    class Dynamics:
        def __init__(self, system, rng):
            if failure_stage == "dynamics":
                raise RuntimeError("dynamics failure")
            self.system, self.callbacks, self.nsteps = system, [], 0
            assert isinstance(rng, np.random.Generator)

        def attach(self, callback, interval=1, **kwargs):
            if failure_stage == "attach":
                raise RuntimeError("attach failure")
            self.callbacks.append((callback, interval, kwargs))

        def run(self, steps):
            if failure_stage == "run":
                raise RuntimeError("run failure")
            for _ in range(steps):
                self.nsteps += 1
                self.system.positions += 1
                for callback, interval, kwargs in self.callbacks:
                    if self.nsteps % interval == 0:
                        callback(**kwargs)

        def get_number_of_steps(self):
            return self.nsteps

    runner = replica.ReplicaWorker(
        output_path=tmp_path,
        dynamics=Dynamics,
        temperature_K=300,
        bias_mode="plumed",
        plumed=functools.partial(
            Plumed,
            input=["umbrella: RESTRAINT ARG=progress AT=__CENTER__ KAPPA=__KAPPA__"],
        ),
        model_name="test",
        task_name="omol",
        settings=None,
        spin=1,
        charge=0,
        label="test",
        traj_interval=1,
        base_seed=42,
        group_size=2,
        workers_per_node=1,
        gp_config={"group_size": 2},
        device="cpu",
    )
    window = {"id": 7, "center": 0.5, "kappa": 2, "seed_index": 0}
    seed_spec = {"kind": "traj", "traj_path": str(seed_path), "index": 0}
    if failure_stage == "trajectory":
        runner.templates[7] = atoms.copy()
        runner.template_seeds[7] = core._seed_identity(seed_spec)

        def failed_trajectory(*args, **kwargs):
            raise RuntimeError("trajectory failure")

        monkeypatch.setattr("ase.io.Trajectory", failed_trajectory)
    if failure_stage is not None:
        message = (
            "nonfinite" if failure_stage == "nonfinite" else f"{failure_stage} failure"
        )
        with pytest.raises((RuntimeError, ValueError), match=message):
            runner.run_chunk(window, None, 4, 2, seed_spec=seed_spec)
        assert finalized == [True]
        assert len(built) == 1
        return
    chunk = runner.run_chunk(window, None, 4, 2, seed_spec=seed_spec)
    assert chunk["md_step"] == 2
    assert np.array_equal(chunk["momenta"], [[1, 2, 3]])
    chunk = runner.run_chunk(window, chunk, 5, 2, seed_spec=seed_spec)
    assert chunk["md_step"] == 4
    assert chunk["rc"] == 4
    assert metadata == [1, 2, 3, 4]
    assert plumed_calls[0][2] is False
    assert plumed_calls[1][2] is True
    assert len(built) == 1
    assert built[0][0] == ("test", 2, None, "omol", "cpu")
    assert built[0][1] == {"gp_config": {"group_size": 2}, "workers_per_node": 1}
    assert finalized == [True, True]


def test_local_worker_and_coordinator_share_explicit_simulation_root(
    tmp_path, fake_engine
):
    output, status = run_pool(tmp_path, n_rounds=1, distinct_metadata=True)
    assert output["attempts"] == 2
    assert status["status"] == "complete"
    assert status["rounds"] == {str(i): 1 for i in range(4)}
    assert (tmp_path / "async_gp_control").is_dir()
    assert not (tmp_path / "coordinator-metadata/async_gp_control").exists()
    assert not (tmp_path / "worker-0-metadata/async_gp_control").exists()


def test_coordinator_passes_explicit_period_to_exchange_math(
    tmp_path, fake_engine, monkeypatch
):
    calls = []
    original = core.exchange_pair
    period = 2 * math.pi

    def exchange(*args, **kwargs):
        calls.append(kwargs["period"])
        return original(*args, **kwargs)

    monkeypatch.setattr(scheduler, "exchange_pair", exchange)
    output, status = run_pool(tmp_path, n_rounds=1, rc_period=period)
    assert output["attempts"] == 2
    assert status["status"] == "complete"
    assert calls == [period] * 2


@pytest.mark.parametrize("period", [0, -1, np.nan, np.inf, True])
def test_coordinator_rejects_invalid_period(period, tmp_path):
    with pytest.raises(ValueError, match="rc_period"):
        scheduler.run_reus_coordinator(
            tmp_path,
            1,
            ladder=[[0, 1]],
            tau=1,
            n_rounds=1,
            temperature_K=300,
            seed_spec={"kind": "pdb", "pdb_path": "unused"},
            rc_period=period,
        )
