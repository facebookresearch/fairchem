"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import functools
import inspect
import threading
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms
from ase.io import Trajectory
from fairchem.applications.enzyme_catalysis.common import dynamics
from fairchem.applications.enzyme_catalysis.common.reus import replica_worker as replica
from fairchem.applications.enzyme_catalysis.common.reus import (
    reus_coordinator as scheduler,
)
from fairchem.applications.enzyme_catalysis.common.reus import reus_core as core
from fairchem.applications.enzyme_catalysis.common.reus import reus_state as state_io

WORKER_TEST_OPTIONS = {
    "plumed": None,
    "model_name": "unused",
    "task_name": "omol",
    "settings": None,
    "charge": 0,
    "spin": 1,
    "traj_interval": 1000,
    "base_seed": 20260822,
}


@pytest.fixture()
def seeds(tmp_path):
    path = tmp_path / "synthetic-seeds.traj"
    with Trajectory(path, "w") as output:
        for index in range(2):
            atoms = Atoms(
                "HO",
                positions=[[index + 1, 0, 0], [0, 2, 0]],
                cell=[12 + index, 13, 14],
                pbc=[True, False, True],
                tags=[3, 4],
            )
            atoms.set_constraint(FixAtoms(indices=[0]))
            atoms.set_momenta([[0, 0, 0], [index + 1, 2, 3]])
            atoms.info["template_marker"] = index
            output.write(atoms)
    return {"kind": "traj", "traj_path": str(path)}


def window(index=0, window_id=7):
    return {
        "id": window_id,
        "center": float(window_id),
        "kappa": 0.0,
        "active_from": 0,
        "seed_index": index,
    }


def assignment(source, selected_window, **changes):
    return {
        "result_protocol": state_io._WORKER_MAILBOX_PROTOCOL,
        "campaign_id": "test",
        "token": "token",
        "worker_id": 0,
        "window": selected_window,
        "round": 0,
        "tau": 1,
        "seed_spec": core.resolve_seed_spec(source, selected_window),
        "state_path": None,
        "assigned_time": 0.0,
        **changes,
    }


@pytest.mark.parametrize(
    "spec",
    [
        None,
        {},
        {"kind": "unsupported"},
        {"kind": "traj", "traj_path": "seed", "indices": [0]},
        {"kind": "traj", "traj_path": "seed", "index": 0},
        {"kind": "traj", "traj_path": ""},
        {"kind": "traj", "traj_path": 3},
        {"kind": "pdb", "pdb_path": "seed", "indices": [0]},
    ],
)
def test_coordinator_seed_source_rejects_legacy_or_ambiguous_specs(spec):
    with pytest.raises(ValueError):
        core._normalize_seed_spec(spec)


@pytest.mark.parametrize("index", [True, False, -1, 0.5, "1", None])
def test_frame_indices_are_typed_before_registry_normalization(index, seeds):
    with pytest.raises(ValueError, match="nonnegative integer"):
        core.normalize_window_registry({"windows": [window(index)]})
    with pytest.raises(ValueError, match="nonnegative integer"):
        core.resolve_seed_spec(seeds, window(index))


def test_coordinator_resolves_only_explicit_window_index(seeds):
    assert core.resolve_seed_spec(seeds, window(1, 41)) == {**seeds, "index": 1}
    with pytest.raises(ValueError, match="requires seed_index"):
        core.resolve_seed_spec(seeds, {"id": 41})
    with pytest.raises(ValueError, match="indices lists are obsolete"):
        core.resolve_seed_spec({**seeds, "indices": [0]}, window(1, 41))
    pdb = core.resolve_seed_spec({"kind": "pdb", "pdb_path": "sample.pdb"}, {"id": 4})
    assert pdb == {"kind": "pdb", "pdb_path": str(Path("sample.pdb").resolve())}


def test_concrete_seed_load_preserves_template_metadata_and_bounds(seeds):
    atoms = replica._seed_atoms({**seeds, "index": 1})
    assert atoms.info["template_marker"] == 1
    assert atoms.get_chemical_symbols() == ["H", "O"]
    assert atoms.cell.lengths() == pytest.approx([13, 13, 14])
    assert atoms.pbc.tolist() == [True, False, True]
    assert atoms.get_tags().tolist() == [3, 4]
    assert isinstance(atoms.constraints[0], FixAtoms)
    assert atoms.constraints[0].index.tolist() == [0]
    for index in [-1, True, 2]:
        with pytest.raises(ValueError, match="integer|bounds"):
            replica._seed_atoms({**seeds, "index": index})
    with pytest.raises(ValueError, match="indices lists are obsolete"):
        replica._seed_atoms({**seeds, "indices": [1]})


def test_worker_api_cannot_own_seed_mapping(tmp_path):
    assert "seed_spec" not in inspect.signature(replica.ReplicaWorker).parameters
    assert "seed_spec" not in inspect.signature(replica.run_reus_worker).parameters
    parameter = inspect.signature(replica.ReplicaWorker.run_chunk).parameters[
        "seed_spec"
    ]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is inspect.Parameter.empty
    assert (
        inspect.signature(scheduler.run_reus_coordinator)
        .parameters["seed_spec"]
        .default
        is inspect.Parameter.empty
    )
    with pytest.raises(ValueError, match="coordinator-owned"):
        replica.run_reus_worker(
            tmp_path,
            1,
            worker_id=0,
            simulation_output_path=tmp_path,
            dynamics=None,
            temperature_K=300,
            seed_spec={"kind": "pdb", "pdb_path": "unused"},
            **WORKER_TEST_OPTIONS,
        )
    assert not (tmp_path / "async_gp_control").exists()


@pytest.fixture()
def worker(tmp_path, monkeypatch):
    observed = []

    class Kernel:
        def __init__(self):
            self.buffer = None

        def cmd(self, command, data):
            if command in {"getDataRank progress", "getDataShape progress"}:
                data[0] = 1
            elif command == "setMemoryForData progress":
                self.buffer = data
            else:
                raise AssertionError(command)

        def finalize(self):
            pass

    class Plumed(Calculator):
        implemented_properties = ("energy", "forces")

        def __init__(self, calc, atoms, input):
            super().__init__()
            self.plumed = Kernel()
            observed.append(atoms.copy())

        def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.results = {"energy": 0.0, "forces": np.zeros((len(atoms), 3))}
            self.plumed.buffer[0] = atoms.positions[0, 0]

    class NoopDynamics:
        def __init__(self, system, rng):
            self.nsteps = 0

        def attach(self, *args, **kwargs):
            pass

        def run(self, steps):
            self.nsteps += steps

        def get_number_of_steps(self):
            return self.nsteps

    monkeypatch.setattr(dynamics, "_build_predictor", lambda *a, **k: "unused")
    runner = replica.ReplicaWorker(
        output_path=tmp_path,
        dynamics=NoopDynamics,
        temperature_K=300,
        bias_mode="plumed",
        plumed=functools.partial(
            Plumed, input=["bias: RESTRAINT ARG=progress AT=__CENTER__ KAPPA=__KAPPA__"]
        ),
        model_name="unused",
        task_name="omol",
        settings=None,
        spin=1,
        charge=0,
        label="seed-test",
        traj_interval=100,
        base_seed=42,
        device="cpu",
    )
    runner.test_observed = observed
    return runner


def test_resume_keeps_seed_topology_cell_constraints_but_checkpoint_state(
    worker, seeds
):
    selected = window(1)
    concrete = core.resolve_seed_spec(seeds, selected)
    state = {
        "positions": np.array([[123.0, 0, 0], [0, 9, 0]]),
        "momenta": np.array([[9.0, 8, 7], [6, 5, 4]]),
        "md_step": 10,
    }
    # Exercise a cold worker: even a resumed task must supply the original seed.
    result = worker.run_chunk(selected, state, 4, 2, seed_spec=concrete)
    np.testing.assert_array_equal(result["positions"], state["positions"])
    np.testing.assert_array_equal(result["momenta"], state["momenta"])
    assert result["md_step"] == 12
    system = worker.test_observed[-1]
    assert system.get_chemical_symbols() == ["H", "O"]
    assert system.cell.lengths() == pytest.approx([13, 13, 14])
    assert system.pbc.tolist() == [True, False, True]
    assert system.get_tags().tolist() == [3, 4]
    assert system.constraints[0].index.tolist() == [0]
    np.testing.assert_array_equal(system.positions, state["positions"])
    np.testing.assert_array_equal(system.get_momenta(), state["momenta"])
    template = worker.templates[selected["id"]]
    assert template.info["template_marker"] == 1
    assert template.get_chemical_symbols() == ["H", "O"]
    assert template.cell.lengths() == pytest.approx([13, 13, 14])
    assert template.pbc.tolist() == [True, False, True]
    assert template.get_tags().tolist() == [3, 4]
    assert template.constraints[0].index.tolist() == [0]
    assert template.positions[0, 0] == 2
    worker.run_chunk(selected, result, 5, 1, seed_spec=concrete)
    assert template.positions[0, 0] == 2  # Never mutate the immutable template.


def test_cached_window_rejects_seed_identity_change(worker, seeds, tmp_path):
    selected = window(0)
    concrete = core.resolve_seed_spec(seeds, selected)
    result = worker.run_chunk(selected, None, 0, 1, seed_spec=concrete)
    with pytest.raises(ValueError, match="immutable seed identity"):
        worker.run_chunk(window(1), result, 1, 1, seed_spec={**seeds, "index": 1})
    with pytest.raises(ValueError, match="immutable seed identity"):
        worker.run_chunk(
            selected,
            result,
            1,
            1,
            seed_spec={
                "kind": "traj",
                "traj_path": str(tmp_path / "other.traj"),
                "index": 0,
            },
        )
    with pytest.raises(ValueError, match="does not match"):
        worker.run_chunk(selected, result, 1, 1, seed_spec={**seeds, "index": 1})


def _run_campaign(tmp_path, monkeypatch, source, windows, worker_count=1):
    calls, errors = [], []

    class Engine:
        def __init__(self, **kwargs):
            assert "seed_spec" not in kwargs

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
            template = replica._seed_atoms(seed_spec)
            calls.append((window["id"], round_idx, seed_spec.copy(), state is not None))
            positions = (
                template.positions.copy()
                if state is None
                else state["positions"].copy()
            )
            momenta = (
                template.get_momenta() if state is None else state["momenta"].copy()
            )
            return {
                "window_id": window["id"],
                "round": round_idx,
                "positions": positions,
                "momenta": momenta,
                "rc": float(positions[0, 0]),
                "md_step": (state["md_step"] if state is not None else 0) + tau,
            }

    monkeypatch.setattr(replica, "ReplicaWorker", Engine)

    def invoke(fn, **kwargs):
        try:
            fn(**kwargs)
        except Exception as exc:
            errors.append(exc)

    common = {
        "campaign_id": "test",
        "label": "seed-test",
        "temperature_K": 300,
        "simulation_output_path": str(tmp_path),
    }
    workers = [
        threading.Thread(
            target=invoke,
            args=(replica.run_reus_worker,),
            daemon=True,
            kwargs={
                "output_path": str(tmp_path),
                "workers": 1,
                "worker_id": i,
                "dynamics": None,
                "poll_s": 0.005,
                "heartbeat_s": 0.01,
                **common,
                **WORKER_TEST_OPTIONS,
            },
        )
        for i in range(worker_count)
    ]
    coordinator = threading.Thread(
        target=invoke,
        args=(scheduler.run_reus_coordinator,),
        daemon=True,
        kwargs={
            "output_path": str(tmp_path),
            "workers": 1,
            "tau": 1,
            "n_rounds": 2,
            "window_registry": {"windows": windows},
            "seed_spec": source,
            "exchange": False,
            "units": "eV",
            "poll_s": 0.005,
            "registry_poll_s": 0.005,
            **common,
        },
    )
    for thread in [*workers, coordinator]:
        thread.start()
    try:
        coordinator.join(5)
        assert not coordinator.is_alive(), errors
        assert not errors
    finally:
        state_io._atomic_write_json(
            state_io._campaign_marker(tmp_path / "async_gp_control", "stopped", "test"),
            {},
        )
        for thread in [*workers, coordinator]:
            thread.join(2)
    assert not any(thread.is_alive() for thread in [*workers, coordinator])
    assert not errors
    return calls


def test_seed_mapping_does_not_depend_on_worker_count(seeds, tmp_path, monkeypatch):
    mappings = []
    for count in (1, 3):
        calls = _run_campaign(
            tmp_path / f"workers-{count}",
            monkeypatch,
            seeds,
            [window(1, 2), window(0, 7)],
            worker_count=count,
        )
        mappings.append(
            sorted((wid, round_idx, spec["index"]) for wid, round_idx, spec, _ in calls)
        )
        assert all(spec["traj_path"] == seeds["traj_path"] for _, _, spec, _ in calls)
    assert mappings[0] == mappings[1] == [(2, 0, 1), (2, 1, 1), (7, 0, 0), (7, 1, 0)]


def test_coordinator_resumed_assignment_still_carries_original_seed(
    seeds, tmp_path, monkeypatch
):
    selected = window(1)
    state_io._freeze_seed_source(tmp_path / "async_gp_control", "test", seeds)
    state_io._atomic_write_json(
        tmp_path / "async_windows.json", {"windows": [selected]}
    )
    checkpoint = Path(
        state_io._window_dir(tmp_path, "seed-test", selected), "async_reus_restart.npz"
    )
    state = {
        "positions": np.full((2, 3), 123.0),
        "momenta": np.full((2, 3), 9.0),
        "md_step": 3,
    }
    state_io._save_restart(checkpoint, state, next_round=1)
    calls = _run_campaign(tmp_path, monkeypatch, seeds, [selected])
    assert calls == [(7, 1, {**seeds, "index": 1}, True)]
    resumed = state_io._load_restart(checkpoint)
    np.testing.assert_array_equal(resumed["positions"], state["positions"])
    np.testing.assert_array_equal(resumed["momenta"], state["momenta"])
    assert resumed["md_step"] == 4


def test_live_registry_missing_seed_is_rejected_before_apply(tmp_path, monkeypatch):
    ready, errors = threading.Event(), []
    write = state_io._atomic_write_json

    def observed_write(path, value):
        write(path, value)
        if Path(path).name == "async_gp_status.json":
            ready.set()

    monkeypatch.setattr(scheduler, "_atomic_write_json", observed_write)
    source = {"kind": "traj", "traj_path": str(tmp_path / "not-opened.traj")}

    def run():
        try:
            scheduler.run_reus_coordinator(
                tmp_path,
                1,
                window_registry={"windows": [window(0)]},
                seed_spec=source,
                tau=1,
                n_rounds=2,
                temperature_K=300,
                campaign_id="test",
                label="seed-test",
                poll_s=0.005,
                registry_poll_s=0.005,
            )
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        assert ready.wait(5)
        state_io.append_window_registry(
            tmp_path / "async_windows.json", center=10, kappa=0, window_id=9
        )
        thread.join(5)
        assert not thread.is_alive()
    finally:
        write(
            state_io._campaign_marker(tmp_path / "async_gp_control", "stopped", "test"),
            {},
        )
        thread.join(2)
    assert len(errors) == 1
    assert isinstance(errors[0], ValueError)
    assert "requires seed_index" in str(errors[0])
    assert (
        state_io._load_json(tmp_path / "async_gp_status.json")["registered_windows"]
        == 1
    )
    assert not Path(state_io._window_dir(tmp_path, "seed-test", window(0, 9))).exists()


@pytest.mark.parametrize("corruption", ["legacy", "path", "index", "indices"])
def test_recovered_assignment_wrong_seed_or_protocol_fails_closed(
    seeds, tmp_path, corruption
):
    selected = window(0)
    state_io._freeze_seed_source(tmp_path / "async_gp_control", "test", seeds)
    data = assignment(seeds, selected)
    if corruption == "legacy":
        data["result_protocol"] = "worker_mailbox_v1"
    elif corruption == "path":
        data["seed_spec"]["traj_path"] = str(tmp_path / "wrong.traj")
    elif corruption == "index":
        data["seed_spec"]["index"] = 1
    else:
        data["seed_spec"] = {**seeds, "indices": [0]}
    path = state_io._assignment_path(tmp_path / "async_gp_control", 0)
    state_io._atomic_write_json(path, data)
    with pytest.raises(ValueError, match="recovered assignment.*provenance"):
        scheduler.run_reus_coordinator(
            tmp_path,
            1,
            window_registry={"windows": [selected]},
            seed_spec=seeds,
            tau=1,
            n_rounds=1,
            temperature_K=300,
            campaign_id="test",
        )
    assert state_io._load_json(path)["cancelled"] is True


def test_missing_manifest_never_migrates_old_state(seeds, tmp_path):
    state_io._atomic_write_json(
        tmp_path / "async_windows.json", {"windows": [window(0)]}
    )
    with pytest.raises(ValueError, match="manifest is missing"):
        scheduler.run_reus_coordinator(
            tmp_path,
            1,
            window_registry={"windows": [window(0)]},
            seed_spec=seeds,
            tau=1,
            n_rounds=1,
            temperature_K=300,
        )
    assert not (tmp_path / "async_gp_control/coordinator_seed_spec.json").exists()


def test_seed_source_manifest_rejects_resume_path_change(seeds, tmp_path):
    state_io._freeze_seed_source(tmp_path, "test", seeds)
    with pytest.raises(ValueError, match="immutable coordinator seed source"):
        state_io._freeze_seed_source(
            tmp_path, "test", {**seeds, "traj_path": "changed.traj"}
        )
    assert state_io._load_seed_source(tmp_path, "test") == seeds


def test_legacy_offers_are_not_accepted(tmp_path):
    path = tmp_path / "legacy-offer.npz"
    state_io._atomic_save_npz(path, rc=0, token="old")
    with pytest.raises(ValueError, match="legacy offers cannot resume"):
        state_io._load_result(path)


def test_same_token_seed_mutation_is_fenced(seeds, tmp_path):
    selected = window(0)
    original = assignment(seeds, selected)
    path = state_io._assignment_path(tmp_path, 0)
    state_io._atomic_write_json(path, original)
    expected = core.resolve_seed_spec(seeds, selected)
    state_io._check_assignment(
        path, "token", "test", tmp_path / "stop", seed_spec=expected
    )
    changed = assignment({**seeds, "traj_path": "changed.traj"}, selected)
    state_io._atomic_write_json(path, changed)
    with pytest.raises(state_io.LeaseLost, match="changed its coordinator-owned seed"):
        state_io._check_assignment(
            path, "token", "test", tmp_path / "stop", seed_spec=expected
        )


def test_startup_rejects_missing_seed_mapping_without_reading_inputs(
    tmp_path, monkeypatch
):
    def forbidden(*args, **kwargs):
        raise AssertionError("coordinator must not read scientific seed files")

    monkeypatch.setattr(replica, "_seed_atoms", forbidden)
    selected = window(0)
    selected.pop("seed_index")
    with pytest.raises(ValueError, match="requires seed_index"):
        scheduler.run_reus_coordinator(
            tmp_path,
            1,
            window_registry={"windows": [selected]},
            seed_spec={"kind": "traj", "traj_path": "unavailable.traj"},
            tau=1,
            n_rounds=1,
            temperature_K=300,
        )
    assert not (tmp_path / "async_windows.json").exists()


def test_worker_rejects_legacy_assignment_before_running_a_chunk(tmp_path, monkeypatch):
    calls = []

    class Engine:
        def __init__(self, **kwargs):
            assert "seed_spec" not in kwargs

        def run_chunk(self, *args, **kwargs):
            calls.append(True)
            raise AssertionError("legacy assignment must not execute")

    monkeypatch.setattr(replica, "ReplicaWorker", Engine)
    source = {"kind": "pdb", "pdb_path": str(tmp_path / "unused.pdb")}
    control = tmp_path / "async_gp_control"
    state_io._freeze_seed_source(control, "test", source)
    data = assignment(source, window(0), result_protocol="worker_mailbox_v1")
    state_io._atomic_write_json(state_io._assignment_path(control, 0), data)
    with pytest.raises(ValueError, match="legacy assignments cannot run"):
        replica.run_reus_worker(
            tmp_path,
            1,
            worker_id=0,
            simulation_output_path=tmp_path,
            dynamics=None,
            temperature_K=300,
            campaign_id="test",
            poll_s=0.005,
            **WORKER_TEST_OPTIONS,
        )
    assert calls == []


def test_legacy_worker_status_cannot_receive_new_seed_assignments(tmp_path):
    state_io._write_worker_status(tmp_path, 0, "idle", campaign_id="test")
    path = state_io._worker_status_path(tmp_path, 0)
    data = state_io._load_json(path)
    data["result_protocol"] = "worker_mailbox_v1"
    state_io._atomic_write_json(path, data)
    available, _ = state_io._available_workers(tmp_path, [0], set(), 300, "test")
    assert available == []


def test_ready_offer_seed_provenance_must_match_coordinator(seeds, tmp_path):
    selected = window(0)
    state_io._freeze_seed_source(tmp_path / "async_gp_control", "test", seeds)
    path = Path(
        state_io._window_dir(tmp_path, "seed-test", selected), "async_reus_offer.npz"
    )
    state_io._atomic_save_npz(
        path,
        result_protocol=state_io._WORKER_MAILBOX_PROTOCOL,
        seed_spec_json=core._seed_identity({**seeds, "index": 1}),
        token="old-token",
        campaign_id="test",
        window_id=7,
        round=0,
        positions=np.zeros((2, 3)),
        momenta=np.zeros((2, 3)),
        rc=0.0,
        md_step=1,
    )
    with pytest.raises(ValueError, match="result seed identity"):
        scheduler.run_reus_coordinator(
            tmp_path,
            1,
            window_registry={"windows": [selected]},
            seed_spec=seeds,
            tau=1,
            n_rounds=1,
            temperature_K=300,
            label="seed-test",
            campaign_id="test",
        )
