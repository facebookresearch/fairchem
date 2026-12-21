"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Coordinator service: schedule chunks, pair endpoints and commit exchanges.
"""

from __future__ import annotations

import math
import time
import uuid
from pathlib import Path

from fairchem.applications.enzyme_catalysis.common.reus.reus_core import (
    KB,
    _normalize_seed_spec,
    _released_window_ids,
    _terminal_round,
    active_neighbor_pairs,
    exchange_pair,
    merge_registry_updates,
    normalize_window_registry,
    pair_uniform,
    registry_from_ladder,
    resolve_seed_spec,
    window_is_active,
    window_target_round,
)
from fairchem.applications.enzyme_catalysis.common.reus.reus_state import (
    _WORKER_MAILBOX_PROTOCOL,
    _assignment_expiration_reason,
    _assignment_path,
    _assignment_seed_spec,
    _atomic_save_npz,
    _atomic_write_json,
    _available_workers,
    _campaign_marker,
    _cancel_assignment,
    _completed_result_paths,
    _freeze_seed_source,
    _load_json,
    _load_restart,
    _load_result,
    _process_lock,
    _read_exchange_counts,
    _recover_pair_transaction,
    _registry_lock,
    _validate_registry_seeds,
    _validate_result_seed,
    _window_dir,
    _write_window_config,
)


def run_reus_coordinator(
    output_path,
    workers,
    *,
    ladder=None,
    window_registry=None,
    tau,
    n_rounds,
    worker_ids=None,
    campaign_id="default",
    simulation_output_path=None,
    seed_spec,
    temperature_K,
    rc_period=None,
    exchange=True,
    base_seed=20260822,
    units="kJ",
    label="async-reus-gp",
    registry_path=None,
    registry_poll_s=5.0,
    worker_timeout_s=300.0,
    task_timeout_s=3600.0,
    poll_s=2.0,
    local=False,
    **_,
):
    del workers, local
    seed_spec = _normalize_seed_spec(seed_spec)
    if "rc_spec" in _:
        raise ValueError(
            "rc_spec is obsolete: define RCs in PLUMED YAML; use rc_period for periodic exchange"
        )
    if rc_period is not None and (
        isinstance(rc_period, bool)
        or not math.isfinite(float(rc_period))
        or float(rc_period) <= 0
    ):
        raise ValueError("rc_period must be a positive finite scalar or null")
    period = float(rc_period) if rc_period is not None else None
    if (
        int(tau) < 1
        or int(n_rounds) < 1
        or temperature_K <= 0
        or not math.isfinite(float(temperature_K))
        or units not in KB
        or min(registry_poll_s, worker_timeout_s, task_timeout_s, poll_s) <= 0
    ):
        raise ValueError("invalid REUS steps, temperature, units or timeouts")
    # Launcher output_path owns submission metadata, not the shared REUS state.
    output_path = str(simulation_output_path or output_path)
    control_dir = str(Path(output_path, "async_gp_control"))
    complete = _campaign_marker(control_dir, "completed", campaign_id)
    stopped = _campaign_marker(control_dir, "stopped", campaign_id)
    if worker_ids is not None:
        worker_ids = list(map(int, worker_ids))
        if len(worker_ids) != len(set(worker_ids)) or any(w < 0 for w in worker_ids):
            raise ValueError("worker_ids must be unique and non-negative")
    for directory in ("workers", "assignments", "results", "locks"):
        Path(control_dir, directory).mkdir(parents=True, exist_ok=True)
    with _process_lock(Path(control_dir, "locks", "coordinator.lock")):
        if complete.exists():
            raise RuntimeError(
                "campaign is complete; use a new campaign ID for an extension"
            )
        registry_path = str(registry_path or Path(output_path, "async_windows.json"))
        with _registry_lock(registry_path):
            initial_registry = (
                normalize_window_registry(window_registry)
                if window_registry is not None
                else registry_from_ladder(ladder)
                if ladder
                else None
            )
            if initial_registry is not None:
                _validate_registry_seeds(seed_spec, initial_registry["windows"])
            exists = Path(registry_path).exists()
            registry = (
                normalize_window_registry(_load_json(registry_path))
                if exists
                else initial_registry
            )
            if registry is None:
                raise ValueError("REUS requires a nonempty window registry or ladder")
            _validate_registry_seeds(seed_spec, registry["windows"])
            if exists and initial_registry is not None and seed_spec["kind"] == "traj":
                persisted = {w["id"]: w for w in registry["windows"]}
                for window in initial_registry["windows"]:
                    if (
                        window["id"] in persisted
                        and window["seed_index"]
                        != persisted[window["id"]]["seed_index"]
                    ):
                        raise ValueError(
                            "configured window changed immutable seed_index"
                        )
            existing_state = (
                exists
                or Path(output_path, "exchange.log").exists()
                or Path(output_path, "async_gp_status.json").exists()
                or Path(output_path, "async_pair_transaction.npz").exists()
                or any(Path(control_dir, "assignments").glob("worker-*.json"))
                or any(
                    Path(_window_dir(output_path, label, w), filename).exists()
                    for w in registry["windows"]
                    for filename in ("async_reus_restart.npz", "async_reus_offer.npz")
                )
            )
            seed_spec = _freeze_seed_source(
                control_dir, campaign_id, seed_spec, existing_state=existing_state
            )
            if not exists:
                _atomic_write_json(registry_path, registry)
        windows = {w["id"]: w for w in registry["windows"]}
        registry_version = registry["version"]
        transaction = Path(output_path, "async_pair_transaction.npz")
        _recover_pair_transaction(transaction, output_path, label, windows)
        states, rounds, offers, in_flight = {}, {}, {}, {}

        def window_file(window_id, filename):
            return Path(_window_dir(output_path, label, windows[window_id]), filename)

        for window_id, window in windows.items():
            _write_window_config(output_path, label, window)
            state = _load_restart(window_file(window_id, "async_reus_restart.npz"))
            states[window_id] = state
            rounds[window_id] = state["next_round"] if state else window["active_from"]
            offer_path = window_file(window_id, "async_reus_offer.npz")
            if offer_path.exists():
                result = _load_result(offer_path)
                _validate_result_seed(result, seed_spec, window)
                if (
                    result["round"] == rounds[window_id]
                    and result["campaign_id"] == campaign_id
                ):
                    offers[(result["round"], window_id)] = result
        _released_window_ids(windows, rounds, states)
        exchange_log = Path(output_path, "exchange.log")
        if not exchange_log.exists():
            exchange_log.write_text("# round parity i j rc_i rc_j delta accepted\n")
        attempts, accepts = _read_exchange_counts(exchange_log)
        requeued_assignments, epoch = 0, uuid.uuid4().hex
        last_poll, registry_mtime = 0.0, Path(registry_path).stat().st_mtime_ns

        def commit(round_idx, *results, exchange_line=None):
            # Use the same journal for a no-partner round and a paired exchange.
            # Each token remains attached to the window that *generated* the MD
            # samples, even when the next checkpoint holds its partner's endpoint.
            next_round = round_idx + 1
            record = {"committed": 0, "next_round": next_round}
            for side, result in zip(("left", "right"), results):
                record.update(
                    {
                        f"{side}_id": result["window_id"],
                        f"{side}_pos": result["positions"],
                        f"{side}_mom": result["momenta"],
                        f"{side}_md_step": result["md_step"],
                        f"{side}_token": result["token"],
                    }
                )
            if exchange_line is not None:
                record["exchange_line"] = exchange_line
            _atomic_save_npz(transaction, **record)
            _recover_pair_transaction(transaction, output_path, label, windows)
            for result in results:
                window_id = result["window_id"]
                states[window_id] = {
                    "positions": result["positions"],
                    "momenta": result["momenta"],
                    "md_step": result["md_step"],
                    "next_round": next_round,
                }
                rounds[window_id] = next_round
                window_file(window_id, "async_reus_offer.npz").unlink(missing_ok=True)

        def write_status(outcome="running"):
            _, workers_status = _available_workers(
                control_dir, worker_ids, set(), worker_timeout_s, campaign_id
            )
            released = _released_window_ids(windows, rounds, states)
            active = {w for w in released if window_is_active(windows[w], rounds[w])}
            _atomic_write_json(
                Path(output_path, "async_gp_status.json"),
                {
                    "epoch": epoch,
                    "campaign_id": campaign_id,
                    "status": outcome,
                    "updated_time": time.time(),
                    "registry_version": registry_version,
                    "registered_windows": len(windows),
                    "active_windows": len(active),
                    "active_window_ids": sorted(active),
                    "inactive_window_ids": sorted(released - active),
                    "pending_activation_window_ids": sorted(windows.keys() - released),
                    "terminal_round": _terminal_round(windows, n_rounds),
                    "rounds": {str(w): r for w, r in sorted(rounds.items())},
                    "in_flight": sorted(m["window_id"] for m in in_flight.values()),
                    "waiting_for_exchange": sorted(w for _, w in offers),
                    "workers": workers_status,
                    "attempts": attempts,
                    "accepts": accepts,
                    "acceptance": accepts / attempts if attempts else 0.0,
                    "requeued_assignments": requeued_assignments,
                },
            )

        # Recover assignments, including live workers that outlasted their coordinator.
        for path in Path(control_dir, "assignments").glob("worker-*.json"):
            assignment = _load_json(path)
            if assignment.get("campaign_id") != campaign_id or assignment.get(
                "cancelled"
            ):
                continue
            try:
                window_id, round_idx = (
                    int(assignment["window"]["id"]),
                    int(assignment["round"]),
                )
                _assignment_seed_spec(
                    assignment, source=seed_spec, window=windows[window_id]
                )
            except (KeyError, TypeError, ValueError) as exc:
                with _registry_lock(path):
                    current = _load_json(path)
                    if current.get("token") == assignment.get("token"):
                        current["cancelled"] = True
                        _atomic_write_json(path, current)
                raise ValueError(
                    "recovered assignment has incompatible seed/protocol provenance; "
                    "legacy assignments require original software"
                ) from exc
            if (
                assignment.get("campaign_id") == campaign_id
                and not assignment.get("cancelled")
                and window_id in rounds
                and rounds[window_id] == round_idx
                and (round_idx, window_id) not in offers
                and window_is_active(windows[window_id], round_idx)
            ):
                if any(m["window_id"] == window_id for m in in_flight.values()):
                    raise RuntimeError("multiple recovered assignments for one window")
                in_flight[assignment["token"]] = {
                    "worker_id": int(assignment["worker_id"]),
                    "window_id": window_id,
                    "round": round_idx,
                    "assigned_time": assignment["assigned_time"],
                }
        outcome = "error"
        try:
            while not stopped.exists():
                now = time.time()
                if now - last_poll >= registry_poll_s:
                    last_poll = now
                    if Path(registry_path).stat().st_mtime_ns != registry_mtime:
                        with _registry_lock(registry_path):
                            requested = normalize_window_registry(
                                _load_json(registry_path)
                            )
                            if requested["version"] <= registry_version:
                                raise ValueError(
                                    "registry changes require an increasing version"
                                )
                            _validate_registry_seeds(seed_spec, requested["windows"])
                            first_safe = (
                                max(
                                    [
                                        *rounds.values(),
                                        *(m["round"] for m in in_flight.values()),
                                    ]
                                )
                                + 1
                            )
                            windows, additions, _deactivations = merge_registry_updates(
                                windows, requested, first_safe_round=first_safe
                            )
                            for window in additions:
                                states[window["id"]] = None
                                rounds[window["id"]] = window["active_from"]
                            registry_version = requested["version"]
                            _atomic_write_json(
                                registry_path,
                                {
                                    "version": registry_version,
                                    "windows": list(windows.values()),
                                },
                            )
                            for window in windows.values():
                                _write_window_config(output_path, label, window)
                            registry_mtime = Path(registry_path).stat().st_mtime_ns
                for token, metadata in list(in_flight.items()):
                    completed = _completed_result_paths(
                        control_dir, token, metadata["worker_id"], campaign_id
                    )
                    if completed is None:
                        continue
                    result = _load_result(completed[0])
                    _validate_result_seed(
                        result, seed_spec, windows[metadata["window_id"]]
                    )
                    if (
                        result["token"] != token
                        or result["campaign_id"] != campaign_id
                        or result["window_id"] != metadata["window_id"]
                        or result["round"] != metadata["round"]
                    ):
                        raise RuntimeError(f"result metadata mismatch for {token}")
                    previous = states[result["window_id"]]
                    expected_step = (previous["md_step"] if previous else 0) + int(tau)
                    if result["md_step"] != expected_step:
                        raise RuntimeError("result did not advance exactly tau steps")
                    _atomic_save_npz(
                        window_file(result["window_id"], "async_reus_offer.npz"),
                        **result,
                    )
                    offers[(result["round"], result["window_id"])] = result
                    del in_flight[token]
                available, worker_status = _available_workers(
                    control_dir, worker_ids, set(), worker_timeout_s, campaign_id
                )
                for token, metadata in list(in_flight.items()):
                    reason = _assignment_expiration_reason(
                        token,
                        metadata,
                        worker_status,
                        now,
                        worker_timeout_s,
                        task_timeout_s,
                        campaign_id,
                    )
                    if reason is not None:
                        _cancel_assignment(control_dir, metadata, token)
                        del in_flight[token]
                        requeued_assignments += 1
                for round_idx, window_id in list(offers):
                    if (round_idx, window_id) not in offers:
                        continue
                    pairs = active_neighbor_pairs(windows, round_idx)
                    pair_index = next(
                        (i for i, pair in enumerate(pairs) if window_id in pair), None
                    )
                    if pair_index is None:
                        commit(round_idx, offers.pop((round_idx, window_id)))
                        continue
                    left, right = pairs[pair_index]
                    if (round_idx, left) not in offers or (
                        round_idx,
                        right,
                    ) not in offers:
                        continue
                    left_result, right_result = (
                        offers.pop((round_idx, left)),
                        offers.pop((round_idx, right)),
                    )
                    left_state, right_state, delta, accepted = exchange_pair(
                        left_result,
                        right_result,
                        windows[left],
                        windows[right],
                        beta=1 / (KB[units] * temperature_K),
                        uniform=pair_uniform(base_seed, round_idx, pair_index)
                        if exchange
                        else 0.0,
                        exchange=exchange,
                        period=period,
                    )
                    line = (
                        f"{round_idx} {round_idx % 2} {left} {right} "
                        f"{left_result['rc']:.9g} {right_result['rc']:.9g} {delta:.9g} {int(accepted)}"
                    )
                    commit(round_idx, left_state, right_state, exchange_line=line)
                    attempts += 1
                    accepts += int(accepted)
                terminal = _terminal_round(windows, n_rounds)
                unfinished = [
                    w
                    for w, r in rounds.items()
                    if r < window_target_round(windows[w], terminal)
                ]
                if not unfinished and not in_flight and not offers:
                    outcome = "complete"
                    break
                busy_workers = {m["worker_id"] for m in in_flight.values()}
                busy_windows = {m["window_id"] for m in in_flight.values()} | {
                    w for _, w in offers
                }
                released = _released_window_ids(windows, rounds, states)
                runnable = sorted(
                    (
                        w
                        for w in unfinished
                        if w not in busy_windows
                        and w in released
                        and window_is_active(windows[w], rounds[w])
                    ),
                    key=lambda w: (rounds[w], windows[w]["center"], w),
                )
                for worker_id, window_id in zip(
                    (w for w in available if w not in busy_workers), runnable
                ):
                    token = uuid.uuid4().hex
                    path = _assignment_path(control_dir, worker_id)
                    assignment = {
                        "token": token,
                        "campaign_id": campaign_id,
                        "worker_id": worker_id,
                        "window": windows[window_id],
                        "seed_spec": resolve_seed_spec(seed_spec, windows[window_id]),
                        "round": rounds[window_id],
                        "tau": int(tau),
                        "state_path": str(
                            window_file(window_id, "async_reus_restart.npz")
                        )
                        if states[window_id]
                        else None,
                        "result_protocol": _WORKER_MAILBOX_PROTOCOL,
                        "assigned_time": time.time(),
                    }
                    with _registry_lock(path):
                        _atomic_write_json(path, assignment)
                    in_flight[token] = {
                        "worker_id": worker_id,
                        "window_id": window_id,
                        "round": rounds[window_id],
                        "assigned_time": assignment["assigned_time"],
                    }
                write_status()
                time.sleep(poll_s)
            else:
                outcome = "stopped"
        finally:
            if outcome == "stopped":
                for token, metadata in in_flight.items():
                    _cancel_assignment(control_dir, metadata, token)
            write_status(outcome)
        if outcome == "complete":
            _atomic_write_json(
                complete,
                {
                    "campaign_id": campaign_id,
                    "epoch": epoch,
                    "completed_time": time.time(),
                },
            )
        return {
            "accept_rate": accepts / attempts if attempts else 0.0,
            "attempts": attempts,
            "accepts": accepts,
        }
