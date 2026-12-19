"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Shared-filesystem state, mailboxes, locks, provenance and transaction recovery.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from fairchem.applications.enzyme_catalysis.common.reus.reus_core import (
    _normalize_seed_spec,
    _seed_identity,
    normalize_window_registry,
    resolve_seed_spec,
)

_WORKER_MAILBOX_PROTOCOL = "worker_mailbox_v3_committed_samples"


class LeaseLost(RuntimeError):
    """
    A cancelled or replaced assignment must not publish a result.
    """


@contextmanager
def _atomic_file(path, binary=False):
    """
    Publish a complete file by same-filesystem rename after flushing its bytes.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb" if binary else "w") as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _atomic_write_json(path, value):
    with _atomic_file(path) as handle:
        json.dump(value, handle, allow_nan=False)


def _atomic_save_npz(path, **arrays):
    with _atomic_file(path, binary=True) as handle:
        np.savez(handle, **arrays)


def _load_json(path, attempts=5, delay_s=0.1):
    for attempt in range(attempts):
        try:
            with open(path) as handle:
                return json.load(handle)
        except (OSError, ValueError):
            if attempt + 1 == attempts:
                raise
            time.sleep(delay_s)
    raise RuntimeError("unreachable")


@contextmanager
def _registry_lock(registry_path):
    path = Path(f"{registry_path}.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def append_window_registry(
    registry_path, *, center, kappa, seed_index=None, window_id=None, active_from=None
):
    with _registry_lock(registry_path):
        registry = normalize_window_registry(_load_json(registry_path))
        if window_id is None:
            window_id = max(window["id"] for window in registry["windows"]) + 1
        window = {
            "id": window_id,
            "center": center,
            "kappa": kappa,
            "active_from": active_from or 0,
        }
        if seed_index is not None:
            window["seed_index"] = seed_index
        registry["windows"].append(window)
        registry["version"] += 1
        registry = normalize_window_registry(registry)
        _atomic_write_json(registry_path, registry)
        return registry["windows"][-1]


def deactivate_window_registry(registry_path, *, window_ids, inactive_from):
    with _registry_lock(registry_path):
        registry = normalize_window_registry(_load_json(registry_path))
        requested = set(map(int, window_ids))
        by_id = {window["id"]: window for window in registry["windows"]}
        if not requested or requested - by_id.keys():
            raise ValueError("unknown or empty window ids")
        for window_id in requested:
            window = by_id[window_id]
            if "inactive_from" in window:
                raise ValueError("window already has inactive_from")
            window["inactive_from"] = max(int(inactive_from), window["active_from"])
        registry["version"] += 1
        _atomic_write_json(registry_path, registry)
        return [by_id[window_id] for window_id in sorted(requested)]


def _window_dir(output_path, label, window):
    return str(
        Path(
            output_path,
            f"{label}-w{int(window['id']):02d}-rc{float(window['center']):g}",
        )
    )


def _load_restart(path):
    if not Path(path).exists():
        return None
    with np.load(path, allow_pickle=False) as state:
        return {
            "positions": state["pos"],
            "momenta": state["mom"],
            "md_step": int(state["md_step"]),
            "next_round": int(state["next_round"]),
        }


def _save_restart(path, state, next_round):
    _atomic_save_npz(
        path,
        pos=state["positions"],
        mom=state["momenta"],
        md_step=int(state["md_step"]),
        next_round=int(next_round),
    )


def _read_exchange_counts(path):
    if not Path(path).exists():
        return 0, 0
    rows = [
        line.split()
        for line in Path(path).read_text().splitlines()
        if line and not line.startswith("#")
    ]
    return len(rows), sum(int(row[7]) for row in rows)


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _sample_attempt(window_dir, token):
    # Tokens identify attempts; they are not path components supplied by callers.
    return Path(
        window_dir, ".sample_attempts", hashlib.sha256(token.encode()).hexdigest()
    )


def _seal_sample_attempt(attempt, round_idx, md_step):
    for path in attempt.iterdir():
        if path.is_file():
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
    _atomic_write_json(
        attempt / "receipt.json",
        {"attempt": attempt.name, "round": round_idx, "end_md_step": md_step},
    )
    _sync_directory(attempt.parent)
    _sync_directory(attempt.parent.parent)


def _sample_publication(window_dir, token, round_idx, md_step):
    attempt = _sample_attempt(window_dir, token)
    committed = Path(window_dir, "samples", f"round-{round_idx:08d}")
    receipt = {"attempt": attempt.name, "round": round_idx, "end_md_step": md_step}
    if committed.exists():
        if _load_json(committed / "receipt.json", attempts=1) != receipt:
            raise ValueError(f"Conflicting committed REUS samples: {committed}")
        # The previous process may have stopped immediately after the rename.
        _sync_directory(committed.parent)
        _sync_directory(attempt.parent)
        _sync_directory(committed.parent.parent)
        return None
    if _load_json(attempt / "receipt.json", attempts=1) != receipt:
        raise ValueError(f"REUS sample receipt does not match endpoint: {attempt}")
    return attempt, committed


def _recover_pair_transaction(transaction_path, output_path, label, windows):
    """
    Replay a one- or two-window commit, including its scientific samples.

    Do not expose any samples until all the selected restart states are durable.
    A replay after a rename must find the same attempt receipt at the destination.
    """
    if not Path(transaction_path).exists():
        return False
    with np.load(transaction_path, allow_pickle=False) as tx:
        if int(tx["committed"]):
            return False
        next_round = int(tx["next_round"])
        sides = ("left", "right") if "right_id" in tx else ("left",)
        endpoints, publications = [], []
        for side in sides:
            window = windows[int(tx[f"{side}_id"])]
            directory = Path(_window_dir(output_path, label, window))
            state = {
                "positions": tx[f"{side}_pos"],
                "momenta": tx[f"{side}_mom"],
                "md_step": int(tx[f"{side}_md_step"]),
            }
            publication = _sample_publication(
                directory, str(tx[f"{side}_token"]), next_round - 1, state["md_step"]
            )
            if publication is not None:
                publications.append(publication)
            endpoints.append((directory / "async_reus_restart.npz", state))
        for restart, state in endpoints:
            _save_restart(restart, state, next_round)
        if "exchange_line" in tx:
            line = str(tx["exchange_line"])
            log = Path(output_path, "exchange.log")
            # Only the latest uncommitted transaction can be replayed. Repair a
            # truncated trailing row, then append its receipt at most once.
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a+b") as handle:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                start = max(0, size - 4096)
                handle.seek(start)
                tail = handle.read()
                if tail and not tail.endswith(b"\n"):
                    last_newline = tail.rfind(b"\n")
                    if last_newline < 0:
                        raise ValueError("exchange log has an oversized incomplete row")
                    handle.truncate(start + last_newline + 1)
                    tail = tail[: last_newline + 1]
                identity = line.split()[:4]
                rows = tail.decode().splitlines()
                if not rows or rows[-1].split()[:4] != identity:
                    if size == 0:
                        handle.write(b"# round parity i j rc_i rc_j delta accepted\n")
                    handle.write((line + "\n").encode())
                handle.flush()
                os.fsync(handle.fileno())
    for attempt, committed in publications:
        committed.parent.mkdir(exist_ok=True)
        os.rename(attempt, committed)
        _sync_directory(committed.parent)
        _sync_directory(attempt.parent)
        _sync_directory(committed.parent.parent)
    _atomic_save_npz(transaction_path, committed=1)
    return True


def _write_window_config(output_path, label, window):
    path = Path(_window_dir(output_path, label, window), "config.yaml")
    with _atomic_file(path) as handle:
        handle.write(
            f"window_id: {window['id']}\nUMB_LOC_K: [{window['center']}, {window['kappa']}]\n"
        )
        handle.write(f"active_from: {window['active_from']}\n")
        if "inactive_from" in window:
            handle.write(f"inactive_from: {window['inactive_from']}\n")


def _load_seed_source(control_dir, campaign_id):
    path = Path(control_dir, "coordinator_seed_spec.json")
    try:
        record = _load_json(path, attempts=1)
    except OSError as exc:
        raise ValueError("coordinator seed source manifest is missing") from exc
    if (
        not isinstance(record, dict)
        or record.get("result_protocol") != _WORKER_MAILBOX_PROTOCOL
        or record.get("campaign_id") != campaign_id
    ):
        raise ValueError(
            "incompatible coordinator seed source manifest; "
            "use original software for legacy campaigns or start a new campaign"
        )
    return _normalize_seed_spec(record.get("seed_spec"))


def _freeze_seed_source(control_dir, campaign_id, seed_spec, *, existing_state=False):
    path = Path(control_dir, "coordinator_seed_spec.json")
    seed_spec = _normalize_seed_spec(seed_spec)
    if path.exists():
        if _load_seed_source(control_dir, campaign_id) != seed_spec:
            raise ValueError("campaign changed immutable coordinator seed source")
    elif existing_state:
        raise ValueError(
            "campaign seed source manifest is missing; use original software for legacy state"
        )
    else:
        _atomic_write_json(
            path,
            {
                "result_protocol": _WORKER_MAILBOX_PROTOCOL,
                "campaign_id": campaign_id,
                "seed_spec": seed_spec,
            },
        )
    return seed_spec


def _validate_registry_seeds(seed_spec, windows):
    for window in windows:
        resolve_seed_spec(seed_spec, window)


def _assignment_seed_spec(assignment, *, source=None, window=None):
    if assignment.get("result_protocol") != _WORKER_MAILBOX_PROTOCOL:
        raise ValueError(
            "incompatible REUS assignment protocol; legacy assignments cannot run"
        )
    if not isinstance(assignment.get("token"), str) or not assignment["token"]:
        raise ValueError("assignment requires a nonempty fencing token")
    concrete = _normalize_seed_spec(assignment.get("seed_spec"), concrete=True)
    assigned_window = assignment.get("window")
    if not isinstance(assigned_window, dict):
        raise ValueError("assignment requires a concrete window")
    payload_source = {k: v for k, v in concrete.items() if k != "index"}
    if concrete != resolve_seed_spec(payload_source, assigned_window):
        raise ValueError("assignment seed index does not match window seed_index")
    if window is not None:
        for key in ("id", "center", "kappa", "seed_index", "active_from"):
            if assigned_window.get(key) != window.get(key):
                raise ValueError(f"assignment changed window field {key}")
    if source is not None and concrete != resolve_seed_spec(
        source, window or assigned_window
    ):
        raise ValueError("assignment seed does not match coordinator seed source")
    return concrete


def _validate_result_seed(result, seed_spec, window):
    expected = _seed_identity(resolve_seed_spec(seed_spec, window))
    if result["seed_spec_json"] != expected:
        raise ValueError("REUS result seed identity does not match coordinator mapping")


@contextmanager
def _process_lock(path):
    """
    Fence duplicate coordinators, worker IDs, and concurrent window writers.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise LeaseLost(f"another process already holds {path}") from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _campaign_marker(control_dir, kind, campaign_id):
    if (
        not campaign_id
        or Path(str(campaign_id)).name != str(campaign_id)
        or campaign_id in {".", ".."}
    ):
        raise ValueError("campaign_id must be a nonempty path component")
    return Path(control_dir, kind, f"{campaign_id}.json")


def _assignment_path(control_dir, worker_id):
    return str(Path(control_dir, "assignments", f"worker-{int(worker_id)}.json"))


def _worker_status_path(control_dir, worker_id):
    return str(Path(control_dir, "workers", f"worker-{int(worker_id)}.json"))


def _worker_result_paths(control_dir, worker_id):
    root = Path(control_dir, "results", f"worker-{int(worker_id)}")
    return str(root.with_suffix(".npz")), str(root.with_suffix(".json"))


def _completed_result_paths(control_dir, token, worker_id, campaign_id):
    result_path, done_path = _worker_result_paths(control_dir, worker_id)
    if not Path(result_path).exists() or not Path(done_path).exists():
        return None
    receipt = _load_json(done_path)
    if (
        receipt.get("token") == token
        and receipt.get("campaign_id") == campaign_id
        and receipt.get("result_protocol") == _WORKER_MAILBOX_PROTOCOL
    ):
        return result_path, done_path
    return None


def _assignment_expiration_reason(
    token, metadata, worker_status, now, worker_timeout_s, task_timeout_s, campaign_id
):
    age = max(0.0, now - float(metadata["assigned_time"]))
    if age > task_timeout_s:
        return "task_timeout"
    if age <= worker_timeout_s:
        return None
    worker = worker_status.get(str(metadata["worker_id"]))
    if worker is None or worker.get("status") in {"missing", "unreadable"}:
        return "worker_missing"
    if worker.get("campaign_id") != campaign_id:
        return "worker_campaign_changed"
    if worker.get("heartbeat_age_s", worker_timeout_s + 1) > worker_timeout_s:
        return "worker_heartbeat_timeout"
    if worker.get("status") != "running" or worker.get("token") != token:
        return "worker_abandoned_assignment"
    return None


def _cancel_assignment(control_dir, metadata, token):
    path = _assignment_path(control_dir, metadata["worker_id"])
    with _registry_lock(path):
        if Path(path).exists():
            assignment = _load_json(path)
            if assignment.get("token") == token:
                assignment["cancelled"] = True
                _atomic_write_json(path, assignment)


def _write_worker_status(
    control_dir,
    worker_id,
    status,
    *,
    campaign_id,
    token=None,
    window_id=None,
    round_idx=None,
):
    _atomic_write_json(
        _worker_status_path(control_dir, worker_id),
        {
            "worker_id": int(worker_id),
            "campaign_id": str(campaign_id),
            "result_protocol": _WORKER_MAILBOX_PROTOCOL,
            "status": status,
            "token": token,
            "window_id": window_id,
            "round": round_idx,
            "heartbeat_time": time.time(),
        },
    )


@contextmanager
def _running_heartbeat(
    control_dir, worker_id, token, window_id, round_idx, heartbeat_s, campaign_id
):
    stop = threading.Event()

    def write():
        _write_worker_status(
            control_dir,
            worker_id,
            "running",
            campaign_id=campaign_id,
            token=token,
            window_id=window_id,
            round_idx=round_idx,
        )

    def update():
        while not stop.wait(heartbeat_s):
            write()

    write()
    thread = threading.Thread(target=update, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def _check_assignment(path, token, campaign_id, stop_path, *, seed_spec=None):
    assignment = _load_json(path)
    if (
        stop_path.exists()
        or assignment.get("cancelled")
        or assignment.get("token") != token
        or assignment.get("campaign_id") != campaign_id
    ):
        raise LeaseLost(f"assignment {token} no longer owns its lease")
    concrete = _assignment_seed_spec(assignment)
    if seed_spec is not None and concrete != seed_spec:
        raise LeaseLost(f"assignment {token} changed its coordinator-owned seed")


def _publish_result(control_dir, worker_id, assignment, result, stop_path):
    """
    Publish only while holding the same lock used to cancel or replace a lease.
    """
    path = _assignment_path(control_dir, worker_id)
    token, campaign_id = assignment["token"], assignment["campaign_id"]
    seed_spec = _assignment_seed_spec(assignment)
    with _registry_lock(path):
        _check_assignment(path, token, campaign_id, stop_path, seed_spec=seed_spec)
        result_path, done_path = _worker_result_paths(control_dir, worker_id)
        payload = dict(result)
        payload.update(
            token=token,
            campaign_id=campaign_id,
            result_protocol=_WORKER_MAILBOX_PROTOCOL,
            seed_spec_json=_seed_identity(seed_spec),
        )
        _atomic_save_npz(result_path, **payload)
        _atomic_write_json(
            done_path,
            {
                "token": token,
                "campaign_id": campaign_id,
                "worker_id": worker_id,
                "result_protocol": _WORKER_MAILBOX_PROTOCOL,
                "seed_spec": seed_spec,
                "completed_time": time.time(),
            },
        )


def _load_result(path):
    with np.load(path, allow_pickle=False) as result:
        if (
            "result_protocol" not in result
            or str(result["result_protocol"]) != _WORKER_MAILBOX_PROTOCOL
        ):
            raise ValueError(
                "incompatible REUS result protocol; legacy offers cannot resume"
            )
        if "seed_spec_json" not in result:
            raise ValueError("REUS result is missing coordinator seed provenance")
        seed_identity = _seed_identity(json.loads(str(result["seed_spec_json"])))
        value = {
            "window_id": int(result["window_id"]),
            "round": int(result["round"]),
            "positions": result["positions"],
            "momenta": result["momenta"],
            "rc": float(result["rc"]),
            "md_step": int(result["md_step"]),
            "token": str(result["token"]),
            "campaign_id": str(result["campaign_id"]),
            "result_protocol": _WORKER_MAILBOX_PROTOCOL,
            "seed_spec_json": seed_identity,
        }
    if (
        not math.isfinite(value["rc"])
        or value["positions"].ndim != 2
        or value["positions"].shape[1] != 3
        or value["momenta"].shape != value["positions"].shape
        or not np.isfinite(value["positions"]).all()
        or not np.isfinite(value["momenta"]).all()
    ):
        raise ValueError("invalid or nonfinite REUS result")
    return value


def _available_workers(
    control_dir, worker_ids, busy_workers, worker_timeout_s, campaign_id
):
    now, available, status = time.time(), [], {}
    if worker_ids is None:
        worker_ids = [
            int(path.stem.removeprefix("worker-"))
            for path in Path(control_dir, "workers").glob("worker-*.json")
        ]
    for worker_id in worker_ids:
        try:
            worker = _load_json(_worker_status_path(control_dir, worker_id), attempts=1)
        except (OSError, ValueError):
            status[str(worker_id)] = {"status": "unreadable"}
            continue
        age = max(0.0, now - float(worker.get("heartbeat_time", 0)))
        worker["heartbeat_age_s"] = age
        status[str(worker_id)] = worker
        if (
            worker.get("campaign_id") == campaign_id
            and worker.get("result_protocol") == _WORKER_MAILBOX_PROTOCOL
            and age <= worker_timeout_s
            and worker.get("status") == "idle"
            and worker_id not in busy_workers
        ):
            available.append(worker_id)
    return sorted(available), status
