"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Pure umbrella exchange mathematics and seed/window scheduling rules.
"""

from __future__ import annotations

import copy
import json
import math
import os
from collections.abc import Mapping
from numbers import Integral

import numpy as np

KB = {"kJ": 0.0083144621, "eV": 8.617333262e-5}


def bias_energy(rc, center, kappa, period=None):
    difference = rc - center
    if period is not None:
        difference = (difference + 0.5 * period) % period - 0.5 * period
    return 0.5 * kappa * difference * difference


def swap_delta(rc_i, rc_j, ci, ki, cj, kj, period=None):
    # Before minus after: positive differences are accepted unconditionally.
    return (
        bias_energy(rc_i, ci, ki, period)
        + bias_energy(rc_j, cj, kj, period)
        - bias_energy(rc_j, ci, ki, period)
        - bias_energy(rc_i, cj, kj, period)
    )


def swap_accept(rc_i, rc_j, ci, ki, cj, kj, beta, uniform, period=None):
    delta = swap_delta(rc_i, rc_j, ci, ki, cj, kj, period)
    return delta >= 0.0 or uniform < math.exp(beta * delta)


def exchange_pair(
    left_result,
    right_result,
    left_window,
    right_window,
    *,
    beta,
    uniform,
    exchange=True,
    period=None,
):
    """
    Decide a harmonic-umbrella exchange and return the two next window states.

    Delta is bias-before minus bias-after. On acceptance only positions and
    momenta move; all other endpoint metadata, including MD clocks, stays with
    its window. Rejection still returns both completed MD endpoints. Inputs are
    not modified; returned dictionaries share the selected array references.

    The caller owns same-round neighbor selection, the deterministic uniform
    variate, provenance validation and durable transaction/commit operations.
    """
    args = (
        left_result["rc"],
        right_result["rc"],
        left_window["center"],
        left_window["kappa"],
        right_window["center"],
        right_window["kappa"],
    )
    delta = swap_delta(*args, period=period)
    accepted = bool(exchange and (delta >= 0.0 or uniform < math.exp(beta * delta)))
    left_state, right_state = dict(left_result), dict(right_result)
    if left_state["positions"].shape != right_state["positions"].shape:
        raise ValueError("exchange requires identical atom ordering and counts")
    if accepted:
        left_state["positions"], right_state["positions"] = (
            right_result["positions"],
            left_result["positions"],
        )
        left_state["momenta"], right_state["momenta"] = (
            right_result["momenta"],
            left_result["momenta"],
        )
    return left_state, right_state, delta, accepted


def _seed_index(value):
    """
    Reject ambiguous frame selectors instead of truncating or using negative indices.
    """
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("seed index must be a nonnegative integer")
    return int(value)


def _normalize_seed_spec(seed_spec, *, concrete=False):
    """
    Normalize a coordinator source or its concrete per-window descriptor without I/O.
    """
    if not isinstance(seed_spec, Mapping):
        raise ValueError("seed_spec must be a traj or pdb mapping")
    kind = seed_spec.get("kind")
    if not isinstance(kind, str) or kind not in {"traj", "pdb"}:
        raise ValueError("seed_spec kind must be traj or pdb")
    path_key = "traj_path" if kind == "traj" else "pdb_path"
    required = {"kind", path_key}
    if concrete and kind == "traj":
        required.add("index")
    if set(seed_spec) != required:
        raise ValueError(
            f"seed_spec requires exactly {sorted(required)}; indices lists are obsolete"
        )
    path = seed_spec[path_key]
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError(f"seed_spec {path_key} must be a nonempty path")
    path = os.fspath(path)
    if not isinstance(path, str) or not path.strip() or "\x00" in path:
        raise ValueError(f"seed_spec {path_key} must be a nonempty path")
    # Lexical absolute paths provide stable JSON identity without reading scientific
    # inputs or resolving filesystem symlinks on the coordinator.
    result = {"kind": kind, path_key: os.path.abspath(os.path.expanduser(path))}
    if concrete and kind == "traj":
        result["index"] = _seed_index(seed_spec["index"])
    return result


def resolve_seed_spec(seed_spec, window):
    """
    Resolve the sole coordinator-owned frame mapping for one logical window.
    """
    concrete = _normalize_seed_spec(seed_spec)
    if concrete["kind"] == "traj":
        if "seed_index" not in window:
            raise ValueError(
                f"trajectory window {window.get('id')} requires seed_index"
            )
        concrete["index"] = _seed_index(window["seed_index"])
    return concrete


def _seed_identity(seed_spec):
    return json.dumps(
        _normalize_seed_spec(seed_spec, concrete=True),
        sort_keys=True,
        separators=(",", ":"),
    )


def _normalized_window(window):
    result = {
        "id": int(window["id"]),
        "center": float(window["center"]),
        "kappa": float(window["kappa"]),
        "active_from": int(window.get("active_from", 0)),
    }
    if "seed_index" in window:
        result["seed_index"] = _seed_index(window["seed_index"])
    if window.get("inactive_from") is not None:
        result["inactive_from"] = int(window["inactive_from"])
    if result["id"] < 0 or result["active_from"] < 0:
        raise ValueError("window id and active_from must be non-negative")
    if not math.isfinite(result["center"]) or not math.isfinite(result["kappa"]):
        raise ValueError("center and kappa must be finite")
    if result["kappa"] < 0:
        raise ValueError("kappa must be non-negative")
    if result.get("inactive_from", result["active_from"]) < result["active_from"]:
        raise ValueError("inactive_from must not precede active_from")
    return result


def normalize_window_registry(value):
    windows = [_normalized_window(window) for window in value["windows"]]
    ids = [window["id"] for window in windows]
    biases = [(window["center"], window["kappa"]) for window in windows]
    if not windows or len(ids) != len(set(ids)):
        raise ValueError("windows must be nonempty with unique ids")
    if len(biases) != len(set(biases)):
        raise ValueError("window center/kappa pairs must be unique")
    return {"version": int(value.get("version", 0)), "windows": windows}


def registry_from_ladder(ladder):
    return normalize_window_registry(
        {
            "windows": [
                {"id": index, "center": center, "kappa": kappa}
                for index, (center, kappa) in enumerate(ladder)
            ]
        }
    )


def window_is_active(window, round_idx):
    return (
        int(window["active_from"])
        <= round_idx
        < int(window.get("inactive_from", round_idx + 1))
    )


def window_target_round(window, terminal_round):
    return min(terminal_round, int(window.get("inactive_from", terminal_round)))


def active_neighbor_pairs(windows, round_idx):
    active = sorted(
        (window for window in windows.values() if window_is_active(window, round_idx)),
        key=lambda window: (window["center"], window["id"]),
    )
    return [
        (active[i]["id"], active[i + 1]["id"])
        for i in range(round_idx % 2, len(active) - 1, 2)
    ]


def pair_uniform(base_seed, round_idx, pair_index):
    rng = np.random.default_rng(int(base_seed) + int(round_idx))
    return float(rng.random(pair_index + 1)[-1])


def merge_registry_updates(current, registry, *, first_safe_round):
    merged, additions, deactivations = copy.deepcopy(current), [], []
    requested = {w["id"]: w for w in normalize_window_registry(registry)["windows"]}
    if current.keys() - requested.keys():
        raise ValueError("async window registry is append-only")
    for window_id, window in requested.items():
        if window_id not in current:
            window["active_from"] = max(window["active_from"], first_safe_round)
            if "inactive_from" in window:
                window["inactive_from"] = max(
                    window["inactive_from"], window["active_from"]
                )
            merged[window_id] = window
            additions.append(window)
            continue
        existing = current[window_id]
        for key in ("center", "kappa", "seed_index", "active_from"):
            if existing.get(key) != window.get(key):
                raise ValueError(f"window {window_id} changed immutable field {key}")
        if "inactive_from" in existing:
            if window.get("inactive_from") != existing["inactive_from"]:
                raise ValueError("changed immutable field inactive_from")
        elif "inactive_from" in window:
            merged[window_id]["inactive_from"] = max(
                window["inactive_from"], first_safe_round
            )
            deactivations.append(merged[window_id])
    normalize_window_registry({"windows": list(merged.values())})
    return merged, additions, deactivations


def _terminal_round(windows, n_rounds):
    return max(window["active_from"] for window in windows.values()) + int(n_rounds)


def _released_window_ids(windows, rounds, states):
    released = {
        window_id
        for window_id, window in windows.items()
        if window["active_from"] == 0 or states.get(window_id) is not None
    }
    if not released:
        raise ValueError("window registry must contain a window active from round 0")
    while True:
        frontier = max(rounds[window_id] for window_id in released)
        additions = {
            window_id
            for window_id, window in windows.items()
            if window_id not in released and window["active_from"] <= frontier
        }
        if not additions:
            return released
        released.update(additions)
