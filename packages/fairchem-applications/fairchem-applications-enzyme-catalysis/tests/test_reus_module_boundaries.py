"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import ast
from importlib import import_module
from pathlib import Path

from fairchem.applications.enzyme_catalysis.common.reus import reus_core

ROOT = Path(reus_core.__file__).parent
NAMESPACE = "fairchem.applications.enzyme_catalysis.common.reus"


def dependencies(name):
    tree = ast.parse((ROOT / f"{name}.py").read_text())
    return {
        node.module.removeprefix(NAMESPACE + ".")
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module
        and node.module.startswith(NAMESPACE + ".")
    }


def test_module_dependency_boundaries():
    assert dependencies("reus_core") == set()
    assert dependencies("reus_state") == {"reus_core"}
    assert dependencies("replica_worker") == {"reus_core", "reus_state"}
    assert dependencies("reus_coordinator") == {"reus_core", "reus_state"}
    assert not (ROOT / "async_reus_gp.py").exists()


def test_core_has_no_simulation_or_file_operations():
    tree = ast.parse((ROOT / "reus_core.py").read_text())
    calls = {
        ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)
    }
    assert not calls.intersection(
        {"open", "os.open", "tempfile.mkstemp", "np.load", "np.savez"}
    )
    imports = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    }
    assert not any(
        module and module.startswith(("ase", "plumed")) for module in imports
    )
    assert not hasattr(reus_core, "ReplicaWorker")
    assert not hasattr(reus_core, "_recover_pair_transaction")


def test_workers_and_coordinator_have_distinct_entry_points():
    worker = import_module(NAMESPACE + ".replica_worker")
    coordinator = import_module(NAMESPACE + ".reus_coordinator")
    state = import_module(NAMESPACE + ".reus_state")
    assert worker.run_reus_worker.__module__ == worker.__name__
    assert worker.ReplicaWorker.__module__ == worker.__name__
    assert coordinator.run_reus_coordinator.__module__ == coordinator.__name__
    assert not hasattr(coordinator, "ReplicaWorker")
    assert state._recover_pair_transaction.__module__ == state.__name__
    assert not hasattr(state, "run_reus_worker")
    assert not hasattr(state, "run_reus_coordinator")
