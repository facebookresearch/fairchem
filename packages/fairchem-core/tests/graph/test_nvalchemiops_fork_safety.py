"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest
import torch

from fairchem.core.graph import radius_graph_pbc_nvidia as nv

requires_nvalchemiops = pytest.mark.skipif(
    not nv.nvalchemiops_installed(), reason="requires nvalchemiops"
)

# Forks a child that builds a neighbor list, after the parent initialized CUDA in
# torch only ("torch") or in torch and Warp ("load"). Prints the child's outcome.
_FORK_PROBE = textwrap.dedent(
    """
    import multiprocessing, sys
    import torch
    from fairchem.core.graph import radius_graph_pbc_nvidia as nv

    def child(queue):
        try:
            centers, *_ = nv.get_neighbors_nvidia(
                positions=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
                cell=30 * torch.eye(3),
                pbc=torch.zeros(3, dtype=torch.bool),
                cutoff=6.0,
                max_neigh=50,
            )
            queue.put(f"ok {len(centers)}")
        except RuntimeError as error:
            queue.put("refused" if "load_nvalchemiops" in str(error) else repr(error))

    if __name__ == "__main__":
        if sys.argv[1] == "load":
            nv.load_nvalchemiops()
        else:
            torch.cuda.is_available()
        context = multiprocessing.get_context("fork")
        queue = context.Queue()
        process = context.Process(target=child, args=(queue,))
        process.start()
        process.join(120)
        print(process.exitcode, queue.get() if not queue.empty() else "no result")
    """
)


def _run_fork_probe(tmp_path, mode: str, **env: str) -> str:
    script = tmp_path / "fork_probe.py"
    script.write_text(_FORK_PROBE)
    result = subprocess.run(
        [sys.executable, str(script), mode],
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
        env={**os.environ, **env},
    )
    return result.stdout.strip().splitlines()[-1]


@pytest.fixture()
def unchecked(monkeypatch):
    # As in a process that has neither run the check nor imported nvalchemiops.
    monkeypatch.setattr(nv, "_FORK_SAFE_PIDS", set())
    monkeypatch.delitem(sys.modules, "nvalchemiops", raising=False)


def test_refuses_import_after_torch_initialized_cuda_in_parent(monkeypatch, unchecked):
    monkeypatch.setattr(torch.cuda, "_is_in_bad_fork", lambda: True)
    monkeypatch.setattr(nv, "_cuda_driver_loaded", lambda: True)
    with pytest.raises(RuntimeError, match="load_nvalchemiops"):
        nv.check_nvalchemiops_fork_safety()


def test_allows_import_without_a_cuda_driver(monkeypatch, unchecked):
    # torch marks the fork even on CPU-only machines, where nothing can crash.
    monkeypatch.setattr(torch.cuda, "_is_in_bad_fork", lambda: True)
    monkeypatch.setattr(nv, "_cuda_driver_loaded", lambda: False)
    nv.check_nvalchemiops_fork_safety()


def test_allows_import_when_torch_did_not_initialize_cuda(monkeypatch, unchecked):
    monkeypatch.setattr(torch.cuda, "_is_in_bad_fork", lambda: False)
    monkeypatch.setattr(nv, "_cuda_driver_loaded", lambda: True)
    nv.check_nvalchemiops_fork_safety()


def test_skips_the_check_once_nvalchemiops_is_imported(monkeypatch, unchecked):
    # Inherited from a parent that loaded it: Warp is already initialized.
    monkeypatch.setitem(sys.modules, "nvalchemiops", object())
    monkeypatch.setattr(torch.cuda, "_is_in_bad_fork", lambda: True)
    monkeypatch.setattr(nv, "_cuda_driver_loaded", lambda: True)
    nv.check_nvalchemiops_fork_safety()


@requires_nvalchemiops
def test_neighbor_lists_import_nvalchemiops_through_the_check(monkeypatch):
    def refuse():
        raise RuntimeError("checked")

    monkeypatch.setattr(nv, "check_nvalchemiops_fork_safety", refuse)
    with pytest.raises(RuntimeError, match="checked"):
        nv.get_neighbors_nvidia(
            positions=torch.zeros(1, 3),
            cell=torch.eye(3),
            pbc=torch.zeros(3, dtype=torch.bool),
            cutoff=1.0,
            max_neigh=1,
        )


def test_dftd3_imports_nvalchemiops_through_the_check(monkeypatch):
    from fairchem.core.calculate import dftd3_calculator

    def refuse():
        raise RuntimeError("checked")

    monkeypatch.setattr(nv, "check_nvalchemiops_fork_safety", refuse)
    with pytest.raises(RuntimeError, match="checked"):
        dftd3_calculator._import_nvalchemiops()


@requires_nvalchemiops
def test_load_nvalchemiops_initializes_torch_cuda_without_nvml_check(monkeypatch):
    # With the NVML-based check torch would not initialize CUDA, and workers forked
    # afterwards segfaulted in torch's first CUDA query (warp-lang 1.17.0).
    seen = []
    monkeypatch.setenv("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: seen.append(os.environ.get("PYTORCH_NVML_BASED_CUDA_CHECK")),
    )
    monkeypatch.setattr(nv, "_import_neighbor_list", lambda: ("nl", "estimate"))
    assert nv.load_nvalchemiops() == ("nl", "estimate")
    assert seen == [None]
    assert os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] == "1"


@requires_nvalchemiops
@pytest.mark.skipif(
    nv._cuda_driver_loaded(), reason="covered by the GPU tests on a CUDA driver"
)
def test_forked_worker_builds_neighbor_list_without_a_cuda_driver(tmp_path):
    assert _run_fork_probe(tmp_path, "torch") == "0 ok 2"


@requires_nvalchemiops
@pytest.mark.gpu()
@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        # Without the check, the child segfaults in warp.init (exit code -11;
        # nvalchemi-toolkit-ops 0.4.1 to 0.6.0, warp-lang 1.17.0 to 1.20.1).
        ("torch", "0 refused"),
        ("load", "0 ok 2"),
    ],
)
def test_forked_worker_from_parent_without_visible_gpu(tmp_path, mode, expected):
    assert _run_fork_probe(tmp_path, mode, CUDA_VISIBLE_DEVICES="") == expected
