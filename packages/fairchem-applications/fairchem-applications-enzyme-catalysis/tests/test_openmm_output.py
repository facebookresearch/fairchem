"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fairchem.applications.enzyme_catalysis.common import openmm_utils
from fairchem.applications.enzyme_catalysis.systems.water_nacl.openmm import run as jc


@pytest.mark.parametrize("module", [openmm_utils, jc], ids=["shared", "jc"])
def test_final_pdb_uses_current_state_box_not_original_topology(
    tmp_path, monkeypatch, module
):
    current_box = "current-NPT-or-restored-box"
    topology = SimpleNamespace(box="original-PDB-box")
    topology.setPeriodicBoxVectors = lambda box: setattr(topology, "box", box)
    state = SimpleNamespace(
        getPeriodicBoxVectors=lambda: current_box,
        getPositions=lambda: "current-positions",
    )
    checkpoints = []
    simulation = SimpleNamespace(
        topology=topology,
        context=SimpleNamespace(getState=lambda **kwargs: state),
        saveCheckpoint=checkpoints.append,
    )

    def write_pdb(topology, positions, handle):
        assert topology.box == current_box
        assert positions == "current-positions"
        handle.write(topology.box)

    monkeypatch.setattr(
        module, "app", SimpleNamespace(PDBFile=SimpleNamespace(writeFile=write_pdb))
    )
    monkeypatch.setattr(
        module,
        "XmlSerializer",
        SimpleNamespace(serialize=lambda _: "current-state-XML"),
    )
    if module is openmm_utils:
        monkeypatch.setattr(module, "state_summary", lambda *args: {})
        returned, _ = module.save_state(simulation, object(), tmp_path, "final")
        assert returned is state
    else:
        module._write_final(simulation, tmp_path)
    assert (tmp_path / "final.pdb").read_text() == current_box
    assert checkpoints
