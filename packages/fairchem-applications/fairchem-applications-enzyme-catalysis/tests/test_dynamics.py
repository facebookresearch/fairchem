"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import functools
import importlib
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.md.verlet import VelocityVerlet
from fairchem.applications.enzyme_catalysis.cli.run_sim import (
    _register_resolvers,
)
from fairchem.applications.enzyme_catalysis.common import dynamics
from fairchem.applications.enzyme_catalysis.common.atom_mapper import AtomMapper
from omegaconf import OmegaConf


class HarmonicCalculator(Calculator):
    implemented_properties = ("energy", "forces")

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {
            "energy": float(np.sum(atoms.positions**2) / 2),
            "forces": -atoms.positions.copy(),
        }


@pytest.fixture()
def fake_model(monkeypatch):
    monkeypatch.setattr(
        dynamics, "_build_predictor", lambda *args, **kwargs: HarmonicCalculator()
    )


def state(tmp_path):
    atoms = Atoms("H2", positions=[[1, 0, 0], [0, 1, 0]], cell=[10, 10, 10], pbc=True)
    atoms.set_momenta([[0.01, 0, 0], [0, 0.01, 0]])
    atoms.info.update(charge=0, spin=1)
    path = tmp_path / "initial.traj"
    write(path, atoms)
    return path


def run(path, output, steps):
    return dynamics.run_dynamics(
        str(path),
        str(output),
        workers=1,
        settings=None,
        dynamics=lambda atoms: VelocityVerlet(atoms, timestep=0.01),
        steps=steps,
        traj_interval=1,
        log_interval=1,
        print_interval=1,
    )


def test_restart_matches_uninterrupted(tmp_path, fake_model):
    path = state(tmp_path)
    run(path, tmp_path / "full", 4)
    run(path, tmp_path / "resume", 2)
    run(path, tmp_path / "resume", 4)
    with Trajectory(str(tmp_path / "full/system.traj")) as full, Trajectory(
        str(tmp_path / "resume/system.traj")
    ) as resumed:
        assert [a.info["md_step"] for a in resumed] == [0, 1, 2, 3, 4]
        np.testing.assert_allclose(
            full[-1].positions, resumed[-1].positions, atol=1e-12
        )
        np.testing.assert_allclose(
            full[-1].get_momenta(), resumed[-1].get_momenta(), atol=1e-12
        )
        assert resumed[-1].info["charge"] == 0
        assert resumed[-1].info["spin"] == 1
    run(path, tmp_path / "resume", 4)
    with Trajectory(str(tmp_path / "resume/system.traj")) as resumed:
        assert len(resumed) == 5


@pytest.mark.parametrize("metad", [False, True], ids=["colvar", "colvar-and-hills"])
def test_native_plumed_resume_appends_outputs(tmp_path, fake_model, metad):
    pytest.importorskip("plumed", reason="PLUMED Python binding is not installed")
    from ase import units
    from ase.calculators.plumed import Plumed

    seed = state(tmp_path)
    timestep = 0.5 * units.fs
    lines = ["d: DISTANCE ATOMS=1,2"]
    if metad:
        lines.append("METAD ARG=d FILE=OUTPUT_DIR/HILLS PACE=2 SIGMA=0.02 HEIGHT=0.1")
    lines += ["PRINT ARG=d FILE=OUTPUT_DIR/COLVAR STRIDE=1", "FLUSH STRIDE=1"]
    output = tmp_path / "biased"
    options = dict(
        input_struct_path=str(seed),
        output_path=str(output),
        workers=1,
        settings=None,
        dynamics=functools.partial(VelocityVerlet, timestep=timestep),
        plumed=functools.partial(
            Plumed, input=lines, timestep=timestep, kT=300 * units.kB
        ),
        traj_interval=1,
        log_interval=1,
        print_interval=1,
    )
    dynamics.run_plumed(**options, steps=4)
    files = [output / name for name in (["COLVAR", "HILLS"] if metad else ["COLVAR"])]
    before = {path: path.read_bytes() for path in files}
    dynamics.run_plumed(**options, steps=8)
    for path, original in before.items():
        old = np.loadtxt(original.splitlines(), ndmin=2)
        new = np.loadtxt(path, ndmin=2)
        assert len(old) > 0
        assert path.read_bytes().startswith(original)
        np.testing.assert_array_equal(new[: len(old)], old)
        added_times = new[len(old) :, 0]
        assert len(added_times) > 0
        # A newly constructed kernel can print the checkpoint boundary again.
        assert added_times[0] >= old[-1, 0]
        assert np.all(np.diff(added_times) > 0)
        assert new[-1, 0] == pytest.approx(8 * 0.0005)
    with Trajectory(output / "system.traj") as traj:
        assert [a.info["md_step"] for a in traj] == list(range(9))


def test_fresh_stage_resets_source_counter(tmp_path, fake_model):
    path = state(tmp_path)
    atoms = read(path)
    atoms.info["md_step"] = 5000
    write(path, atoms)
    run(path, tmp_path / "fresh", 2)
    with Trajectory(str(tmp_path / "fresh/system.traj")) as traj:
        assert [a.info["md_step"] for a in traj] == [0, 1, 2]


def test_requires_initial_velocities(tmp_path, fake_model):
    path = tmp_path / "no_velocity.traj"
    write(path, Atoms("H", positions=[[0, 0, 0]]))
    with pytest.raises(ValueError, match="momenta"):
        run(path, tmp_path / "out", 2)


def test_single_points_write_raw_frames(tmp_path, fake_model):
    path = state(tmp_path)
    dynamics.run_single_point(str(path), str(tmp_path / "sp"), charge=1)
    with Trajectory(str(tmp_path / "sp/single_points.traj")) as evaluated:
        assert len(evaluated) == 1
        assert evaluated[0].info["charge"] == 1
        assert evaluated[0].get_potential_energy() == pytest.approx(1)
        np.testing.assert_allclose(evaluated[0].get_forces(), -evaluated[0].positions)


def test_minimization_outputs(tmp_path, fake_model):
    path = state(tmp_path)
    dynamics.run_em(str(path), str(tmp_path / "em"), 1, None, steps=2)
    assert (tmp_path / "em/system_final.pdb").is_file()


def pdb(tmp_path):
    path = tmp_path / "reference.pdb"
    atoms = Atoms(
        "OH2", positions=[[1, 1, 1], [1, 1, 2], [1, 2, 1]], cell=[10, 11, 12], pbc=True
    )
    write(path, atoms)
    return path


def test_mapping_preserves_current_box_and_constraints(tmp_path):
    path = pdb(tmp_path)
    text = path.read_text()
    path.write_text("REMARK FIXED_ATOMS 2\n" + text)
    mapper = AtomMapper(str(path))
    a = mapper.to_reduced()
    assert a.pbc.all()
    np.testing.assert_allclose(a.cell.lengths(), [10, 11, 12], atol=0.001)
    assert isinstance(a.constraints[0], FixAtoms)
    a.set_cell([13, 14, 15])
    out = tmp_path / "updated.pdb"
    mapper.to_pdb(a, str(out))
    np.testing.assert_allclose(read(out).cell.lengths(), [13, 14, 15], atol=0.001)
    assert AtomMapper(str(out)).reduced_to_serial == mapper.reduced_to_serial


def test_duplicate_serial_and_wrong_order_rejected(tmp_path):
    path = pdb(tmp_path)
    atomline = next(l for l in path.read_text().splitlines() if l.startswith("ATOM"))
    bad = tmp_path / "duplicate.pdb"
    bad.write_text(path.read_text() + atomline + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        AtomMapper(str(bad))
    mapper = AtomMapper(str(path))
    with pytest.raises(ValueError, match="composition"):
        mapper.to_pdb(Atoms("H"), str(tmp_path / "wrong.pdb"))


def test_plumed_serial_translation_and_restart(tmp_path):
    import functools

    path = pdb(tmp_path)
    # Sparse serial numbers demonstrate that PDB serials are not ASE row IDs.
    text = (
        path.read_text()
        .replace("ATOM      1", "ATOM     10")
        .replace("ATOM      2", "ATOM     20")
        .replace("ATOM      3", "ATOM     30")
    )
    path.write_text(text)
    (tmp_path / "STATE").write_text("#! FIELDS time a\n0 1\n#! FIELDS time a\n1 2\n")
    partial = functools.partial(
        dict,
        input=[
            f"MOLINFO STRUCTURE={path}",
            "d: DISTANCE ATOMS=10,20",
            "opes: OPES_METAD ARG=d STATE_WFILE=OUTPUT_DIR/STATE",
        ],
    )
    result = dynamics._resolve_plumed_setup(partial, tmp_path, is_resuming=True)
    lines = result.keywords["input"]
    assert lines[0] == "RESTART"
    assert "d: DISTANCE ATOMS=1,2" in lines
    assert "STATE_RFILE=" in lines[-1]
    assert (tmp_path / "RESUME_STATE").read_text() == "#! FIELDS time a\n1 2\n"


def test_plumed_resume_uses_each_declared_state_file(tmp_path):
    (tmp_path / "STATE").write_text("#! FIELDS time x\n0 unrelated\n")
    for filename, value in (("State_opes.dat", "flood"), ("other.dat", "other")):
        (tmp_path / filename).write_text(
            f"#! FIELDS time x\n0 old\n#! FIELDS time x\n1 {value}\n"
        )
    partial = functools.partial(
        dict,
        input=[
            "flood: OPES_METAD ARG=cv1 STATE_WFILE=OUTPUT_DIR/State_opes.dat STORE_STATES",
            "other: OPES_METAD ARG=cv2 STATE_WFILE=OUTPUT_DIR/other.dat STORE_STATES",
        ],
    )
    result = dynamics._resolve_plumed_setup(partial, tmp_path, is_resuming=True)
    lines = result.keywords["input"]
    assert lines[0] == "RESTART"
    assert f"STATE_RFILE={tmp_path / 'RESUME_State_opes.dat'}" in lines[1]
    assert f"STATE_RFILE={tmp_path / 'RESUME_other.dat'}" in lines[2]
    assert (
        tmp_path / "RESUME_State_opes.dat"
    ).read_text() == "#! FIELDS time x\n1 flood\n"
    assert (tmp_path / "RESUME_other.dat").read_text() == "#! FIELDS time x\n1 other\n"


def test_plumed_resume_preserves_explicit_state_read_file(tmp_path):
    partial = functools.partial(
        dict,
        input=[
            "opes: OPES_METAD ARG=x STATE_WFILE=OUTPUT_DIR/State_opes.dat STATE_RFILE=custom.dat"
        ],
    )
    result = dynamics._resolve_plumed_setup(partial, tmp_path, is_resuming=True)
    assert result.keywords["input"][-1].count("STATE_RFILE=") == 1
    assert "STATE_RFILE=custom.dat" in result.keywords["input"][-1]


def test_plumed_resume_keeps_same_basename_states_separate(tmp_path):
    for directory, value in (("left", "one"), ("right", "two")):
        folder = tmp_path / directory
        folder.mkdir()
        (folder / "STATE").write_text(f"#! FIELDS time x\n1 {value}\n")
    partial = functools.partial(
        dict,
        input=[
            "one: OPES_METAD ARG=x STATE_WFILE=OUTPUT_DIR/left/STATE",
            "two: OPES_METAD ARG=y STATE_WFILE=OUTPUT_DIR/right/STATE",
        ],
    )
    result = dynamics._resolve_plumed_setup(partial, tmp_path, is_resuming=True)
    files = [line.split("STATE_RFILE=")[1] for line in result.keywords["input"][1:]]
    assert files[0] != files[1]
    assert [Path(file).read_text() for file in files] == [
        "#! FIELDS time x\n1 one\n",
        "#! FIELDS time x\n1 two\n",
    ]


def test_plumed_resume_does_not_overwrite_explicit_state_file(tmp_path):
    explicit = tmp_path / "RESUME_STATE"
    explicit.write_text("#! FIELDS time x\n1 explicit\n")
    (tmp_path / "STATE").write_text("#! FIELDS time x\n1 automatic\n")
    partial = functools.partial(
        dict,
        input=[
            "manual: OPES_METAD ARG=x STATE_RFILE=OUTPUT_DIR/RESUME_STATE",
            "auto: OPES_METAD ARG=y STATE_WFILE=OUTPUT_DIR/STATE",
        ],
    )
    result = dynamics._resolve_plumed_setup(partial, tmp_path, is_resuming=True)
    generated = Path(result.keywords["input"][-1].split("STATE_RFILE=")[1])
    assert generated != explicit
    assert explicit.read_text() == "#! FIELDS time x\n1 explicit\n"
    assert generated.read_text() == "#! FIELDS time x\n1 automatic\n"


def test_plumed_resume_rechecks_generated_state_name_collisions(tmp_path):
    inputs = []
    for folder, name, value in (
        ("left", "STATE", "one"),
        ("middle", "3_STATE", "two"),
        ("right", "STATE", "three"),
    ):
        directory = tmp_path / folder
        directory.mkdir()
        (directory / name).write_text(f"#! FIELDS time x\n1 {value}\n")
        inputs.append(
            f"{folder}: OPES_METAD ARG=x STATE_WFILE=OUTPUT_DIR/{folder}/{name}"
        )
    result = dynamics._resolve_plumed_setup(
        functools.partial(dict, input=inputs), tmp_path, is_resuming=True
    )
    banks = [
        Path(line.split("STATE_RFILE=")[1]) for line in result.keywords["input"][1:]
    ]
    assert len(set(banks)) == 3
    assert [bank.read_text() for bank in banks] == [
        "#! FIELDS time x\n1 one\n",
        "#! FIELDS time x\n1 two\n",
        "#! FIELDS time x\n1 three\n",
    ]


def test_plumed_relative_state_path_follows_plumed_cwd(tmp_path, monkeypatch):
    cwd, output = tmp_path / "cwd", tmp_path / "output"
    cwd.mkdir()
    output.mkdir()
    (cwd / "state.dat").write_text("#! FIELDS time x\n1 correct\n")
    (output / "state.dat").write_text("#! FIELDS time x\n1 unrelated\n")
    monkeypatch.chdir(cwd)
    partial = functools.partial(
        dict, input=["opes: OPES_METAD ARG=x STATE_WFILE=state.dat"]
    )
    result = dynamics._resolve_plumed_setup(partial, output, is_resuming=True)
    line = result.keywords["input"][-1]
    assert "STATE_WFILE=state.dat" in line
    assert (
        Path(line.split("STATE_RFILE=")[1]).read_text()
        == "#! FIELDS time x\n1 correct\n"
    )


def test_unit_resolver():
    _register_resolvers()
    _register_resolvers()
    config = OmegaConf.create({"x": "${get_const:ase.units,fs}"})
    from ase import units

    assert config.x == units.fs


def test_base_imports_do_not_require_optional_packages():
    for name in ["common.dynamics", "common.atom_mapper", "cli.run_sim"]:
        importlib.import_module("fairchem.applications.enzyme_catalysis." + name)


def test_metadata_does_not_capture_credentials(tmp_path, fake_model, monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "never_record_this")
    run(state(tmp_path), tmp_path / "out", 1)
    text = (tmp_path / "out/run_metadata.json").read_text()
    assert "never_record_this" not in text
    assert "spin_multiplicity" in text


def test_plumed_atom_ranges_and_named_groups():
    mapping = {10: 0, 20: 1, 30: 2}
    translated = dynamics._translate_plumed_atoms(
        "d: DISTANCE ATOMS=10-30:10 GROUPB=named,20", mapping
    )
    assert "ATOMS=1,2,3" in translated
    assert "GROUPB=named,2" in translated
    with pytest.raises(ValueError, match="range"):
        dynamics._translate_plumed_atoms("ATOMS=10-30:0", mapping)


def test_rotated_periodic_cell_pdb_roundtrip(tmp_path):
    path = pdb(tmp_path)
    mapper = AtomMapper(str(path))
    atoms = mapper.to_reduced()
    atoms.set_cell([[0, 10, 0], [-11, 0, 0], [0, 0, 12]])
    atoms.set_scaled_positions([[0.05, 0.05, 0], [0.95, 0.05, 0], [0.05, 0.95, 0]])
    before = atoms.get_all_distances(mic=True)
    output = tmp_path / "rotated.pdb"
    mapper.to_pdb(atoms, str(output))
    np.testing.assert_allclose(
        read(output).get_all_distances(mic=True), before, atol=0.003
    )


def test_plumed_preserves_seed_pbc_and_finalizes(tmp_path, fake_model):
    import functools
    from types import SimpleNamespace

    finalized = []
    path = state(tmp_path)
    atoms = read(path)
    atoms.set_pbc(False)
    write(path, atoms)

    class FakePlumed(HarmonicCalculator):
        def __init__(self, calc, atoms, input):
            super().__init__()
            self.plumed = SimpleNamespace(finalize=lambda: finalized.append(True))

    dynamics.run_plumed(
        str(path),
        str(tmp_path / "biased"),
        1,
        None,
        dynamics=lambda atoms: VelocityVerlet(atoms, timestep=0.01),
        plumed=functools.partial(FakePlumed, input=[]),
        steps=1,
        traj_interval=1,
        log_interval=1,
        print_interval=1,
    )
    with Trajectory(str(tmp_path / "biased/system.traj")) as traj:
        assert not traj[-1].pbc.any()
    assert finalized == [True]

    def fail(atoms):
        raise RuntimeError("Integrator construction failed")

    with pytest.raises(RuntimeError, match="construction"):
        dynamics.run_plumed(
            str(path),
            str(tmp_path / "failed"),
            1,
            None,
            dynamics=fail,
            plumed=functools.partial(FakePlumed, input=[]),
            steps=1,
        )
    assert finalized == [True, True]
