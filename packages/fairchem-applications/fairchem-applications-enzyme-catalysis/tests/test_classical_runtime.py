"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

APP = Path(__file__).resolve().parents[1] / "src/fairchem/applications/enzyme_catalysis"
PREFIX = "fairchem.applications.enzyme_catalysis"
RUNNERS = (
    ("water_nacl", "run"),
    ("water_nacl", "run_amoeba"),
    ("water_nacl", "run_drude"),
    ("hexane_nacl", "run"),
)


def _load(path, name, monkeypatch):
    """
    Load only this small runtime module, never the core model or CUDA package.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def optional_runtime(monkeypatch):
    """
    Force the optional dependency to be unavailable, even on an OpenMM test host.
    """
    monkeypatch.setitem(sys.modules, "openmm", None)
    helper = _load(
        APP / "common/openmm_utils.py", PREFIX + ".common.openmm_utils", monkeypatch
    )
    modules = {
        (system, runner): _load(
            APP / f"systems/{system}/openmm/{runner}.py",
            f"{PREFIX}.systems.{system}.openmm.{runner}",
            monkeypatch,
        )
        for system, runner in RUNNERS
    }
    return helper, modules


@pytest.mark.parametrize("identity", RUNNERS)
def test_optional_import_and_feature_error(optional_runtime, identity):
    """
    Source callable modules import without OpenMM and fail clearly at execution.
    """
    helper, modules = optional_runtime
    assert helper.openmm is None
    with pytest.raises(ImportError, match="OpenMM >=8.5.2"):
        modules[identity].run(output_path="unused", center=5.0)


@pytest.mark.parametrize("identity", RUNNERS)
def test_source_cli_help_without_optional_dependency(
    optional_runtime, identity, capsys
):
    """
    Help is metadata-only and does not require OpenMM or a scientific input.
    """
    _, modules = optional_runtime
    with pytest.raises(SystemExit) as exc:
        modules[identity].parse_args(["--help"])
    assert exc.value.code == 0
    assert "umbrella" in capsys.readouterr().out


@pytest.mark.parametrize("identity", RUNNERS)
def test_run_sim_adapter_passes_source_options(
    optional_runtime, monkeypatch, tmp_path, identity
):
    """
    The adapter delegates to the actual source stage without scheduling or writes.
    """
    _, modules = optional_runtime
    module = modules[identity]
    monkeypatch.setattr(module, "require_openmm", lambda: None)
    captured = []
    monkeypatch.setattr(module, "umbrella", lambda args: captured.append(args))
    options = {
        "input_pdb": "seed.pdb",
        "center": 5.0,
        "kappa": 20.0,
        "production_steps": 1234,
    }
    if identity != ("water_nacl", "run"):
        options.update(state_file="seed_state.xml", seed=17)
    if identity[0] == "water_nacl" and identity[1] != "run":
        options["density"] = "normal"
    module.run(output_path=str(tmp_path), workers=1, local=True, **options)
    assert len(captured) == 1
    assert captured[0].output_dir == tmp_path / "openmm"
    assert captured[0].input_pdb == Path("seed.pdb")
    assert captured[0].center == 5.0
    assert captured[0].kappa == 20.0
    assert captured[0].production_steps == 1234
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="workers"):
        module.run(output_path=str(tmp_path), workers=8, **options)


def test_periodic_restraint_conversion(optional_runtime, monkeypatch):
    """
    Preserve the Å to nm center and kJ/mol/Å² to kJ/mol/nm² spring conversion.
    """
    helper, _ = optional_runtime

    class Bond:
        def __init__(self, expression):
            self.expression = expression
            self.parameters = {}

        def addGlobalParameter(self, name, value):
            self.parameters[name] = value

        def addBond(self, atom1, atom2):
            self.atoms = (atom1, atom2)

        def setUsesPeriodicBoundaryConditions(self, value):
            self.periodic = value

    monkeypatch.setattr(helper, "openmm", SimpleNamespace(CustomBondForce=Bond))
    forces = []
    restraint = helper.add_distance_restraint(
        SimpleNamespace(addForce=forces.append), 0, 1, 5.0, 20.0
    )
    assert restraint.expression == "0.5*k*(r-r0)^2"
    assert restraint.parameters == {"r0": 0.5, "k": 2000.0}
    assert restraint.atoms == (0, 1)
    assert restraint.periodic
    assert forces == [restraint]


def test_restoring_seed_does_not_replace_new_umbrella(
    optional_runtime, monkeypatch, tmp_path
):
    """
    Preserve the source boundary between transferable state and a new restraint.
    """
    helper, _ = optional_runtime
    updates = {}
    context = SimpleNamespace(
        setPeriodicBoxVectors=lambda *x: updates.update(box=x),
        setPositions=lambda x: updates.update(positions=x),
        setVelocities=lambda x: updates.update(velocities=x),
        setTime=lambda x: updates.update(time=x),
        setStepCount=lambda x: updates.update(step=x),
        getParameters=lambda: {"r0": 0.5, "k": 2000.0},
        setParameter=lambda key, value: updates.update({key: value}),
    )
    state = SimpleNamespace(
        getPeriodicBoxVectors=lambda: (1, 2, 3),
        getPositions=lambda: "positions",
        getVelocities=lambda: "momenta",
        getTime=lambda: 100.0,
        getStepCount=lambda: 200000,
        getParameters=lambda: {"r0": 0.25, "k": 20000.0},
    )
    monkeypatch.setattr(
        helper, "XmlSerializer", SimpleNamespace(deserialize=lambda _: state)
    )
    path = tmp_path / "seed.xml"
    path.write_text("fake XML for mocked reader")
    helper.restore_state(
        SimpleNamespace(context=context), path, restore_parameters=False
    )
    assert updates["box"] == (1, 2, 3)
    assert updates["velocities"] == "momenta"
    assert updates["step"] == 200000
    assert "r0" not in updates
    assert "k" not in updates


def _constants(path):
    """
    Extract literal scientific constants without importing any simulation backend.
    """
    values = {}
    for node in ast.parse(path.read_text()).body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            with suppress(ValueError, TypeError):
                values[node.targets[0].id] = ast.literal_eval(node.value)
    return values


@pytest.mark.parametrize(
    "system,runner,expected",
    [
        (
            "water_nacl",
            "run",
            {
                "FORCE_FIELD": "amber14/tip3p.xml",
                "TIMESTEP_FS": 2.0,
                "TEMPERATURE_K": 300.0,
                "FRICTION_PER_PS": 1.0,
            },
        ),
        (
            "water_nacl",
            "run_amoeba",
            {
                "FORCE_FIELD": "amoeba2018.xml",
                "TIMESTEP_FS": 1.0,
                "NONBONDED_CUTOFF_NM": 1.2,
                "EWALD_TOLERANCE": 1e-6,
                "MUTUAL_INDUCED_TOLERANCE": 1e-6,
                "MUTUAL_INDUCED_MAX_ITERATIONS": 200,
            },
        ),
        (
            "water_nacl",
            "run_drude",
            {
                "FORCE_FIELD": "charmm_polar_2023.xml",
                "DEFAULT_TIMESTEP_FS": 0.25,
                "DRUDE_HARDWALL_NM": 0.02,
                "TEMPERATURE_K": 300.0,
                "DRUDE_TEMPERATURE_K": 1.0,
                "FRICTION_PER_PS": 5.0,
                "DRUDE_FRICTION_PER_PS": 20.0,
            },
        ),
        (
            "hexane_nacl",
            "run",
            {
                "FORCE_FIELD": "charmm_polar_2023.xml",
                "TIMESTEP_FS": 0.5,
                "DRUDE_HARDWALL_NM": 0.02,
                "TEMPERATURE_K": 300.0,
                "DRUDE_TEMPERATURE_K": 1.0,
                "FRICTION_PER_PS": 5.0,
                "DRUDE_FRICTION_PER_PS": 20.0,
            },
        ),
    ],
)
def test_source_baseline_scientific_constants(system, runner, expected):
    """
    Baselines are distinct classical force fields, not renamed eSEN calculators.
    """
    constants = _constants(APP / f"systems/{system}/openmm/{runner}.py")
    assert {name: constants[name] for name in expected} == expected


@pytest.mark.parametrize(
    "system,edge,us_steps,first_umbrella",
    [
        ("water_nacl", 30.0, 1500000, [5.0, 20]),
        ("hexane_nacl", 43.625, 300000, [2.5, 200]),
    ],
)
def test_mlip_stage_physics(system, edge, us_steps, first_umbrella):
    """
    Keep source physics and take local equilibration input paths.
    """
    configs = {
        stage: OmegaConf.load(APP / f"systems/{system}/configs/{stage}.yaml")
        for stage in ("em", "nvt", "npt", "us")
    }
    for config in configs.values():
        assert config.reus is False
        assert config.cluster is False
        assert config.workers == 1
        assert config.output == "./results"
        assert config.function._partial_ is True
        assert config.function.model_name == "esen-sm-conserving-all-omol"
        assert config.function.task_name == "omol"
        assert config.function.charge == 0
        assert config.function.spin == 1
        assert config.function.settings._target_ == (
            "fairchem.core.units.mlip_unit.api.inference.inference_settings_multigpu"
        )
    assert list(configs["em"].function.cell) == [edge] * 3
    assert list(configs["nvt"].function.cell) == [edge] * 3
    assert configs["em"].function.fmax == 0.05
    assert configs["nvt"].function.steps == 100000
    assert configs["npt"].function.steps == 200000
    for stage in ("nvt", "npt"):
        config = configs[stage]
        assert OmegaConf.is_missing(config, "traj_input_path")
        assert (
            OmegaConf.to_container(config, resolve=False)["function"][
                "input_struct_path"
            ]
            == "${traj_input_path}"
        )
    assert configs["npt"].function.starting_traj_index == -1
    us = configs["us"]
    assert us.function.steps == us_steps
    assert us.time_step == 0.5
    assert us.temperature_K == 300
    assert list(us.UMB_LOC_K) == first_umbrella
    assert us.plumed_setup[0] == "d: DISTANCE ATOMS=1,2"
    assert "COEFFICIENTS=10" in us.plumed_setup[1]
    assert "STRIDE=10" in us.plumed_setup[3]
    assert us.function.dynamics.friction._args_[0] == 0.001
    assert OmegaConf.is_missing(us, "traj_input_path")
    assert us.function.starting_traj_index == -1


@pytest.mark.parametrize(
    "system,name,duration,equil",
    [
        ("water_nacl", "jc_tip3p_us", 1000000, 50000),
        ("water_nacl", "amoeba2018_us", 1000000, 100000),
        ("water_nacl", "charmm_drude_us", 2000000, 400000),
        ("hexane_nacl", "charmm_drude_us", 600000, 50000),
    ],
)
def test_classical_single_window_configs(system, name, duration, equil):
    """
    Explicit documented production lengths do not masquerade as final campaigns.
    """
    config = OmegaConf.load(APP / f"systems/{system}/configs/{name}.yaml")
    assert config.reus is False
    assert config.cluster is False
    assert config.workers == 1
    assert config.function._partial_ is True
    assert config.function.stage == "umbrella"
    assert "model_name" not in config.function
    assert "settings" not in config.function
    assert config.function.production_steps == duration
    assert config.function.equilibration_steps == equil
    assert OmegaConf.is_missing(config.function, "center")
    if system == "water_nacl" and name == "charmm_drude_us":
        assert config.function.integrator == "nose-hoover"
        assert config.function.timestep_fs == 0.25
        assert config.function.sample_interval == 20


def test_pme_constraint_default_and_explicit_none(optional_runtime, monkeypatch):
    """
    The optional-import sentinel preserves HBonds by default and explicit flexibility.
    """
    helper, _ = optional_runtime
    monkeypatch.setattr(helper, "openmm", SimpleNamespace())
    monkeypatch.setattr(helper, "app", SimpleNamespace(PME="PME", HBonds="HBonds"))
    monkeypatch.setattr(helper, "unit", SimpleNamespace(nanometer=1.0))
    field = SimpleNamespace(createSystem=lambda topology, **options: options)
    rigid = helper.create_pme_system(field, "topology", cutoff_nm=1.2, switch_nm=1.0)
    assert rigid["constraints"] == "HBonds"
    assert rigid["nonbondedMethod"] == "PME"
    assert rigid["nonbondedCutoff"] == 1.2
    assert rigid["switchDistance"] == 1.0
    assert rigid["ewaldErrorTolerance"] == 5e-4
    flexible = helper.create_pme_system(
        field, "topology", cutoff_nm=1.2, constraints=None
    )
    assert flexible["constraints"] is None
