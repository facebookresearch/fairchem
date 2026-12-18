"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import functools
import inspect
import re
from collections import Counter
from importlib.resources import files
from pathlib import Path

import pytest
from ase import units
from fairchem.applications.enzyme_catalysis.cli.reus_manager import build_role_config
from fairchem.applications.enzyme_catalysis.cli.run_sim import (
    _register_resolvers,
)
from fairchem.applications.enzyme_catalysis.common.reus import plumed_rc_name
from hydra import compose, initialize_config_dir
from hydra.utils import get_object, instantiate
from omegaconf import OmegaConf
from omegaconf.errors import InterpolationResolutionError, MissingMandatoryValue

from fairchem.core.units.mlip_unit.api.inference import inference_settings_multigpu

SYSTEMS = Path(str(files("fairchem.applications.enzyme_catalysis") / "systems"))
ALL_CONFIGS = sorted(SYSTEMS.glob("**/configs/**/*.yaml"))
CONFIGS = [path for path in ALL_CONFIGS if not OmegaConf.load(path).get("reus", False)]
SYSTEM_NAMES = {
    "ch_mutase",
    "petase",
    "ndpk",
    "1fme",
    "water",
    "water_nacl",
    "hexane_nacl",
    "ala15",
}
FORBIDDEN_KEYS = {
    "renderer",
    "render_interval_steps",
    "health_checker",
    "log_wandb",
    "density_logging_interval",
    "charge_logging",
    "xtc_pdb_path",
    "parent_wandb_run_id",
    "workers_per_node",
}


def _walk(value):
    """
    Visit composed config nodes without instantiating any simulation component.
    """
    yield value
    if isinstance(value, dict):
        for child in value.values():
            yield from _walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk(child)


def _compose(path):
    """
    Supply only the user-owned mandatory fields for a CPU composition check.
    """
    overrides = []
    source = OmegaConf.load(path)
    _register_resolvers()

    def missing_paths(value, prefix=""):
        if isinstance(value, dict):
            for key, child in value.items():
                yield from missing_paths(child, f"{prefix}.{key}".lstrip("."))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                yield from missing_paths(child, f"{prefix}.{index}")
        elif value == "???":
            yield prefix

    for key in missing_paths(OmegaConf.to_container(source, resolve=False)):
        field = key.rsplit(".", 1)[-1]
        if field == "campaign_id":
            value = "config-test"
        elif field in {"center", "kappa"}:
            value = "3.5" if field == "center" else "20.0"
        elif field in {"worker_count", "seed", "steps"}:
            value = {"worker_count": "2", "seed": "1234", "steps": "1000"}[field]
        else:
            value = "/tmp/config-test-unused-input.traj"
        overrides.append(f"{key}={value}")
    with initialize_config_dir(version_base=None, config_dir=str(path.parent)):
        return compose(config_name=path.stem, overrides=overrides)


def _resolved(path):
    return OmegaConf.to_container(_compose(path), resolve=True, throw_on_missing=True)


def _config(system, name):
    path = SYSTEMS / system / f"{name}.yaml"
    if not path.is_file():
        path = SYSTEMS / system / "configs" / f"{name}.yaml"
    return _resolved(path)


@pytest.fixture(autouse=True)
def local_data_root(monkeypatch, tmp_path):
    """
    Use an empty test directory, never a model, scientific input or shared state.
    """
    monkeypatch.setenv("FAIRCHEM_ENZYME_DATA_ROOT", str(tmp_path))
    return tmp_path


def test_curated_scope_and_pending_recipes():
    assert len(ALL_CONFIGS) == 47
    assert len(CONFIGS) == 45
    assert {p.name for p in SYSTEMS.iterdir() if p.is_dir()} == SYSTEM_NAMES
    for system in SYSTEM_NAMES:
        assert (SYSTEMS / system / "README.md").is_file()
    for system, count in (("water_nacl", 7), ("hexane_nacl", 5)):
        assert len(list((SYSTEMS / system).glob("configs/*.yaml"))) == count
        assert (SYSTEMS / system / "openmm").is_dir()
    assert {p.stem for p in (SYSTEMS / "ndpk/configs").glob("*.yaml")} == {
        "em",
        "nvt",
        "npt",
        "2d_metad",
        "us_cv1",
        "us_cv2",
        "opes_flooding_cv1",
    }
    assert all(
        p.suffix in {".md", ".yaml", ".py"}
        for p in SYSTEMS.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: str(p.relative_to(SYSTEMS)))
def test_safe_composition_and_target_signatures(path, local_data_root):
    cfg = _compose(path)
    resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    assert resolved["cluster"] is False
    assert resolved["workers"] == 1
    assert resolved["output"] == "./results"
    assert resolved["data_root"] == str(local_data_root)
    assert resolved["function"]["_partial_"] is True
    for node in _walk(resolved):
        if not isinstance(node, dict):
            continue
        assert FORBIDDEN_KEYS.isdisjoint(node)
        assert not any(
            key.startswith(("wandb", "bayeswham", "dashboard", "overlap"))
            for key in node
        )
        if "_target_" not in node:
            continue
        target_name = node["_target_"]
        assert target_name.startswith(
            (
                "fairchem.applications.enzyme_catalysis.common.dynamics.",
                "fairchem.applications.enzyme_catalysis.common.reus.",
                "fairchem.applications.enzyme_catalysis.systems.water_nacl.openmm.",
                "fairchem.applications.enzyme_catalysis.systems.hexane_nacl.openmm.",
                "fairchem.core.units.mlip_unit.api.inference.",
                "ase.",
                "operator.",
            )
        )
        target = get_object(target_name)
        assert callable(target)
        kwargs = {k: v for k, v in node.items() if not k.startswith("_")}
        inspect.signature(target).bind_partial(*node.get("_args_", []), **kwargs)
    # Prevent recursive instantiation of model settings, integrators or PLUMED.
    # Only construct the launcher's deferred callable; never call it.
    deferred = instantiate(cfg.function, _recursive_=False)
    assert isinstance(deferred, functools.partial)
    inspect.signature(deferred.func).bind(
        output_path="unused-output", workers=1, local=True, **deferred.keywords
    )
    text = path.read_text()
    assert "uma_enzyme_internal" not in text
    assert "inference_settings_turbo" not in text
    assert not re.search(r"/(checkpoint|storage|home)/", text)


def test_data_root_is_required_and_can_be_overridden(monkeypatch, tmp_path):
    monkeypatch.delenv("FAIRCHEM_ENZYME_DATA_ROOT")
    cfg = _compose(SYSTEMS / "water/configs/water512_em.yaml")
    with pytest.raises(InterpolationResolutionError, match="FAIRCHEM_ENZYME_DATA_ROOT"):
        OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    cfg.data_root = str(tmp_path)
    resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    assert resolved["function"]["input_struct_path"] == str(
        tmp_path / "water/starting_structures/reference_512_water.pdb"
    )


@pytest.mark.parametrize(
    ("path", "missing"),
    [
        ("ch_mutase/2CHT/configs/em.yaml", "structure_input_path"),
        ("ch_mutase/2CHT/configs/opes_metad.yaml", "mole_input_path"),
        ("ch_mutase/3ZO8/configs/cluster_single_points.yaml", "cluster_file"),
        ("petase/acylation/configs/reus/reus.yaml", "campaign_id"),
        ("petase/deacylation/configs/reus/reus.yaml", "campaign_id"),
    ],
)
def test_unreleased_input_and_campaign_are_not_fabricated(path, missing):
    cfg = OmegaConf.load(SYSTEMS / path)
    _register_resolvers()
    assert OmegaConf.is_missing(cfg, missing)
    with pytest.raises((MissingMandatoryValue, InterpolationResolutionError)):
        OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)


def test_model_settings_use_multigpu_preset():
    mlip_recipes = 0
    for path in ALL_CONFIGS:
        cfg = _compose(path)
        function = (
            build_role_config(cfg, "worker").function if cfg.reus else cfg.function
        )
        if "model_name" not in function:
            assert "settings" not in function
            continue
        mlip_recipes += 1
        assert function.model_name == "esen-sm-conserving-all-omol"
        assert function.task_name == "omol"
        assert function.spin == 1
        assert function.charge == (1 if path.stem == "cluster_single_points" else 0)
        actual = instantiate(function.settings)
        assert actual == inference_settings_multigpu()
        assert actual.nitro is False
    assert mlip_recipes == 43


def test_requested_petase_reaction_method_layout():
    assert not (SYSTEMS / "petase/configs").exists()
    for reaction in ("acylation", "deacylation"):
        root = SYSTEMS / "petase" / reaction / "configs"
        assert root.is_dir()
        assert {p.stem for p in root.glob("*.yaml")} == {"em", "nvt", "npt"}
        assert {p.stem for p in (root / "reus").glob("*.yaml")} == {"reus"}
        assert (root / "metad" / f"{reaction}_wt_metad.yaml").is_file()
        assert not any(p.name == "configs" for p in root.rglob("*") if p.is_dir())
        wrapper = OmegaConf.load(root / "reus/reus.yaml")
        assert wrapper.reus is True
        assert "coordinator_config" not in wrapper.campaign
        assert "worker_config" not in wrapper.campaign
        assert "indices" not in wrapper.coordinator.function.seed_spec
        assert "seed_spec" not in wrapper.worker.function
        assert all(
            "seed_index" in window
            for window in wrapper.coordinator.function.window_registry.windows
        )
    for path in ALL_CONFIGS:
        assert "source_candidate" not in path.name
        text = "\n".join(
            line
            for line in path.read_text().splitlines()
            if not line.startswith("# Source")
        )
        assert "source_candidate" not in text


def test_petase_preparation_stage_physics():
    acyl = {
        stage: _config("petase", f"acylation/configs/{stage}")["function"]
        for stage in ("em", "nvt", "npt")
    }
    deacyl = {
        stage: _config("petase", f"deacylation/configs/{stage}")["function"]
        for stage in ("em", "nvt", "npt")
    }
    assert acyl["em"]["steps"] == 10_000
    assert acyl["em"]["fmax"] == 0.05
    assert acyl["em"]["cell"] == [80.0] * 3
    assert acyl["nvt"]["steps"] == 100_000
    assert acyl["nvt"]["dynamics"]["timestep"]["_args_"] == [1.0, units.fs]
    assert acyl["nvt"]["initialize_velocities"]["temperature_K"] == 310
    for group in (acyl, deacyl):
        assert group["npt"]["steps"] == 200_000
        assert group["npt"]["dynamics"]["timestep"]["_args_"] == [0.5, units.fs]
        assert group["npt"]["dynamics"]["temperature_K"] == 310
        assert group["npt"]["dynamics"]["tdamp"]["_args_"] == [100.0, units.fs]
        assert group["npt"]["dynamics"]["pdamp"]["_args_"] == [5000.0, units.fs]
    assert deacyl["em"]["steps"] == 5000
    assert deacyl["em"]["cell"] == [80.994] * 3
    assert deacyl["nvt"]["initialize_velocities"]["temperature_K"] == 50


def test_run_types_and_key_physical_parameters():
    counts = Counter(
        _resolved(path)["function"]["_target_"].rsplit(".", 1)[-1] for path in CONFIGS
    )
    assert counts == {
        "run_em": 10,
        "run_dynamics": 17,
        "run_plumed": 13,
        "run": 4,
        "run_single_point": 1,
    }
    water = _config("water", "water512_nvt")["function"]
    assert water["cell"] == [24.859] * 3
    assert water["steps"] == 4_000_000
    assert water["dynamics"]["timestep"]["_args_"] == [0.5, units.fs]
    assert water["dynamics"]["friction"]["_args_"] == [0.01, units.fs]
    fsd = _config("1fme", "1fme_nvt")["function"]
    assert fsd["steps"] == 2_000_000
    assert fsd["dynamics"]["timestep"]["_args_"] == [1.0, units.fs]
    ndpk = _config("ndpk", "nvt")["function"]
    assert ndpk["steps"] == 1_000_000
    assert ndpk["dynamics"]["timestep"]["_args_"] == [0.5, units.fs]
    cm = _config("ch_mutase/3ZO8", "enzyme_opes_flooding")
    assert cm["barrier"] == 60
    assert cm["BIAS_EXCLUSION"] == 0.075  # Source value, not repaired to paper.
    assert any("ATOMS=5777,5764" in line for line in cm["plumed_setup"])
    acyl = _config("petase/acylation/configs/metad", "acylation_wt_metad")
    assert acyl["lower_wall"] == -11.0
    assert acyl["upper_wall"] == 2.2
    # The packaged one-frame seed preserves source frame 198 at index 0.
    assert acyl["function"]["starting_traj_index"] == 0
    deacyl = _config("petase/deacylation/configs/metad", "deacylation_wt_metad")
    assert any("ser_restrain:" in line for line in deacyl["plumed_setup"])
    assert any("wat_restrain:" in line for line in deacyl["plumed_setup"])


@pytest.mark.parametrize(
    ("reaction", "entries", "active", "version"),
    [("acylation", 85, 74, 36), ("deacylation", 62, 52, 20)],
)
def test_reus_canonical_registry_and_worker_pair(reaction, entries, active, version):
    path = SYSTEMS / f"petase/{reaction}/configs/reus/reus.yaml"
    cfg = _compose(path)
    coordinator = OmegaConf.to_container(
        build_role_config(cfg, "coordinator").function, resolve=True
    )
    worker = OmegaConf.to_container(
        build_role_config(cfg, "worker").function, resolve=True
    )
    registry = coordinator["window_registry"]
    windows = registry["windows"]
    assert registry["version"] == version
    assert len(windows) == entries
    assert len({w["id"] for w in windows}) == entries
    assert (
        sum(
            w["active_from"] <= 1999 < w.get("inactive_from", float("inf"))
            for w in windows
        )
        == active
    )
    assert coordinator["tau"] == 1000
    assert coordinator["n_rounds"] == 2000
    assert coordinator["exchange"] is True
    assert coordinator["temperature_K"] == worker["temperature_K"] == 310
    assert coordinator["base_seed"] == worker["base_seed"] == 20260828
    assert "seed_spec" not in worker
    assert coordinator["seed_spec"]["kind"] == "traj"
    assert "indices" not in coordinator["seed_spec"]
    assert coordinator["simulation_output_path"] == worker["simulation_output_path"]
    assert "rc_spec" not in coordinator
    assert "rc_spec" not in worker
    assert coordinator["rc_period"] is None
    assert plumed_rc_name(instantiate(worker["plumed"])) == "rc"
    assert worker["group_size"] == 1
    assert worker["gp_config"] is None
    assert "workers_per_node" not in worker
    assert "__CENTER__" in "\n".join(worker["plumed"]["input"])
    assert "__KAPPA__" in "\n".join(worker["plumed"]["input"])
    max_seed = 67 if reaction == "acylation" else 43
    assert all(0 <= w["seed_index"] <= max_seed for w in windows)
    # Preserve what the old WORKER actually selected, not the ignored coordinator list.
    if reaction == "acylation":
        expected_seeds = dict(enumerate(range(68)))
        expected_seeds.update(
            dict(
                enumerate(
                    [
                        44,
                        24,
                        23,
                        23,
                        24,
                        24,
                        24,
                        24,
                        25,
                        25,
                        26,
                        26,
                        26,
                        26,
                        27,
                        27,
                        27,
                    ],
                    start=68,
                )
            )
        )
    else:
        expected_seeds = dict(enumerate(range(44)))
        expected_seeds.update(
            dict(
                enumerate(
                    [
                        19,
                        19,
                        19,
                        20,
                        20,
                        31,
                        31,
                        31,
                        32,
                        32,
                        14,
                        14,
                        15,
                        15,
                        16,
                        16,
                        17,
                        18,
                    ],
                    start=44,
                )
            )
        )
    assert {w["id"]: w["seed_index"] for w in windows} == expected_seeds
    assert worker["model_name"] == "esen-sm-conserving-all-omol"


def test_requested_cm_layout_and_ala15_sources():
    two = SYSTEMS / "ch_mutase/2CHT/configs"
    three = SYSTEMS / "ch_mutase/3ZO8/configs"
    assert {p.stem for p in two.glob("*.yaml")} == {"em", "nvt", "npt", "opes_metad"}
    assert {p.stem for p in three.glob("*.yaml")} == {
        "em",
        "nvt",
        "npt",
        "enzyme_opes_metad",
        "enzyme_opes_flooding",
        "solution_opes_metad",
        "solution_opes_flooding",
        "cluster_single_points",
    }
    assert not (SYSTEMS / "ch_mutase/configs").exists()
    for stage in ("em", "nvt"):
        path = SYSTEMS / f"ala15/configs/{stage}.yaml"
        function = _resolved(path)["function"]
        assert function["pbc"] is True
        assert function["cell"] == [68.0] * 3
    em = _config("ala15", "em")["function"]
    assert em["fmax"] == 0.05
    assert em["steps"] == 1000
    nvt = _config("ala15", "nvt")["function"]
    assert nvt["steps"] == 1_000_000
    assert nvt["dynamics"]["timestep"]["_args_"] == [1.0, units.fs]
    assert nvt["dynamics"]["friction"]["_args_"] == [0.01, units.fs]


def test_release_3zo8_names_have_no_fill_voids_tokens():
    for path in (SYSTEMS / "ch_mutase/3ZO8/configs").glob("*.yaml"):
        resolved = repr(_resolved(path)).lower()
        assert "filled_voids" not in resolved
        assert "filled-voids" not in resolved
    em = _config("ch_mutase/3ZO8", "em")["function"]
    nvt = _config("ch_mutase/3ZO8", "nvt")["function"]
    npt = _config("ch_mutase/3ZO8", "npt")["function"]
    assert Path(em["input_struct_path"]).name == "reference_ch_mutase_3zo8.pdb"
    assert em["label"] == "3ZO8_em"
    assert nvt["label"] == "3ZO8_nvt_300K"
    assert npt["label"] == "3ZO8_npt_300K"
    npt_source = OmegaConf.load(SYSTEMS / "ch_mutase/3ZO8/configs/npt.yaml")
    assert OmegaConf.is_missing(npt_source, "traj_input_path")
    assert npt["starting_traj_index"] == -1


def test_starting_frame_can_be_replaced_by_a_local_trajectory(local_data_root):
    path = SYSTEMS / "petase/acylation/configs/metad/acylation_wt_metad.yaml"
    default = _resolved(path)["function"]
    assert Path(default["input_struct_path"]) == (
        local_data_root
        / "petase/acylation/starting_structures/wt_metad_starting_frame.traj"
    )
    assert default["starting_traj_index"] == 0
    local_traj = local_data_root / "my_npt.traj"
    with initialize_config_dir(version_base=None, config_dir=str(path.parent)):
        cfg = compose(
            config_name=path.stem,
            overrides=[
                f"traj_input_path={local_traj}",
                "function.starting_traj_index=198",
            ],
        )
    assert cfg.function.input_struct_path == str(local_traj)
    assert cfg.function.starting_traj_index == 198


def test_saved_3zo8_opes_source_parameters():
    cfg = _config("ch_mutase/3ZO8", "enzyme_opes_metad")
    assert cfg["barrier"] == 75
    assert cfg["prod_wall"] == -0.05
    assert cfg["function"]["model_name"] == "esen-sm-conserving-all-omol"
    assert cfg["function"]["steps"] == 10_000_000
    assert cfg["function"]["starting_traj_index"] == 0
    assert Path(cfg["function"]["input_struct_path"]).name == "opes_starting_frame.traj"
    assert any("ATOMS=5777,5764" in line for line in cfg["plumed_setup"])
    assert any("ATOMS=5772,5762" in line for line in cfg["plumed_setup"])
    assert all("KAPPA=50000" in line for line in cfg["plumed_setup"] if "WALLS" in line)
    assert instantiate(cfg["plumed"]["timestep"]) == pytest.approx(0.5 * units.fs)
    assert instantiate(cfg["function"]["dynamics"]["friction"]) == pytest.approx(
        0.001 / units.fs
    )


def test_ndpk_metad_and_flooding_use_distinct_starting_frames():
    for recipe, seed in (
        ("2d_metad", ("starting_structures", "wt_metad_starting_frame.traj")),
        (
            "opes_flooding_cv1",
            ("starting_structures", "opes_flooding_starting_frame.traj"),
        ),
    ):
        function = _config("ndpk", recipe)["function"]
        assert Path(function["input_struct_path"]).parts[-2:] == seed
        assert function["starting_traj_index"] == 0


@pytest.mark.parametrize("recipe", ["solution_opes_metad", "solution_opes_flooding"])
def test_chorismate_solution_inputs_are_grouped_under_solvent(recipe, local_data_root):
    cfg = _config("ch_mutase/3ZO8", recipe)
    solvent = local_data_root / "ch_mutase/solvent"
    assert Path(cfg["mole_input_path"]) == (
        solvent / "starting_structures/reference_ch_mutase_solvent.pdb"
    )
    assert Path(cfg["function"]["input_struct_path"]) == (
        solvent / "starting_structures/opes_starting_frame.traj"
    )
    assert Path(cfg["function"]["reference_pdb_path"]) == Path(cfg["mole_input_path"])


@pytest.mark.parametrize(("recipe", "count"), [("us_cv1", 14), ("us_cv2", 16)])
def test_ndpk_umbrella_sweep_covers_every_window(recipe, count):
    path = SYSTEMS / "ndpk/configs" / f"{recipe}.yaml"
    cfg = OmegaConf.load(path)
    sweep = cfg.hydra.sweeper.params.window.split(",")
    assert sweep == list(cfg.windows)
    assert len(sweep) == count


def test_ndpk_recipes_share_the_archive_reference(local_data_root):
    reference = local_data_root / "ndpk/starting_structures/reference_ndpk.pdb"
    for recipe in ("nvt", "npt", "2d_metad", "opes_flooding_cv1", "us_cv1", "us_cv2"):
        assert (
            Path(_config("ndpk", recipe)["function"]["reference_pdb_path"]) == reference
        )
    assert Path(_config("ndpk", "em")["function"]["input_struct_path"]) == reference
