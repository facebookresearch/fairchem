"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Which fine-tunes of uma-s-1p2p1 UMA Nitro admits (``uma_nitro.admit``): the
config comparison against uma-s-1p2p1 and the user's checkpoint list. The GPU
test that runs a listed fine-tune is in test_uma_nitro_predict.py.
"""

from __future__ import annotations

import copy
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
from tests.models.uma.uma_nitro.nitro_test_utils import (
    TASKS,
    _task,
    checkpoint_path,
    list_checkpoint,
    model_config,
)

from fairchem.core.models.uma.uma_nitro import admit
from fairchem.core.models.uma.uma_nitro._checkpoints import (
    config_mismatches,
    user_checkpoints,
    user_list,
)
from fairchem.core.units.mlip_unit.api.inference import (
    MLIPInferenceCheckpoint,
    UMANitroNotSupportedError,
)


def _uma_s(**backbone_changes) -> dict:
    """
    uma-s-1p2p1's config: model_config with its 64 experts.
    """
    return model_config(**{"num_experts": 64, **backbone_changes})


def _head(config: dict) -> dict:
    return config["heads"]["energyandforcehead"]


def _second_head(config: dict, tasks: list) -> None:
    config["heads"]["copy"] = copy.deepcopy(_head(config))


_CHANGES = {
    "cutoff": (
        lambda config, tasks: config["backbone"].update(cutoff=5),
        "backbone.cutoff=5",
    ),
    "head-reduce": (
        lambda config, tasks: _head(config)["head_kwargs"].update(reduce="mean"),
        "heads.energyandforcehead.head_kwargs.reduce='mean'",
    ),
    "unknown-key": (
        lambda config, tasks: config["backbone"].update(radius_pbc_version=1),
        "backbone.radius_pbc_version=1 (unexpected)",
    ),
    "missing-key": (
        lambda config, tasks: config["backbone"].pop("use_composition_embedding"),
        "backbone.use_composition_embedding missing",
    ),
    "experts": (
        lambda config, tasks: config["backbone"].update(num_experts=8),
        "backbone.num_experts=8 (expected 64)",
    ),
    "no-single-atoms": (
        lambda config, tasks: config.update(supports_single_atoms=False),
        "supports_single_atoms=False (expected True)",
    ),
    "two-heads": (_second_head, "heads has 2 entries"),
    "dipole-task": (
        lambda config, tasks: tasks.append(_task("omat", "dipole", "system", False)),
        "'omat_dipole' predicts 'dipole'",
    ),
    "task-dataset-not-in-head": (
        lambda config, tasks: tasks.append(_task("oc20", "energy", "system", True)),
        "'oc20_energy' uses dataset 'oc20'",
    ),
}


def test_uma_s_config_matches():
    assert config_mismatches(_uma_s(), TASKS) == []


def test_data_keys_may_change():
    """
    Keys fine-tunes change without changing what Nitro computes.
    """
    config = _uma_s(
        otf_graph=True,
        always_use_pbc=False,
        composition_dropout=0.5,
        moe_dropout=0.5,
        dataset_emb_grad=False,
        cs_emb_grad=False,
    )
    config["backbone"]["dataset_mapping"] = {"omat": "omat", "omol": "omol", "x": "x"}
    _head(config)["dataset_mapping"] = {"omat": "omat", "omol": "omol", "y": "y"}
    assert config_mismatches(config, TASKS) == []


@pytest.mark.parametrize(("change", "named"), _CHANGES.values(), ids=_CHANGES)
def test_config_change_is_a_mismatch(change, named):
    config, tasks = _uma_s(), copy.deepcopy(TASKS)
    change(config, tasks)
    mismatches = config_mismatches(config, tasks)
    assert any(named in mismatch for mismatch in mismatches), mismatches


def _fine_tune(path: Path, **backbone_changes) -> MLIPInferenceCheckpoint:
    """
    Save a checkpoint with a UMA-S config to ``path``; admission reads no
    weights, so it has none.
    """
    checkpoint = MLIPInferenceCheckpoint(
        model_config=_uma_s(**backbone_changes),
        model_state_dict={},
        ema_state_dict={},
        tasks_config=copy.deepcopy(TASKS),
    )
    torch.save(checkpoint, path)
    return checkpoint


def test_a_listed_fine_tune_is_admitted(tmp_path):
    path = tmp_path / "ft.pt"
    checkpoint = _fine_tune(path)
    list_checkpoint(path)
    admit(checkpoint, path)


def test_a_mismatch_raises_even_if_listed(tmp_path):
    path = tmp_path / "ft.pt"
    checkpoint = _fine_tune(path, cutoff=5)
    list_checkpoint(path)
    with pytest.raises(UMANitroNotSupportedError, match="backbone.cutoff=5") as error:
        admit(checkpoint, path)
    assert "md5sum" not in str(error.value)


@pytest.mark.skipif(shutil.which("md5sum") is None, reason="needs md5sum")
def test_an_unlisted_fine_tune_raises_with_a_command_that_lists_it(tmp_path):
    """
    Running the printed command, from any directory, lists the checkpoint.
    """
    path = tmp_path / "my ft.pt"
    checkpoint = _fine_tune(path)
    with pytest.raises(UMANitroNotSupportedError, match="md5sum") as error:
        admit(checkpoint, path)
    command = re.search(r"`([^`]+)`", str(error.value))[1]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    subprocess.run(["bash", "-c", command], cwd=elsewhere, check=True)
    admit(checkpoint, path)


_DIGEST = "0123456789abcdef0123456789abcdef"


def test_reads_md5sum_lines():
    plain, binary, upper, bare = (f"{_DIGEST[:-1]}{i}" for i in range(4))
    user_list().write_text(
        f"# my fine-tunes\n\n{plain}  my_ft.pt\n{binary} *my_ft.pt\n"
        f"{upper.upper()}  my_ft.pt\n{bare}\n"
    )
    assert {plain, binary, upper, bare} <= user_checkpoints()


def test_malformed_user_list_raises_naming_the_line():
    user_list().write_text(f"{_DIGEST}  ok.pt\nmy_ft.pt\n")
    with pytest.raises(ValueError, match=re.escape(f"{user_list()}:2")):
        user_checkpoints()


@pytest.mark.parametrize(
    ("value", "directory"),
    [
        (None, "~/.fairchem"),
        ("~/my_config", "~/my_config"),
    ],
    ids=["unset", "tilde"],
)
def test_user_list_location(monkeypatch, value, directory):
    if value is None:
        monkeypatch.delenv("FAIRCHEM_CONFIG_DIR")
    else:
        monkeypatch.setenv("FAIRCHEM_CONFIG_DIR", value)
    expected = Path(os.path.expanduser(directory), "nitro_compatible_checkpoints.txt")
    assert user_list() == expected


@pytest.mark.pretrained("uma-s-1p2p1", "uma-s-1p2p1-ft-d4rev", "uma-s-1p2p1-ft-r2scan")
def test_the_released_checkpoints_match(pretrained_model_name):
    """
    For uma-s-1p2p1 this pins the reference config, and so what Nitro admits,
    to the real checkpoint outside the data keys.
    """
    path = checkpoint_path(pretrained_model_name)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    assert config_mismatches(checkpoint.model_config, checkpoint.tasks_config) == []
