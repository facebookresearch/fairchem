"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

CPU tests for choosing a UMA Nitro variant and for its generated files.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tests.models.uma.uma_nitro.nitro_test_utils import random_checkpoint

from fairchem.core.models.uma import uma_nitro
from fairchem.core.models.uma.uma_nitro import (
    NITRO_CHECKPOINTS,
    NITRO_VARIANTS,
    UMANitroNotSupportedError,
    nitro_module,
)
from fairchem.core.units.mlip_unit import MLIPPredictUnit
from fairchem.core.units.mlip_unit.api.inference import (
    inference_settings_help,
    inference_settings_md,
)

GB300 = "NVIDIA GB300"
UMA_S_1P2P1_MD5 = next(iter(NITRO_CHECKPOINTS))


@pytest.fixture()
def gpu(monkeypatch):
    """
    Pretend the device has a name and SM count, and the checkpoint an MD5.
    """

    def set_device(name=GB300, md5=UMA_S_1P2P1_MD5, sms=132):
        monkeypatch.setattr(
            uma_nitro.torch.cuda, "get_device_name", lambda device: name
        )
        monkeypatch.setattr(
            uma_nitro.torch.cuda,
            "get_device_properties",
            lambda device: SimpleNamespace(multi_processor_count=sms),
        )
        monkeypatch.setattr(uma_nitro, "cached_file_md5", lambda path: md5)

    return set_device


@pytest.mark.parametrize(
    ("name", "precision", "variant"),
    [
        ("NVIDIA H200 NVL", "tf32", "sm90/tf32"),
        ("NVIDIA H100 NVL", "tf32", "sm90/tf32"),
        ("NVIDIA A100 80GB PCIe", "tf32", "sm80/tf32"),
        ("NVIDIA PG509-200", "tf32", "sm80/tf32"),
        ("NVIDIA A100 80GB PCIe", "fp32", "sm80/fp32"),
    ],
)
def test_each_gpu_picks_its_variant(gpu, name, precision, variant):
    gpu(name=name)
    settings = inference_settings_md()
    settings.tf32 = precision == "tf32"
    module = nitro_module(settings, "uma-s-1p2p1.pt", "cuda")
    assert module.__name__.endswith(f"_inference_{variant.replace('/', '_')}")
    assert variant == module._VARIANT


@pytest.mark.parametrize(
    ("name", "tf32", "sms"),
    [
        ("NVIDIA H100 PCIe", True, 114),
        ("NVIDIA H100 80GB HBM3 MIG 3g.40gb", True, 60),
        ("NVIDIA GB200 MIG 3g.93gb", True, 66),
        ("NVIDIA GH200 480GB", True, 132),
        ("NVIDIA B300 SXM6 AC", True, 148),
        ("NVIDIA B200", True, 148),
        ("NVIDIA A800-SXM4-80GB", True, 108),
        ("Tesla T4", True, 40),
    ],
    ids=[
        "h100-pcie",
        "h100-mig",
        "gb200-mig",
        "gh200",
        "b300",
        "b200",
        "a800",
        "t4",
    ],
)
def test_other_gpus_and_precisions_are_not_supported(gpu, name, tf32, sms):
    gpu(name=name, sms=sms)
    settings = inference_settings_md()
    settings.tf32 = tf32
    with pytest.raises(UMANitroNotSupportedError, match="no Nitro variant"):
        nitro_module(settings, "x.pt", "cuda")


@pytest.mark.parametrize(("md5", "name"), NITRO_CHECKPOINTS.items())
def test_nitro_checkpoints_are_supported(gpu, md5, name):
    gpu(md5=md5)
    module = nitro_module(inference_settings_md(), f"{name}.pt", "cuda")
    assert module._VARIANT == "sm100/tf32"


def test_other_checkpoints_are_not_supported(gpu):
    gpu(md5="0" * 32)
    with pytest.raises(UMANitroNotSupportedError, match="not supported in nitro"):
        nitro_module(inference_settings_md(), "x.pt", "cuda")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"merge_mole": False}, "merge_mole=False"),
        ({"external_graph_gen": True}, "external graph generation"),
        ({"predict_untrained_hessian": {"omat"}}, "Hessian"),
    ],
)
def test_unsupported_settings_raise(gpu, change, reason):
    gpu()
    settings = inference_settings_md()
    for name, value in change.items():
        setattr(settings, name, value)
    with pytest.raises(UMANitroNotSupportedError, match=reason):
        nitro_module(settings, "x.pt", "cuda")


@pytest.mark.parametrize(
    ("name", "sms", "arch"),
    [
        (GB300, 132, "sm100"),
        ("NVIDIA GB200", 152, "sm100"),
        ("NVIDIA H200", 132, "sm90"),
        ("NVIDIA H100 80GB HBM3", 132, "sm90"),
        ("NVIDIA A100-SXM4-80GB", 108, "sm80"),
        ("NVIDIA PG509-210", 108, "sm80"),
    ],
)
@pytest.mark.parametrize("precision", ["tf32", "fp32"])
def test_activation_checkpointing_runs_on_its_files(gpu, name, sms, arch, precision):
    gpu(name=name, sms=sms)
    settings = inference_settings_md()
    settings.tf32 = precision == "tf32"
    settings.activation_checkpointing = True
    module = nitro_module(settings, "uma-s-1p2p1.pt", "cuda")
    assert f"{arch}/{precision}" == module._VARIANT


@pytest.mark.parametrize(
    ("mode", "named"),
    [
        ("md", "'md'"),
        ("md_high_precision", "'md_high_precision'"),
    ],
)
def test_a_request_nitro_cannot_serve_raises_with_the_modes(tmp_path, mode, named):
    """
    On the CPU UMA Nitro cannot run, so constructing the predictor raises,
    through the real loading code: the reason first, then the modes. It does
    not fall back to another mode.
    """
    path = tmp_path / "uma-s.pt"
    torch.save(random_checkpoint(num_layers=1), path)
    with pytest.raises(UMANitroNotSupportedError) as error:
        MLIPPredictUnit(str(path), "cpu", inference_settings=mode)
    message = str(error.value)
    assert message.startswith(f"Cannot run with inference_settings={named}: ")
    assert message.endswith(inference_settings_help())


def test_there_is_no_default(tmp_path):
    path = tmp_path / "uma-s.pt"
    torch.save(random_checkpoint(num_layers=1), path)
    with pytest.raises(ValueError, match="inference_settings is required"):
        MLIPPredictUnit(str(path), "cpu")


@pytest.mark.parametrize("name", sorted(NITRO_VARIANTS.values()))
def test_section_line_numbers_match_the_file(name):
    module = importlib.import_module(f"fairchem.core.models.uma.uma_nitro.{name}")
    lines = Path(module.__file__).read_text().splitlines()
    importer = next(
        finder
        for finder in sys.meta_path
        if getattr(finder, "package", None) == module._PACKAGE
    )
    code = importer.sections["__init__"].splitlines()
    first = next(number for number, text in enumerate(code) if text.strip())
    assert lines[first] == module._INDENT + code[first]
