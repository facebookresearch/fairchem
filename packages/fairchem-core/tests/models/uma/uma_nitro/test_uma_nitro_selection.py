"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

CPU tests for choosing a UMA Nitro variant and for its generated files.
"""

from __future__ import annotations

import ast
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
    NAME_TO_INFERENCE_SETTING,
    InferenceSettings,
    inference_settings_help,
    inference_settings_high_precision,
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
        ("NVIDIA GB300", "tf32", "sm100/tf32"),
        ("NVIDIA GB300", "fp32", "sm100/fp32"),
        ("NVIDIA H200", "tf32", "sm90/tf32"),
        ("NVIDIA H200", "fp32", "sm90/fp32"),
        ("NVIDIA H200 NVL", "tf32", "sm90/tf32"),
        ("NVIDIA H100 80GB HBM3", "tf32", "sm90/tf32"),
        ("NVIDIA H100 80GB HBM3", "fp32", "sm90/fp32"),
        ("NVIDIA H100 NVL", "tf32", "sm90/tf32"),
        ("NVIDIA A100-SXM4-80GB", "tf32", "sm80/tf32"),
        ("NVIDIA A100 80GB PCIe", "tf32", "sm80/tf32"),
        ("NVIDIA PG509-210", "tf32", "sm80/tf32"),
        ("NVIDIA PG509-200", "tf32", "sm80/tf32"),
        ("NVIDIA A100-SXM4-80GB", "fp32", "sm80/fp32"),
        ("NVIDIA A100 80GB PCIe", "fp32", "sm80/fp32"),
        ("NVIDIA PG509-210", "fp32", "sm80/fp32"),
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
    ("precision", "variant"), [("tf32", "sm100/tf32"), ("fp32", "sm100/fp32")]
)
def test_gb200_runs_the_sm100_files(gpu, precision, variant):
    gpu(name="NVIDIA GB200", sms=152)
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
        ("NVIDIA A30", True, 56),
        ("NVIDIA A800-SXM4-80GB", True, 108),
        ("NVIDIA L40S", True, 142),
        ("NVIDIA GeForce RTX 5090", True, 170),
        ("Tesla T4", True, 40),
    ],
    ids=[
        "h100-pcie",
        "h100-mig",
        "gb200-mig",
        "gh200",
        "b300",
        "b200",
        "a30",
        "a800",
        "l40s",
        "rtx",
        "t4",
    ],
)
def test_other_gpus_and_precisions_are_not_supported(gpu, name, tf32, sms):
    gpu(name=name, sms=sms)
    settings = inference_settings_md()
    settings.tf32 = tf32
    with pytest.raises(UMANitroNotSupportedError, match="no Nitro variant"):
        nitro_module(settings, "x.pt", "cuda")


@pytest.mark.parametrize(
    ("md5", "name"),
    [
        ("3497615fd30a24c5b35cd3b41a682e6e", "uma-s-1p2p1"),
        ("eb6fed512b3f0801b27dfdd6e8c1f9ee", "uma-s-1p2p1-ft-d4rev"),
        ("fc041fe67c6e1501bf8b71cc490826f7", "uma-s-1p2p1-ft-r2scan"),
    ],
)
def test_uma_s_1p2p1_and_its_fine_tunes_are_supported(gpu, md5, name):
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
        ("NVIDIA A100-SXM4-80GB", 108, "sm80"),
        ("NVIDIA PG509-210", 108, "sm80"),
    ],
)
@pytest.mark.parametrize("precision", ["tf32", "fp32"])
def test_activation_checkpointing_runs_on_the_sm100_and_sm80_files(
    gpu, name, sms, arch, precision
):
    gpu(name=name, sms=sms)
    settings = inference_settings_md()
    settings.tf32 = precision == "tf32"
    settings.activation_checkpointing = True
    module = nitro_module(settings, "uma-s-1p2p1.pt", "cuda")
    assert f"{arch}/{precision}" == module._VARIANT
    assert (
        module.__name__.rsplit(".", 1)[1] in uma_nitro.ACTIVATION_CHECKPOINTING_VARIANTS
    )


@pytest.mark.parametrize(
    ("name", "tf32"),
    [
        ("NVIDIA H200", True),
        ("NVIDIA H200", False),
        ("NVIDIA H100 80GB HBM3", True),
    ],
)
def test_activation_checkpointing_elsewhere_raises(gpu, name, tf32):
    gpu(name=name)
    settings = inference_settings_md()
    settings.tf32 = tf32
    settings.activation_checkpointing = True
    with pytest.raises(UMANitroNotSupportedError, match="activation checkpointing"):
        nitro_module(settings, "uma-s-1p2p1.pt", "cuda")


def test_md_high_precision_mode():
    settings = NAME_TO_INFERENCE_SETTING["md_high_precision"]
    assert settings.nitro is True
    assert settings.tf32 is False
    expected = inference_settings_high_precision()
    expected.nitro = True
    assert settings == expected
    assert isinstance(settings, InferenceSettings)


@pytest.mark.parametrize(
    ("mode", "named"),
    [
        ("md", "'md'"),
        ("md_high_precision", "'md_high_precision'"),
        ("nitro-tf32", "'md'"),
        ("high-precision", "'md_high_precision'"),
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
def test_generated_file_sections_compile(name):
    """
    Every section of a generated file parses as its own module, and the file
    embeds the CUDA sources and memory plans its sections read.
    """
    module = importlib.import_module(f"fairchem.core.models.uma.uma_nitro.{name}")
    importer = next(
        finder
        for finder in sys.meta_path
        if getattr(finder, "package", None) == module._PACKAGE
    )
    sections = importer.sections
    assert "build_fast" in sections["__init__"]
    source = Path(module.__file__).read_text()
    for key, code in sections.items():
        tree = ast.parse(code, filename=f"{name}:{key}")
        assert tree is not None
    assert any(rel.endswith(".cu") for rel in module._RESOURCES)
    assert any(rel.endswith("buffers.json") for rel in module._RESOURCES)
    assert module.__doc__.count(
        "generated by packages/fairchem-core/src/fairchem/core/scripts/flatten_uma_nitro.py"
    )
    assert source.rstrip().endswith(module._END_MARKER)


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
