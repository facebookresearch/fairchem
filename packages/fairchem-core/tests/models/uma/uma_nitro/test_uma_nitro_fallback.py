"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

A UMA Nitro that cannot start, cannot honor model overrides, declines on its
first call, or fails on its first call falls back, at the same precision, with
the reason. Runs on any CUDA GPU: the variant is a stand-in.
"""

from __future__ import annotations

import errno
import logging

import pytest
import torch
from ase.build import molecule
from tests.models.uma.uma_nitro.nitro_test_utils import (
    batch,
    checkpoint_path,
    nitro_settings,
)

from fairchem.core.models.uma import uma_nitro
from fairchem.core.units.mlip_unit import MLIPPredictUnit
from fairchem.core.units.mlip_unit.api.inference import UMANitroNotSupportedError

pytestmark = [
    pytest.mark.gpu(),
    pytest.mark.pretrained("uma-s-1p2p1"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]


# Factories, not exception objects: an exception raised once keeps its
# traceback, whose frames hold the predictor and the loaded checkpoint, and
# pytest keeps the parameters for the whole session.
@pytest.mark.parametrize(
    ("make_error", "fix"),
    [
        (
            lambda: ModuleNotFoundError("No module named 'cutlass'", name="cutlass"),
            "nvidia-cutlass-dsl==4.7.1",
        ),
        (
            lambda: PermissionError(
                errno.EACCES, "Permission denied", "/cache/uma_nitro"
            ),
            "FAIRCHEM_CACHE_DIR",
        ),
        (
            lambda: OSError("libnvrtc.so.13: cannot open shared object file"),
            "CUDA 13 build of PyTorch",
        ),
    ],
    ids=["missing-package", "read-only-cache", "missing-library"],
)
@pytest.mark.parametrize("tf32", [True, False], ids=["tf32", "fp32"])
def test_a_variant_that_cannot_start_falls_back(
    pretrained_model_name, monkeypatch, caplog, make_error, fix, tf32
):
    class Variant:
        @staticmethod
        def build_fast(path, device):
            raise make_error()

    monkeypatch.setattr(uma_nitro, "nitro_module", lambda *args: Variant)
    with caplog.at_level(logging.WARNING):
        predictor = MLIPPredictUnit(
            checkpoint_path(pretrained_model_name),
            "cuda",
            inference_settings=nitro_settings(tf32=tf32),
        )
    assert predictor._nitro is None
    assert predictor.inference_settings.nitro is False
    assert predictor.inference_settings.tf32 is tf32
    assert "UMA Nitro cannot serve this request" in caplog.text
    assert str(make_error()) in caplog.text
    assert fix in caplog.text


def _nitro_predictor(pretrained_model_name, monkeypatch, predict, tf32):
    """
    An MLIPPredictUnit whose UMA Nitro variant is a stand-in calling ``predict``.
    """

    class StandIn:
        def __init__(self):
            self.tasks = {}
            self.dataset_to_tasks = {}

        def predict(self, data, undo_element_references=True):
            return predict(data)

    class Variant:
        @staticmethod
        def build_fast(path, device):
            return StandIn()

    monkeypatch.setattr(uma_nitro, "nitro_module", lambda *args: Variant)
    return MLIPPredictUnit(
        checkpoint_path(pretrained_model_name),
        "cuda",
        inference_settings=nitro_settings(tf32=tf32, compile=False),
    )


@pytest.mark.parametrize("tf32", [True, False], ids=["tf32", "fp32"])
def test_a_variant_that_declines_on_its_first_call_falls_back(
    pretrained_model_name, monkeypatch, caplog, tf32
):
    def declines(data):
        raise UMANitroNotSupportedError("not the supported configuration (forced)")

    predictor = _nitro_predictor(pretrained_model_name, monkeypatch, declines, tf32)
    with caplog.at_level(logging.WARNING):
        output = predictor.predict(batch((molecule("H2O"), "omol", 0, 1)))
    assert predictor._nitro is None
    assert predictor.inference_settings.nitro is False
    assert predictor.inference_settings.tf32 is tf32
    assert (
        "UMA Nitro cannot serve this request: "
        "not the supported configuration (forced)." in caplog.text
    )
    assert "failed on its first call" not in caplog.text
    assert torch.isfinite(output["energy"]).all()


@pytest.mark.parametrize("tf32", [True, False], ids=["tf32", "fp32"])
def test_a_variant_that_fails_after_moving_the_input_falls_back(
    pretrained_model_name, monkeypatch, tf32
):
    # A variant moves the caller's AtomicData to the GPU in place before its
    # kernels run, as fairchem's predict does; the fallback still answers.
    def moves_then_fails(data):
        data.to("cuda")
        raise RuntimeError("kernel compilation failed")

    predictor = _nitro_predictor(
        pretrained_model_name, monkeypatch, moves_then_fails, tf32
    )
    water = (molecule("H2O"), "omol", 0, 1)
    output = predictor.predict(batch(water))
    assert predictor._nitro is None
    assert predictor.inference_settings.nitro is False
    reference = MLIPPredictUnit(
        checkpoint_path(pretrained_model_name),
        "cuda",
        inference_settings=nitro_settings(tf32=tf32, compile=False, nitro=False),
    ).predict(batch(water))
    # Fresh predictors with these settings differ by up to 4e-5 eV/A in forces
    # at TF32 and 1e-7 at FP32.
    assert output["energy"].item() == pytest.approx(
        reference["energy"].item(), rel=1e-6
    )
    atol = 1e-3 if tf32 else 1e-5
    assert torch.allclose(output["forces"], reference["forces"], atol=atol)


def test_model_overrides_make_nitro_decline(pretrained_model_name, monkeypatch, caplog):
    # UMA Nitro is built from the checkpoint alone, so it cannot honor them.
    built = []

    class Variant:
        @staticmethod
        def build_fast(path, device):
            built.append(path)

    monkeypatch.setattr(uma_nitro, "nitro_module", lambda *args: Variant)
    overrides = {"backbone": {"max_neighbors": 8}}
    with caplog.at_level(logging.WARNING):
        predictor = MLIPPredictUnit(
            checkpoint_path(pretrained_model_name),
            "cuda",
            inference_settings=nitro_settings(compile=False),
            overrides=overrides,
        )
    assert built == []
    assert predictor._nitro is None
    assert predictor.inference_settings.nitro is False
    assert "UMA Nitro cannot serve this request: model overrides" in caplog.text
    assert predictor.model.module.backbone.max_neighbors == 8


def test_assert_on_nans_makes_nitro_decline(pretrained_model_name, monkeypatch, caplog):
    # UMA Nitro's outputs skip the NaN/Inf check that assert_on_nans asks for.
    built = []

    class Variant:
        @staticmethod
        def build_fast(path, device):
            built.append(path)

    monkeypatch.setattr(uma_nitro, "nitro_module", lambda *args: Variant)
    with caplog.at_level(logging.WARNING):
        predictor = MLIPPredictUnit(
            checkpoint_path(pretrained_model_name),
            "cuda",
            inference_settings=nitro_settings(compile=False),
            assert_on_nans=True,
        )
    assert built == []
    assert predictor._nitro is None
    assert predictor.inference_settings.nitro is False
    assert "UMA Nitro cannot serve this request: assert_on_nans=True" in caplog.text
