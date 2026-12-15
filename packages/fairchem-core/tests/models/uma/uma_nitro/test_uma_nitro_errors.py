"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

A UMA Nitro that cannot start, cannot honor model overrides, declines on its
first call, or fails on its first call raises: the actual error first, then the
modes to choose from. No mode falls back to another. Runs on any CUDA GPU: the
variant is a stand-in.
"""

from __future__ import annotations

import pytest
import torch
from ase.build import molecule
from tests.models.uma.uma_nitro.nitro_test_utils import (
    assert_lists_the_modes,
    batch,
    checkpoint_path,
    nitro_settings,
)

from fairchem.core.models.uma import uma_nitro
from fairchem.core.units.mlip_unit import MLIPPredictUnit
from fairchem.core.units.mlip_unit.api.inference import (
    UMANitroNotSupportedError,
)

pytestmark = [
    pytest.mark.gpu(),
    pytest.mark.pretrained("uma-s-1p2p1"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]


@pytest.mark.parametrize("tf32", [True, False], ids=["tf32", "fp32"])
def test_a_variant_that_cannot_start_raises(pretrained_model_name, monkeypatch, tf32):
    class Variant:
        @staticmethod
        def build_fast(path, device):
            raise ModuleNotFoundError("No module named 'cutlass'", name="cutlass")

    monkeypatch.setattr(uma_nitro, "nitro_module", lambda *args: Variant)
    with pytest.raises(UMANitroNotSupportedError) as error:
        MLIPPredictUnit(
            checkpoint_path(pretrained_model_name),
            "cuda",
            inference_settings=nitro_settings(tf32=tf32),
        )
    message = assert_lists_the_modes(error, tf32)
    assert "could not start on this machine" in message
    assert "No module named 'cutlass'" in message
    assert "nvidia-cutlass-dsl==4.9.0" in message


def _nitro_predictor(pretrained_model_name, monkeypatch, predict):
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
        inference_settings=nitro_settings(),
    )


def test_a_variant_that_declines_on_its_first_call_raises(
    pretrained_model_name, monkeypatch
):
    def declines(data):
        raise UMANitroNotSupportedError("not the supported configuration (forced)")

    predictor = _nitro_predictor(pretrained_model_name, monkeypatch, declines)
    with pytest.raises(UMANitroNotSupportedError) as error:
        predictor.predict(batch((molecule("H2O"), "omol", 0, 1)))
    message = assert_lists_the_modes(error, True)
    assert "not the supported configuration (forced)" in message
    assert "failed on its first call" not in message
    # The predictor keeps its mode: nothing fell back.
    assert predictor._nitro is not None
    assert predictor.inference_settings.nitro is True


def test_a_variant_that_fails_on_its_first_call_raises(
    pretrained_model_name, monkeypatch
):
    # A variant moves the caller's AtomicData to the GPU in place before its
    # kernels run, as fairchem's predict does.
    def moves_then_fails(data):
        data.to("cuda")
        raise RuntimeError("kernel compilation failed")

    predictor = _nitro_predictor(pretrained_model_name, monkeypatch, moves_then_fails)
    with pytest.raises(UMANitroNotSupportedError) as error:
        predictor.predict(batch((molecule("H2O"), "omol", 0, 1)))
    message = assert_lists_the_modes(error, True)
    assert "failed on its first call" in message
    assert "RuntimeError: kernel compilation failed" in message
    assert isinstance(error.value.__cause__, RuntimeError)


def test_a_failure_after_the_first_call_propagates(pretrained_model_name, monkeypatch):
    calls = []

    def fails_the_second_time(data):
        calls.append(data)
        if len(calls) > 1:
            raise RuntimeError("out of memory")
        return {"energy": torch.zeros(1)}

    predictor = _nitro_predictor(
        pretrained_model_name, monkeypatch, fails_the_second_time
    )
    water = (molecule("H2O"), "omol", 0, 1)
    predictor.predict(batch(water))
    with pytest.raises(RuntimeError, match="^out of memory$"):
        predictor.predict(batch(water))


@pytest.mark.parametrize(
    ("option", "reason"),
    [
        # UMA Nitro is built from the checkpoint alone, so it cannot honor them.
        ({"overrides": {"backbone": {"max_neighbors": 8}}}, "model overrides"),
        # UMA Nitro's outputs skip the NaN/Inf check that assert_on_nans asks for.
        ({"assert_on_nans": True}, "assert_on_nans=True"),
    ],
    ids=["overrides", "assert_on_nans"],
)
def test_an_option_nitro_cannot_honor_raises(
    pretrained_model_name, monkeypatch, option, reason
):
    built = []

    class Variant:
        @staticmethod
        def build_fast(path, device):
            built.append(path)

    monkeypatch.setattr(uma_nitro, "nitro_module", lambda *args: Variant)
    with pytest.raises(UMANitroNotSupportedError) as error:
        MLIPPredictUnit(
            checkpoint_path(pretrained_model_name),
            "cuda",
            inference_settings=nitro_settings(),
            **option,
        )
    assert built == []
    assert reason in assert_lists_the_modes(error, True)
