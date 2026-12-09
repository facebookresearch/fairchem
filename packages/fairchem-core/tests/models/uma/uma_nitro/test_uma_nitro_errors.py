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

import errno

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
from fairchem.core.units.mlip_unit.api.inference import (
    UMANitroNotSupportedError,
    inference_settings_help,
)

pytestmark = [
    pytest.mark.gpu(),
    pytest.mark.pretrained("uma-s-1p2p1"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]


def _mode(tf32: bool) -> str:
    return "'md'" if tf32 else "'md_high_precision'"


def _assert_lists_the_modes(error: pytest.ExceptionInfo, tf32: bool) -> str:
    message = str(error.value)
    assert message.startswith(f"Cannot run with inference_settings={_mode(tf32)}: ")
    assert message.endswith(inference_settings_help())
    return message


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
def test_a_variant_that_cannot_start_raises(
    pretrained_model_name, monkeypatch, make_error, fix, tf32
):
    class Variant:
        @staticmethod
        def build_fast(path, device):
            raise make_error()

    monkeypatch.setattr(uma_nitro, "nitro_module", lambda *args: Variant)
    with pytest.raises(UMANitroNotSupportedError) as error:
        MLIPPredictUnit(
            checkpoint_path(pretrained_model_name),
            "cuda",
            inference_settings=nitro_settings(tf32=tf32),
        )
    message = _assert_lists_the_modes(error, tf32)
    assert "could not start on this machine" in message
    assert str(make_error()) in message
    assert fix in message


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
        inference_settings=nitro_settings(tf32=tf32),
    )


@pytest.mark.parametrize("tf32", [True, False], ids=["tf32", "fp32"])
def test_a_variant_that_declines_on_its_first_call_raises(
    pretrained_model_name, monkeypatch, tf32
):
    def declines(data):
        raise UMANitroNotSupportedError("not the supported configuration (forced)")

    predictor = _nitro_predictor(pretrained_model_name, monkeypatch, declines, tf32)
    with pytest.raises(UMANitroNotSupportedError) as error:
        predictor.predict(batch((molecule("H2O"), "omol", 0, 1)))
    message = _assert_lists_the_modes(error, tf32)
    assert "not the supported configuration (forced)" in message
    assert "failed on its first call" not in message
    # The predictor keeps its mode: nothing fell back.
    assert predictor._nitro is not None
    assert predictor.inference_settings.nitro is True


@pytest.mark.parametrize("tf32", [True, False], ids=["tf32", "fp32"])
def test_a_variant_that_fails_on_its_first_call_raises(
    pretrained_model_name, monkeypatch, tf32
):
    # A variant moves the caller's AtomicData to the GPU in place before its
    # kernels run, as fairchem's predict does.
    def moves_then_fails(data):
        data.to("cuda")
        raise RuntimeError("kernel compilation failed")

    predictor = _nitro_predictor(
        pretrained_model_name, monkeypatch, moves_then_fails, tf32
    )
    with pytest.raises(UMANitroNotSupportedError) as error:
        predictor.predict(batch((molecule("H2O"), "omol", 0, 1)))
    message = _assert_lists_the_modes(error, tf32)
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
        pretrained_model_name, monkeypatch, fails_the_second_time, True
    )
    water = (molecule("H2O"), "omol", 0, 1)
    predictor.predict(batch(water))
    with pytest.raises(RuntimeError, match="^out of memory$"):
        predictor.predict(batch(water))


def test_model_overrides_make_nitro_raise(pretrained_model_name, monkeypatch):
    # UMA Nitro is built from the checkpoint alone, so it cannot honor them.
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
            overrides={"backbone": {"max_neighbors": 8}},
        )
    assert built == []
    assert "model overrides" in _assert_lists_the_modes(error, True)


def test_assert_on_nans_makes_nitro_raise(pretrained_model_name, monkeypatch):
    # UMA Nitro's outputs skip the NaN/Inf check that assert_on_nans asks for.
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
            assert_on_nans=True,
        )
    assert built == []
    assert "assert_on_nans=True" in _assert_lists_the_modes(error, True)
