"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

A UMA Nitro that cannot start falls back, at the same precision, with the error
and a suggested fix. Runs on any CUDA GPU: the variant is a stand-in.
"""

from __future__ import annotations

import errno
import logging

import pytest
import torch
from tests.models.uma.uma_nitro.nitro_test_utils import (
    checkpoint_path,
    nitro_settings,
)

from fairchem.core.models.uma import uma_nitro
from fairchem.core.units.mlip_unit import MLIPPredictUnit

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
