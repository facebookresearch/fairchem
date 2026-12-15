"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import dataclasses
import logging

import pytest
import torch

from fairchem.core.units.mlip_unit.api import inference
from fairchem.core.units.mlip_unit.api.inference import (
    INFERENCE_MODES,
    LEGACY_INFERENCE_SETTINGS,
    NAME_TO_INFERENCE_SETTING,
    InferenceSettings,
    describe_inference_settings,
    guess_inference_settings,
    inference_settings_batch,
    inference_settings_help,
    inference_settings_high_precision,
    inference_settings_md_high_precision,
    inference_settings_multigpu,
    inference_settings_nitro,
    inference_settings_single_point_fp64,
    inference_settings_traineval,
)
from fairchem.core.units.mlip_unit.predict import (
    _REDUCED_PRECISION_WARNING,
    _uses_reduced_precision,
)

# --- __post_init__ ---


def test_default_dtype_is_float32():
    settings = InferenceSettings()
    assert settings.base_precision_dtype is torch.float32


def test_named_modes_use_expected_paths():
    high_precision = inference_settings_high_precision()
    batch = inference_settings_batch()
    multigpu = inference_settings_multigpu()

    assert high_precision.merge_mole is True
    assert high_precision.compile is True
    assert high_precision.tf32 is False
    assert high_precision.activation_checkpointing is False
    assert batch.merge_mole is False
    assert batch.compile is False
    assert batch.tf32 is False
    assert batch.activation_checkpointing is True
    assert multigpu.merge_mole is True
    assert multigpu.compile is True
    assert multigpu.tf32 is True
    assert multigpu.activation_checkpointing is False


def test_batch_is_a_named_inference_mode():
    assert guess_inference_settings("batch") == inference_settings_batch()


def test_single_point_fp64_is_the_general_path_in_float64():
    fp64 = inference_settings_single_point_fp64()
    assert fp64.base_precision_dtype is torch.float64
    assert fp64.tf32 is False
    assert fp64.activation_checkpointing is True
    assert fp64.merge_mole is False
    assert fp64.compile is False
    assert fp64.nitro is False


def test_the_help_lists_the_modes_one_per_line():
    lines = inference_settings_help().splitlines()
    assert list(INFERENCE_MODES) == [line.split()[0] for line in lines[1:-1]]
    assert list(INFERENCE_MODES) == [
        "md",
        "md_high_precision",
        "single_point",
        "single_point_fp64",
        "md_multigpu",
    ]
    assert lines[0] == "Choose one:"
    assert lines[-1] == "For legacy inference_settings please see documentation."


@pytest.mark.parametrize(
    ("value", "match"),
    [
        (None, "inference_settings is required"),
        ("default", "inference_settings is required"),
        ("turbo", "Unknown inference_settings 'turbo'"),
        (3, "got int"),
    ],
)
def test_anything_but_a_mode_raises_with_the_modes(value, match):
    with pytest.raises(ValueError, match=match) as error:
        guess_inference_settings(value)
    assert inference_settings_help() in str(error.value)


@pytest.mark.parametrize(
    ("legacy", "mode"),
    [
        ("nitro", "md"),
        ("nitro-tf32", "md"),
        ("nitro-fp32", "md_high_precision"),
        ("high-precision", "md_high_precision"),
        ("batch", "single_point"),
        ("multigpu", "md_multigpu"),
    ],
)
def test_legacy_names_select_their_mode(legacy, mode, caplog, monkeypatch):
    assert LEGACY_INFERENCE_SETTINGS[legacy] == mode
    monkeypatch.setattr(inference, "_WARNED_LEGACY", set())
    with caplog.at_level(logging.WARNING):
        assert guess_inference_settings(legacy) is NAME_TO_INFERENCE_SETTING[mode]
        guess_inference_settings(legacy)
    assert caplog.text.count(f"inference_settings={legacy!r} is a legacy name") == 1
    assert f"it selects {mode!r}" in caplog.text


def test_multigpu_is_the_reduced_precision_tf32_counterpart_of_high_precision():
    """
    The two presets differ only in tf32: multigpu trades precision for speed.
    """
    import dataclasses

    high_precision = inference_settings_high_precision()
    assert dataclasses.replace(inference_settings_multigpu(), tf32=False) == (
        high_precision
    )


def test_nitro_mode_is_multigpu_plus_nitro():
    """
    Turning nitro off gives exactly multigpu (md_high_precision: high precision).
    """
    import dataclasses

    nitro = inference_settings_nitro()

    assert nitro.nitro is True
    assert dataclasses.replace(nitro, nitro=False) == inference_settings_multigpu()
    assert guess_inference_settings("nitro").nitro is True
    md_high_precision = guess_inference_settings("md_high_precision")
    assert md_high_precision.nitro is True
    assert dataclasses.replace(md_high_precision, nitro=False) == (
        inference_settings_high_precision()
    )
    for name in ("single_point_fp64", "batch", "multigpu", "traineval"):
        assert guess_inference_settings(name).nitro is False


def test_uma_nitro_survives_omegaconf_roundtrip():
    import hydra

    config = inference_settings_nitro().to_omegaconf()
    assert config["nitro"] is True
    assert hydra.utils.instantiate(config) == inference_settings_nitro()


@pytest.mark.parametrize(
    "dtype_str, expected",
    [
        ("float32", torch.float32),
        ("float64", torch.float64),
    ],
)
def test_string_input_converted_to_dtype(dtype_str, expected):
    settings = InferenceSettings(base_precision_dtype=dtype_str)
    assert settings.base_precision_dtype is expected


def test_torch_dtype_input_passes_through():
    settings = InferenceSettings(base_precision_dtype=torch.float64)
    assert settings.base_precision_dtype is torch.float64


def test_invalid_string_raises():
    with pytest.raises(AssertionError):
        InferenceSettings(base_precision_dtype="int8")


# --- to_omegaconf ---


@pytest.mark.parametrize(
    "dtype, expected_str",
    [
        (torch.float32, "float32"),
        (torch.float64, "float64"),
    ],
)
def test_to_omegaconf_dtype_serialized_as_string(dtype, expected_str):
    settings = InferenceSettings(base_precision_dtype=dtype)
    config = settings.to_omegaconf()
    assert config["base_precision_dtype"] == expected_str


def test_to_omegaconf_has_target():
    config = InferenceSettings().to_omegaconf()
    assert config["_target_"] == (
        "fairchem.core.units.mlip_unit.api.inference.InferenceSettings"
    )


def test_to_omegaconf_roundtrip():
    """Hydra can reinstantiate InferenceSettings from to_omegaconf() output."""
    import hydra

    original = InferenceSettings(base_precision_dtype=torch.float64, tf32=True)
    config = original.to_omegaconf()
    restored = hydra.utils.instantiate(config)
    assert isinstance(restored, InferenceSettings)
    assert restored.base_precision_dtype is torch.float64
    assert restored.tf32 is True


# --- reduced-precision warning ---


@pytest.mark.parametrize(
    "settings",
    [
        inference_settings_md_high_precision(),
        inference_settings_high_precision(),
        inference_settings_batch(),
        inference_settings_traineval(),
        InferenceSettings(tf32=True, base_precision_dtype=torch.float64),
    ],
)
def test_standard_precision_modes_do_not_warn(settings):
    assert not _uses_reduced_precision(settings, "cuda")


@pytest.mark.parametrize(
    "settings",
    [
        inference_settings_multigpu(),
        InferenceSettings(tf32=True),
        inference_settings_nitro(),
    ],
)
def test_reduced_precision_modes_warn_on_cuda_only(settings):
    assert _uses_reduced_precision(settings, "cuda")
    assert _uses_reduced_precision(settings, "cuda:0")
    # TF32 does not apply on the CPU.
    assert not _uses_reduced_precision(settings, "cpu")


def test_reduced_precision_warning_is_short_and_says_how_to_get_fp32():
    assert "higher-order derivatives" in _REDUCED_PRECISION_WARNING
    assert "phonon" in _REDUCED_PRECISION_WARNING
    assert "inference_settings='md_high_precision'" in _REDUCED_PRECISION_WARNING
    assert len(_REDUCED_PRECISION_WARNING) < 220


# --- describe_inference_settings ---


@pytest.mark.parametrize("name", sorted(set(NAME_TO_INFERENCE_SETTING) - {"default"}))
def test_presets_describe_as_their_name(name):
    assert describe_inference_settings(guess_inference_settings(name)) == name


def test_preset_with_a_selected_backend_keeps_its_name():
    from fairchem.core.models.uma.nn.execution_backends import ExecutionMode

    settings = dataclasses.replace(
        inference_settings_multigpu(),
        execution_mode=ExecutionMode.UMAS_FAST_GPU,
    )
    assert describe_inference_settings(settings) == "md_multigpu"


@pytest.mark.parametrize(
    "settings",
    [
        InferenceSettings(tf32=True, merge_mole=False),
        dataclasses.replace(inference_settings_multigpu(), compile=False),
    ],
)
def test_custom_settings_describe_as_their_full_repr(settings):
    assert describe_inference_settings(settings) == repr(settings)
