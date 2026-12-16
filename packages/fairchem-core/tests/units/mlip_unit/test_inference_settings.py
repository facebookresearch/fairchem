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
    inference_settings_error,
    inference_settings_help,
    inference_settings_high_precision,
    inference_settings_md,
    inference_settings_md_high_precision,
    inference_settings_md_multigpu,
    inference_settings_multigpu,
    inference_settings_nitro,
    inference_settings_single_point,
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


# --- the modes ---


def test_the_help_lists_the_five_modes_one_per_line():
    assert list(INFERENCE_MODES) == [
        "md",
        "md_high_precision",
        "single_point",
        "single_point_fp64",
        "md_multigpu",
    ]
    lines = inference_settings_help().splitlines()
    assert lines[0] == "Choose one:"
    assert (
        lines[1] == "  md                \u2014 Fixed-system MD with UMA Nitro in TF32."
    )
    assert lines[2] == (
        "  md_high_precision \u2014 Fixed-system MD with UMA Nitro at FP32-level "
        "accuracy."
    )
    assert lines[3].startswith("  single_point      \u2014 FP32 for individual")
    assert lines[4] == "  single_point_fp64 \u2014 FP64 for numerical checks."
    assert lines[5] == (
        "  md_multigpu       \u2014 Fixed-system MD with TF32 over multiple GPUs."
    )
    assert lines[6] == "For legacy inference_settings please see documentation."
    assert len(lines) == 7


def test_each_mode_is_named_and_listed():
    assert set(INFERENCE_MODES) <= set(NAME_TO_INFERENCE_SETTING)
    for name in INFERENCE_MODES:
        assert guess_inference_settings(name) is NAME_TO_INFERENCE_SETTING[name]


def test_md_is_nitro_tf32():
    md = inference_settings_md()
    assert md.nitro is True
    assert md.tf32 is True
    assert dataclasses.replace(md, nitro=False) == inference_settings_md_multigpu()


def test_md_high_precision_is_nitro_fp32():
    md = inference_settings_md_high_precision()
    assert md.nitro is True
    assert md.tf32 is False
    assert dataclasses.replace(md, nitro=False) == (inference_settings_high_precision())


def test_single_point_saves_memory_on_the_general_path():
    single_point = inference_settings_single_point()
    assert single_point.tf32 is False
    assert single_point.activation_checkpointing is True
    assert single_point.merge_mole is False
    assert single_point.compile is False
    assert single_point.nitro is False


def test_single_point_fp64_is_the_general_path_in_float64():
    fp64 = inference_settings_single_point_fp64()
    assert fp64.base_precision_dtype is torch.float64
    assert fp64.tf32 is False
    assert fp64.activation_checkpointing is True
    assert fp64.merge_mole is False
    assert fp64.compile is False
    assert fp64.nitro is False


def test_md_multigpu_is_merged_compiled_tf32():
    multigpu = inference_settings_md_multigpu()
    assert multigpu.merge_mole is True
    assert multigpu.compile is True
    assert multigpu.tf32 is True
    assert multigpu.activation_checkpointing is False
    assert multigpu.nitro is False


def test_only_the_md_modes_run_nitro():
    for name in ("single_point", "single_point_fp64", "md_multigpu", "traineval"):
        assert guess_inference_settings(name).nitro is False
    for name in ("md", "md_high_precision"):
        assert guess_inference_settings(name).nitro is True


@pytest.mark.parametrize("name", ["md", "md_high_precision"])
def test_uma_nitro_survives_omegaconf_roundtrip(name):
    import hydra

    config = guess_inference_settings(name).to_omegaconf()
    assert config["nitro"] is True
    assert hydra.utils.instantiate(config) == guess_inference_settings(name)


# --- no default ---


@pytest.mark.parametrize("value", [None, "default"])
def test_there_is_no_default_mode(value):
    with pytest.raises(ValueError, match="inference_settings is required") as error:
        guess_inference_settings(value)
    assert inference_settings_help() in str(error.value)


@pytest.mark.parametrize("value", ["turbo", "fast_md", "nitro-fp64"])
def test_an_unknown_name_lists_the_modes(value):
    with pytest.raises(ValueError, match=f"Unknown inference_settings '{value}'") as e:
        guess_inference_settings(value)
    assert inference_settings_help() in str(e.value)


def test_another_type_lists_the_modes():
    with pytest.raises(ValueError, match="got int") as error:
        guess_inference_settings(3)
    assert inference_settings_help() in str(error.value)


def test_a_settings_object_is_used_as_given():
    settings = InferenceSettings(tf32=True, merge_mole=False)
    assert guess_inference_settings(settings) is settings


# --- legacy names ---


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


def test_legacy_factories_build_their_mode():
    assert inference_settings_batch() == inference_settings_single_point()
    assert inference_settings_multigpu() == inference_settings_md_multigpu()
    assert inference_settings_nitro() == inference_settings_md()


# --- errors ---


def test_an_error_shows_the_actual_error_first_then_the_modes():
    message = inference_settings_error(
        "md", "UMA Nitro requires the same composition, charge, spin, and task"
    )
    first, rest = message.split("\n\n", 1)
    assert first == (
        "Cannot run with inference_settings='md': UMA Nitro requires the same "
        "composition, charge, spin, and task"
    )
    assert rest == inference_settings_help()


def test_an_error_for_custom_settings_names_them():
    settings = InferenceSettings(tf32=True, merge_mole=False)
    message = inference_settings_error(describe_inference_settings(settings), "x")
    assert message.startswith(f"Cannot run with inference_settings={settings!r}: x")


# --- dtype ---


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
        inference_settings_single_point(),
        inference_settings_single_point_fp64(),
        inference_settings_traineval(),
        InferenceSettings(tf32=True, base_precision_dtype=torch.float64),
    ],
)
def test_standard_precision_modes_do_not_warn(settings):
    assert not _uses_reduced_precision(settings, "cuda")


@pytest.mark.parametrize(
    "settings",
    [
        inference_settings_md_multigpu(),
        InferenceSettings(tf32=True),
        inference_settings_md(),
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


@pytest.mark.parametrize("name", sorted(NAME_TO_INFERENCE_SETTING))
def test_modes_describe_as_their_name(name):
    assert describe_inference_settings(guess_inference_settings(name)) == name


@pytest.mark.parametrize(("legacy", "mode"), sorted(LEGACY_INFERENCE_SETTINGS.items()))
def test_legacy_names_describe_as_their_mode(legacy, mode):
    assert describe_inference_settings(guess_inference_settings(legacy)) == mode


def test_mode_with_a_selected_backend_keeps_its_name():
    from fairchem.core.models.uma.nn.execution_backends import ExecutionMode

    settings = dataclasses.replace(
        inference_settings_md_multigpu(),
        execution_mode=ExecutionMode.UMAS_FAST_GPU,
    )
    assert describe_inference_settings(settings) == "md_multigpu"


@pytest.mark.parametrize(
    "settings",
    [
        InferenceSettings(tf32=True, merge_mole=False),
        dataclasses.replace(inference_settings_md_multigpu(), compile=False),
        inference_settings_high_precision(),
    ],
)
def test_custom_settings_describe_as_their_full_repr(settings):
    assert describe_inference_settings(settings) == repr(settings)
