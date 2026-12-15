"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the LICENSE
file in the root directory of this source tree.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

import torch

from fairchem.core.units.mlip_unit.api.inference import (
    InferenceSettings,
    guess_inference_settings,
)
from fairchem.core.units.mlip_unit.predict import MLIPPredictUnit

if TYPE_CHECKING:
    from pathlib import Path


def load_predict_unit(
    path: str | Path,
    inference_settings: InferenceSettings | str | None = None,
    overrides: dict | None = None,
    device: Literal["cuda", "cpu"] | None = None,
    atom_refs: dict | None = None,
    form_elem_refs: dict | None = None,
    workers: int = 1,
    seed: int = 41,
    gp_config=None,
) -> MLIPPredictUnit:
    """Load a MLIPPredictUnit from a checkpoint file.

    Args:
        path: Path to the checkpoint file
        inference_settings: The inference mode, required (there is no default):
            "md", "md_high_precision", "single_point", "single_point_fp64" or
            "md_multigpu" (INFERENCE_MODES in units/mlip_unit/api/inference.py), a
            legacy name, or an InferenceSettings object. A request the mode cannot
            serve raises; modes do not fall back to one another.
        overrides: Optional dictionary of settings to override default inference settings.
        device: Optional torch device to load the model onto.
        atom_refs: Optional dictionary of isolated atom reference energies.
        form_elem_refs: Optional dictionary of element reference energies for formation energy calculations.
        workers: Number of parallel workers for prediction unit. Default is 1. If greater than 1,
            we will instantiate a ParallelMLIPPredictUnit instead of the normal predict unit.
        seed: Optional random seed for reproducibility. If provided, will set the random seed for
            Python's random module, NumPy, and PyTorch to ensure reproducible predictions.

    Returns:
        A MLIPPredictUnit instance ready for inference
    """

    # First, so a missing mode is reported before anything else.
    inference_settings = guess_inference_settings(inference_settings)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logging.warning(f"device was not explicitly set, using {device=}.")

    if workers > 1:
        from fairchem.core.units.mlip_unit.predict import ParallelMLIPPredictUnit

        return ParallelMLIPPredictUnit(
            path,
            device=device,
            inference_settings=inference_settings,
            overrides=overrides,
            atom_refs=atom_refs,
            form_elem_refs=form_elem_refs,
            num_workers=workers,
            seed=seed,
            gp_config=gp_config,
        )
    else:
        return MLIPPredictUnit(
            path,
            device=device,
            inference_settings=inference_settings,
            overrides=overrides,
            atom_refs=atom_refs,
            form_elem_refs=form_elem_refs,
            seed=seed,
        )
