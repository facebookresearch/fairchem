"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the LICENSE
file in the root directory of this source tree.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field, replace
from typing import Literal

import torch  # - needed at runtime for dataclass field type resolution

from fairchem.core.common.utils import StrEnum


class UMATask(StrEnum):
    OMOL = "omol"
    OMAT = "omat"
    ODAC = "odac"
    OC20 = "oc20"
    OC25 = "oc25"
    OMC = "omc"


CHARGE_RANGE = [-100, 100]
SPIN_RANGE = [0, 100]
DEFAULT_CHARGE = 0
DEFAULT_SPIN_OMOL = 1
DEFAULT_SPIN = 0

ALLOWED_DTYPES = [torch.float32, torch.float64]


class MergeMoleConsistencyError(ValueError):
    """Raised when input data is incompatible with an already merged MOLE model."""


# The released checkpoint nitro mode is for, and the model_id of every checkpoint
# it serves: uma_nitro's MD5 list also admits the fine-tunes of uma-s-1p2p1,
# which keep this model_id.
NITRO_CHECKPOINT = "uma-s-1p2p1"
NITRO_MODEL_ID = "UMA-S-1.2.1"


class UMANitroNotSupportedError(RuntimeError):
    """
    Raised when a request is outside what UMA Nitro supports: at construction,
    or by a variant on its first call.

    The predict unit raises it with the mode and the modes to choose from
    (inference_settings_error); modes do not fall back to one another. A failure
    on Nitro's first call (its kernels compile then) is raised the same way;
    after Nitro has served a call, an exception propagates unchanged.
    """


def validate_uma_atoms_data(atoms, task_name: str, logger=None) -> None:
    """
    UMA-specific validation: handle charge/spin for OMOL task.

    Sets default values for charge and spin in atoms.info and validates
    they are within acceptable ranges.

    Args:
        atoms: ASE Atoms object
        task_name: Task name (e.g., "omol", "omat")
        logger: Optional logger for warnings. If None, uses Python logging module.
    """
    import logging as log_module

    import numpy as np

    _logger = logger if logger is not None else log_module

    # Set charge defaults
    if "charge" not in atoms.info:
        if task_name == UMATask.OMOL.value:
            _logger.warning(
                "task_name='omol' detected, but charge is not set in atoms.info. "
                "Defaulting to charge=0. Ensure charge is an integer representing "
                "the total charge on the system and is within the range -100 to 100."
            )
        atoms.info["charge"] = DEFAULT_CHARGE

    # Set spin defaults (OMOL uses spin=1, others use spin=0)
    if "spin" not in atoms.info:
        if task_name == UMATask.OMOL.value:
            atoms.info["spin"] = DEFAULT_SPIN_OMOL
            _logger.warning(
                "task_name='omol' detected, but spin multiplicity is not set in "
                "atoms.info. Defaulting to spin=1. Ensure spin is an integer "
                "representing the spin multiplicity from 0 to 100."
            )
        else:
            atoms.info["spin"] = DEFAULT_SPIN

    # Validate charge range
    charge = atoms.info["charge"]
    if not isinstance(charge, (int, np.integer)):
        raise TypeError(
            f"Invalid type for charge: {type(charge)}. "
            "Charge must be an integer representing the total charge on the system."
        )
    if not (CHARGE_RANGE[0] <= charge <= CHARGE_RANGE[1]):
        raise ValueError(
            f"Invalid value for charge: {charge}. "
            f"Charge must be within the range {CHARGE_RANGE[0]} to {CHARGE_RANGE[1]}."
        )

    # Validate spin range
    spin = atoms.info["spin"]
    if not isinstance(spin, (int, np.integer)):
        raise TypeError(
            f"Invalid type for spin: {type(spin)}. "
            "Spin must be an integer representing the spin multiplicity."
        )
    if not (SPIN_RANGE[0] <= spin <= SPIN_RANGE[1]):
        raise ValueError(
            f"Invalid value for spin: {spin}. "
            f"Spin must be within the range {SPIN_RANGE[0]} to {SPIN_RANGE[1]}."
        )


@dataclass
class MLIPInferenceCheckpoint:
    # contains original config that trained the model
    model_config: dict

    # the model state dict
    model_state_dict: dict

    # the ema state dict, used for inference
    ema_state_dict: dict

    # the config containing information about "tasks", a task contains
    # things like normalizers and element references and tells the model
    # how to produce the correct outputs
    tasks_config: dict


@dataclass
class InferenceSettings:
    # Flag to enable or disable the use of tf32 data type for inference.
    # TF32 will slightly reduce accuracy compared to FP32 but will still
    # keep energy conservation in most cases. The predictor warns when it runs
    # in a reduced-precision mode (tf32=True on CUDA).
    tf32: bool = False

    # Flag to enable or disable activation checkpointing during
    # inference. This will dramatically decrease the memory footprint
    # especially for large number of atoms (i.e. 10k+) at a slight cost to
    # inference speed.
    activation_checkpointing: bool = True

    # Flag to enable or disable the merging of MOLE experts during
    # inference. This slightly increases speed and significantly reduces
    # parameter memory. The merged model serves the composition, task, total
    # charge, and spin of the first call; another one raises
    # MergeMoleConsistencyError (single_point serves mixed inputs).
    merge_mole: bool = False

    # Flag to enable or disable the compilation of the inference model.
    compile: bool = False

    # Deprecated
    # Flag to enable or disable the use of CUDA Graphs for compute
    # This flag is no longer used and will be removed in future versions
    wigner_cuda: bool | None = None

    # Flag to enable or disable the generation of external graphs during
    # inference.
    external_graph_gen: bool = False

    # Internal graph generation version to use during inference.
    # version 2 is the an internal implementation that is optimized for gpu.
    # version 3 uses Nvidia alchemi library's neighbor list.
    internal_graph_gen_version: int = 2

    # Number of internal torch threads to use for inference
    torch_num_threads: int | None = None

    # Used for padding edges during inference, this is useful to reduce recompiling time during dynamic inference runs
    edge_chunk_size: int | None = None

    # Flag to enable quaternion-based Wigner D matrix computation.
    use_quaternion_wigner: bool = True

    # Base precision dtype for model parameters and input data.
    # All model parameters, buffers, and float input tensors will be
    # cast to this dtype. Set to torch.float64 for higher precision.
    # Accepts a torch.dtype or a string in ALLOWED_DTYPES (e.g. "float32").
    base_precision_dtype: torch.dtype | str = torch.float32

    # Run UMA Nitro (uma-s-1p2p1 and its fine-tunes on GB300, GB200, H200, H100,
    # and A100 GPUs, one fixed system per call) instead of the HydraModel, at
    # TF32 or, with tf32=False, at FP32-level accuracy (uma_nitro.NITRO_VARIANTS).
    # execution_mode does not apply and compile only affects the HydraModel. A
    # request Nitro cannot serve raises with the reason and the modes to choose
    # from; it does not fall back to another mode. nitro="nvalchemi" serves the
    # same contract with NVIDIA's nvalchemi-models FastF32 kernels instead
    # (fairchem.core.models.uma.nvalchemi_predictor; FP32 only).
    nitro: bool | Literal["nvalchemi"] = False

    # Execution backend mode for the backbone.
    # Set to "general" for the default execution mode that works across all models and hardware.
    # Set to "umas_fast_pytorch" to enable block-diagonal SO2 GEMM conversion for faster inference.
    # Set to "umas_fast_gpu" to enable highly optimized backend with triton kernels for maximum speed.
    # If None, the predictor will decide the best execution mode based on the model and hardware capabilities (e.g., will choose "umas_fast_gpu" for uma-s if running on compatible Nvidia GPU).
    execution_mode: str | None = None

    # New fields for untrained derivative properties
    # These flags request computation of properties NOT in the checkpoint's task list.
    # If a property is already in the checkpoint (e.g., omol_forces task exists),
    # it will be computed regardless of these flags.
    # Specify datasets as a set of strings (e.g., {"omol", "oc20"}).
    # Empty set means no untrained properties will be computed (default).
    predict_untrained_forces: set[str] = field(default_factory=set)
    predict_untrained_stress: set[str] = field(default_factory=set)
    predict_untrained_hessian: set[str] = field(default_factory=set)
    # Disable for backends whose custom backward operators lack vmap rules.
    # The loop uses less memory but performs one backward pass per force component.
    hessian_vmap: bool = True

    # When True, allow backbones to add their default untrained tasks
    # (e.g., eSCNMDBackbone adds stress for all energy tasks by default)
    auto_add_default_untrained_tasks: bool = True

    # Maximum number of atoms per system for padding. Required when
    # compile=True for models that use padding (e.g., AllScAIP).
    # All inputs will be padded to this size. Larger values consume more
    # VRAM but allow bigger systems; reduce if you run into OOM errors.
    max_atoms: int | None = None

    def __post_init__(self):
        if self.nitro not in (False, True, "nvalchemi"):
            raise ValueError(
                f"nitro must be False, True or 'nvalchemi', got {self.nitro!r}"
            )
        if isinstance(self.base_precision_dtype, str):
            self.base_precision_dtype = getattr(torch, self.base_precision_dtype)
            assert (
                self.base_precision_dtype in ALLOWED_DTYPES
            ), f"base_precision_dtype must be one of {ALLOWED_DTYPES}, got {self.base_precision_dtype}"

    def to_omegaconf(self) -> dict:
        """
        Return an OmegaConf-compatible dict for use with hydra.utils.instantiate.

        torch.dtype is not natively serializable by OmegaConf, so
        base_precision_dtype is stored as a string; __post_init__ converts it
        back to a torch.dtype when InferenceSettings is reinstantiated.
        """
        config = asdict(self)
        config["base_precision_dtype"] = str(self.base_precision_dtype).replace(
            "torch.", ""
        )
        config["_target_"] = (
            "fairchem.core.units.mlip_unit.api.inference.InferenceSettings"
        )
        return config


# The merged MOLE fast path at full FP32 precision: merged MOLE and
# torch.compile, serving the composition, task, charge, and spin of its first
# call. md_high_precision is this plus UMA Nitro.
def inference_settings_high_precision():
    return InferenceSettings(
        tf32=False,
        activation_checkpointing=False,
        merge_mole=True,
        compile=True,
        external_graph_gen=False,
        internal_graph_gen_version=2,
    )


# single_point: the general, unmerged and uncompiled path, with activation
# checkpointing to save GPU memory. It serves any structure or mixed batch;
# keeping it a named mode lets heterogeneous inputs be optimized on their own
# (for example, by compiling without merging MOLE).
def inference_settings_single_point():
    return InferenceSettings(
        tf32=False,
        activation_checkpointing=True,
        merge_mole=False,
        compile=False,
        external_graph_gen=False,
        internal_graph_gen_version=2,
    )


# single_point_fp64: the general path in float64, for numerical checks.
def inference_settings_single_point_fp64():
    return InferenceSettings(
        tf32=False,
        activation_checkpointing=False,
        merge_mole=False,
        compile=False,
        external_graph_gen=False,
        internal_graph_gen_version=2,
        base_precision_dtype=torch.float64,
    )


# md_multigpu: a reduced-precision fast path, merged MOLE and torch.compile
# with TF32 matrix multiplies on CUDA (tensors stay FP32), trading precision for
# speed. workers sets how many GPUs it runs on; TF32 does not apply on the CPU.
def inference_settings_md_multigpu():
    return InferenceSettings(
        tf32=True,
        activation_checkpointing=False,
        merge_mole=True,
        compile=True,
        external_graph_gen=False,
        internal_graph_gen_version=2,
    )


# The UMA Nitro modes are another mode plus nitro=True. Nitro has its own fused
# kernels and CUDA graphs, so compile=True only affects the HydraModel.


# md: UMA Nitro with TF32 matrix multiplies (md_multigpu plus Nitro).
def inference_settings_md():
    settings = inference_settings_md_multigpu()
    settings.nitro = True
    return settings


# md_high_precision: UMA Nitro at FP32-level accuracy (high-precision plus Nitro).
def inference_settings_md_high_precision():
    settings = inference_settings_high_precision()
    settings.nitro = True
    return settings


# this mode corresponds to the default settings used for training and evaluation
def inference_settings_traineval():
    return InferenceSettings(
        tf32=False,
        activation_checkpointing=False,
        merge_mole=False,
        compile=False,
        internal_graph_gen_version=1,
    )


# The factories of the legacy names (LEGACY_INFERENCE_SETTINGS).
def inference_settings_batch():
    return inference_settings_single_point()


def inference_settings_multigpu():
    return inference_settings_md_multigpu()


def inference_settings_nitro():
    return inference_settings_md()


# The modes a caller chooses from, as the help lists them. There is no default:
# predictors require one, so a benchmark or a single point never runs a mode
# it did not ask for.
INFERENCE_MODES = {
    "md": "Fixed-system MD with Nitro v2 TF32.",
    "md_high_precision": "Fixed-system MD with Nitro v2 at FP32-level accuracy.",
    "single_point": (
        "FP32 for individual structures, mixed batches, or very large systems."
    ),
    "single_point_fp64": "FP64 for numerical checks.",
    "md_multigpu": "Fixed-system MD with TF32 over multiple GPUs.",
}

NAME_TO_INFERENCE_SETTING = {
    "md": inference_settings_md(),
    "md_high_precision": inference_settings_md_high_precision(),
    "single_point": inference_settings_single_point(),
    "single_point_fp64": inference_settings_single_point_fp64(),
    "md_multigpu": inference_settings_md_multigpu(),
    # Not offered in the help: a model run as it was evaluated in training.
    "traineval": inference_settings_traineval(),
}

# Names from before the modes, and the mode each now selects. The documentation
# (docs/core/common_tasks/ase_calculator.md) lists them.
LEGACY_INFERENCE_SETTINGS = {
    "nitro": "md",
    "nitro-tf32": "md",
    "nitro-fp32": "md_high_precision",
    "high-precision": "md_high_precision",
    "batch": "single_point",
    "multigpu": "md_multigpu",
}

_WARNED_LEGACY: set[str] = set()


def inference_settings_help() -> str:
    """
    The modes to choose from, one per line, and where the legacy names are.
    """
    width = max(map(len, INFERENCE_MODES))
    modes = [
        f"  {name:<{width}} \u2014 {text}" for name, text in INFERENCE_MODES.items()
    ]
    return "\n".join(
        [
            "Choose one:",
            *modes,
            "For legacy inference_settings please see documentation.",
        ]
    )


def inference_settings_error(mode: str, error: BaseException | str) -> str:
    """
    The message for a request a mode cannot serve: the actual error first, then
    the modes to choose from.

    Args:
        mode: The mode's name, or a description of custom settings
            (describe_inference_settings).
        error: What went wrong.
    """
    named = repr(mode) if mode in NAME_TO_INFERENCE_SETTING else mode
    return (
        f"Cannot run with inference_settings={named}: {error}\n\n"
        f"{inference_settings_help()}"
    )


def describe_inference_settings(settings: InferenceSettings) -> str:
    """
    A mode's name, or the full settings on one line.

    Modes leave execution_mode to automatic backend selection, which fills it in
    when the model loads, so the comparison ignores it.
    """
    auto_backend = replace(settings, execution_mode=None)
    for name, preset in NAME_TO_INFERENCE_SETTING.items():
        if auto_backend == preset:
            return name
    return repr(settings)


def guess_inference_settings(
    settings: str | InferenceSettings | None,
) -> InferenceSettings:
    """
    The InferenceSettings that a mode name, a legacy name, or a settings object
    selects.

    Raises:
        ValueError: For None (there is no default mode), "default", an unknown
            name, or another type; the message lists the modes to choose from.
    """
    if isinstance(settings, InferenceSettings):
        return settings
    if settings is None or settings == "default":
        note = " (there is no 'default' mode)" if settings == "default" else ""
        raise ValueError(
            f"inference_settings is required{note}\n\n{inference_settings_help()}"
        )
    if not isinstance(settings, str):
        raise ValueError(
            "inference_settings must be a mode name or an InferenceSettings "
            f"object, got {type(settings).__name__}\n\n{inference_settings_help()}"
        )
    name = LEGACY_INFERENCE_SETTINGS.get(settings, settings)
    if name not in NAME_TO_INFERENCE_SETTING:
        raise ValueError(
            f"Unknown inference_settings {settings!r}\n\n{inference_settings_help()}"
        )
    if name != settings and settings not in _WARNED_LEGACY:
        _WARNED_LEGACY.add(settings)
        logging.warning(
            f"inference_settings={settings!r} is a legacy name; it selects "
            f"{name!r}: {INFERENCE_MODES[name]}"
        )
    return NAME_TO_INFERENCE_SETTING[name]
