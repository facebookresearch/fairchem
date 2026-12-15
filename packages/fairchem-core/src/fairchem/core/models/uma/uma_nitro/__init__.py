"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

UMA Nitro: fast energy, force, and stress inference for uma-s-1p2p1, its
fine-tunes uma-s-1p2p1-ft-d4rev and uma-s-1p2p1-ft-r2scan, the fine-tunes of
uma-s-1p2p1 a user lists (``admit``), and esen-sm-conserving-all-omol, on the
GPUs and precisions it was built and verified for.

Select it with ``inference_settings="md_high_precision"`` (FP32-level
accuracy) or ``"md"`` (TF32 matrix multiplies, faster). Each variant is one
generated file, ``_inference_<arch>_<precision>.py``, named by the CUDA
architecture its kernels are built for (``sm80``, ``sm90`` or ``sm100``; see
``fairchem/core/scripts/flatten_uma_nitro.py``). Its ``build_fast`` returns
the predictor that ``MLIPPredictUnit`` delegates its calls to. ``nitro_module``
picks the variant for a request, and raises ``UMANitroNotSupportedError`` for
any request no variant serves, which the predict unit raises with the modes to
choose from; it does not fall back to another mode.
"""

from __future__ import annotations

import atexit
import errno
import importlib
import logging
import os
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from fairchem.core.common.checksums import cached_file_md5
from fairchem.core.models.uma.uma_nitro._checkpoints import (
    compatible_checkpoints,
    config_mismatches,
    user_list,
)
from fairchem.core.units.mlip_unit.api.inference import UMANitroNotSupportedError

if TYPE_CHECKING:
    from types import ModuleType

# (GPU, precision) -> the file that serves it. Each file holds the kernels of
# one CUDA architecture, which names it: sm100 (compute capability 10.0 and
# 10.3, tuned on GB300), sm90 (9.0, tuned on H200) and sm80 (8.0, tuned on
# A100). The GPU is a whole word of torch.cuda.get_device_name(): "H200" is
# "NVIDIA H200" or "NVIDIA H200 NVL", not "NVIDIA GH200". Every GPU listed passed
# the regression suite with its files; H100 and GB200 run files tuned on another
# GPU (BORROWED_SMS). Every other GPU is refused, including ones of a listed
# architecture (GH200 is 9.0 like H200, A30 and A800 8.0 like A100, B300 10.3
# like GB300, B200 10.0 like GB200).
NITRO_VARIANTS = {
    ("GB300", "tf32"): "_inference_sm100_tf32",
    ("GB300", "fp32"): "_inference_sm100_fp32",
    ("GB200", "tf32"): "_inference_sm100_tf32",
    ("GB200", "fp32"): "_inference_sm100_fp32",
    ("H200", "tf32"): "_inference_sm90_tf32",
    ("H200", "fp32"): "_inference_sm90_fp32",
    ("H100", "tf32"): "_inference_sm90_tf32",
    ("H100", "fp32"): "_inference_sm90_fp32",
    ("A100", "tf32"): "_inference_sm80_tf32",
    ("A100", "fp32"): "_inference_sm80_fp32",
}

# Boards some hosts name by NVIDIA board number rather than product: A100 SXM4
# modules report "NVIDIA PG509-200" (40 GB) or "NVIDIA PG509-210" (80 GB).
BOARD_NAMES = {"PG509": "A100"}

# GPUs that run files tuned on another GPU of their architecture, and the SM
# count those files were tuned at: H100 SXM and NVL (132 SMs, like H200), not
# H100 PCIe (114) or MIG slices, and GB200 (152 SMs, like GB300), not its MIG
# slices.
BORROWED_SMS = {"H100": 132, "GB200": 152}

# The checkpoints Nitro serves, by MD5: uma-s-1p2p1 and its two fine-tunes,
# which share its backbone, and esen-sm-conserving-all-omol, whose backbone is
# a merged UMA-S's with 64 radial Gaussians, no dataset embedding and no
# charge-balanced channels.
NITRO_CHECKPOINTS = {
    "3497615fd30a24c5b35cd3b41a682e6e": "uma-s-1p2p1",
    "eb6fed512b3f0801b27dfdd6e8c1f9ee": "uma-s-1p2p1-ft-d4rev",
    "fc041fe67c6e1501bf8b71cc490826f7": "uma-s-1p2p1-ft-r2scan",
    "e6697a7a114c80d2809dc775ba587c33": "esen-sm-conserving-all-omol",
}


def admit(checkpoint, path) -> None:
    """
    Check that Nitro runs this checkpoint: one of ``NITRO_CHECKPOINTS``, or a
    fine-tune of uma-s-1p2p1 in the user's list whose config matches that
    architecture, which Nitro's kernels hard-code.

    Args:
        checkpoint: The loaded checkpoint; its config is read only for a file
            Nitro does not ship.
        path: The checkpoint file; its MD5 is cached in a ``<path>.md5`` sidecar.

    Raises:
        UMANitroNotSupportedError: For a file whose config differs, or an
            unlisted one, with the command that lists it.
    """
    digest = cached_file_md5(path)
    if digest in NITRO_CHECKPOINTS:
        return
    refusal = f"{path} is not supported in nitro mode (md5 {digest})"
    mismatches = config_mismatches(checkpoint.model_config, checkpoint.tasks_config)
    if mismatches:
        raise UMANitroNotSupportedError(
            f"{refusal}: its config differs from uma-s-1p2p1's architecture, "
            f"which Nitro's kernels hard-code: {'; '.join(mismatches)}"
        )
    listing = user_list()
    if digest not in compatible_checkpoints():
        command = (
            f"mkdir -p {shlex.quote(str(listing.parent))} && md5sum "
            f"{shlex.quote(os.path.abspath(path))} >> {shlex.quote(str(listing))}"
        )
        raise UMANitroNotSupportedError(
            f"{refusal}; Nitro runs {', '.join(NITRO_CHECKPOINTS.values())} and "
            f"the fine-tunes of uma-s-1p2p1 listed in {listing}. To list this "
            f"one: `{command}`"
        )


def validate_settings(settings) -> None:
    """
    Check that Nitro can honor the inference settings.

    Raises:
        UMANitroNotSupportedError: For a setting outside Nitro's contract.
    """
    reasons = {
        "execution_mode is set (it selects HydraModel kernels)": (
            settings.execution_mode is not None
        ),
        "merge_mole=False": not settings.merge_mole,
        "external graph generation": settings.external_graph_gen,
        "a precision other than float32": (
            settings.base_precision_dtype != torch.float32
        ),
        "Hessian prediction": bool(settings.predict_untrained_hessian),
    }
    unsupported = [reason for reason, applies in reasons.items() if applies]
    if unsupported:
        raise UMANitroNotSupportedError(", ".join(unsupported))


_PRIVATE_DIRS: dict[str, Path] = {}


def _private(path: Path) -> bool:
    """A directory this user owns and nobody else can write to."""
    info = path.stat()
    return (
        stat.S_ISDIR(info.st_mode)
        and info.st_uid == os.getuid()
        and not info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
    )


def private_cache_dir(name: str) -> Path:
    """
    A directory for one variant's resources and compiled kernels that only this
    user can write, since UMA Nitro loads code from it.

    ``uma_nitro/<name>`` under the fairchem cache (``FAIRCHEM_CACHE_DIR``, by
    default ``~/.cache/fairchem``) when this user owns the cache, ``uma_nitro``
    and ``<name>`` and nobody else can write to them. Otherwise a private
    temporary directory, removed at exit: kernels are then compiled again in
    every process.
    """
    if name not in _PRIVATE_DIRS:
        base = Path(
            os.environ.get("FAIRCHEM_CACHE_DIR") or Path.home() / ".cache" / "fairchem"
        )
        path = base / "uma_nitro" / name
        try:
            base.mkdir(parents=True, exist_ok=True)
            for directory in (path.parent, path):
                directory.mkdir(mode=0o700, exist_ok=True)
            for directory in (base, path.parent, path):
                if not _private(directory) or not os.access(directory, os.W_OK):
                    raise PermissionError(
                        errno.EACCES, "not private to this user", str(directory)
                    )
        except OSError as error:
            path = Path(tempfile.mkdtemp(prefix=f"uma_nitro_{name}."))
            atexit.register(shutil.rmtree, path, ignore_errors=True)
            logging.warning(
                f"UMA Nitro: not caching kernels in {base} ({error}); using {path} "
                "for this process. To keep them, set FAIRCHEM_CACHE_DIR to a "
                "directory you own that nobody else can write to (chmod go-w)."
            )
        _PRIVATE_DIRS[name] = path
    return _PRIVATE_DIRS[name]


def nitro_gpu(device) -> str | None:
    """
    The GPU of ``NITRO_VARIANTS`` that ``device`` is, by a whole word of its
    name (or of the product its board number names, ``BOARD_NAMES``) and, for a
    GPU that runs another GPU's files, its SM count; or None.
    """
    words = set(re.split(r"[^0-9A-Z]+", torch.cuda.get_device_name(device).upper()))
    words |= {BOARD_NAMES[word] for word in words & BOARD_NAMES.keys()}
    gpu = next((gpu for gpu, _ in NITRO_VARIANTS if gpu in words), None)
    sms = BORROWED_SMS.get(gpu)
    if sms and torch.cuda.get_device_properties(device).multi_processor_count != sms:
        return None
    return gpu


def nitro_module(settings, checkpoint, path, device) -> ModuleType:
    """
    The Nitro variant that serves this request.

    Args:
        settings: The request's inference settings (nitro mode).
        checkpoint: The loaded checkpoint (``admit``).
        path: The checkpoint file.
        device: The CUDA device.

    Returns:
        The imported variant module; ``build_fast(path, device)`` returns its
        predictor (``implementation().build_fast(path, device,
        activation_checkpointing=True)`` its activation-checkpointing one).

    Raises:
        UMANitroNotSupportedError: For settings Nitro cannot honor, a GPU and
            precision with no variant, or a checkpoint that is neither shipped
            nor a listed fine-tune of uma-s-1p2p1.
    """
    validate_settings(settings)
    precision = "tf32" if settings.tf32 else "fp32"
    name = NITRO_VARIANTS.get((nitro_gpu(device), precision))
    if name is None:
        supported = ", ".join(
            f"{gpu}{f' ({BORROWED_SMS[gpu]} SMs)' if gpu in BORROWED_SMS else ''} {p}"
            for gpu, p in NITRO_VARIANTS
        )
        raise UMANitroNotSupportedError(
            f"no Nitro variant for {torch.cuda.get_device_name(device)} at "
            f"{precision}; Nitro runs on {supported}"
            + (
                "; inference_settings='md' runs Nitro on this GPU"
                if (nitro_gpu(device), "tf32") in NITRO_VARIANTS
                else ""
            )
        )
    admit(checkpoint, path)
    return importlib.import_module(f"{__name__}.{name}")


# The packages UMA Nitro imports, by top-level module, and how to install them
# (fairchem-core declares them on Linux x86_64 and aarch64).
_PACKAGES = {
    "cutlass": "pip install 'nvidia-cutlass-dsl==4.9.0'",
    "cuda": "pip install 'cuda-python>=12.8'",
    "tvm_ffi": "pip install 'apache-tvm-ffi>=0.1.14,<0.2'",
    "triton": "pip install triton",
}
_CUDA_13_PYTORCH = (
    "install a CUDA 13 build of PyTorch, whose wheels ship the CUDA 13 libraries "
    "UMA Nitro loads: `pip install torch==2.13.0 --index-url "
    "https://download.pytorch.org/whl/cu130`"
)


def startup_hint(error: BaseException) -> str | None:
    """
    A suggested fix for a common reason UMA Nitro cannot start, or None.

    Args:
        error: What starting UMA Nitro, or its first call, raised.
    """
    text = str(error)
    if isinstance(error, ImportError):
        module = (getattr(error, "name", None) or "").split(".")[0]
        if not module:
            match = re.search(r"No module named '([\w]+)", text)
            module = match.group(1) if match else ""
        if module in _PACKAGES:
            note = (
                " (the version your PyTorch build requires)"
                if module == "triton"
                else ""
            )
            return f"install the missing package: `{_PACKAGES[module]}`{note}"
    if "tvm_ffi" in text or "tvm-ffi" in text:
        return f"install apache-tvm-ffi: `{_PACKAGES['tvm_ffi']}`"
    if re.search(r"lib(nvrtc|nvrtc-builtins|cublasLt|cublas)\.so\.13", text):
        return _CUDA_13_PYTORCH
    if "libcuda.so" in text:
        return "check the NVIDIA driver installation (libcuda.so.1 was not found)"
    if re.search(
        r"driver version is insufficient|UNSUPPORTED_PTX_VERSION|unsupported toolchain",
        text,
        re.IGNORECASE,
    ):
        return (
            "update the NVIDIA driver to version 580 or newer: UMA Nitro compiles "
            "its kernels with CUDA 13"
        )
    compiler = os.environ.get("CC", "gcc")
    if isinstance(error, FileNotFoundError) and error.filename in {
        compiler,
        "gcc",
        "cc",
    }:
        return (
            "install a C compiler (gcc), or set CC to one: UMA Nitro's A100 kernels "
            "build a small C launcher on first use"
        )
    if isinstance(error, subprocess.CalledProcessError):
        stderr = error.stderr.decode(errors="replace") if error.stderr else ""
        if "Python.h" in stderr:
            return (
                "install the Python development headers (e.g. `apt install "
                "python3-dev`), which UMA Nitro's A100 launcher compiles against"
            )
        first = next((line for line in stderr.splitlines() if line.strip()), "")
        return f"fix the C compiler error: {first}" if first else None
    if isinstance(error, OSError) and error.errno in {errno.EACCES, errno.EROFS}:
        return (
            "set FAIRCHEM_CACHE_DIR to a writable directory: UMA Nitro writes its "
            "kernel sources and compiled kernels there"
        )
    if isinstance(error, torch.OutOfMemoryError):
        return "free GPU memory used by other processes, then retry"
    return None


def startup_failure(error: BaseException, when: str) -> UMANitroNotSupportedError:
    """
    The error for a UMA Nitro that cannot start: what went wrong, and a
    suggested fix where the failure is a common one.

    Args:
        error: What starting UMA Nitro, or its first call, raised.
        when: When it failed, e.g. "could not start on this machine".
    """
    message = f"it {when} ({type(error).__name__}: {error})"
    hint = startup_hint(error)
    if hint is not None:
        message += f". Suggested fix: {hint}"
    else:
        message += ". Set logging to DEBUG for the full traceback"
    return UMANitroNotSupportedError(message)


__all__ = [
    "BORROWED_SMS",
    "NITRO_CHECKPOINTS",
    "NITRO_VARIANTS",
    "UMANitroNotSupportedError",
    "admit",
    "nitro_gpu",
    "nitro_module",
    "private_cache_dir",
    "startup_failure",
    "startup_hint",
    "validate_settings",
]
