"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

CPU tests of what happens when UMA Nitro cannot start: the suggested fixes for
common failures, and the generated files' resources without a writable cache.
"""

from __future__ import annotations

import errno
import importlib
import subprocess

import pytest
import torch

from fairchem.core.models.uma import uma_nitro
from fairchem.core.models.uma.uma_nitro import (
    NITRO_VARIANTS,
    startup_failure,
    startup_hint,
)


@pytest.mark.parametrize(
    ("error", "fix"),
    [
        (
            ModuleNotFoundError("No module named 'cutlass'", name="cutlass"),
            "nvidia-cutlass-dsl==4.7.1",
        ),
        (
            ModuleNotFoundError(
                "No module named 'cuda.bindings'", name="cuda.bindings"
            ),
            "cuda-python",
        ),
        (
            ModuleNotFoundError("No module named 'tvm_ffi'", name="tvm_ffi"),
            "apache-tvm-ffi",
        ),
        (ImportError("No module named 'triton'"), "pip install triton"),
        (RuntimeError("--enable-tvm-ffi needs tvm_ffi"), "apache-tvm-ffi"),
        (
            OSError("libnvrtc.so.13: cannot open shared object file"),
            "CUDA 13 build of PyTorch",
        ),
        (
            OSError("libcublasLt.so.13: cannot open shared object file"),
            "CUDA 13 build of PyTorch",
        ),
        (OSError("libcuda.so.1: cannot open shared object file"), "NVIDIA driver"),
        (
            RuntimeError(
                "CUDA driver version is insufficient for CUDA runtime version"
            ),
            "580",
        ),
        (
            FileNotFoundError(errno.ENOENT, "No such file or directory", "gcc"),
            "C compiler",
        ),
        (
            subprocess.CalledProcessError(
                1,
                ["gcc"],
                stderr=b"launch.c:1:10: fatal error: Python.h: No such file or directory",
            ),
            "python3-dev",
        ),
        (
            subprocess.CalledProcessError(
                1, ["gcc"], stderr=b"\nld: cannot find -ldl\n"
            ),
            "ld: cannot find -ldl",
        ),
        (
            PermissionError(errno.EACCES, "Permission denied", "/cache/uma_nitro"),
            "FAIRCHEM_CACHE_DIR",
        ),
        (
            OSError(errno.EROFS, "Read-only file system", "/cache/uma_nitro"),
            "FAIRCHEM_CACHE_DIR",
        ),
        (torch.OutOfMemoryError("CUDA out of memory"), "free GPU memory"),
    ],
    ids=[
        "cutlass",
        "cuda-python",
        "tvm-ffi",
        "triton",
        "tvm-ffi-compile",
        "nvrtc",
        "cublaslt",
        "driver-library",
        "old-driver",
        "no-compiler",
        "no-python-headers",
        "compiler-error",
        "permission",
        "read-only",
        "out-of-memory",
    ],
)
def test_common_failures_suggest_a_fix(error, fix):
    hint = startup_hint(error)
    assert hint is not None
    assert fix in hint


def test_other_failures_suggest_no_fix():
    assert startup_hint(ValueError("an unexpected bug")) is None


def test_a_startup_failure_names_the_error_and_the_fix():
    error = ModuleNotFoundError("No module named 'cutlass'", name="cutlass")
    message = str(startup_failure(error, "could not start on this machine"))
    assert "could not start on this machine" in message
    assert "ModuleNotFoundError: No module named 'cutlass'" in message
    assert "Suggested fix: install the missing package" in message
    unknown = str(startup_failure(ValueError("boom"), "failed on its first call"))
    assert "ValueError: boom" in unknown
    assert "DEBUG" in unknown


@pytest.mark.parametrize("name", sorted(NITRO_VARIANTS.values()))
def test_resources_without_a_writable_cache(tmp_path, monkeypatch, name):
    module = importlib.import_module(f"fairchem.core.models.uma.uma_nitro.{name}")
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    monkeypatch.setenv("FAIRCHEM_CACHE_DIR", str(blocker))
    monkeypatch.setattr(uma_nitro, "_PRIVATE_DIRS", {})
    monkeypatch.setattr(module, "_RESOURCE_ROOT", None)
    root = module._resource_dir()
    assert blocker not in root.parents
    for rel, text in module._RESOURCES.items():
        assert (root / rel).read_text() == text
