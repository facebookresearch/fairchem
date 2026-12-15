"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

CPU tests of where UMA Nitro caches the resources and compiled kernels it loads
as code: only in a directory nobody else can write.
"""

from __future__ import annotations

import importlib
import logging
import os
import stat

import pytest

from fairchem.core.models.uma import uma_nitro
from fairchem.core.models.uma.uma_nitro import NITRO_VARIANTS, private_cache_dir


@pytest.fixture()
def cache(tmp_path, monkeypatch):
    """A fresh fairchem cache directory, owned by this user and private."""
    base = tmp_path / "cache"
    base.mkdir(mode=0o700)
    monkeypatch.setenv("FAIRCHEM_CACHE_DIR", str(base))
    monkeypatch.setattr(uma_nitro, "_PRIVATE_DIRS", {})
    return base


def _is_private(path) -> bool:
    info = path.stat()
    return info.st_uid == os.getuid() and not info.st_mode & (
        stat.S_IWGRP | stat.S_IWOTH
    )


def test_a_private_cache_is_used(cache):
    path = private_cache_dir("gpu_tf32")
    assert path == cache / "uma_nitro" / "gpu_tf32"
    assert _is_private(path)
    assert _is_private(path.parent)


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param(0o777, id="others-can-write"),
        pytest.param(
            0o500,
            id="read-only",
            marks=pytest.mark.skipif(
                os.getuid() == 0, reason="root writes to read-only directories"
            ),
        ),
    ],
)
def test_an_unsafe_or_read_only_cache_is_not_used(cache, caplog, mode):
    cache.chmod(mode)
    try:
        with caplog.at_level(logging.WARNING):
            path = private_cache_dir("gpu_tf32")
    finally:
        cache.chmod(0o700)
    assert cache not in path.parents
    assert _is_private(path)
    assert "chmod go-w" in caplog.text


@pytest.mark.parametrize("name", sorted(set(NITRO_VARIANTS.values())))
def test_a_changed_cached_resource_is_not_used(cache, monkeypatch, name):
    module = importlib.import_module(f"fairchem.core.models.uma.uma_nitro.{name}")
    monkeypatch.setattr(module, "_RESOURCE_ROOT", None)
    cached = module._resource_dir()
    assert cache in cached.parents
    rel, text = next(iter(module._RESOURCES.items()))
    (cached / rel).write_text(text + "# changed\n")
    monkeypatch.setattr(module, "_RESOURCE_ROOT", None)
    root = module._resource_dir()
    assert root != cached
    for rel, text in module._RESOURCES.items():
        assert (root / rel).read_text() == text
