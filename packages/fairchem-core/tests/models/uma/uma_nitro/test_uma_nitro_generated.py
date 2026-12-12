"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

CPU tests of UMA Nitro's generated files as the source of record: each
regenerates exactly from its extracted package, and none names an internal
project or repository.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from fairchem.core.models.uma.uma_nitro import NITRO_VARIANTS
from fairchem.core.scripts import flatten_uma_nitro

NAMES = sorted(NITRO_VARIANTS.values())


def _module(name):
    return importlib.import_module(f"fairchem.core.models.uma.uma_nitro.{name}")


@pytest.mark.parametrize("name", NAMES)
def test_extract_and_flatten_reproduce_the_file(tmp_path, name):
    module = _module(name)
    path = Path(module.__file__)
    flatten_uma_nitro.extract(path, tmp_path / module._VARIANT)
    regenerated = flatten_uma_nitro.flatten(tmp_path, module._VARIANT)
    assert regenerated == path.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", NAMES)
def test_no_internal_names(name):
    text = Path(_module(name).__file__).read_text(encoding="utf-8")
    assert not flatten_uma_nitro.BANNED.search(text)


def test_flatten_refuses_internal_names(tmp_path):
    package = tmp_path / "gpu" / "tf32"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("# made by an any-fast run\n")
    with pytest.raises(SystemExit, match="any-fast"):
        flatten_uma_nitro.flatten(tmp_path, "gpu/tf32")
