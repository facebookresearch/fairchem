"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

Flatten one UMA Nitro variant package into a single self-contained module, or
extract a generated module back into its package.

A variant (for example ``gb300/tf32``) is a package of Python modules plus the
CUDA sources and JSON plans they read through ``Path(__file__)``. The output
keeps every module as readable code in its own marked section of one file,
embeds every resource as a string, and adds a small loader that executes each
section as its own module under a private package name. Module semantics are
unchanged: relative imports, ``importlib.import_module``, attributes set on
modules, and ``global`` statements behave exactly as in the package.

The generated files are the source of record. To change one, extract its
package, edit the package, and flatten it again::

    python packages/fairchem-core/src/fairchem/core/scripts/flatten_uma_nitro.py --extract \
        packages/fairchem-core/src/fairchem/core/models/uma/uma_nitro/_inference_gb300_tf32.py /tmp/nitro/gb300/tf32
    # edit /tmp/nitro/gb300/tf32/...
    python packages/fairchem-core/src/fairchem/core/scripts/flatten_uma_nitro.py /tmp/nitro gb300/tf32 \
        packages/fairchem-core/src/fairchem/core/models/uma/uma_nitro/_inference_gb300_tf32.py

Extracting a file and flattening its package again reproduces the file byte for
byte. Flattening refuses output that names an internal project or repository
(``BANNED``).
"""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import re
from pathlib import Path

INDENT = "    "
MARKER = "# %% uma-nitro module: "
END_MARKER = "# %% uma-nitro end"
FUTURE = re.compile(r"^from __future__ import annotations\s*$")
SKIP_SUFFIXES = {".pyc"}
# The variants were written as "UMA Nitro 2"; in fairchem they are UMA Nitro.
# Applied to the Python sections only: the resources' memory plans are pinned to
# their own hashes, and none of them carries these names. Idempotent, so
# extracted packages flatten back unchanged.
RENAMES = (
    ("UMA Nitro 2", "UMA Nitro"),
    ("UMA_NITRO_2", "UMA_NITRO"),
    ("uma_nitro_2", "uma_nitro"),
)
SKIP_DIRS = {"__pycache__"}
# Names that must not ship in fairchem: internal projects, runs and repositories.
BANNED = re.compile(
    r"any-fast|any_fast|claude|fairinternal|recipe/tricks", re.IGNORECASE
)

LOADER = '''
_RESOURCES_SHA = hashlib.sha256(
    "".join(
        f"{k}\\0{v}\\0" for k, v in sorted({**_RESOURCES, **_BINARY_RESOURCES}.items())
    ).encode()
).hexdigest()
_PACKAGE = __name__ + "_impl"


def _write_resources(root: Path) -> None:
    for rel, text in _RESOURCES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    for rel, encoded in _BINARY_RESOURCES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(encoded))


def _resources_match(root: Path) -> bool:
    try:
        return all((root / rel).read_text() == text for rel, text in _RESOURCES.items()) and all(
            (root / rel).read_bytes() == base64.b64decode(encoded)
            for rel, encoded in _BINARY_RESOURCES.items()
        )
    except (OSError, ValueError):
        return False


_RESOURCE_ROOT = None


def _resource_dir() -> Path:
    """
    The variant's resources on disk, so code that reads them through
    ``Path(__file__)`` works: written once per content hash into the variant's
    private cache directory (uma_nitro.private_cache_dir) and compared with the
    embedded ones before use. A copy that differs is not used: this process
    gets a private temporary one, removed at exit.
    """
    global _RESOURCE_ROOT
    if _RESOURCE_ROOT is None:
        from . import private_cache_dir

        base = private_cache_dir(_VARIANT.replace("/", "_"))
        root = base / f"src-{_RESOURCES_SHA[:16]}"
        if not root.exists():
            tmp = Path(tempfile.mkdtemp(prefix=root.name + ".", dir=base))
            _write_resources(tmp)
            try:
                os.replace(tmp, root)
            except OSError:  # another process wrote it first
                shutil.rmtree(tmp, ignore_errors=True)
        if not _resources_match(root):
            logging.warning(
                f"UMA Nitro: {root} differs from {_VARIANT}'s resources; using a "
                "private copy (delete it to cache them again)"
            )
            root = Path(tempfile.mkdtemp(prefix=f"uma_nitro_{_VARIANT.replace('/', '_')}."))
            _write_resources(root)
            atexit.register(shutil.rmtree, root, ignore_errors=True)
        _RESOURCE_ROOT = root
    return _RESOURCE_ROOT


def _read_sections() -> dict[str, str]:
    """
    Each module's code, cut from this file between its markers and dedented,
    padded with blank lines so tracebacks report this file's line numbers.
    """
    lines = Path(__file__).read_text().splitlines(keepends=True)
    sections, name, start = {}, None, 0
    for number, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(_MARKER) or stripped == _END_MARKER:
            if name is not None:
                body = "".join(
                    text[len(_INDENT) :] if text.startswith(_INDENT) else text
                    for text in lines[start:number]
                )
                sections[name] = "\\n" * start + body
            name = stripped[len(_MARKER) :] if stripped.startswith(_MARKER) else None
            start = number + 1
    return sections


class _SectionImporter(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """
    Serves ``_PACKAGE`` and its submodules from this file's sections.
    """

    def __init__(self) -> None:
        self.sections = _read_sections()
        self.packages = {""} | {
            ".".join(key.split(".")[:depth])
            for key in self.sections
            for depth in range(1, key.count(".") + 1)
        }

    def find_spec(self, fullname, path=None, target=None):
        if fullname != _PACKAGE and not fullname.startswith(_PACKAGE + "."):
            return None
        rel = fullname[len(_PACKAGE) + 1 :]
        is_package = rel in self.packages
        if not is_package and rel not in self.sections:
            return None
        return importlib.util.spec_from_loader(fullname, self, is_package=is_package)

    def create_module(self, spec):
        return None

    def exec_module(self, module) -> None:
        rel = module.__name__[len(_PACKAGE) + 1 :]
        is_package = rel in self.packages
        key = f"{rel}.__init__" if is_package and rel else ("__init__" if is_package else rel)
        relpath = key.replace(".", "/") + ".py"
        module.__file__ = str(_resource_dir() / relpath)
        code = compile(
            self.sections.get(key, ""),
            __file__,
            "exec",
            flags=__future__.annotations.compiler_flag,
            dont_inherit=True,
        )
        exec(code, module.__dict__)  # noqa: S102


if not any(
    isinstance(finder, _SectionImporter) and getattr(finder, "package", None) == _PACKAGE
    for finder in sys.meta_path
):
    _importer = _SectionImporter()
    _importer.package = _PACKAGE
    sys.meta_path.insert(0, _importer)


def implementation():
    """
    The variant package, imported from this file's sections.
    """
    return importlib.import_module(_PACKAGE)


def build_fast(checkpoint: str, device: str):
    """
    The variant's predictor for ``checkpoint`` on ``device``.
    """
    return implementation().build_fast(checkpoint, device)
'''


def collect(
    variant_dir: Path,
) -> tuple[dict[str, str], dict[str, str], dict[str, bytes]]:
    modules, resources, binary = {}, {}, {}
    for path in sorted(variant_dir.rglob("*")):
        if not path.is_file() or path.suffix in SKIP_SUFFIXES:
            continue
        if SKIP_DIRS & set(path.relative_to(variant_dir).parts):
            continue
        rel = path.relative_to(variant_dir).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            binary[rel] = path.read_bytes()
            continue
        if path.suffix == ".py":
            modules[rel[: -len(".py")].replace("/", ".")] = text
        else:
            resources[rel] = text
    return modules, resources, binary


def renamed(text: str) -> str:
    for old, new in RENAMES:
        text = text.replace(old, new)
    return text


def section(name: str, text: str) -> str:
    text = renamed(text)
    out = [f"{INDENT}{MARKER}{name}\n"]
    for line in text.splitlines(keepends=True):
        code = "\n" if FUTURE.match(line) else line
        out.append(INDENT + code if code.strip() else "\n")
    if not out[-1].endswith("\n"):
        out[-1] += "\n"
    return "".join(out)


def resource_literal(rel: str, text: str) -> str:
    lines = text.splitlines(keepends=True) or [""]
    body = "\n".join(f"        {line!r}" for line in lines)
    return f"    {rel!r}: (\n{body}\n    ),\n"


def binary_literal(rel: str, data: bytes) -> str:
    encoded = base64.b64encode(data).decode()
    chunks = [encoded[i : i + 76] for i in range(0, len(encoded), 76)]
    body = "\n".join(f"        {chunk!r}" for chunk in chunks)
    return f"    {rel!r}: (\n{body}\n    ),\n"


def flatten(src_root: Path, variant: str) -> str:
    modules, resources, binary = collect(src_root / variant)
    digest = hashlib.sha256()
    for name, text in sorted({**modules, **resources}.items()):
        digest.update(f"{name}\0{text}\0".encode())
    for name, data in sorted(binary.items()):
        digest.update(f"{name}\0".encode() + data + b"\0")
    licence = (
        "\nThe sections marked ``SPDX-License-Identifier: Apache-2.0`` adapt code from\n"
        "QuACK and are licensed under the Apache License, Version 2.0\n"
        "(licenses/LICENSE.quack), not the MIT license; their headers keep the\n"
        "upstream copyright notices and list Meta's changes, and the THIRD_PARTY.md\n"
        "resource below records their provenance.\n"
        if "THIRD_PARTY.md" in resources
        else ""
    )
    header = f'''"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
{licence}
UMA Nitro, {variant}: generated by packages/fairchem-core/src/fairchem/core/scripts/flatten_uma_nitro.py
(content sha256 {digest.hexdigest()[:16]}). This file is the source of record:
to change it, extract its package with ``flatten_uma_nitro.py --extract``, edit
the package, and flatten it again. Do not edit or reformat this file by hand.

Each module of the variant is kept as code in its own section below, between
``{MARKER.strip()}`` markers, and executed as its own module under a private
package name by the loader at the top. The CUDA sources and JSON plans the
modules read are embedded in ``_RESOURCES``. See
UMA_NITRO_LICENSE_PROVENANCE.md for provenance and licenses.
"""

from __future__ import annotations

import __future__
import atexit
import base64
import hashlib
import importlib
import importlib.abc
import importlib.util
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

_VARIANT = {variant!r}
_INDENT = {INDENT!r}
_MARKER = {MARKER!r}
_END_MARKER = {END_MARKER!r}
_RESOURCES = {{
'''
    parts = [header]
    parts += [resource_literal(rel, text) for rel, text in sorted(resources.items())]
    parts.append("}\n_BINARY_RESOURCES = {\n")
    parts += [binary_literal(rel, data) for rel, data in sorted(binary.items())]
    parts.append("}\n")
    parts.append(LOADER)
    parts.append("\n\nif TYPE_CHECKING:  # the sections run through _SectionImporter\n")
    for name in sorted(modules):
        parts.append(section(name, modules[name]))
    parts.append(f"{INDENT}{END_MARKER}\n")
    output = "".join(parts)
    banned = sorted({match.group(0) for match in BANNED.finditer(output)})
    if banned:
        raise SystemExit(
            f"{variant}: the output names {banned}; remove them from the package"
        )
    return output


def extract(generated: Path, out: Path) -> None:
    """
    Write a generated file's modules and resources back out as its package.
    """
    source = generated.read_text(encoding="utf-8")
    values = {}
    for node in ast.parse(source).body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id
            in {"_RESOURCES", "_BINARY_RESOURCES", "_INDENT", "_MARKER", "_END_MARKER"}
        ):
            values[node.targets[0].id] = ast.literal_eval(node.value)
    indent, marker = values["_INDENT"], values["_MARKER"]
    end_marker = values["_END_MARKER"]
    lines = source.splitlines(keepends=True)
    files, name, start = {}, None, 0
    for number, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(marker) or stripped == end_marker:
            if name is not None:
                files[name.replace(".", "/") + ".py"] = "".join(
                    text[len(indent) :] if text.startswith(indent) else text
                    for text in lines[start:number]
                )
            name = stripped[len(marker) :] if stripped.startswith(marker) else None
            start = number + 1
    files.update(values["_RESOURCES"])
    for rel, text in files.items():
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    for rel, encoded in values["_BINARY_RESOURCES"].items():
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(encoded))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument(
        "--extract",
        nargs=2,
        metavar=("GENERATED", "OUT_DIR"),
        type=Path,
        help="write GENERATED's package to OUT_DIR instead of flattening",
    )
    parser.add_argument("src_root", type=Path, nargs="?")
    parser.add_argument("variant", nargs="?")
    parser.add_argument("out", type=Path, nargs="?")
    args = parser.parse_args()
    if args.extract:
        extract(*args.extract)
        return
    if not (args.src_root and args.variant and args.out):
        parser.error("flattening needs SRC_ROOT VARIANT OUT")
    args.out.write_text(flatten(args.src_root, args.variant), encoding="utf-8")


if __name__ == "__main__":
    main()
