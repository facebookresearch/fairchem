"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import shutil
import tarfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import urlopen

SUPPLEMENT_S3_URI = (
    "s3://dl.fbaipublicfiles.com/opencatalystproject/data/enzyme_catalysis/"
    "enzyme-simulation-supplement-v1.tar.gz"
)
SUPPLEMENT_URL = "https://" + SUPPLEMENT_S3_URI.removeprefix("s3://")


class SupplementArchive:
    """
    Read manifest-verified members from an open supplementary TAR.
    """

    def __init__(self, archive: tarfile.TarFile) -> None:
        self._archive = archive
        self._members: dict[str, tarfile.TarInfo] = {}
        for member in archive:
            name = member.name
            path = PurePosixPath(name)
            if (
                not member.isfile()
                or not path.parts
                or path.is_absolute()
                or ".." in path.parts
                or path.as_posix() != name
                or name in self._members
            ):
                raise ValueError(f"Invalid supplement TAR member: {name!r}")
            self._members[name] = member
        try:
            manifest = json.loads(self._read("manifest.json"))
        except (KeyError, ValueError) as exc:
            raise ValueError("Invalid or missing supplement manifest.json") from exc
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != 1
            or not isinstance(manifest.get("files"), list)
        ):
            raise ValueError("Unsupported supplement manifest schema")
        self._hashes: dict[str, str] = {}
        for entry in manifest["files"]:
            if not isinstance(entry, dict):
                raise ValueError("Invalid supplement manifest entry")
            name, size, digest = (entry.get(k) for k in ("output", "bytes", "sha256"))
            if (
                not isinstance(name, str)
                or name == "manifest.json"
                or name in self._hashes
                or name not in self._members
                or type(size) is not int
                or size != self._members[name].size
                or not isinstance(digest, str)
                or not re.fullmatch(r"[0-9a-f]{64}", digest)
            ):
                raise ValueError(f"Invalid supplement manifest entry: {name!r}")
            self._hashes[name] = digest
        if self._hashes.keys() != self._members.keys() - {"manifest.json"}:
            raise ValueError("Supplement manifest and TAR members differ")

    def names(self) -> tuple[str, ...]:
        """
        List manifest-indexed paths relative to the archive root.
        """
        return tuple(sorted(self._hashes))

    def read_bytes(self, name: str) -> bytes:
        """
        Read a single archive-relative member and verify its SHA-256.
        """
        expected = self._hashes[name]
        data = self._read(name)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Supplement checksum mismatch: {name!r}")
        return data

    def _read(self, name: str) -> bytes:
        with self._archive.extractfile(self._members[name]) as member:
            return member.read()


@contextmanager
def open_supplement(archive_path: str | Path | None = None):
    """
    Open the published gzip-compressed TAR or a local TAR or TAR.GZ.

    With no local path, downloads the S3-backed HTTPS object once. Gzip input
    is decompressed once to a temporary TAR for random access. Temporary files
    are removed when the context exits. No members are extracted and run-sim
    does not use this helper to download inputs.
    """
    if archive_path is not None:
        with Path(archive_path).open("rb") as source:
            compressed = source.read(2) == b"\x1f\x8b"
            source.seek(0)
            if not compressed:
                with tarfile.open(fileobj=source, mode="r:") as archive:
                    yield SupplementArchive(archive)
                return

            with TemporaryDirectory(prefix="fairchem-enzyme-tar-") as directory:
                dest = Path(directory) / "supplement.tar"
                with gzip.GzipFile(fileobj=source) as stream, dest.open("wb") as out:
                    shutil.copyfileobj(stream, out, length=1024 * 1024)
                with tarfile.open(dest, "r:") as archive:
                    yield SupplementArchive(archive)
        return

    with TemporaryDirectory(prefix="fairchem-enzyme-supplement-") as directory:
        dest = Path(directory) / "supplement.tar.gz"
        try:
            response = urlopen(SUPPLEMENT_URL, timeout=60)
        except HTTPError as exc:
            if exc.code == 404:
                raise FileNotFoundError(
                    f"The enzyme supplement is not available at {SUPPLEMENT_URL}; "
                    "check publication status or pass a local archive path."
                ) from exc
            raise
        with response, dest.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        with open_supplement(dest) as supplement:
            yield supplement
