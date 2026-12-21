"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from tempfile import TemporaryDirectory
from urllib.error import HTTPError

import pytest
from fairchem.applications.enzyme_catalysis.common import supplement

MEMBER = "1FME/starting_structures/reference_1fme.pdb"
DATA = b"END\n"


def _tar(path, *, digest=None, extra=None, mode="w"):
    digest = digest or hashlib.sha256(DATA).hexdigest()
    manifest = {
        "schema_version": 1,
        "files": [{"output": MEMBER, "bytes": len(DATA), "sha256": digest}],
    }
    with tarfile.open(path, mode, format=tarfile.USTAR_FORMAT) as archive:
        for name, data in (
            (MEMBER, DATA),
            ("manifest.json", json.dumps(manifest).encode()),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        if extra is not None:
            archive.addfile(tarfile.TarInfo(extra))
    return path


@pytest.mark.parametrize(("suffix", "mode"), [(".tar", "w"), (".tar.gz", "w:gz")])
def test_reads_local_member_without_extracting(tmp_path, suffix, mode):
    path = _tar(tmp_path / f"supplement{suffix}", mode=mode)
    with supplement.open_supplement(path) as archive:
        assert archive.names() == (MEMBER,)
        assert archive.read_bytes(MEMBER) == DATA
        with pytest.raises(KeyError):
            archive.read_bytes("1fme/starting_structures/reference_1fme.pdb")
    assert list(tmp_path.iterdir()) == [path]


def test_reads_one_https_object(tmp_path, monkeypatch):
    payload = _tar(tmp_path / "fixture.tar.gz", mode="w:gz").read_bytes()
    calls = []

    def download(url, *, timeout):
        calls.append((url, timeout))
        return io.BytesIO(payload)

    monkeypatch.setattr(supplement, "urlopen", download)
    monkeypatch.setattr(
        supplement,
        "TemporaryDirectory",
        lambda **kwargs: TemporaryDirectory(dir=tmp_path, **kwargs),
    )
    with supplement.open_supplement() as archive:
        assert archive.read_bytes(MEMBER) == DATA
        assert archive.read_bytes(MEMBER) == DATA
    assert calls == [(supplement.SUPPLEMENT_URL, 60)]
    assert (
        supplement.SUPPLEMENT_S3_URI.replace("s3://", "https://", 1)
        == supplement.SUPPLEMENT_URL
    )
    assert supplement.SUPPLEMENT_URL.endswith("enzyme-simulation-supplement-v1.tar.gz")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fixture.tar.gz"]


def test_checksum_mismatch(tmp_path):
    path = _tar(tmp_path / "supplement.tar", digest="0" * 64)
    with supplement.open_supplement(path) as archive, pytest.raises(
        ValueError, match="checksum mismatch"
    ):
        archive.read_bytes(MEMBER)


@pytest.mark.parametrize("extra", [MEMBER, "../outside", "unlisted"])
def test_rejects_ambiguous_or_unlisted_members(tmp_path, extra):
    path = _tar(tmp_path / "supplement.tar", extra=extra)
    with pytest.raises(ValueError, match="TAR member"), supplement.open_supplement(
        path
    ):
        pytest.fail("Archive should fail before yielding")


def test_unpublished_object_message(monkeypatch):
    def missing(url, *, timeout):
        raise HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(supplement, "urlopen", missing)
    with pytest.raises(
        FileNotFoundError, match="publication status"
    ), supplement.open_supplement():
        pytest.fail("Archive should fail before yielding")
