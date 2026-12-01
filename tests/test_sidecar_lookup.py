"""``siblings.find_sidecar``: a sidecar found by scenario name.

Regression, 2026-12-01: the sidecars moved into ``linux/`` and ``windows/`` (scenarios#60) and
the lookups still read ``scenarios/<name>.yaml``, so the release gate, ``record-replay`` and
``label-cases`` found none and the workspace's contract suites went red.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from synthaea_ml.siblings import find_sidecar


def _write(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    sidecar = directory / f"{name}.yaml"
    sidecar.write_text(f"name: {name}\n", encoding="utf-8")
    return sidecar


@pytest.mark.parametrize("platform", ["linux", "windows"])
def test_a_sidecar_in_a_platform_folder_is_found_by_name(tmp_path: Path, platform: str) -> None:
    sidecar = _write(tmp_path / platform, "beacon")
    assert find_sidecar(tmp_path, "beacon") == sidecar


def test_a_sidecar_directly_in_the_directory_is_found(tmp_path: Path) -> None:
    sidecar = _write(tmp_path, "beacon")
    assert find_sidecar(tmp_path, "beacon") == sidecar


def test_a_missing_sidecar_names_the_path_in_the_directory(tmp_path: Path) -> None:
    _write(tmp_path / "linux", "argv")
    assert find_sidecar(tmp_path, "beacon") == tmp_path / "beacon.yaml"


def test_a_missing_directory_names_the_path_in_it(tmp_path: Path) -> None:
    absent = tmp_path / "scenarios"
    assert find_sidecar(absent, "beacon") == absent / "beacon.yaml"


def test_a_name_held_by_two_folders_is_refused(tmp_path: Path) -> None:
    _write(tmp_path / "linux", "beacon")
    _write(tmp_path / "windows", "beacon")
    with pytest.raises(ValueError, match="more than one sidecar"):
        find_sidecar(tmp_path, "beacon")
