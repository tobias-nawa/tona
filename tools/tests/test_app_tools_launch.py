# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The drafter arguments of `just test-app-tools` come from the model catalog, without a GPU."""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench" / "agent"))

import app_tools_launch as launch  # noqa: E402

CATALOG = {
    "m": {"kind": "model", "mtp": "m-mtp", "files": [{"path": "m.gguf"}]},
    "m-mtp": {"kind": "drafter", "files": [{"path": "mtp-m.gguf"}]},
    "d": {"kind": "model", "dflash": "d-flash", "files": [{"path": "d.gguf"}]},
    "d-flash": {"kind": "drafter", "files": [{"path": "flash-d.gguf"}]},
    "n": {"kind": "model", "files": [{"path": "n.gguf"}]},
}


def baseline(**entry: str) -> dict:
    return {"models": {"x": entry}}


def test_mtp_file_comes_from_the_catalog() -> None:
    args = launch.drafter_args(baseline(catalog="m", drafter="mtp"), CATALOG, "x", Path("w"))
    assert args == ["--mtp", "w/m/mtp-m.gguf"]


def test_dflash_file_comes_from_the_catalog() -> None:
    args = launch.drafter_args(baseline(catalog="d", drafter="dflash"), CATALOG, "x", Path("w"))
    assert args == ["--dflash", "w/d/flash-d.gguf"]


def test_a_model_without_drafter_gets_no_arguments() -> None:
    assert launch.drafter_args(baseline(catalog="n"), CATALOG, "x", Path("w")) == []


@pytest.mark.parametrize(
    "entry",
    [
        {"catalog": "n", "drafter": "mtp"},  # the catalog offers no such drafter
        {"catalog": "zzz", "drafter": "mtp"},  # not in the catalog
        {"catalog": "m", "drafter": "eagle"},  # not a kind
    ],
)
def test_a_drafter_the_catalog_cannot_name_is_an_error(entry: dict) -> None:
    with pytest.raises(ValueError):
        launch.drafter_args(baseline(**entry), CATALOG, "x", Path("w"))


def test_unknown_model_is_an_error() -> None:
    with pytest.raises(ValueError):
        launch.drafter_args(baseline(), CATALOG, "other", Path("w"))


def test_every_drafter_of_the_real_baseline_resolves_in_the_real_catalog() -> None:
    base = json.loads((ROOT / "bench/agent/app_tools_baseline.json").read_text())
    catalog = tomllib.loads((ROOT / "toolchain/models.toml").read_text())
    for name, entry in base["models"].items():
        args = launch.drafter_args(base, catalog, name, Path("work/models"))
        assert bool(args) == ("drafter" in entry)
        assert "server_args" not in entry
    assert launch.drafter_args(base, catalog, "qwen4-35b-a3b", Path("work/models")) == [
        "--mtp",
        "work/models/qwen4-35b-a3b/mtp-Qwen4-35B-A3B-Q8_0.gguf",
    ]
