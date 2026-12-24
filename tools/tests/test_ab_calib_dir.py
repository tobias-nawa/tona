# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""scripts/ab_server.py: every server start of a measurement gets a calibration folder of its own, so that the memory
an earlier load measured (core/memory/start_outside.h) never reaches a timed run or the user's data folder."""

from pathlib import Path

import ab_server


def env_of(tmp_path, **base):
    (tmp_path / "work/tmp").mkdir(parents=True)
    cfg = ab_server.ServerConfig(tmp_path, "m.gguf", "", 0, base_env=base)
    return ab_server.child_env(cfg, ab_server.Arm("A", "a"))


def test_every_start_has_its_own_empty_folder(tmp_path):
    (tmp_path / "work/tmp").mkdir(parents=True)
    cfg = ab_server.ServerConfig(tmp_path, "m.gguf", "", 0)
    arm = ab_server.Arm("A", "a")
    first, second = (ab_server.child_env(cfg, arm)["TONA_START_CALIB_DIR"] for _ in range(2))
    assert first != second
    assert all(Path(d).is_dir() and not any(Path(d).iterdir()) for d in (first, second))


def test_the_caller_shell_cannot_set_it(tmp_path, monkeypatch):
    monkeypatch.setenv("TONA_START_CALIB_DIR", "/home/someone/data")
    assert env_of(tmp_path)["TONA_START_CALIB_DIR"] != "/home/someone/data"


def test_a_config_can_name_the_folder(tmp_path):
    assert env_of(tmp_path, TONA_START_CALIB_DIR="/x/y")["TONA_START_CALIB_DIR"] == "/x/y"
