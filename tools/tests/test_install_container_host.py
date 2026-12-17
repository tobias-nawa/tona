# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The host side of scripts/test-install-container.sh without a container: key, catalog, release server, the
hardware comparison of two setup runs and the chat wait. The container run is `scripts/test-install-container.sh`."""

import json
import urllib.request
from pathlib import Path

import pytest
from conftest import load_script

host = load_script("scripts/install_container_host.py")


def test_the_key_is_kept_so_a_later_release_is_still_trusted(tmp_path: Path) -> None:
    first = host.load_key(tmp_path)
    again = host.load_key(tmp_path)
    assert first.public_line == again.public_line
    assert (tmp_path / "key.json").stat().st_mode & 0o777 == 0o600


def test_prep_writes_the_catalog_and_prints_the_public_key(tmp_path: Path, monkeypatch, capsys) -> None:
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    monkeypatch.setattr(host, "model_file", lambda work: model)
    seen = []
    monkeypatch.setattr(host.e2e_cpu, "write_catalog", lambda work, m: seen.append((work, m)))
    host.prep(tmp_path / "w")
    assert seen == [(tmp_path / "w", model)]
    assert capsys.readouterr().out.strip() == host.load_key(tmp_path / "w").public_line


class Stop(Exception):
    pass


def test_serve_publishes_release_and_model_then_stops_the_server(tmp_path: Path, monkeypatch) -> None:
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    monkeypatch.setattr(host, "model_file", lambda work: model)
    monkeypatch.setattr(host.e2e_cpu, "make_release", lambda web, build, key: (web / "rel").mkdir(parents=True))

    class Server:
        stopped = False

        def shutdown(self) -> None:
            Server.stopped = True

    monkeypatch.setattr(host.e2e_cpu, "serve", lambda web: (Server(), 4321))

    def sleep(_: float) -> None:
        raise Stop

    monkeypatch.setattr(host.time, "sleep", sleep)
    with pytest.raises(Stop):
        host.serve(tmp_path, tmp_path / "build")
    hub = tmp_path / "web" / "hub" / "e2e" / host.e2e_cpu.MODEL_ID / "resolve" / host.e2e_cpu.REVISION
    assert (hub / host.e2e_cpu.MODEL_FILE).read_bytes() == b"GGUF"
    assert (tmp_path / "web.port").read_text() == "4321"
    assert Server.stopped


def write_run(tmp_path: Path, name: str, disk: int, gpu: str, ram: str) -> tuple[str, str]:
    data = {
        "hardware": {"cpu": "x", "disk_free_bytes": disk, "gpu": gpu},
        "models": [{"role": "coding", "id": "a"}],
        "drafter": None,
        "room": 1,
    }
    js = tmp_path / f"{name}.json"
    js.write_text(json.dumps(data))
    txt = tmp_path / f"{name}.txt"
    txt.write_text(f"CPU: x\nRAM: {ram}\nGPU: {gpu}\nOther: ignored\n")
    return str(js), str(txt)


def test_diff_ignores_free_disk_and_free_ram(tmp_path: Path, capsys) -> None:
    a = write_run(tmp_path, "host", 1, "card", "64 GB (40 GB free)")
    b = write_run(tmp_path, "box", 2, "card", "64 GB (12 GB free)")
    assert host.diff(a[0], b[0], a[1], b[1]) == 0
    assert "DIFF" not in capsys.readouterr().out


def test_diff_reports_a_gpu_the_container_does_not_see(tmp_path: Path, capsys) -> None:
    a = write_run(tmp_path, "host", 1, "card", "64 GB")
    b = write_run(tmp_path, "box", 1, "none", "64 GB")
    assert host.main_args(["diff", a[0], b[0], a[1], b[1]]) == 1
    out = capsys.readouterr().out
    assert "DIFF  detected" in out
    assert "DIFF  hardware" in out


def test_chat_gives_up_with_the_port_when_the_server_never_gets_ready(monkeypatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError("refused")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(host.time, "sleep", lambda _: None)
    with pytest.raises(SystemExit, match="port 9 was not ready after 0 s"):
        host.chat(9, 0)


def test_chat_waits_for_ready_then_sends_one_request(monkeypatch) -> None:
    answers = iter([{"ready": False}, {"ready": True}])

    class Reply:
        def __enter__(self) -> "Reply":
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def read(self) -> bytes:
            return json.dumps(next(answers)).encode()

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Reply())
    monkeypatch.setattr(host.time, "sleep", lambda _: None)
    sent = []
    monkeypatch.setattr(host.e2e_cpu, "chat", sent.append)
    assert host.main_args(["chat", "--port", "7", "--seconds", "5"]) == 0
    assert sent == [7]


def test_main_runs_prep_and_serve_with_absolute_paths(tmp_path: Path, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(host, "prep", lambda d: calls.append(("prep", d)))
    monkeypatch.setattr(host, "serve", lambda d, b: calls.append(("serve", d, b)))
    monkeypatch.chdir(tmp_path)
    assert host.main_args(["prep", "--dir", "w"]) == 0
    assert host.main_args(["serve", "--dir", "w", "--build", "b"]) == 0
    assert calls == [("prep", tmp_path / "w"), ("serve", tmp_path / "w", tmp_path / "b")]
