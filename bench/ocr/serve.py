# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""A tona-server of its own for the page-reading run, on a free port, and the POST /v1/ocr call.

The server is started with a scratch models directory that links the two files of the model under the names the
engine looks for, so any quantization of the text model can be tested without installing it.
"""

import base64
import contextlib
import json
import os
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL_ID = "mineru-2.5-pro"  # folder name of the model in the models directory (engine/server/ocr/ocr_service.h)
TEXT_NAME = "MinerU2.5-Pro-2605-1.2B.Q8_0.gguf"  # the file names the engine looks for, whatever the quantization
PROJECTOR_NAME = "MinerU2.5-Pro-2605-1.2B.mmproj-f16.gguf"
NEVER_PORTS = {8662, 8667, 8668, 8080}  # ports of the real server and of other sessions
DEFAULT_QUANT = "Q8_0"  # what the offer installs; a folder with several text files is read with this one
REPO = Path(__file__).resolve().parents[2]
READY_WAIT_S = 600  # the limit of every wait in the project


def free_port():
    while True:
        with contextlib.closing(socket.socket()) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        if port not in NEVER_PORTS:
            return port


def in_repo(path):
    """A path as given when it exists from here, else below the repository (the run starts from any directory)."""
    p = Path(path)
    return p.resolve() if p.is_absolute() or p.exists() else (REPO / p).resolve()


def pick_quant(texts, quant):
    """The one text file of a quantization (`<name>.Q8_0.gguf`), compared without case."""
    return [p for p in texts if p.name.lower().endswith(f".{quant.lower()}.gguf")]


def list_model_files(model):
    """(folder, text files, projectors) of a model directory or of the folder of a model file."""
    if model is None:
        return None, [], []
    if model.is_dir():
        found = sorted(model.glob("*.gguf"))
        projectors = [p for p in found if "mmproj" in p.name.lower()]
        return model, [p for p in found if p not in projectors], projectors
    return model.parent, [model], sorted(model.parent.glob("*mmproj*.gguf"))


def find_model_files(model, text_file, quant=None):
    """(text gguf, projector gguf) from a model directory or file, and an optional text file that overrides the text.

    A folder with several text files is read with `quant` (default: the quantization the offer installs)."""
    folder, texts, projectors = list_model_files(in_repo(model) if model else None)
    if text_file:
        texts = [in_repo(text_file)]
        folder = folder or texts[0].parent
        projectors = projectors or sorted(texts[0].parent.glob("*mmproj*.gguf"))
    elif quant or len(texts) > 1:
        wanted = quant or DEFAULT_QUANT
        texts = pick_quant(texts, wanted)
        if len(texts) != 1:
            raise SystemExit(f"need exactly one text model file for {wanted}, found {len(texts)} in {folder}")
    if len(texts) != 1:
        raise SystemExit(f"need exactly one text model file, found {len(texts)}: pass --quant or --text-file")
    if len(projectors) != 1:
        raise SystemExit(f"need exactly one *mmproj*.gguf next to the model, found {len(projectors)} in {folder}")
    return texts[0], projectors[0]


def link_models(work_dir, text, projector):
    """The two files under the names the engine looks for. Hard links: the engine refuses a link that leaves the
    models folder, so a symlink would hide the model; another file system gets a copy."""
    folder = Path(work_dir) / "models" / MODEL_ID
    folder.mkdir(parents=True, exist_ok=True)
    for name, target in ((TEXT_NAME, text), (PROJECTOR_NAME, projector)):
        link = folder / name
        if link.is_symlink() or link.exists():
            link.unlink()
        try:
            os.link(target, link)
        except OSError:
            shutil.copy2(target, link)
    return folder.parent


def wait_ready(base, proc):
    end = time.monotonic() + READY_WAIT_S
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise SystemExit(f"tona-server ended with code {proc.returncode} before it answered; see its log")
        try:
            with urllib.request.urlopen(base + "/status", timeout=2):
                return
        except (urllib.error.URLError, OSError):
            time.sleep(1)
    raise SystemExit(f"tona-server did not answer within {READY_WAIT_S} s")


@contextlib.contextmanager
def started_server(server_bin, models_dir, log_path):
    """Runs tona-server on a free port; stops exactly the process it started."""
    port = free_port()
    log = open(log_path, "wb")  # noqa: SIM115 closed in the finally below, after the server is gone
    proc = subprocess.Popen(
        [str(server_bin), "--models-dir", str(models_dir), "--host", "127.0.0.1", "--port", str(port)],
        stdout=log,
        stderr=subprocess.STDOUT,
        env=dict(os.environ),
    )
    base = f"http://127.0.0.1:{port}"
    try:
        wait_ready(base, proc)
        yield base
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()


def post_page(base, png, language, timeout):
    """One page to POST /v1/ocr. Returns (status, answer object or None, error message)."""
    body = json.dumps(
        {"image": "data:image/png;base64," + base64.b64encode(png).decode(), "page": 1, "language": language}
    ).encode()
    req = urllib.request.Request(base + "/v1/ocr", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read()), ""
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        e.close()
        with contextlib.suppress(ValueError, KeyError, TypeError):
            raw = json.loads(raw)["error"]["message"]
        return e.code, None, str(raw)
    except (urllib.error.URLError, OSError, ValueError) as e:
        return 0, None, str(e)
