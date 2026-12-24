# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Every tested model against the weight type list of each GPU backend that registers its architecture.

The lists live in C++ of three backends that no single build compiles (HIP needs ROCm, CUDA needs nvcc, Metal needs a
Mac), so this test reads their sources. Each reader checks that it found what it expects, so a changed layout fails
here instead of passing with an empty list. The tensor types of the models are in toolchain/model_tensor_types.json.
"""

import json
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BACKENDS = ROOT / "engine" / "backends"


def norm(arch: str) -> str:
    """qwen4exp, Qwen4Exp and qwen4_exp name one architecture; nemotron_h_moe is NemotronHMoe."""
    return arch.replace("_", "").lower()


def numbers(text: str) -> set[int]:
    return {int(n) for n in re.findall(r"\b\d+\b", text)}


def archs_of(register_text: str) -> list[tuple[str, str]]:
    """(architecture, expression of its type list) of every `{ArchId::X, <types>, Tier}` entry."""
    found = re.findall(r"\{ArchId::(\w+),\s*([^,]+?(?:\([^)]*\))?),\s*(?:reg::)?Tier::\w+\}", register_text)
    return [(norm(a), expr.strip()) for a, expr in found]


def hip() -> dict[str, set[int]]:
    text = (BACKENDS / "hip" / "register.cpp").read_text()
    lists = {
        name: numbers(body) for name, body in re.findall(r"QuantSet (\w+_types)\(\) \{ return \{([^}]*)\}; \}", text)
    }
    out = {a: lists[expr.removesuffix("()")] for a, expr in archs_of(text)}
    assert len(out) >= 7, "HIP: expected the seven launch architectures"
    return out


def cuda() -> dict[str, set[int]]:
    plan = (BACKENDS / "cuda" / "plan.h").read_text()
    body = re.search(r"supported_weight_types\(\) \{(.*?)\n\}", plan, re.S).group(1)
    types = numbers(re.search(r"return \{([^}]*)\};", body).group(1))
    assert len(types) >= 15
    register = (BACKENDS / "cuda" / "register.cpp").read_text()
    out = {a: types for a, _ in archs_of(register.replace("QuantSet(weight_types())", "types"))}
    assert len(out) >= 7, "CUDA: expected the seven launch architectures"
    return out


def metal() -> dict[str, set[int]]:
    weights = (BACKENDS / "metal" / "weights.mm").read_text()
    table = re.search(r"kernel_types\(\) \{.*?names = \{(.*?)\};", weights, re.S).group(1)
    types = {int(n) for n in re.findall(r"\{(\d+),\s*\"", table)}
    assert len(types) >= 15
    register = (BACKENDS / "metal" / "register.mm").read_text()
    out = {a: types for a, _ in archs_of(register.replace("types()", "types"))}
    assert len(out) >= 7, "Metal: expected the seven launch architectures"
    return out


def tables() -> dict[str, dict]:
    return json.loads((ROOT / "toolchain" / "model_tensor_types.json").read_text())


def pinned() -> dict[str, dict]:
    return tomllib.loads((ROOT / "toolchain" / "models.toml").read_text())


def rows() -> list[tuple[str, str, set[int]]]:
    """Tested models with a recorded tensor directory: (id, architecture, types)."""
    models, toml = tables()["models"], pinned()
    return [(k, norm(v["arch"]), set(v["types"])) for k, v in models.items() if toml[k].get("tested") is True]


def test_every_pinned_model_has_a_row_or_a_reason():
    t, toml = tables(), pinned()
    declared = set(t["models"]) | set(t["unread"]) | set(t["cpu_only"])
    models = {k for k, v in toml.items() if isinstance(v, dict) and v.get("kind") == "model" and "mmproj" not in k}
    assert models - declared == set(), "pin a model: add its tensor types to toolchain/model_tensor_types.json"
    assert declared - models == set(), "a row names a model that is not pinned"
    assert len(set(t["models"]) & set(t["unread"]) & set(t["cpu_only"])) == 0


def test_every_offered_gpu_model_is_checked():
    offer = json.loads((ROOT / "data" / "modeldb" / "offer.json").read_text())
    t = tables()
    checked = {k for k, _, _ in rows()}
    for model_id in offer["models"]:
        if model_id in t["cpu_only"] or model_id in t["unread"]:
            continue
        assert model_id in checked, f"{model_id} is offered but not a tested row of model_tensor_types.json"


def test_modeldb_runs_records_are_offered():
    offer = json.loads((ROOT / "data" / "modeldb" / "offer.json").read_text())
    offered = {m.get("modeldb") for m in offer["models"].values()}
    for path in sorted((ROOT / "data" / "modeldb" / "models").glob("*.json")):
        record = json.loads(path.read_text())
        if record["engine_support"]["tona"] == "runs":
            assert record["id"] in offered, f"{path.name} says tona runs it but the offer does not carry it"


def test_row_architecture_matches_modeldb():
    offer = json.loads((ROOT / "data" / "modeldb" / "offer.json").read_text())
    for model_id, arch, _ in rows():
        record_id = offer["models"].get(model_id, {}).get("modeldb")
        if not record_id:
            continue
        record = json.loads((ROOT / "data" / "modeldb" / "models" / f"{record_id}.json").read_text())
        gguf_arch = record["architecture"].get("gguf_arch")
        if gguf_arch:
            assert norm(gguf_arch) == arch, f"{model_id}: modeldb says {gguf_arch}, the file says {arch}"


@pytest.mark.parametrize("backend", [hip, cuda, metal], ids=lambda f: f.__name__)
def test_weight_types_cover_every_tested_model(backend):
    lists = backend()
    for model_id, arch, types in rows():
        if arch not in lists:
            continue  # the backend does not register this architecture
        missing = sorted(types - lists[arch])
        assert not missing, (
            f"{backend.__name__}: {model_id} ({arch}) has ggml types {missing} that no kernel list names"
        )


def test_readers_agree_with_the_known_lists():
    assert hip()["qwen4exp"] >= {0, 20, 1019}
    assert 1019 not in cuda()["qwen4exp"]
    assert metal()["qwen4exp"] >= {40, 42, 1019}
