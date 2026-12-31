# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Model status: the standards every offered model meets, per platform (called by modeldb_sync.py, no hook of its own).

Data: data/modeldb/standards.json (platforms and standards) and data/modeldb/status/<model id>/<part>.json, where the
part is `shared` (model-wide work and the model's kind, MoE flag, features and platforms) or a platform id. One file per
part, so two contributors on one model never edit the same file. A cell is one of:
missing (a known gap, with the issue that holds it), unproven (the code has it, the proof is missing: the command or
test of the standard's `verify` would prove it), unknown (nothing known; also the state of a cell without an entry),
in-work (with the issue or pull request), done (with evidence) or not-useful (with a reason).

Derived, never typed: standards with an `auto` name get their state from the repository (record, licence, catalog).

Blocks: a malformed cell, a typed cell for a derived standard, an unknown standard or platform, a model offered without
a `shared.json`, an offered model whose platform list misses the platform of an offer, and every applicable standard
of level `block` that is not done or not useful. Reports only: standards of level `report` that are not done, counted
apart by state.
A new standard starts at `report`; promoting it to `block` is one edit of standards.json once every model is done.
"""

import json
import lzma
import re
import struct
from pathlib import Path

from offer import offered_ids

STATES = ("missing", "unproven", "unknown", "in-work", "done", "not-useful")
CLOSED = ("done", "not-useful")
REF = re.compile(r"^#[0-9]+$")
MIN_REASON_WORDS = 3
KINDS = ("text", "documents", "speech", "embeddings")
FEATURES = ("drafter", "vision")
OFFER_TASK_KIND = {"coding": "text", "knowledge": "text", "documents": "documents", "transcription": "speech"}
STATUS_DIR = "data/modeldb/status"
AUTO = ("model-record", "licence", "catalog-pin", "mini-reference", "outside-reference")


def load_standards(root: Path) -> dict | None:
    path = root / "data/modeldb/standards.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def load_status(root: Path) -> tuple[dict[str, dict[str, dict]], list[str]]:
    """model id -> part -> file content, plus parse problems."""
    status: dict[str, dict[str, dict]] = {}
    problems: list[str] = []
    base = root / STATUS_DIR
    for path in sorted(base.glob("*/*.json")) if base.is_dir() else []:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as err:
            problems.append(f"{STATUS_DIR}/{path.parent.name}/{path.name}: invalid JSON ({err})")
            continue
        status.setdefault(path.parent.name, {})[path.stem] = data
    return status, problems


def applies(std: dict, shared: dict) -> bool:
    """Whether a standard applies to a model, from its kind, MoE flag and features."""
    if shared.get("kind") not in std.get("kinds", KINDS):
        return False
    if "moe" in std and bool(shared.get("moe")) != std["moe"]:
        return False
    return all(f in shared.get("features", []) for f in std.get("features", []))


REPO = Path(__file__).resolve().parents[2]
MINI = "data/mini-models"


_GGUF_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _gguf_arch(head: bytes) -> str | None:
    """Read general.architecture from a GGUF header prefix with key-name and bounds checks."""
    if len(head) < 24 or head[:4] != b"GGUF":
        return None
    kv_count = struct.unpack_from("<Q", head, 16)[0]
    pos = 24
    for _ in range(min(kv_count, 64)):
        if pos + 8 > len(head):
            return None
        klen = struct.unpack_from("<Q", head, pos)[0]
        pos += 8
        if klen > len(head) - pos or pos + klen + 4 > len(head):
            return None
        key = head[pos : pos + klen]
        pos += klen
        vtype = struct.unpack_from("<I", head, pos)[0]
        pos += 4
        if vtype == 8:
            if pos + 8 > len(head):
                return None
            vlen = struct.unpack_from("<Q", head, pos)[0]
            pos += 8
            if vlen > len(head) - pos:
                return None
            if key == b"general.architecture":
                return head[pos : pos + vlen].decode("utf-8", errors="replace")
            pos += vlen
        elif vtype in _GGUF_SCALAR_SIZES:
            step = _GGUF_SCALAR_SIZES[vtype]
            if pos + step > len(head):
                return None
            pos += step
        else:
            return None
    return None


def mini_archs(fixture: str, root: Path = REPO) -> set[str]:
    """GGUF architectures that have a mini model with values recorded in data/mini-models/expected/<fixture>."""
    path = root / MINI / "expected" / fixture
    if not path.is_file():
        return set()
    archs = set()
    for mini_id in json.loads(path.read_text(encoding="utf-8")).get("models", {}):
        header = root / MINI / f"{mini_id}.header.gguf.xz"
        if header.is_file():
            with lzma.open(header, "rb") as f:
                head = f.read(4096)
            arch = _gguf_arch(head)
            if arch:
                archs.add(arch)
    return archs


def derive(auto: str, model_id: str, offer: dict, catalog: dict, records: dict[str, dict], root: Path = REPO) -> bool:
    """State of a derived standard: true is done."""
    card = offer.get("models", {}).get(model_id, {})
    record = records.get(card.get("modeldb", ""))
    if auto == "model-record":
        return record is not None
    arch = (record or {}).get("architecture", {}).get("gguf_arch")
    if auto == "mini-reference":
        return arch in mini_archs("cpu.json", root)
    if auto == "outside-reference":
        return arch in mini_archs("llama.json", root)
    if auto == "licence":
        return bool(record and (record.get("license") or {}).get("verified") is True)
    entry = catalog.get(model_id)
    files = entry.get("files") if isinstance(entry, dict) else None
    return bool(files) and all(isinstance(f, dict) and f.get("sha256") for f in files)


def evidence_problems(where: str, cell: dict, root: Path) -> list[str]:
    evidence = cell.get("evidence")
    paths = [e for e in evidence if isinstance(e, str) and not REF.match(e)] if isinstance(evidence, list) else []
    if not paths:
        return [f"{where}: done needs evidence: the path of a test, a measurement file or a golden of the repository"]
    return [
        f"{where}: evidence {p!r} is no file of the repository"
        for p in paths
        if p.startswith("/") or ".." in p.split("/") or not (root / p).exists()
    ]


def cell_problems(where: str, cell: object, root: Path) -> list[str]:
    """The rules of one cell; the state decides what it must carry."""
    if not isinstance(cell, dict) or cell.get("state") not in STATES:
        return [f"{where}: needs a state of {', '.join(STATES)}"]
    state, ref = cell["state"], cell.get("ref")
    if ref is not None and not (isinstance(ref, str) and REF.match(ref)):
        return [f"{where}: ref {ref!r} must be an issue or pull request number like #123"]
    if state in ("in-work", "missing") and ref is None:
        return [f"{where}: {state} needs the ref of the issue or pull request that holds it"]
    if state == "not-useful" and len(str(cell.get("reason", "")).split()) < MIN_REASON_WORDS:
        return [f"{where}: not-useful needs a reason of a full sentence"]
    return evidence_problems(where, cell, root) if state == "done" else []


def part_problems(root: Path, where: str, part: str, data: dict, std_data: dict, shared: dict) -> list[str]:
    """The cells of one status file against the standards."""
    stds = {s["id"]: s for s in std_data["standards"]}
    scope = "shared" if part == "shared" else "platform"
    problems: list[str] = []
    for sid, cell in sorted((data.get("cells") or {}).items()):
        std = stds.get(sid)
        if std is None or std["scope"] != scope:
            problems.append(f"{where}/{part}.json: {sid!r} is no {scope} standard")
        elif "auto" in std:
            problems.append(f"{where}/{part}.json: {sid!r} is derived, do not type it")
        elif not applies(std, shared):
            problems.append(f"{where}/{part}.json: {sid!r} does not apply to this model")
        else:
            problems += cell_problems(f"{where}/{part}.json {sid}", cell, root)
    return problems


def layout_problems(where: str, parts: dict[str, dict], std_data: dict) -> list[str]:
    """The shared file names a known kind, known platforms and features, and every platform has its file."""
    platform_ids = {p["id"] for p in std_data["platforms"]}
    shared = parts.get("shared", {})
    listed = shared.get("platforms", [])
    problems: list[str] = []
    if shared.get("kind") not in KINDS:
        problems.append(f"{where}/shared.json: kind must be one of {', '.join(KINDS)}")
    problems += [f"{where}/shared.json: unknown platform {p!r}" for p in listed if p not in platform_ids]
    problems += [f"{where}/shared.json: unknown feature {f!r}" for f in shared.get("features", []) if f not in FEATURES]
    problems += [f"{where}/{p}.json: missing, one file per platform of shared.json" for p in listed if p not in parts]
    problems += [
        f"{where}/{part}.json: {part} is not in the platforms of shared.json"
        for part in sorted(parts)
        if part != "shared" and part not in listed
    ]
    return problems


def model_problems(
    root: Path, model_id: str, parts: dict[str, dict], std_data: dict, derived: dict[str, bool]
) -> list[str]:
    """Every problem of one model's status files; derived is the state of each derived standard."""
    shared = parts.get("shared", {})
    where = f"{STATUS_DIR}/{model_id}"
    problems = layout_problems(where, parts, std_data)
    for part, data in sorted(parts.items()):
        problems += part_problems(root, where, part, data, std_data, shared)
    for std in std_data["standards"]:
        if std["level"] == "block" and applies(std, shared):
            for part in ["shared"] if std["scope"] == "shared" else shared.get("platforms", []):
                if state_of(std, parts.get(part, {}), derived) not in CLOSED:
                    problems.append(f"{where}/{part}.json: standard {std['id']!r} must be done or not-useful")
    return problems


def state_of(std: dict, part: dict, derived: dict[str, bool]) -> str:
    if "auto" in std:
        return "done" if derived[std["auto"]] else "missing"
    cell = (part.get("cells") or {}).get(std["id"])
    return cell.get("state", "unknown") if isinstance(cell, dict) else "unknown"


def platform_problems(model_id: str, shared: dict, offer: dict) -> list[str]:
    """A model offered for a Mac class runs on Metal or CPU; one offered for a PC class on a GPU platform or CPU."""
    wanted = {"mac": {"metal", "cpu"}, "pc": {"hip-linux", "hip-windows", "cuda-linux", "cuda-windows", "cpu"}}
    listed = set(shared.get("platforms", []))
    problems = []
    for item in offer.get("offers", []):
        if model_id in (item.get("recommended"), item.get("alternative")):
            family = item["hw_class"].split("-")[0]
            if family in wanted and not listed & wanted[family]:
                problems.append(
                    f"{STATUS_DIR}/{model_id}/shared.json: offered for {item['hw_class']} but no platform of that kind"
                )
    return sorted(set(problems))


def derived_states(
    model_id: str, offer: dict, catalog: dict, records: dict[str, dict], root: Path = REPO
) -> dict[str, bool]:
    return {a: derive(a, model_id, offer, catalog, records, root) for a in AUTO}


def check(root: Path, offer: dict, catalog: dict, records: dict[str, dict]) -> list[str]:
    """Blocking problems of all status data; a repository without standards.json has not adopted it yet."""
    std_data = load_standards(root)
    if std_data is None:
        return []
    status, problems = load_status(root)
    offered = offered_ids(offer)
    for model_id in sorted(set(status) | set(offered)):
        if model_id not in offer.get("models", {}):
            problems.append(f"{STATUS_DIR}/{model_id}: no card in offer.json")
        elif model_id not in status:
            problems.append(f"{STATUS_DIR}/{model_id}: an offered model needs shared.json and a file per platform")
        else:
            parts = status[model_id]
            derived = derived_states(model_id, offer, catalog, records, root)
            problems += model_problems(root, model_id, parts, std_data, derived)
            problems += platform_problems(model_id, parts.get("shared", {}), offer)
    return problems


def gap_lines(root: Path, model_id: str, offer: dict, catalog: dict, records: dict[str, dict]) -> list[str]:
    """One line per applicable point that is not closed (what the check only reports): model, part, standard, state."""
    std_data = load_standards(root)
    parts = load_status(root)[0].get(model_id)
    if std_data is None or parts is None:
        return []
    shared = parts.get("shared", {})
    derived = derived_states(model_id, offer, catalog, records, root)
    lines = []
    for std in std_data["standards"]:
        if not applies(std, shared):
            continue
        for part in ["shared"] if std["scope"] == "shared" else shared.get("platforms", []):
            state = state_of(std, parts.get(part, {}), derived)
            if state not in CLOSED:
                lines.append(f"{model_id} {part} {std['id']} {state}")
    return lines


def state_counts(lines: list[str]) -> dict[str, int]:
    """Number of not-closed points per state, from gap_lines."""
    found = [line.rsplit(" ", 1)[1] for line in lines]
    return {state: found.count(state) for state in STATES if state not in CLOSED}


def counts_text(counts: dict[str, int]) -> str:
    return ", ".join(f"{n} {state.replace('-', ' ')}" for state, n in counts.items())
