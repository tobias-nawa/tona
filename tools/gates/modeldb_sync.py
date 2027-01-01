# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""ModelDB sync gate: verify consistency across toolchain/models.toml, data/modeldb/models/*.json, and offer.json.

Usage: modeldb_sync.py [--root DIR]

Checks:
- every record in data/modeldb/models/*.json parses as JSON, matches its filename id, declares required fields, valid
  schema tasks, and a non-empty architecture.kind;
- every entry in toolchain/models.toml has valid kind, repo, 40-char hex revision (unless UNPUBLISHED), non-empty files
  with positive sizes and 64-char hex sha256 pins, valid drafter references, and no orphaned drafters;
- every modeldb file path cited in toolchain/models.toml exists and agrees with data/modeldb/offer.json;
- every model in offer.json exists in toolchain/models.toml as kind "model", is tested and published when listed, points
  to a modeldb record with compatible engine_support, verdict, architecture, task categories, and matching pinned
  variant revision;
- every modeldb record with engine_support.tona == "runs" is referenced by offer.json or toolchain/models.toml;
- the `hardware_fit` of every offered model names the quantization and the file size of the offered files, not those of
  an earlier or community file (tools/gates/modeldb_fit.py);
- the model status (tools/gates/model_status.py): every offered model has status files, every cell is well formed with
  evidence that exists, standards of level `block` are met, open points of level `report` are only counted, and
  docs/contribute/model-status.md is the generated overview.
"""

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

import model_status
import model_status_render
import modeldb_fit
from offer import offered_ids

HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
MODELDB_REF = re.compile(r"data/modeldb/models/([a-z0-9][a-z0-9._-]*)\.json")

REQUIRED_RECORD_KEYS = ("id", "name", "vendor", "tasks", "license", "architecture", "sources", "last_checked")
VALID_KINDS = ("model", "drafter", "mmproj")
INVALID_RUNNING_ARCHES = {"unknown", "none"}

OFFER_TO_MODELDB_TASKS = {
    "coding": {"coding"},
    "knowledge": {"general", "research"},
    "documents": {"documents", "vision"},
    "transcription": {"audio-transcription"},
}


def load_allowed_tasks(root: Path) -> set[str]:
    schema = json.loads((root / "data/modeldb/schema.json").read_text(encoding="utf-8"))
    return set(schema["properties"]["tasks"]["items"]["enum"])


def load_records(root: Path, allowed_tasks: set[str]) -> tuple[dict[str, dict], list[str]]:
    """Load every data/modeldb/models/*.json record and validate required fields and id alignment."""
    models_dir = root / "data/modeldb/models"
    records: dict[str, dict] = {}
    problems: list[str] = []
    if not models_dir.is_dir():
        return records, ["data/modeldb/models directory is missing"]
    for path in sorted(models_dir.glob("*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as err:
            problems.append(f"modeldb/{path.name}: invalid JSON ({err})")
            continue
        if not isinstance(rec, dict):
            problems.append(f"modeldb/{path.name}: top-level value must be a JSON object")
            continue
        records[path.stem] = rec
        problems.extend(check_record(path.stem, rec, allowed_tasks))
    return records, problems


def check_record(stem: str, rec: dict, allowed_tasks: set[str]) -> list[str]:
    problems: list[str] = []
    where = f"modeldb/{stem}.json"
    if rec.get("id") != stem:
        problems.append(f"{where}: id {rec.get('id')!r} does not match filename stem {stem!r}")
    for key in REQUIRED_RECORD_KEYS:
        if key not in rec:
            problems.append(f"{where}: missing required field {key!r}")
    tasks = rec.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        problems.append(f"{where}: tasks must be a non-empty list")
    else:
        for task in tasks:
            if task not in allowed_tasks:
                problems.append(f"{where}: unknown task {task!r}")
    arch = rec.get("architecture")
    if not isinstance(arch, dict) or not str(arch.get("kind", "")).strip():
        problems.append(f"{where}: architecture.kind must be a non-empty string")
    elif "gguf_arch" in arch and not str(arch["gguf_arch"]).strip():
        problems.append(f"{where}: architecture.gguf_arch must not be empty when set")
    return problems


def _check_target_name(where: str, item: dict, path: object, seen_names: set[str]) -> list[str]:
    save_as = item.get("save_as")
    if save_as is not None:
        if not isinstance(save_as, str) or not save_as.strip():
            return [f"{where}: save_as must be a non-empty string"]
        target = save_as
    elif isinstance(path, str) and path.strip():
        target = Path(path).name
    else:
        return []
    if target in seen_names:
        return [f"{where}: duplicate target filename {target!r}"]
    seen_names.add(target)
    return []


def check_catalog_file(model_id: str, idx: int, item: dict, seen_names: set[str]) -> list[str]:
    problems: list[str] = []
    where = f"models.toml/{model_id}/files[{idx}]"
    if not isinstance(item, dict):
        return [f"{where}: entry must be a table"]
    path = item.get("path", "")
    if not isinstance(path, str) or not path.strip():
        problems.append(f"{where}: path must be a non-empty string")
    size = item.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        problems.append(f"{where}: size must be a positive integer")
    sha = item.get("sha256", "")
    if not isinstance(sha, str) or not HEX64.match(sha):
        problems.append(f"{where}: sha256 {sha!r} must be 64 lowercase hex characters")
    file_repo = item.get("repo")
    if file_repo and file_repo != "UNPUBLISHED":
        file_rev = item.get("revision", "")
        if not isinstance(file_rev, str) or not HEX40.match(file_rev):
            problems.append(f"{where}: file revision {file_rev!r} must be a 40-char lowercase hex SHA")
    problems.extend(_check_target_name(where, item, path, seen_names))
    return problems


def _check_companion_refs(where: str, entry: dict, catalog: dict) -> list[str]:
    problems: list[str] = []
    for key, want_kind, label in (
        ("mtp", "drafter", "a drafter"),
        ("dflash", "drafter", "a drafter"),
        ("mmproj", "mmproj", "an mmproj"),
    ):
        ref = entry.get(key)
        if ref is not None:
            target = catalog.get(ref)
            if not isinstance(target, dict) or target.get("kind") != want_kind:
                problems.append(f"{where}: {key} reference {ref!r} is not {label} entry in toolchain/models.toml")
    return problems


def check_catalog_entry(model_id: str, entry: dict, catalog: dict) -> list[str]:
    problems: list[str] = []
    where = f"models.toml/{model_id}"
    kind = entry.get("kind")
    if kind not in VALID_KINDS:
        problems.append(f"{where}: kind {kind!r} must be one of {VALID_KINDS}")
    repo = entry.get("repo", "")
    if not isinstance(repo, str) or not repo.strip():
        problems.append(f"{where}: repo must be a non-empty string")
    rev = entry.get("revision", "")
    if repo != "UNPUBLISHED" and (not isinstance(rev, str) or not HEX40.match(rev)):
        problems.append(f"{where}: revision {rev!r} must be a 40-char lowercase hex SHA")
    files = entry.get("files")
    if not isinstance(files, list) or not files:
        problems.append(f"{where}: files must be a non-empty list")
    else:
        seen_names: set[str] = set()
        for idx, item in enumerate(files):
            problems.extend(check_catalog_file(model_id, idx, item, seen_names))
    problems.extend(_check_companion_refs(where, entry, catalog))
    return problems


def check_catalog(catalog: dict, records: dict[str, dict], offer: dict) -> list[str]:
    problems: list[str] = []
    used_drafters: set[str] = set()
    used_mmproj: set[str] = set()
    offer_models = offer.get("models", {})
    for model_id, entry in catalog.items():
        if not isinstance(entry, dict):
            problems.append(f"models.toml/{model_id}: entry must be a table")
            continue
        problems.extend(check_catalog_entry(model_id, entry, catalog))
        for key in ("mtp", "dflash"):
            if entry.get(key):
                used_drafters.add(entry[key])
        if entry.get("mmproj"):
            used_mmproj.add(entry["mmproj"])
        problems.extend(check_toml_modeldb_refs(model_id, entry, records, offer_models))
    for model_id, entry in catalog.items():
        if isinstance(entry, dict) and entry.get("kind") == "drafter" and model_id not in used_drafters:
            problems.append(f"models.toml/{model_id}: orphaned drafter not referenced by any model")
        if isinstance(entry, dict) and entry.get("kind") == "mmproj" and model_id not in used_mmproj:
            problems.append(f"models.toml/{model_id}: orphaned mmproj not referenced by any model")
    return problems


def check_toml_modeldb_refs(model_id: str, entry: dict, records: dict[str, dict], offer_models: dict) -> list[str]:
    problems: list[str] = []
    for value in entry.values():
        if not isinstance(value, str):
            continue
        for match in MODELDB_REF.finditer(value):
            ref_id = match.group(1)
            if ref_id not in records:
                problems.append(f"models.toml/{model_id}: referenced record {match.group(0)!r} does not exist")
            elif model_id in offer_models and offer_models[model_id].get("modeldb") != ref_id:
                want = offer_models[model_id].get("modeldb")
                problems.append(f"models.toml/{model_id}: cites modeldb {ref_id!r}, but offer.json points to {want!r}")
    return problems


def check_offer_card(model_id: str, card: dict, catalog: dict, records: dict[str, dict]) -> list[str]:
    problems: list[str] = []
    where = f"offer.json/models/{model_id}"
    entry = catalog.get(model_id)
    if not isinstance(entry, dict) or entry.get("kind") != "model":
        return [f"{where}: missing model entry in toolchain/models.toml"]
    listed = card.get("listed", True)
    if listed and not entry.get("tested"):
        problems.append(f"{where}: listed model must have tested = true in toolchain/models.toml")
    if listed and entry.get("repo") == "UNPUBLISHED":
        problems.append(f"{where}: listed model cannot have repo = UNPUBLISHED in toolchain/models.toml")
    if listed:
        for idx, item in enumerate(entry.get("files") or []):
            if isinstance(item, dict) and item.get("repo") == "UNPUBLISHED":
                problems.append(
                    f"{where}: listed model cannot have files[{idx}].repo = UNPUBLISHED in toolchain/models.toml"
                )
    rec_id = card.get("modeldb", "")
    rec = records.get(rec_id)
    if rec is None:
        return [*problems, f"{where}: modeldb record {rec_id!r} does not exist"]
    problems.extend(check_card_against_record(where, card, entry, rec))
    return problems


def check_listed_record_status(where: str, rec: dict) -> list[str]:
    problems: list[str] = []
    rec_id = rec.get("id")
    tona_status = (rec.get("engine_support") or {}).get("tona")
    if tona_status != "runs":
        problems.append(f"{where}: linked record {rec_id!r} has engine_support.tona={tona_status!r}, want 'runs'")
    verdict = (rec.get("tona_fit") or {}).get("verdict")
    if verdict != "offer":
        problems.append(f"{where}: linked record {rec_id!r} has tona_fit.verdict={verdict!r}, want 'offer'")
    gguf_arch = str((rec.get("architecture") or {}).get("gguf_arch", "")).strip().lower()
    if gguf_arch in INVALID_RUNNING_ARCHES:
        problems.append(f"{where}: linked record {rec_id!r} has invalid gguf_arch {gguf_arch!r}")
    return problems


def check_card_against_record(where: str, card: dict, entry: dict, rec: dict) -> list[str]:
    problems = check_listed_record_status(where, rec) if card.get("listed", True) else []
    rec_id = rec.get("id")
    rec_tasks = set(rec.get("tasks") or [])
    for offer_task in card.get("tasks", []):
        compat = OFFER_TO_MODELDB_TASKS.get(offer_task)
        if compat and not (rec_tasks & compat):
            problems.append(
                f"{where}: offer task {offer_task!r} has no matching task in modeldb {rec_id!r} ({sorted(rec_tasks)})"
            )
    variants = rec.get("variants")
    if variants is not None and not isinstance(variants, list):
        problems.append(f"{where}: variants in modeldb {rec_id!r} must be a list")
        variants = []
    for var in variants or []:
        if not isinstance(var, dict):
            problems.append(f"{where}: variant entry in modeldb {rec_id!r} must be an object")
            continue
        if var.get("repo") == entry.get("repo") and var.get("revision") and var["revision"] != entry.get("revision"):
            problems.append(
                f"{where}: revision drift vs modeldb {rec_id!r} "
                f"(models.toml={entry.get('revision')!r}, modeldb={var['revision']!r})"
            )
    return problems


def check_offer_sync(offer: dict, catalog: dict, records: dict[str, dict]) -> list[str]:
    problems: list[str] = []
    offer_models = offer.get("models", {})
    for model_id, card in offer_models.items():
        problems.extend(check_offer_card(model_id, card, catalog, records))
    for item in offer.get("offers", []):
        for key in ("recommended", "alternative"):
            mid = item.get(key)
            if mid and mid not in offer_models:
                problems.append(f"offer.json/offers: {key} model {mid!r} has no card under models")
            cat_entry = catalog.get(mid) if mid else None
            if mid and (not isinstance(cat_entry, dict) or cat_entry.get("kind") != "model"):
                problems.append(f"offer.json/offers: {key} model {mid!r} is missing from toolchain/models.toml")
    return problems


def check_running_orphans(offer: dict, catalog: dict, records: dict[str, dict]) -> list[str]:
    referenced = {card.get("modeldb") for card in offer.get("models", {}).values() if card.get("modeldb")}
    for model_id, entry in catalog.items():
        referenced.add(model_id)
        if not isinstance(entry, dict):
            continue
        for value in entry.values():
            if isinstance(value, str):
                for match in MODELDB_REF.finditer(value):
                    referenced.add(match.group(1))
    problems: list[str] = []
    for stem, rec in sorted(records.items()):
        if (rec.get("engine_support") or {}).get("tona") == "runs" and stem not in referenced:
            problems.append(
                f"modeldb/{stem}.json: engine_support.tona is 'runs' but no entry in "
                "toolchain/models.toml or offer.json references it"
            )
    return problems


def check(root: Path) -> list[str]:
    allowed_tasks = load_allowed_tasks(root)
    records, problems = load_records(root, allowed_tasks)
    catalog = tomllib.loads((root / "toolchain/models.toml").read_text(encoding="utf-8"))
    offer = json.loads((root / "data/modeldb/offer.json").read_text(encoding="utf-8"))
    problems.extend(check_catalog(catalog, records, offer))
    problems.extend(check_offer_sync(offer, catalog, records))
    problems.extend(check_running_orphans(offer, catalog, records))
    problems.extend(modeldb_fit.check_hardware_fit(offer, catalog, records))
    problems.extend(model_status.check(root, offer, catalog, records))
    problems.extend(model_status_render.overview_problems(root, offer, catalog, records))
    return problems


def open_points(root: Path) -> str:
    """Applicable standards of offered models that are not done: reported, never blocking (see model_status.py)."""
    offer = json.loads((root / "data/modeldb/offer.json").read_text(encoding="utf-8"))
    catalog = tomllib.loads((root / "toolchain/models.toml").read_text(encoding="utf-8"))
    records, _ = load_records(root, load_allowed_tasks(root))
    lines = [x for m in offered_ids(offer) for x in model_status.gap_lines(root, m, offer, catalog, records)]
    return model_status.counts_text(model_status.state_counts(lines)) if lines else ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    problems = check(Path(ap.parse_args().root))
    for problem in problems:
        print(f"modeldb-sync: {problem}", file=sys.stderr)
    if problems:
        print(
            f"modeldb-sync: {len(problems)} violation(s). Keep toolchain/models.toml, data/modeldb/models/*.json, "
            "and data/modeldb/offer.json in sync.",
            file=sys.stderr,
        )
        return 1
    print("modeldb-sync: ok")
    gaps = open_points(Path(ap.parse_args().root))
    if gaps:
        print(f"modeldb-sync: not done in the model status: {gaps} (python3 tools/model_table.py --gaps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
