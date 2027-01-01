# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Hardware-fit gate: the `hardware_fit` of an offered model describes the file the installer fetches.

A record can carry fit entries from an earlier file (for example the Q4_K_M of a community repository) after the offer
moved to a smaller quantization; the page and the installer then show a verdict for a file nobody downloads. For every
model of offer.json the entries of `hardware_fit` are checked against its entry in toolchain/models.toml:

- a `variant` that names a quantization (IQ2_XS, Q4_K_M, Q8_0, F16, ...) names only quantizations of the offered files,
  of the drafters the entry lists (`mtp`, `dflash`), or of a catalog entry the variant names by its id;
- a size in the notes written as "<N> GB file" or "file (<N> GB)" equals the total size of the offered files within
  the rounding of the notes (decimal GB or GiB).
"""

import re

QUANT = re.compile(r"(?<![A-Za-z0-9])(IQ\d_[A-Z]+|Q\d_K(?:_[A-Z])?|Q\d_\d|BF16|F16|F32)(?![A-Za-z0-9])", re.IGNORECASE)
SIZE_NOTE = re.compile(r"(\d+(?:\.\d+)?) GB file|file \((\d+(?:\.\d+)?) GB\)")
GIB = 2**30
GB = 10**9
SIZE_TOLERANCE = 0.015  # the notes round to 2 decimals or to 0.1 GB: 0.05 GB of a 3 GB file is 1.7%


def quants_of(entry: dict) -> set[str]:
    texts = [str(entry.get("title", ""))] + [
        str(f.get("path", "")) for f in entry.get("files", []) if isinstance(f, dict)
    ]
    return {m.upper() for t in texts for m in QUANT.findall(t)}


def allowed_quants(entry: dict, catalog: dict) -> set[str]:
    allowed = quants_of(entry)
    for key in ("mtp", "dflash", "mmproj"):
        drafter = catalog.get(entry.get(key, ""))
        if isinstance(drafter, dict):
            allowed |= quants_of(drafter)
    return allowed


def total_bytes(entry: dict) -> int:
    return sum(int(f.get("size", 0)) for f in entry.get("files", []) if isinstance(f, dict))


def check_variant(where: str, fit: dict, entry: dict, catalog: dict) -> list[str]:
    variant = str(fit.get("variant", ""))
    named = {m.upper() for m in QUANT.findall(variant)}
    if not named:
        return []
    allowed = allowed_quants(entry, catalog)
    for cid, other in catalog.items():
        if isinstance(other, dict) and other.get("kind") == "model" and re.search(rf"\b{re.escape(cid)}\b", variant):
            allowed |= allowed_quants(other, catalog)
    wrong = sorted(named - allowed)
    if not wrong:
        return []
    return [
        f"{where}: variant {variant!r} names {', '.join(wrong)}, the offered files are {', '.join(sorted(allowed))}"
    ]


def check_size_notes(where: str, fit: dict, entry: dict) -> list[str]:
    problems: list[str] = []
    size = total_bytes(entry)
    if not size:
        return problems
    for match in SIZE_NOTE.finditer(str(fit.get("notes", ""))):
        value = float(match.group(1) or match.group(2))
        if not any(abs(value * unit - size) <= SIZE_TOLERANCE * size for unit in (GB, GIB)):
            problems.append(f"{where}: notes give a file of {value} GB, the offered files total {size / GB:.2f} GB")
    return problems


def check_hardware_fit(offer: dict, catalog: dict, records: dict[str, dict]) -> list[str]:
    problems: list[str] = []
    for model_id, card in offer.get("models", {}).items():
        entry = catalog.get(model_id)
        record = records.get(card.get("modeldb", ""))
        if not isinstance(entry, dict) or not record:
            continue
        for cls, fit in record.get("hardware_fit", {}).items():
            where = f"modeldb/{card['modeldb']}/hardware_fit/{cls}"
            problems.extend(check_variant(where, fit, entry, catalog))
            problems.extend(check_size_notes(where, fit, entry))
    return problems
