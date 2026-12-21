# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Server arguments of `just test-app-tools`: the drafter a model needs comes from the model catalog.

Usage: app_tools_launch.py <model> [--baseline FILE] [--catalog FILE] [--models-dir DIR]
Prints one server argument per line (nothing for a model that needs no drafter).

The baseline entry of a model names its catalog entry (`catalog`) and, when the server refuses to start without one,
the kind of drafter (`drafter`: `mtp` or `dflash`). The catalog (toolchain/models.toml, the file `tona start` installs
from) names the drafter entry of that kind and its file, which lies next to the model in <models-dir>/<catalog id>/.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KINDS = ("mtp", "dflash")


def drafter_args(baseline: dict, catalog: dict, model: str, models_dir: Path) -> list[str]:
    """`--mtp FILE` or `--dflash FILE` for the model, [] when its baseline entry asks for no drafter."""
    entry = baseline["models"].get(model)
    if entry is None:
        raise ValueError(f"unknown model {model!r} in the baseline")
    kind = entry.get("drafter")
    if kind is None:
        return []
    if kind not in KINDS:
        raise ValueError(f"{model}: drafter must be one of {', '.join(KINDS)}, not {kind!r}")
    model_id = entry.get("catalog")
    if model_id not in catalog:
        raise ValueError(f"{model}: catalog entry {model_id!r} is not in the catalog")
    drafter_id = catalog[model_id].get(kind)
    if not drafter_id:
        raise ValueError(f"{model}: the catalog entry {model_id} has no {kind} drafter")
    files = catalog[drafter_id]["files"]
    return [f"--{kind}", str(models_dir / model_id / files[0]["path"])]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model")
    ap.add_argument("--baseline", type=Path, default=ROOT / "bench/agent/app_tools_baseline.json")
    ap.add_argument("--catalog", type=Path, default=ROOT / "toolchain/models.toml")
    ap.add_argument("--models-dir", type=Path, default=Path("work/models"))
    a = ap.parse_args(argv)
    try:
        args = drafter_args(
            json.loads(a.baseline.read_text()), tomllib.loads(a.catalog.read_text()), a.model, a.models_dir
        )
    except ValueError as e:
        print(f"test-app-tools: {e}", file=sys.stderr)
        return 1
    if args:
        print("\n".join(args))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
