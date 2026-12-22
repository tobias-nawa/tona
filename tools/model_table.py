#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Prints the status table of one model, or writes the generated overview (docs/contribute/model-status.md).

tools/model_table.py --model ID   Markdown table for the tracking issue of the model
tools/model_table.py --write      rewrite the overview in the docs
tools/model_table.py --gaps       one line per open or in-work point of every offered model
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools/gates"))

import model_status  # noqa: E402
import model_status_render as render  # noqa: E402
from offer import offered_ids  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(REPO))
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--model")
    group.add_argument("--write", action="store_true")
    group.add_argument("--gaps", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    offer, catalog, records = render.load_inputs(root)
    if args.model:
        if args.model not in offer["models"]:
            print(f"model_status: {args.model!r} is no model of offer.json", file=sys.stderr)
            return 1
        print(render.model_table(root, args.model, offer, catalog, records), end="")
    elif args.write:
        (root / render.OVERVIEW).write_text(render.overview(root, offer, catalog, records), encoding="utf-8")
    else:
        for model_id in offered_ids(offer):
            for line in model_status.gap_lines(root, model_id, offer, catalog, records):
                print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
