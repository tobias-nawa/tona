#!/usr/bin/env python3
"""Embed a ledger graph (ledger_graph.py format) into the self-contained viewer: one HTML file, no network.

    ledger_view.py LEDGER.json OUT.html

The output holds session content: write it under work/, never commit it. Without the embedding, ledger_view.html also
opens a ledger file through its file picker.
"""

import json
import sys
from pathlib import Path

import ledger_graph


def embed(doc, template):
    problems = ledger_graph.validate(doc)
    if problems:
        raise ValueError("; ".join(problems))
    data = json.dumps(doc, ensure_ascii=False).replace("</", "<\\/")  # a "</script>" in a turn must not end the block
    return template.replace("__LEDGER_JSON__", data)


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    template = (Path(__file__).parent / "ledger_view.html").read_text(encoding="utf-8")
    out.write_text(embed(json.loads(src.read_text(encoding="utf-8")), template), encoding="utf-8")


if __name__ == "__main__":
    main()
