#!/usr/bin/env python3
"""Scores what a captured harness compaction kept, on the labels of the rig (numbers only on stdout).

The compacted prompt is the first request after the compaction; it is scored like an event of the rig, with the
same functions as probes.py, so the harness baseline and the Lookback variants face the same labels. A sidecar
without checkpoints scores every `returns` fact at the compaction point.

    score_capture.py SESSION_DIR [--json]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import capture_to_messages as cap
import probes


def score_session(session_dir):
    d = Path(session_dir)
    labels = json.loads((d / "labels.json").read_text(encoding="utf-8"))
    compaction = labels["compaction_request_index"][0]
    requests = cap.load_requests(d / "requests.jsonl")
    before = len(requests[compaction - 1])
    event = {"messages": [cap.convert(m) for m in requests[compaction + 1]], "end": before}
    if not labels.get("checkpoints"):
        labels["checkpoints"] = [{"fact": f["id"], "end": before} for f in labels["facts"] if f["class"] == "returns"]
    return probes.label_scores(labels, event, before)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    result = score_session(a.session_dir)
    if a.json:
        print(json.dumps(result))
        return
    for k, (hit, total) in sorted(result.items()):
        print(f"{k:11s} {hit}/{total}")


if __name__ == "__main__":
    main()
