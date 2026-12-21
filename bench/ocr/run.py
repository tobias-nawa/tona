#!/usr/bin/env python3 -I
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Page-reading evaluation: the 40 pages of the comparison of 2026-12-20 through POST /v1/ocr, scored like that run.

    run.py --mock                                  # replays the recorded answers: CI, no model, no server
    run.py MODEL_DIR                               # starts tona-server on a free port with MODEL_DIR (its Q8_0 file)
    run.py MODEL_DIR --quant f16                   # the f16 text file of MODEL_DIR, same projector
    run.py MODEL_DIR --text-file F16.gguf          # any other text file (relative paths: here, else the repository)
    run.py --url http://127.0.0.1:PORT             # a server that already runs (never 8662, 8667, 8668, 8080)

Pages: --pages DIR holds <id>.png of the set (hashes in pages.json; see README.md). Answers go to
<out>/<label>/answers/<id>.json, the scores to report.json and report.md. No timings are recorded.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report  # noqa: E402
import score  # noqa: E402
import serve  # noqa: E402

DEFAULT_PAGES = "work/ocr-eval/pages"  # where make_pages.py writes
DATA = HERE.parent / "quality" / "ocr"  # next to the other German test data: the English gate exempts bench/quality/
NBSP = "<nbsp>"  # the no-break space of the texts is written out: the hidden-character gate rejects it in bench/


def load_data(name):
    text = (DATA / name).read_text(encoding="utf-8")
    return json.loads(text.replace(NBSP, "\u00a0"))


def load_pages():
    return load_data("pages.json")


def load_recorded():
    return load_data("recorded.json")


def select(pages, wanted):
    if not wanted:
        return pages
    known = {p["id"] for p in pages}
    unknown = [w for w in wanted if w not in known]
    if unknown:
        raise SystemExit(f"unknown page ids: {', '.join(unknown)}")
    return [p for p in pages if p["id"] in wanted]


def read_png(pages_dir, page):
    """The image of a page, checked against the hash of the set so a regenerated or edited page cannot slip in."""
    path = Path(pages_dir) / f"{page['id']}.png"
    if not path.is_file():
        raise SystemExit(f"{path} is missing: generate the set or pass --pages (see bench/ocr/README.md)")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != page["sha256"]:
        raise SystemExit(f"{path} differs from the page set of pages.json (sha256)")
    return data


def valid_answer(answer):
    return (
        isinstance(answer, dict) and isinstance(answer.get("markdown"), str) and isinstance(answer.get("blocks"), list)
    )


def collect(pages, fetch):
    """Calls fetch(page) -> (status, answer, error) for every page; returns (answers, failures)."""
    answers, failed = {}, []
    for p in pages:
        status, answer, error = fetch(p)
        if status == 200 and valid_answer(answer):
            answers[p["id"]] = answer
        else:
            failed.append({"id": p["id"], "status": status, "error": error or "answer without markdown or blocks"})
    return answers, failed


def evaluate(pages, answers, recorded):
    rows = []
    for p in pages:
        a = answers.get(p["id"])
        if a is None:
            continue
        row = score.score_answer(p, a["markdown"])
        ref = recorded.get(p["id"])
        if ref is not None:
            row.update(report.type_agreement(ref["blocks"], a["blocks"]))
        rows.append(row)
    return rows


def write_results(out_dir, label, source, answers, rows, failed):
    folder = Path(out_dir) / label
    (folder / "answers").mkdir(parents=True, exist_ok=True)
    for pid, a in answers.items():
        (folder / "answers" / f"{pid}.json").write_text(json.dumps(a, ensure_ascii=False), encoding="utf-8")
    data = {"label": label, "source": source, "summary": report.summarize(rows), "pages": rows, "failed": failed}
    (folder / "report.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    text = report.render(label, rows, failed, source)
    (folder / "report.md").write_text(text, encoding="utf-8")
    return text, folder


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="directory with the text and projector GGUF files, or the text file")
    ap.add_argument("--text-file", help="text model GGUF to use instead of the one in MODEL (the quantization to test)")
    ap.add_argument(
        "--quant", help=f"quantization of the text file in MODEL (default {serve.DEFAULT_QUANT}, the offer's)"
    )
    ap.add_argument("--mock", action="store_true", help="replay the recorded answers; no server, no model")
    ap.add_argument("--url", help="base URL of a running tona-server (a free port, never 8662, 8667, 8668, 8080)")
    ap.add_argument(
        "--server-bin", default="work/build/engine/tona-server", help="tona-server to start (here, else repo)"
    )
    ap.add_argument("--pages", default=DEFAULT_PAGES, help="directory with the page images <id>.png")
    ap.add_argument("--out", default="work/ocr-eval", help="directory for answers and reports")
    ap.add_argument("--label", help="name of the run (default: file name of the text model, or mock)")
    ap.add_argument("--only", help="comma-separated page ids (default: all 40)")
    ap.add_argument("--timeout", type=float, default=900, help="seconds to wait for one page (default 900)")
    args = ap.parse_args(argv)
    if sum(bool(x) for x in (args.mock, args.url, args.model or args.text_file)) != 1:
        ap.error("give exactly one of: --mock, --url, or a model (MODEL and/or --text-file)")
    return args


def port_of(url):
    return int(url.rsplit(":", 1)[-1].split("/")[0]) if url.rsplit(":", 1)[-1][:1].isdigit() else 0


def main(argv=None):
    args = parse_args(argv)
    pages = select(load_pages(), args.only.split(",") if args.only else [])
    recorded = load_recorded()
    if args.url and port_of(args.url) in serve.NEVER_PORTS:
        raise SystemExit(f"port {port_of(args.url)} is not for tests")
    if args.mock:
        label, source = args.label or "mock", "recorded answers of the comparison run (mock)"
        answers, failed = collect(pages, lambda p: (200, recorded[p["id"]], ""))
    else:
        label = args.label or ("server" if args.url else Path(args.text_file or args.model).stem)
        if not args.label and not args.url and not args.text_file and args.quant:
            label = f"{label}.{args.quant}"
        answers, failed = run_live(args, pages, label)
        source = args.url or "tona-server started by the run"
    rows = evaluate(pages, answers, recorded)
    text, folder = write_results(args.out, label, source, answers, rows, failed)
    print(text)
    print(f"Answers and report: {folder}")
    return 1 if failed else 0


def run_live(args, pages, label):
    images = {p["id"]: read_png(args.pages, p) for p in pages}  # verify all before the model loads

    def fetch(base):
        return lambda p: serve.post_page(base, images[p["id"]], p["lang"], args.timeout)

    if args.url:
        return collect(pages, fetch(args.url.rstrip("/")))
    text, projector = serve.find_model_files(args.model, args.text_file, args.quant)
    folder = Path(args.out) / label
    folder.mkdir(parents=True, exist_ok=True)
    models = serve.link_models(folder, text, projector)
    with serve.started_server(serve.in_repo(args.server_bin), models, folder / "server.log") as base:
        return collect(pages, fetch(base))


if __name__ == "__main__":
    sys.exit(main())
