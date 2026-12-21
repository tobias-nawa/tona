# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""POST /v1/ocr: the golden vectors satisfy data/contracts/schemas/ocr.schema.json."""

import json
from pathlib import Path

from test_web_contracts import _matches_schema

CONTRACTS_DIR = Path(__file__).resolve().parents[2] / "data" / "contracts"
SCHEMA = json.loads((CONTRACTS_DIR / "schemas" / "ocr.schema.json").read_text(encoding="utf-8"))
VECTORS = json.loads((CONTRACTS_DIR / "vectors" / "ocr_vectors.json").read_text(encoding="utf-8"))


def _def(name: str) -> dict:
    return SCHEMA["$defs"][name]


def test_requests_match_the_request_schema() -> None:
    for case in VECTORS["requests"]:
        assert _matches_schema(SCHEMA, _def("Request"), case["body"]), case["name"]


def test_bad_requests_break_the_request_schema_or_its_rules() -> None:
    for case in VECTORS["bad_requests"]:
        body = case["body"]
        image = body.get("image", "")
        valid = (
            _matches_schema(SCHEMA, _def("Request"), body)
            and image.startswith(("data:image/png;base64,", "data:image/jpeg;base64,"))
            and body.get("page", 1) >= 1
        )
        # "not an image" has the right shape; only the decoder can refuse it, the server test covers that
        assert not valid or case["name"] == "not an image", case["name"]


def test_responses_match_the_response_schema_and_are_consistent() -> None:
    for case in VECTORS["responses"]:
        body = case["body"]
        assert _matches_schema(SCHEMA, _def("Response"), body), case["fixture"]
        for block in body["blocks"]:
            x0, y0, x1, y1 = block["bbox"]
            assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
            assert block["type"] == "text" or not block["merge_prev"]


def test_errors_match_the_error_schema() -> None:
    for case in VECTORS["errors"]:
        body = {"error": {"message": case["message"], "type": case["type"]}}
        assert _matches_schema(SCHEMA, _def("ErrorResponse"), body)
    assert {e["status"] for e in VECTORS["errors"]} == {400, 413, 503}
