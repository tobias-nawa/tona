# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import copy
import json
import shutil
from pathlib import Path

import offer
import pytest
from conftest import ROOT

CATALOG = {
    "coder": {"kind": "model", "files": [{"path": "a", "size": 1, "sha256": "x"}]},
    "mtp": {"kind": "drafter"},
}


@pytest.fixture
def data():
    return json.loads((ROOT / "data/modeldb/offer.json").read_text())


@pytest.fixture
def small(tmp_path):
    """A repository root with one source file and the record the card points to."""
    (tmp_path / "research").mkdir()
    (tmp_path / "research/m.md").write_text("x")
    (tmp_path / "data/modeldb/models").mkdir(parents=True)
    (tmp_path / "data/modeldb/models/rec.json").write_text("{}")
    return tmp_path


def card(languages):
    verdict = {"level": "open", "basis": "none", "detail": "a", "source": "research/m.md"}
    return {"name": "C", "modeldb": "rec", "languages": {x: dict(verdict) for x in languages}}


def small_offer(**changes):
    base = {
        "hw_classes": [{"id": "pc", "measured": True}],
        "languages": [{"id": "rust"}, {"id": "go"}],
        "tasks": [{"id": "coding", "status": "available"}, {"id": "images", "status": "coming"}],
        "offers": [{"task": "coding", "hw_class": "pc", "recommended": "coder"}],
        "models": {"coder": card(["rust", "go"])},
    }
    base.update(changes)
    return base


def test_the_shipped_offer_passes_every_check_but_the_schema():
    root = Path(offer.__file__).resolve().parents[2]
    data = json.loads((root / "data/modeldb/offer.json").read_text())
    import tomllib

    catalog = tomllib.loads((root / "toolchain/models.toml").read_text())
    problems = (
        offer.check_sources(root, data)
        + offer.check_models(root, data, catalog)
        + offer.check_offers(data)
        + offer.check_verdicts(data)
        + offer.check_word_errors(data)
        + offer.check_licences(root, data)
    )
    assert problems == []


def test_the_words_wrong_numbers_equal_what_the_remarks_show(data):
    assert data["models"]["cohere-transcribe-2.0"]["word_error_pct"] == {"de": 2.56, "en": 3.54}
    drifted = copy.deepcopy(data)
    drifted["models"]["cohere-transcribe-2.0"]["word_error_pct"]["de"] = 9.0
    problems = offer.check_word_errors(drifted)
    assert len(problems) == 1 and "cohere-transcribe-2.0" in problems[0] and "de" in problems[0]
    assert offer.check_word_errors(data) == []


def test_the_shipped_offer_validates_against_its_schema():
    pytest.importorskip("jsonschema")  # the pre-commit hook installs it; the test venv is hash-pinned without it
    assert offer.check_schema(ROOT, json.loads((ROOT / "data/modeldb/offer.json").read_text())) == []


def test_schema_rejects_a_coming_task_without_note_and_an_unknown_basis(data):
    pytest.importorskip("jsonschema")
    broken = copy.deepcopy(data)
    broken["tasks"][2]["status"] = "coming"  # no task is coming any more; the schema asks a coming task for its note
    broken["tasks"][2].pop("coming_note", None)
    broken["models"]["coder-iq1_m"]["rates"][0]["basis"] = "guess"
    messages = " ".join(offer.check_schema(ROOT, broken))
    assert "coming_note" in messages
    assert "guess" in messages


def test_missing_source_file_is_reported_with_its_location(small):
    data = small_offer()
    data["models"]["coder"]["languages"]["go"]["source"] = "research/gone.md"
    data["offers"][0]["source"] = "https://example.org/x"
    problems = offer.check_sources(small, data)
    assert len(problems) == 1
    assert "models/coder/languages/go/source" in problems[0]
    assert "research/gone.md" in problems[0]


def test_doc_of_a_hardware_class_is_a_source_too(small):
    data = small_offer(hw_classes=[{"id": "pc", "measured": True, "doc": "docs/none.md"}])
    assert any("doc" in p for p in offer.check_sources(small, data))


def test_model_must_be_a_model_entry_of_the_catalog(small):
    data = small_offer()
    data["offers"][0]["alternative"] = "mtp"
    data["models"]["mtp"] = card(["rust", "go"])
    problems = offer.check_models(small, data, CATALOG)
    assert any("'mtp' is no model entry" in p for p in problems)
    data["offers"][0]["recommended"] = "nope"
    problems = offer.check_models(small, data, CATALOG)
    assert any("'nope' is no model entry" in p for p in problems)
    assert any("'nope' is offered but has no card" in p for p in problems)


def test_card_needs_its_modeldb_record(small):
    data = small_offer()
    data["models"]["coder"]["modeldb"] = "missing"
    assert any("modeldb record 'missing'" in p for p in offer.check_models(small, data, CATALOG))
    assert offer.check_models(small, small_offer(), CATALOG) == []


def test_offer_rules(small):
    assert offer.check_offers(small_offer()) == []
    twice = small_offer(offers=small_offer()["offers"] * 2)
    assert any("two offers" in p for p in offer.check_offers(twice))
    same = small_offer()
    same["offers"][0]["alternative"] = "coder"
    assert any("alternative equals" in p for p in offer.check_offers(same))
    coming = small_offer()
    coming["offers"].append({"task": "images", "hw_class": "pc", "recommended": "coder"})
    assert any("is coming and must have no offer" in p for p in offer.check_offers(coming))
    none = small_offer(offers=[])
    assert any("has no offer for the measured class" in p for p in offer.check_offers(none))
    unknown = small_offer()
    unknown["offers"][0]["hw_class"] = "mac"
    assert any("unknown hardware class" in p for p in offer.check_offers(unknown))


def test_unmeasured_class_needs_no_offer():
    data = small_offer(hw_classes=[{"id": "pc", "measured": False}], offers=[])
    assert offer.check_offers(data) == []


def test_verdict_rules():
    assert offer.check_verdicts(small_offer()) == []
    missing = small_offer()
    del missing["models"]["coder"]["languages"]["go"]
    assert any("no verdict for language 'go'" in p for p in offer.check_verdicts(missing))
    extra = small_offer()
    extra["models"]["coder"]["languages"]["cobol"] = copy.deepcopy(extra["models"]["coder"]["languages"]["go"])
    assert any("'cobol' is not in the language list" in p for p in offer.check_verdicts(extra))
    guess = small_offer()
    guess["models"]["coder"]["languages"]["go"]["level"] = "strong"
    assert any("needs a basis" in p for p in offer.check_verdicts(guess))
    claim = small_offer()
    claim["models"]["coder"]["languages"]["go"]["basis"] = "measured"
    assert any("open must not claim a basis" in p for p in offer.check_verdicts(claim))
    twice = small_offer(languages=[{"id": "rust"}, {"id": "rust"}, {"id": "go"}])
    assert any("appears twice" in p for p in offer.check_verdicts(twice))


def test_check_stops_at_schema_errors(small):
    pytest.importorskip("jsonschema")
    shutil.copy(ROOT / "data/modeldb/offer.schema.json", small / "data/modeldb/offer.schema.json")
    (small / "data/modeldb/offer.json").write_text("{}")
    (small / "toolchain").mkdir()
    (small / "toolchain/models.toml").write_text("")
    problems = offer.check(small)
    assert problems and all(p.startswith("schema ") for p in problems)


TEXT_URL = "https://example.org/raw/LICENSE"


def licence_card(note=None):
    lic = {
        "text": "t",
        "verified": True,
        "source": "research/m.md",
        "name": "MIT",
        "url": "https://example.org/LICENSE",
        "text_url": TEXT_URL,
    }
    if note:
        lic["licence_note"] = note
    return {**card(["rust", "go"]), "license": lic}


def with_record(small, **licence):
    source = {"url": TEXT_URL, "read": "2026-11-29"}
    record = {"license": {"name": "MIT", "verified": True, "commercial_use": "yes", "text_source": source, **licence}}
    (small / "data/modeldb/models/rec.json").write_text(json.dumps(record))
    data = small_offer(models={"coder": licence_card()})
    return data


def test_an_offered_model_with_a_verified_licence_passes(small):
    assert offer.check_licences(small, with_record(small)) == []


@pytest.mark.parametrize("name", ["not stated", "none declared on the HF card", "No license", "unknown"])
def test_a_model_without_a_stated_licence_is_never_offered(small, name):
    problems = offer.check_licences(small, with_record(small, name=name))
    assert any("without a stated licence" in p for p in problems)


@pytest.mark.parametrize(
    "name",
    [
        "Qwen Research License Agreement (release date 2026-09-20)",
        "Apple Machine Learning Research Model License (apple-amlr)",
    ],
)
def test_a_research_only_licence_is_never_offered(small, name):
    problems = offer.check_licences(small, with_record(small, name=name))
    assert any("research or evaluation only" in p for p in problems)


def test_cc_by_nc_is_offered_with_its_note(small):
    data = with_record(small, name="CC-BY-NC-4.0", commercial_use="no")
    data["models"]["coder"] = licence_card("Non-commercial use only.")
    assert offer.check_licences(small, data) == []


def test_an_unverified_licence_is_never_offered(small):
    problems = offer.check_licences(small, with_record(small, verified=False))
    assert any("not verified" in p for p in problems)


def test_verified_needs_a_recorded_source_that_the_card_repeats(small):
    problems = offer.check_licences(small, with_record(small, text_source=None))
    assert any("names no text_source" in p for p in problems)
    other = with_record(small, text_source={"url": "https://example.org/other", "read": "2026-11-29"})
    assert any("text_url must be" in p for p in offer.check_licences(small, other))


def test_a_territorial_exclusion_is_never_offered(small):
    problems = offer.check_licences(small, with_record(small, territorial_exclusion=True))
    assert any("excludes a territory" in p for p in problems)


def test_a_licence_with_conditions_needs_its_note(small):
    data = with_record(small, commercial_use="limited")
    assert any("no licence_note" in p for p in offer.check_licences(small, data))
    data["models"]["coder"] = licence_card("Non-commercial use only.")
    assert offer.check_licences(small, data) == []


def test_a_model_that_is_not_offered_is_not_checked(small):
    data = with_record(small, name="not stated")
    data["offers"] = []
    assert offer.check_licences(small, data) == []


def test_an_offered_id_without_a_card_is_left_to_check_models(small):
    data = with_record(small)
    data["offers"][0]["recommended"] = "ghost"
    assert offer.check_licences(small, data) == []


def test_check_stops_at_schema_problems(small, monkeypatch):
    (small / "data/modeldb").mkdir(parents=True, exist_ok=True)
    (small / "data/modeldb/offer.json").write_text(json.dumps(small_offer()))
    monkeypatch.setattr(offer, "check_schema", lambda root, data: ["schema: broken"])
    assert offer.check(small) == ["schema: broken"]


def test_char_error_matches_the_measured_remark(data):
    assert data["models"]["mineru-2.5-pro"]["char_error_pct"] == 1.0
    assert offer.check_char_errors(data) == []
    drifted = copy.deepcopy(data)
    drifted["models"]["mineru-2.5-pro"]["char_error_pct"] = 3.0
    assert any("char_error_pct is 3.0" in p for p in offer.check_char_errors(drifted))


def test_listing_rules(data, tmp_path):
    root = ROOT
    assert offer.check_listing(root, data) == []
    # a listed card needs a rate
    broken = copy.deepcopy(data)
    broken["models"]["inkling-2-mini-iq3_s"]["listed"] = True
    broken["models"]["inkling-2-mini-iq3_s"]["rates"] = []
    assert any("needs at least one rate" in p for p in offer.check_listing(root, broken))
    # a document reader has no token rate: its speed is a page rate, unset until measured
    reader = copy.deepcopy(data)
    assert reader["models"]["mineru-2.5-pro"]["rates"] == []
    assert offer.check_listing(root, reader) == []
    # an offered model cannot be unlisted
    broken = copy.deepcopy(data)
    broken["models"]["ornith-1.5-35b-a3b"]["listed"] = False
    assert any("cannot be `listed: false`" in p for p in offer.check_listing(root, broken))
