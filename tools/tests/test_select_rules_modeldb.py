# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""data/modeldb (model records, offer data and schemas) feeds tona_offer and the offer gate, not an engine binary with a
golden check: unit and installer tests, no GPU verification."""

import select_rules


def test_modeldb_files_need_no_golden_but_the_unit_and_installer_tests():
    for path in ("data/modeldb/offer.json", "data/modeldb/models/ornith-1.5-35b-a3b.json", "data/modeldb/schema.json"):
        verdict = select_rules.outside_engine(path)
        assert verdict is not None and verdict.cls == "C1" and not verdict.everything
        assert verdict.goldens == [] and verdict.unit_all and verdict.installer and verdict.python


def test_other_data_still_triggers_everything():
    assert select_rules.outside_engine("data/unknown/file.bin").everything


def test_installer_and_offer_code_generators_run_unit_and_installer_tests():
    for path in (
        "tools/gen_installer_data.py",
        "tools/gen_offer_data.py",
        "tools/gen_app_icons.py",
    ):
        verdict = select_rules.outside_engine(path)
        assert verdict is not None and verdict.cls == "C1" and not verdict.everything
        assert verdict.goldens == [] and verdict.unit_all and verdict.installer and verdict.python
