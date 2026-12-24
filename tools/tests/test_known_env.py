# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""engine/base/known_env.h (the names tona-server does not report as unknown) equals a fresh scan of the code."""

import known_env


def test_the_generated_table_is_current():
    known, _ = known_env.scan()
    want = known_env.render(sorted(known))
    assert known_env.HEADER.read_text() == want, (
        "engine/base/known_env.h is out of date: run python3 tools/known_env.py"
    )


def test_a_name_only_a_document_mentions_is_not_in_the_table():
    known, _ = known_env.scan()
    assert "TONA_KV_FORMAT" in known and "TONA_PORT" in known
    assert "TONA_INKLING_" + "KV" not in known
    assert not {"TONA_KV_FORMA", "TONA_KV_FROMA"} & known  # the typos of the unit test are built from parts


def test_every_documented_setting_is_read_by_some_code_unless_it_is_a_build_define():
    known, _ = known_env.scan()
    assert sorted(known_env.documented() - known) == []
