# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""tona-app (app/) and its Go pins are no engine code: gates and `just test`, no golden, no prior-art search."""

import prior_art
import select_rules


def test_tona_app_files_are_class_c1_with_just_test():
    for path in ("app/internal/server/server.go", "app/web/js/main.js", "toolchain/go.toml", "scripts/go.sh"):
        verdict = select_rules.outside_engine(path)
        assert verdict is not None and verdict.cls == "C1" and verdict.python and not verdict.everything


def test_the_other_toolchain_pins_still_trigger_everything():
    assert select_rules.outside_engine("toolchain/rocm-10.1.lock").everything


def test_change_type_none_is_allowed_for_tona_app():
    assert prior_art.engine_files(["app/cmd/tona-app/main.go", "toolchain/go.toml"]) == []
