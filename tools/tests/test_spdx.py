# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for the SPDX and Copyright header gate (tools/gates/spdx.py)."""

import sys
from pathlib import Path

import pytest

GATES = Path(__file__).resolve().parents[1] / "gates"
sys.path.insert(0, str(GATES))

import spdx  # noqa: E402


@pytest.mark.parametrize(
    ("rel", "expected"),
    [
        ("engine/core/foo.cpp", "c"),
        ("engine/core/foo.h", "c"),
        ("engine/backends/hip/k.hip", "c"),
        ("engine/backends/cuda/k.cu", "c"),
        ("engine/backends/metal/k.mm", "c"),
        ("engine/backends/metal/k.metal", "c"),
        ("app/internal/main.go", "c"),
        ("app/web/app.js", "c"),
        ("mobile/ios/Client.swift", "c"),
        ("mobile/android/Client.kt", "c"),
        ("tools/gates/spdx.py", "hash"),
        ("scripts/setup.sh", "hash"),
        ("scripts/install.ps1", "hash"),
        ("engine/CMakeLists.txt", "hash"),
        ("engine/cmake/hardening.cmake", "hash"),
        ("app/web/style.css", "css"),
        ("engine/third_party/httplib.h", None),
        ("app/web/fonts/font.css", None),
        ("data/mini-models/test.py", None),
        ("README.md", None),
        ("data/modeldb/offer.json", None),
    ],
)
def test_comment_kind(rel: str, expected: str | None) -> None:
    assert spdx.comment_kind(rel) == expected


def test_header_lines_all_kinds() -> None:
    assert spdx.header_lines("c") == ("// Copyright the Tona contributors.", "// SPDX-License-Identifier: MIT")
    assert spdx.header_lines("hash") == ("# Copyright the Tona contributors.", "# SPDX-License-Identifier: MIT")
    assert spdx.header_lines("css") == ("/* Copyright the Tona contributors. */", "/* SPDX-License-Identifier: MIT */")
    with pytest.raises(ValueError, match="unsupported comment kind"):
        spdx.header_lines("xml")


@pytest.mark.parametrize(
    ("rel", "text"),
    [
        ("engine/foo.cpp", "// Copyright the Tona contributors.\n// SPDX-License-Identifier: MIT\nint x = 1;\n"),
        ("engine/foo.cu", "/* Copyright the Tona contributors. */\n/* SPDX-License-Identifier: MIT */\n"),
        ("engine/foo.metal", "// Copyright 2026 Tona\n// SPDX-License-Identifier: MIT\nkernel void f() {}\n"),
        ("app/main.go", "// Copyright the Tona contributors.\n// SPDX-License-Identifier: MIT\n//go:build linux\n"),
        ("app/web/app.js", "// Copyright the Tona contributors.\n// SPDX-License-Identifier: MIT\nexport {};\n"),
        ("mobile/ios/A.swift", "// Copyright the Tona contributors.\n// SPDX-License-Identifier: MIT\nstruct A {}\n"),
        ("mobile/android/B.kt", "// Copyright the Tona contributors.\n// SPDX-License-Identifier: MIT\nclass B\n"),
        ("app/web/style.css", "/* Copyright the Tona contributors. */\n/* SPDX-License-Identifier: MIT */\nbody {}\n"),
        (
            "tools/foo.py",
            '#!/usr/bin/env python3\n# Copyright the Tona contributors.\n# SPDX-License-Identifier: MIT\n"""Doc."""\n',
        ),
        ("scripts/run.sh", "#!/usr/bin/env bash\n# Copyright the Tona contributors.\n# SPDX-License-Identifier: MIT\n"),
        ("engine/CMakeLists.txt", "# Copyright the Tona contributors.\n# SPDX-License-Identifier: MIT\nproject(t)\n"),
        ("engine/third_party/vendor.h", "// no header required for vendored files\n"),
    ],
)
def test_valid_headers(rel: str, text: str) -> None:
    assert spdx.check_text(rel, text) == []


def test_missing_headers_and_wrong_comment_style() -> None:
    missing_both = spdx.check_text("engine/foo.cpp", "int main() { return 0; }\n")
    assert len(missing_both) == 2
    assert any("Copyright" in p for p in missing_both)
    assert any("SPDX-License-Identifier: MIT" in p for p in missing_both)

    only_spdx = spdx.check_text("tools/foo.py", "# SPDX-License-Identifier: MIT\nprint(1)\n")
    assert len(only_spdx) == 1
    assert "Copyright" in only_spdx[0]

    only_copy = spdx.check_text("tools/foo.py", "# Copyright the Tona contributors.\nprint(1)\n")
    assert len(only_copy) == 1
    assert "SPDX-License-Identifier: MIT" in only_copy[0]

    # Wrong comment syntax (C comment in Python, or Python comment in C++) must fail
    assert (
        len(spdx.check_text("tools/foo.py", "// Copyright the Tona contributors.\n// SPDX-License-Identifier: MIT\n"))
        == 2
    )
    assert (
        len(spdx.check_text("engine/foo.cpp", "# Copyright the Tona contributors.\n# SPDX-License-Identifier: MIT\n"))
        == 2
    )

    # Wrong license identifier must fail
    wrong_lic = spdx.check_text(
        "engine/foo.cpp", "// Copyright the Tona contributors.\n// SPDX-License-Identifier: GPL-3.0\n"
    )
    assert len(wrong_lic) == 1
    assert "SPDX-License-Identifier: MIT" in wrong_lic[0]


def test_shebang_must_stay_on_line_one() -> None:
    bad = "# Copyright the Tona contributors.\n# SPDX-License-Identifier: MIT\n#!/usr/bin/env bash\necho hi\n"
    problems = spdx.check_text("scripts/run.sh", bad)
    assert any("shebang must stay on line 1" in p for p in problems)


def test_headers_past_window_fail_and_bom_handled() -> None:
    late = "\n" * 10 + "// Copyright the Tona contributors.\n// SPDX-License-Identifier: MIT\n"
    assert len(spdx.check_text("engine/foo.h", late)) == 2
    with_bom = "\ufeff// Copyright the Tona contributors.\n// SPDX-License-Identifier: MIT\n"
    assert spdx.check_text("engine/foo.h", with_bom) == []


def test_cli_explicit_files_and_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    good = tmp_path / "good.py"
    good.write_text("# Copyright the Tona contributors.\n# SPDX-License-Identifier: MIT\n", encoding="utf-8")
    bad = tmp_path / "bad.cpp"
    bad.write_text("int x = 0;\n", encoding="utf-8")
    ignored = tmp_path / "notes.md"
    ignored.write_text("# No header needed\n", encoding="utf-8")

    monkeypatch.setattr(spdx, "repo_root", lambda: tmp_path)
    assert spdx.main([str(good), str(ignored)]) == 0
    assert "spdx: ok (1 checked)" in capsys.readouterr().out

    assert spdx.main([str(good), str(bad)]) == 1
    err = capsys.readouterr().err
    assert "bad.cpp:1: missing Copyright" in err
    assert "bad.cpp:1: missing `SPDX-License-Identifier: MIT`" in err


def test_cli_default_tracked_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "ok.go").write_text(
        "// Copyright the Tona contributors.\n// SPDX-License-Identifier: MIT\n", encoding="utf-8"
    )
    monkeypatch.setattr(spdx, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(spdx, "tracked_files", lambda _suffixes: ["ok.go", "engine/third_party/x.h"])
    assert spdx.main([]) == 0
