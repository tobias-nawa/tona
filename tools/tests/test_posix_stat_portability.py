# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""C++ sources and tests read stat timestamps the way both Linux and macOS compile.

glibc names the fields st_mtim, st_atim and st_ctim; macOS names them st_mtimespec, st_atimespec and st_ctimespec. A
test that used only st_mtim built on Linux and stopped the whole Metal build. Every file that uses a Linux name must
also carry the macOS branch (installer/core/model_fetch.cpp shows the pattern).
"""

import re

from common import repo_root

LINUX_FIELD_RE = re.compile(r"\bst_[amc]tim\b")
ROOTS = ("engine", "installer")
SUFFIXES = (".cpp", ".h", ".hpp", ".mm")


def unportable_files(root) -> list[str]:
    hits = []
    for top in ROOTS:
        for path in sorted((root / top).rglob("*")):
            rel = path.relative_to(root).as_posix()
            if path.suffix not in SUFFIXES or rel.startswith("engine/third_party/"):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if LINUX_FIELD_RE.search(text) and "__APPLE__" not in text:
                hits.append(rel)
    return hits


def test_stat_timestamp_fields_have_a_macos_branch():
    assert unportable_files(repo_root()) == []


def test_detects_a_linux_only_field(tmp_path):
    (tmp_path / "engine").mkdir()
    (tmp_path / "installer").mkdir()
    (tmp_path / "engine" / "a.cpp").write_text("auto t = st.st_mtim.tv_sec;\n")
    (tmp_path / "engine" / "b.cpp").write_text("#ifdef __APPLE__\nst.st_mtimespec;\n#else\nst.st_mtim;\n#endif\n")
    assert unportable_files(tmp_path) == ["engine/a.cpp"]
