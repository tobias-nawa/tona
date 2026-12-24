# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_tidy_jobs_are_split_and_tests_ok_waits_for_them():
    text = (ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    block = re.search(r"^  clang-tidy:\n((?:(?!^  \S).*\n)*)", text, re.MULTILINE).group(1)
    assert 'part: ["1/2", "2/2"]' in block and "fail-fast: false" in block and '--shard "$PART"' in block
    needs = re.search(r"^  tests-ok:\n(?:.*\n)*?    needs: \[(.*)\]", text, re.MULTILINE).group(1).split(", ")
    assert {"clang-tidy", "lint-tidy", "ubuntu-no-gpu"} <= set(needs)
    gates = re.search(r"^  ubuntu-no-gpu:\n((?:(?!^  \S).*\n)*)", text, re.MULTILINE).group(1)
    assert "just lint-gates" in gates and "just lint\n" not in gates
    assert "just lint-tidy" in re.search(r"^  lint-tidy:\n((?:(?!^  \S).*\n)*)", text, re.MULTILINE).group(1)
