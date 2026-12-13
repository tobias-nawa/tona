# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import sys

import pytest
import workflows
import workflows_cache
from conftest import write


def run(monkeypatch, *files):
    monkeypatch.setattr(sys, "argv", ["workflows.py", *files])
    return workflows.main()


def with_job(extra: str) -> str:
    return f"name: t\non: push\njobs:\n  a:\n{extra}\n"


@pytest.mark.parametrize(
    "path_block",
    [
        "          path: ~/.cache/pip",
        "          path: ~/.cache/pre-commit",
        "          path: |\n            ~/.gradle/caches\n            ~/.gradle/wrapper\n            ~/.m2/repository",
        "          path: ~/Library/Caches/org.swift.swiftpm",
        "          path: |\n            work/go\n            ~/go/pkg/mod",
        "          path: |\n            work/pdfium\n            ~/.cache/go-build",
        "          path: /opt/ccache",
        "          path: ${{ runner.temp }}\\ccache",
    ],
)
def test_plain_actions_cache_on_large_paths_is_rejected(repo, monkeypatch, capsys, path_block):
    step = (
        "      - uses: actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9\n"
        f"        with:\n{path_block}\n          key: k"
    )
    text = with_job(f"    runs-on: ubuntu-latest\n    steps:\n{step}")
    write(repo, ".github/workflows/w.yml", text)
    assert run(monkeypatch, ".github/workflows/w.yml") == 1
    assert workflows_cache.MSG_PLAIN_CACHE in capsys.readouterr().err
    assert any(workflows_cache.MSG_PLAIN_CACHE in m for _, m in workflows._check_text(".github/workflows/w.yml", text))


@pytest.mark.parametrize(
    "if_line",
    [
        "",
        "        if: ${{ !cancelled() }}\n",
        "        if: ${{ github.event_name == 'push' }}\n",
        "        if: ${{ github.ref == 'refs/heads/main' }}\n",
        "        if: ${{ github.event_name == 'push' && github.ref == 'refs/heads/main' || true }}\n",
    ],
)
def test_ungated_cache_save_on_large_path_is_rejected(repo, monkeypatch, capsys, if_line):
    step = (
        f"      - name: Save pip\n{if_line}"
        "        uses: actions/cache/save@55cc8345863c7cc4c66a329aec7e433d2d1c52a9\n"
        "        with:\n          path: ~/.cache/pip\n          key: pip-k"
    )
    text = with_job(f"    runs-on: ubuntu-latest\n    steps:\n{step}")
    write(repo, ".github/workflows/w.yml", text)
    assert run(monkeypatch, ".github/workflows/w.yml") == 1
    assert workflows_cache.MSG_UNSAFE_CACHE_SAVE in capsys.readouterr().err
    assert any(
        workflows_cache.MSG_UNSAFE_CACHE_SAVE in m for _, m in workflows._check_text(".github/workflows/w.yml", text)
    )


def test_restore_and_main_gated_save_and_small_cache_pass(repo, monkeypatch):
    steps = (
        "      - id: cache-pip\n"
        "        uses: actions/cache/restore@55cc8345863c7cc4c66a329aec7e433d2d1c52a9\n"
        "        with:\n          path: ~/.cache/pip\n          key: pip-k\n"
        "      - name: Save pip\n"
        "        if: ${{ !cancelled() && github.event_name == 'push' && github.ref == 'refs/heads/main' "
        "&& steps.cache-pip.outputs.cache-hit != 'true' }}\n"
        "        uses: actions/cache/save@55cc8345863c7cc4c66a329aec7e433d2d1c52a9\n"
        "        with:\n          path: ~/.cache/pip\n          key: pip-k\n"
        "      - uses: actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9\n"
        "        with:\n          path: work/small-stamp\n          key: small-k\n"
        "      # uses: actions/cache@abc with path: ~/.cache/pip\n"
        "      - run: |\n          echo 'uses: actions/cache@abc path: ~/.cache/pip'\n"
    )
    text = with_job(f"    runs-on: ubuntu-latest\n    steps:\n{steps}")
    write(repo, ".github/workflows/w.yml", text)
    assert run(monkeypatch, ".github/workflows/w.yml") == 0
    assert workflows._check_text(".github/workflows/w.yml", text) == []


def test_flow_and_yaml_structural_cache_checks(repo, monkeypatch):
    flow = '      - { uses: actions/cache@abc, with: { path: "~/.cache/pip", key: k } }'
    text = with_job(f"    runs-on: ubuntu-latest\n    steps:\n{flow}")
    write(repo, ".github/workflows/w.yml", text)
    assert run(monkeypatch, ".github/workflows/w.yml") == 1
    assert any(workflows_cache.MSG_PLAIN_CACHE in m for _, m in workflows._check_text(".github/workflows/w.yml", text))

    problems: list[tuple[str, str]] = []
    workflows_cache.check_yaml_step("w.yml", {"uses": 123}, problems)
    workflows_cache.check_yaml_step("w.yml", {"uses": "actions/checkout@abc"}, problems)
    workflows_cache.check_yaml_step("w.yml", {"uses": "actions/cache@abc", "with": {"path": 42}}, problems)
    workflows_cache.check_yaml_step("w.yml", {"uses": "actions/cache@abc", "with": {"path": ["~/.gradle"]}}, problems)
    workflows_cache.check_yaml_step(
        "w.yml",
        {"uses": "actions/cache/save@abc", "with": {"path": "~/Library/Caches/org.swift.swiftpm"}},
        problems,
    )
    assert [tag for tag, _ in problems] == ["large-cache", "large-cache-save"]
