# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import sys

import pytest
import workflows
import workflows_cache
from conftest import write

GOOD = """name: ok
on:
  pull_request:
permissions: {}
jobs:
  a:
    runs-on: ubuntu-latest
    permissions:
      contents: read
    steps:
      - env:
          TITLE: ${{ github.event.pull_request.title }}
        run: |
          echo "$TITLE"
"""


def run(monkeypatch, *files):
    monkeypatch.setattr(sys, "argv", ["workflows.py", *files])
    return workflows.main()


def with_job(extra: str) -> str:
    return f"name: t\non: push\njobs:\n  a:\n{extra}\n"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (with_job("    permissions:\n      statuses: write\n    runs-on: ubuntu-latest"), "statuses: write"),
        ("name: t\non: push\npermissions: write-all\njobs: {}\n", "statuses: write"),
        ("name: t\non: push\n'permissions': write-all\njobs: {}\n", "statuses: write"),
        ('name: t\non: push\n"permissions": "write-all"\njobs: {}\n', "statuses: write"),
        (with_job("    runs-on: self-hosted"), "self-hosted"),
        (with_job("    runs-on: [self-hosted, linux]"), "self-hosted"),
        (
            with_job(
                "    runs-on: ubuntu-latest\n    steps:\n      - run: echo ${{ github.event.head_commit.message }}"
            ),
            "github.event",
        ),
        (
            with_job(
                '    runs-on: ubuntu-latest\n    steps:\n      - "run": echo ${{ github.event.pull_request.title }}'
            ),
            "github.event",
        ),
        (
            with_job(
                "    runs-on: ubuntu-latest\n    steps:\n      - 'run': |\n"
                "          echo ${{ github.event.pull_request.title }}"
            ),
            "github.event",
        ),
        (
            with_job(
                "    runs-on: ubuntu-latest\n    steps:\n      - run: |\n          echo hi\n"
                "          echo '${{ github.event.pull_request.title }}'"
            ),
            "github.event",
        ),
    ],
)
def test_each_forbidden_pattern_is_rejected(repo, monkeypatch, capsys, text, message):
    write(repo, ".github/workflows/w.yml", text)
    assert run(monkeypatch, ".github/workflows/w.yml") == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "step",
    [
        "      - uses: anthropics/claude-code-action@v1",
        "      - uses: anthropics/claude-code-security-review@abc",
        "      - uses: google-github-actions/run-gemini-cli@v0",
        "      - uses: github/copilot-setup@v1",
        "      - uses: openai/codex-action@v1",
        "      - uses: actions/ai-inference@v1",
        "      - uses: coderabbitai/ai-pr-reviewer@latest",
        "      - run: curl https://api.anthropic.com/v1/messages",
        "      - run: npm install -g @anthropic-ai/claude-code",
        "      - run: pip install openai",
        "      - env:\n          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}\n        run: true",
        "      - run: curl https://models.github.ai/inference/chat",
    ],
)
def test_llm_services_are_rejected(repo, monkeypatch, capsys, step):
    write(repo, ".github/workflows/w.yml", with_job(f"    runs-on: ubuntu-latest\n    steps:\n{step}"))
    assert run(monkeypatch, ".github/workflows/w.yml") == 1
    assert "LLM service" in capsys.readouterr().err


def test_ordinary_actions_and_commented_llm_mentions_pass(repo, monkeypatch):
    steps = (
        "      - uses: actions/checkout@abc\n"
        "      # anthropics/claude-code-action is not used\n"
        "      - run: pip install pytest\n"
    )
    write(repo, ".github/workflows/w.yml", with_job(f"    runs-on: ubuntu-latest\n    steps:\n{steps}"))
    assert run(monkeypatch, ".github/workflows/w.yml") == 0


def test_allowed_workflow_passes_and_env_indirection_is_fine(repo, monkeypatch):
    write(repo, ".github/workflows/w.yml", GOOD)
    assert run(monkeypatch, ".github/workflows/w.yml") == 0


def test_mentions_in_comments_and_outside_run_do_not_count(repo, monkeypatch):
    text = GOOD + "      # a self-hosted runner and statuses: write would be refused\n"
    text += "      - name: ${{ github.event.pull_request.number }}\n        run: true\n"
    write(repo, ".github/workflows/w.yml", text)
    assert run(monkeypatch, ".github/workflows/w.yml") == 0


def test_files_outside_the_workflow_directory_are_ignored(repo, monkeypatch):
    write(repo, "other/w.yml", "runs-on: self-hosted\n")
    assert run(monkeypatch, "other/w.yml") == 0


def test_without_arguments_checks_the_tracked_workflows(repo, monkeypatch):
    write(repo, ".github/workflows/w.yml", with_job("    runs-on: self-hosted"))
    assert run(monkeypatch) == 1


TARGET = "name: t\non:\n  pull_request_target:\njobs:\n  a:\n    runs-on: ubuntu-latest\n    steps:\n{step}\n"


@pytest.mark.parametrize(
    "step",
    [
        "      - uses: actions/checkout@abc\n        with:\n          ref: ${{ github.event.pull_request.head.sha }}",
        "      - uses: actions/checkout@abc\n        with:\n          ref: ${{ github.head_ref }}",
        "      - uses: actions/checkout@abc\n        with:\n          ref: refs/pull/1/merge",
        '      - run: |\n          echo "a #b" && git fetch origin refs/pull/1/head',
    ],
)
def test_pull_request_target_must_not_touch_the_head(repo, monkeypatch, capsys, step):
    write(repo, ".github/workflows/w.yml", TARGET.format(step=step))
    assert run(monkeypatch, ".github/workflows/w.yml") == 1
    assert "head of the pull request" in capsys.readouterr().err


def test_pull_request_target_on_the_base_and_head_outside_it_pass(repo, monkeypatch):
    base = "      - uses: actions/checkout@abc\n        with:\n          ref: main  # not pull_request.head\n"
    write(repo, ".github/workflows/w.yml", TARGET.format(step=base))
    write(repo, ".github/workflows/x.yml", GOOD.replace("echo", "echo $X # pull_request.head.sha"))
    other = "name: t\non: pull_request\njobs:\n  a:\n    steps:\n      - with:\n          ref: ${{ github.head_ref }}\n"
    write(repo, ".github/workflows/y.yml", other)
    assert run(monkeypatch, *(f".github/workflows/{n}.yml" for n in "wxy")) == 0


@pytest.mark.parametrize(
    "on_block",
    [
        "on: pull_request_target\n",
        "on: [push, pull_request_target]\n",
        "on:\n  - push\n  - pull_request_target\n",
        "on:\n- pull_request_target\n",
    ],
)
def test_pull_request_target_scalar_and_sequence_forms_are_caught(repo, monkeypatch, capsys, on_block):
    text = (
        f"name: t\n{on_block}jobs:\n  a:\n    runs-on: ubuntu-latest\n    steps:\n"
        "      - uses: actions/checkout@abc\n        with:\n          ref: ${{ github.head_ref }}\n"
    )
    write(repo, ".github/workflows/w.yml", text)
    assert run(monkeypatch, ".github/workflows/w.yml") == 1
    assert "head of the pull request" in capsys.readouterr().err


@pytest.mark.parametrize(
    "perm_line",
    [
        "    permissions: { statuses: write }",
        "    permissions: { contents: read, statuses: write }",
        '    permissions: { "statuses": "write" }',
    ],
)
def test_inline_flow_mapping_statuses_write_is_caught(repo, monkeypatch, capsys, perm_line):
    write(repo, ".github/workflows/w.yml", with_job(f"{perm_line}\n    runs-on: ubuntu-latest"))
    assert run(monkeypatch, ".github/workflows/w.yml") == 1
    assert "statuses: write" in capsys.readouterr().err


@pytest.mark.parametrize(
    "step",
    [
        "      - run: |\n          echo ${{\n            github.event.pull_request.title\n          }}",
        "      - run: |2-\n          echo ${{ github.event.pull_request.title }}",
        "      - run:\n          echo ${{ github.event.pull_request.title }}",
        "      - run: echo\n          ${{ github.event.pull_request.title }}",
    ],
)
def test_multiline_expressions_and_run_scalar_forms_are_caught(repo, monkeypatch, capsys, step):
    write(repo, ".github/workflows/w.yml", with_job(f"    runs-on: ubuntu-latest\n    steps:\n{step}"))
    assert run(monkeypatch, ".github/workflows/w.yml") == 1
    assert "github.event" in capsys.readouterr().err


def test_github_event_outside_expression_in_run_block_is_not_flagged(repo, monkeypatch):
    step = '      - run: |\n          echo "${{ steps.a.outputs.b }}"\n          # github.event is passed through env\n'
    write(repo, ".github/workflows/w.yml", with_job(f"    runs-on: ubuntu-latest\n    steps:\n{step}"))
    assert run(monkeypatch, ".github/workflows/w.yml") == 0


@pytest.mark.parametrize(
    "step",
    [
        "      - run: echo ${{ github['event'].pull_request.title }}",
        '      - run: echo ${{ github["event"]["pull_request"]["title"] }}',
        "      - run: echo ${{ github [ 'event' ] .pull_request.title }}",
        '      - run: "echo\n        ${{ github.event.pull_request.title }}"',
        "      - run: 'echo\n        ${{ github.event.pull_request.title }}'",
        '      - name: x\n        run: "echo\n        ${{ github.event.pull_request.title }}"',
    ],
)
def test_bracket_notation_and_multiline_quoted_run_scalars_are_caught(repo, monkeypatch, capsys, step):
    write(repo, ".github/workflows/w.yml", with_job(f"    runs-on: ubuntu-latest\n    steps:\n{step}"))
    assert run(monkeypatch, ".github/workflows/w.yml") == 1
    assert "github.event" in capsys.readouterr().err


def test_single_line_quoted_run_does_not_swallow_following_env(repo, monkeypatch):
    step = '      - run: "echo ok"\n        env:\n          TITLE: ${{ github.event.pull_request.title }}\n'
    write(repo, ".github/workflows/w.yml", with_job(f"    runs-on: ubuntu-latest\n    steps:\n{step}"))
    assert run(monkeypatch, ".github/workflows/w.yml") == 0


@pytest.mark.parametrize(
    "text",
    [
        "{ name: t, on: push, permissions: write-all, jobs: {} }\n",
        "name: t\non: push\njobs:\n  a: { permissions: write-all, runs-on: ubuntu-latest }\n",
        'name: t\non: push\njobs:\n  a: { "permissions": "write-all", runs-on: ubuntu-latest }\n',
    ],
)
def test_flow_style_write_all_is_caught(repo, monkeypatch, capsys, text):
    write(repo, ".github/workflows/w.yml", text)
    assert run(monkeypatch, ".github/workflows/w.yml") == 1
    assert "statuses: write" in capsys.readouterr().err


@pytest.mark.parametrize(
    "step",
    [
        "      - uses: actions/checkout@abc\n        with:\n          ref: ${{ github['head_ref'] }}",
        '      - uses: actions/checkout@abc\n        with:\n          ref: ${{ github["head_ref"] }}',
        (
            "      - uses: actions/checkout@abc\n        with:\n"
            "          ref: ${{ github.event.pull_request['head'].sha }}"
        ),
        (
            "      - uses: actions/checkout@abc\n        with:\n"
            '          ref: ${{ github.event["pull_request"]["head"]["sha"] }}'
        ),
    ],
)
def test_pull_request_target_bracket_notation_head_is_caught(repo, monkeypatch, capsys, step):
    write(repo, ".github/workflows/w.yml", TARGET.format(step=step))
    assert run(monkeypatch, ".github/workflows/w.yml") == 1
    assert "head of the pull request" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            with_job(
                "    runs-on: ubuntu-latest\n    steps:\n"
                '      - { name: pwn, run: "echo ${{ github.event.pull_request.title }}" }'
            ),
            "github.event",
        ),
        (
            with_job(
                "    runs-on: ubuntu-latest\n    steps:\n"
                '      - name: x\n        run: "echo\n${{ github.event.pull_request.title }}"'
            ),
            "github.event",
        ),
        (
            with_job(
                "    runs-on: ubuntu-latest\n    steps:\n"
                "      - name: x\n        run: 'echo\n  ${{ github.event.pull_request.title }}'"
            ),
            "github.event",
        ),
        (
            with_job("    permissions:\n      statuses:\n        write\n    runs-on: ubuntu-latest"),
            "statuses: write",
        ),
        ("name: t\non: push\npermissions:\n  write-all\njobs: {}\n", "statuses: write"),
    ],
)
def test_flow_mapping_dedented_run_and_multiline_permissions_are_caught(repo, monkeypatch, capsys, text, message):
    write(repo, ".github/workflows/w.yml", text)
    assert run(monkeypatch, ".github/workflows/w.yml") == 1
    assert message in capsys.readouterr().err
    assert any(message in msg for _, msg in workflows._check_text(".github/workflows/w.yml", text))


def test_flow_mapping_safe_run_with_env_passes(repo, monkeypatch):
    step = '      - { name: ok, run: "echo ok", env: { TITLE: "${{ github.event.pull_request.title }}" } }'
    text = with_job(f"    runs-on: ubuntu-latest\n    steps:\n{step}")
    write(repo, ".github/workflows/w.yml", text)
    assert run(monkeypatch, ".github/workflows/w.yml") == 0
    assert workflows._check_text(".github/workflows/w.yml", text) == []


def test_structural_yaml_checks_cover_all_rules(monkeypatch):
    import types

    class FakeYamlError(Exception):
        pass

    def with_doc(doc):
        monkeypatch.setattr(workflows, "yaml", types.SimpleNamespace(safe_load=lambda _: doc, YAMLError=FakeYamlError))

    with_doc(
        {
            True: ["pull_request_target"],
            "permissions": "write-all",
            "env": {"KEY": "ANTHROPIC_API_KEY"},
            "jobs": {
                "a": {
                    "permissions": {"statuses": "write"},
                    "runs-on": ["self-hosted", "linux"],
                    "uses": "anthropics/claude-code-action@v1",
                    "steps": [
                        "non-dict-ignored",
                        {"run": "echo ${{ github.event.pull_request.title }}", "uses": "openai/codex-action@v1"},
                    ],
                },
                "b": {"runs-on": "ubuntu-latest", "with": {"ref": "${{ github.head_ref }}"}},
            },
        }
    )
    problems = workflows.check_file(".github/workflows/w.yml", "name: x\n")
    joined = "\n".join(problems)
    assert "statuses: write" in joined
    assert "self-hosted" in joined
    assert workflows.MSG_LLM in joined
    assert "github.event" in joined
    assert "pull_request_target" in joined

    with_doc({"on": "pull_request_target", "jobs": {"j": {"runs-on": "ubuntu-latest"}}})
    assert workflows.check_file(".github/workflows/w.yml", "name: x\n") == []

    with_doc({"on": {"pull_request_target": {}}, "jobs": {"j": {"runs-on": "ubuntu-latest"}}})
    assert workflows.check_file(".github/workflows/w.yml", "name: x\n") == []

    with_doc(["not-a-dict"])
    assert workflows.check_file(".github/workflows/w.yml", "name: x\n") == []

    def boom(_):
        raise FakeYamlError("bad yaml")

    monkeypatch.setattr(workflows, "yaml", types.SimpleNamespace(safe_load=boom, YAMLError=FakeYamlError))
    err = workflows.check_file(".github/workflows/w.yml", "name: x\n")
    assert len(err) == 1 and "could not parse workflow YAML: bad yaml" in err[0]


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


def test_yaml_missing_or_invalid_fails_closed(repo, monkeypatch, capsys):
    write(repo, ".github/workflows/good.yml", GOOD)
    with monkeypatch.context() as mp:
        mp.setattr(workflows, "yaml", None)
        assert run(mp, ".github/workflows/good.yml") == 1
    assert "PyYAML is required" in capsys.readouterr().err
    write(repo, ".github/workflows/broken.yml", "name: [unterminated\n")
    assert run(monkeypatch, ".github/workflows/broken.yml") == 1
    assert "could not parse workflow YAML" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("name: t\non: push\npermissions: &p write-all\njobs: {}\n", "statuses: write"),
        (with_job("    permissions:\n      statuses: &s write\n    runs-on: ubuntu-latest"), "statuses: write"),
        (
            with_job(
                "    runs-on: ubuntu-latest\n    steps:\n"
                '      - { uses: "actions/cache@abc", with: { path: "~/.cache/pip", key: k } }'
            ),
            workflows_cache.MSG_PLAIN_CACHE,
        ),
        (
            with_job(
                '    runs-on: ubuntu-latest\n    steps:\n      - run: "\\u0024{{ github.event.pull_request.title }}"'
            ),
            "github.event",
        ),
    ],
)
def test_yaml_ast_catches_anchors_flow_cache_and_unicode_escapes(repo, monkeypatch, capsys, text, expected):
    assert workflows.yaml is not None
    write(repo, ".github/workflows/w.yml", text)
    assert run(monkeypatch, ".github/workflows/w.yml") == 1
    assert expected in capsys.readouterr().err
