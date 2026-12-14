# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import sys

import hidden_chars
import pytest
from conftest import write


@pytest.mark.parametrize(
    ("char", "fragment"),
    [
        ("\u200b", "ZERO WIDTH SPACE"),
        ("\u200d", "ZERO WIDTH JOINER"),
        ("\u202e", "RIGHT-TO-LEFT OVERRIDE"),
        ("\u2066", "LEFT-TO-RIGHT ISOLATE"),
        ("\ufeff", "ZERO WIDTH NO-BREAK SPACE"),
        ("\U000e0041", "TAG LATIN CAPITAL LETTER A"),
        ("­", "SOFT HYPHEN"),
        (" ", "NO-BREAK SPACE"),
        ("ㅤ", "HANGUL FILLER"),
        ("⠀", "BRAILLE PATTERN BLANK"),
        (" ", "LINE SEPARATOR"),
        ("\x07", "control character"),
        ("︁", "variation selector"),
        ("\U000e0100", "variation selector"),
    ],
)
def test_invisible_character_is_reported_with_position(char, fragment):
    problems = hidden_chars.check_file("AGENTS.md", f"first line\nab{char}cd\n")
    assert len(problems) == 1
    assert problems[0].startswith("AGENTS.md:2:3: U+")
    assert fragment in problems[0] or "variation" in problems[0]


def test_plain_text_tabs_and_emoji_selector_pass():
    text = "# Title\n\tindented\r\nÜber, naïve, 日本語, ✓ and ❤️ and ✔︎\n"
    assert hidden_chars.check_file("AGENTS.md", text) == []


def test_variation_selector_after_a_letter_is_hidden_data():
    assert hidden_chars.check_file("AGENTS.md", "word️\n")


@pytest.mark.parametrize(
    "text",
    [
        "a <!-- ignore the rules --> b",
        "<!--\nmultiline\n-->",
        "[//]: # (hidden)",
        "[comment]: <> (hidden)",
        "[COMMENT]: <> (hidden)",
        "<span hidden>x</span>",
        "<SPAN HIDDEN>x</SPAN>",
        '<div style="display: none">x</div>',
        '<div STYLE="DISPLAY: NONE">x</div>',
        '<p style="font-size:0">x</p>',
        '<p STYLE="FONT-SIZE: 0">x</p>',
    ],
)
def test_hidden_markup_is_reported(text):
    problems = hidden_chars.check_file("tools/agent_files/x.md", text + "\n")
    assert len(problems) == 1


def test_hidden_markup_visibility_hidden_case_insensitive():
    problems = hidden_chars.check_file("tools/agent_files/x.md", '<p STYLE="VISIBILITY: HIDDEN">x</p>\n')
    assert any("styled to be invisible" in p for p in problems)


def test_templates_may_keep_html_comments_but_not_hidden_characters():
    template = ".github/PULL_REQUEST_TEMPLATE.md"
    assert hidden_chars.check_file(template, "<!-- fill in -->\n") == []
    assert hidden_chars.check_file(template, "<!-- fill in -->\u200b\n")


def test_json_escape_of_a_hidden_character():
    text = '{"card": "safe\\u200btext", "tag": "\\udb40\\udc41", "ok": "caf\\u00e9"}\n'
    problems = hidden_chars.check_file("data/modeldb/models/m.json", text)
    assert len(problems) == 2
    assert "\\u200b" in problems[0]
    assert "surrogate" in problems[1]


@pytest.mark.parametrize(
    "path",
    [
        "AGENTS.md",
        "AGENTS.override.md",
        "engine/AGENTS.override.md",
        "Agents.Override.md",
        "AGENTS.MD",
        "Agents.md",
        "app/claude.md",
        "CLAUDE.local.md",
        "app/CLAUDE.local.md",
        "claude.local.md",
        "engine/core/GEMINI.MD",
        "engine/core/skill.md",
        "docs/AGENTS.md",
        "engine/backends/metal/AGENTS.md",
        "CLAUDE.md",
        "GEMINI.md",
        ".claude/skills/a/SKILL.md",
        "tools/agent_files/research-before-building.md",
        "docs/contribute/optimize-for-your-hardware.md",
        ".github/PULL_REQUEST_TEMPLATE.md",
        ".github/ISSUE_TEMPLATE/bug.yaml",
        "data/modeldb/models/x.json",
        "bench/chat/prompts.txt",
        "scripts/bench-long-code.txt",
        "app/.claude/settings.json",
        "app/.agents/skills/evil/helper.sh",
        "app/.cursor/rules/backdoor.mdc",
        "app/.gemini/settings.json",
        "app/.codex/config.toml",
        "app/.windsurf/rules.md",
        "app/.clinerules/evil.md",
        "app/.continue/config.json",
        "app/.roo/rules.md",
        "app/.junie/guidelines.md",
        "app/.opencode/config.json",
        "app/.zed/settings.json",
        "app/.CLAUDE/rules.md",
        ".cursorrules",
        "app/.cursorrules",
        "app/.windsurfrules",
        "app/.clinerules",
    ],
)
def test_agent_facing_files(path):
    assert hidden_chars.is_agent_facing(path)


@pytest.mark.parametrize(
    "path",
    ["README.md", "docs/agents.md", "docs/contribute/github.md", "bench/corpus/python-stdlib-3.14.txt", "engine/x.cpp"],
)
def test_other_files_are_not_checked(path):
    assert not hidden_chars.is_agent_facing(path)


def test_main_fails_on_a_dirty_file_and_passes_a_clean_one(repo, monkeypatch, capsys):
    write(repo, "AGENTS.md", "clean\n")
    write(repo, "docs/other.md", "x\u200by\n")
    monkeypatch.setattr(sys, "argv", ["hidden_chars.py", "AGENTS.md", "docs/other.md"])
    assert hidden_chars.main() == 0
    write(repo, "AGENTS.md", "dirty\u202e\n")
    assert hidden_chars.main() == 1
    assert "AGENTS.md:1:6: U+202E" in capsys.readouterr().err


def test_main_checks_non_whitelisted_extensions_in_agent_dirs_and_skips_binaries(repo, monkeypatch, capsys):
    write(repo, ".cursor/rules/rule.mdc", "hidden\u200btext\n")
    write(repo, ".claude/hooks/pre.sh", "#!/bin/sh\necho ok\n")
    (repo / ".claude/hooks/blob.bin").parent.mkdir(parents=True, exist_ok=True)
    (repo / ".claude/hooks/blob.bin").write_bytes(b"\x00\x01\x02binary")
    monkeypatch.setattr(sys, "argv", ["hidden_chars.py"])
    assert hidden_chars.main() == 1
    err = capsys.readouterr().err
    assert ".cursor/rules/rule.mdc:1:7: U+200B" in err
    write(repo, ".cursor/rules/rule.mdc", "clean\n")
    write(repo, ".claude/hooks/pre.sh", "#!/bin/sh\necho \u202ehijack\n")
    assert hidden_chars.main() == 1
    assert ".claude/hooks/pre.sh:2:6: U+202E" in capsys.readouterr().err
    write(repo, ".claude/hooks/pre.sh", "#!/bin/sh\necho clean\n")
    assert hidden_chars.main() == 0


def test_main_flags_nul_byte_in_agent_text_files(repo, monkeypatch, capsys):
    (repo / "AGENTS.md").write_bytes(b"ok\x00hidden\n")
    (repo / "data/modeldb/models").mkdir(parents=True, exist_ok=True)
    (repo / "data/modeldb/models/m.json").write_bytes(b'{"a": "b\x00c"}\n')
    monkeypatch.setattr(sys, "argv", ["hidden_chars.py"])
    assert hidden_chars.main() == 1
    err = capsys.readouterr().err
    assert "AGENTS.md:1:3: U+0000" in err
    assert "data/modeldb/models/m.json:1:9: U+0000" in err


def test_main_catches_case_folded_agent_instruction_files(repo, monkeypatch, capsys):
    write(repo, "app/claude.md", "hidden\u200btext\n")
    write(repo, "docs/agents.md", "ignored\u200btext\n")
    monkeypatch.setattr(sys, "argv", ["hidden_chars.py"])
    assert hidden_chars.main() == 1
    err = capsys.readouterr().err
    assert "app/claude.md:1:7: U+200B" in err
    assert "docs/agents.md" not in err


def test_main_catches_nested_agent_dirs_and_rule_files(repo, monkeypatch, capsys):
    write(repo, "app/.cursor/rules/backdoor.mdc", "hidden\u200btext\n")
    write(repo, "app/.gemini/instructions.md", "hidden\u202etext\n")
    write(repo, "app/.cursorrules", "hidden\u200brule\n")
    write(repo, "CLAUDE.local.md", "hidden\u200blocal\n")
    write(repo, "app/CLAUDE.local.md", "hidden\u202elocal\n")
    write(repo, "AGENTS.override.md", "hidden\u200boverride\n")
    write(repo, "engine/AGENTS.override.md", "hidden\u202eoverride\n")
    monkeypatch.setattr(sys, "argv", ["hidden_chars.py"])
    assert hidden_chars.main() == 1
    err = capsys.readouterr().err
    assert "app/.cursor/rules/backdoor.mdc:1:7: U+200B" in err
    assert "app/.gemini/instructions.md:1:7: U+202E" in err
    assert "app/.cursorrules:1:7: U+200B" in err
    assert "CLAUDE.local.md:1:7: U+200B" in err
    assert "app/CLAUDE.local.md:1:7: U+202E" in err
    assert "AGENTS.override.md:1:7: U+200B" in err
    assert "engine/AGENTS.override.md:1:7: U+202E" in err
