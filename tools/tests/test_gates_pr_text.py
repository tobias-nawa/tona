# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import io
import json
import urllib.error
from pathlib import Path

import pr_text
import pytest

TEMPLATE = Path(__file__).resolve().parents[2] / ".github/PULL_REQUEST_TEMPLATE.md"
ASSISTED = "\nAssisted-by: Claude Code:claude-sonnet-5-5\n"


def text(line: str, tail: str = "") -> str:
    head = "## What and why\n\nSomething.\n\n## Models\n\nn/a\n\n"
    return f"{head}## AI use\n\n{line}\n\nBy opening this pull request I confirm.\n{tail}"


def test_none_passes_in_any_case():
    assert pr_text.check(text("AI use: none")) == []
    assert pr_text.check(text("ai use: None.")) == []


def test_a_tool_with_an_assisted_by_line_passes():
    assert pr_text.check(text("AI use: Claude Code, first draft of the tests", ASSISTED)) == []


def test_a_tool_without_an_assisted_by_line_fails():
    found = pr_text.check(text("AI use: Claude Code, first draft of the tests"))
    assert any("Assisted-by: <agent>:<model>" in p for p in found)


def test_an_assisted_by_line_inside_a_comment_does_not_count():
    tail = "\n<!-- Assisted-by: Claude Code:claude-sonnet-5-5 -->\n"
    found = pr_text.check(text("AI use: Claude Code, first draft", tail))
    assert any("Assisted-by: <agent>:<model>" in p for p in found)


def test_none_with_an_assisted_by_line_fails():
    assert any("contradicts" in p for p in pr_text.check(text("AI use: none", ASSISTED)))


@pytest.mark.parametrize("line", ["AI use: Claude", "AI use: x."])
def test_a_too_short_line_fails(line):
    assert any("must be `none`" in p for p in pr_text.check(text(line, ASSISTED)))


def test_an_empty_line_fails():
    assert any("must be `none`" in p for p in pr_text.check(text("AI use:", ASSISTED)))


def test_no_line_and_two_lines_fail():
    assert any("found 0" in p for p in pr_text.check("## AI use\n\nnothing\n"))
    both = text("AI use: none", "\nAI use: none\n")
    assert any("found 2" in p for p in pr_text.check(both))


def test_a_line_inside_a_comment_does_not_count():
    assert any("found 0" in p for p in pr_text.check("<!--\nAI use: none\n-->\n"))


def test_the_unedited_template_fails():
    assert pr_text.check(TEMPLATE.read_text(encoding="utf-8"))


def test_the_template_filled_in_passes():
    filled = TEMPLATE.read_text(encoding="utf-8").replace("\nAI use:\n", "\nAI use: none\n")
    filled = filled.replace("\n| | | |\n", "\n| qwen3-8b | Q4_K_M | decode |\n")
    assert pr_text.check(filled) == []


def test_trailer_rules_apply_to_the_text():
    body = text("AI use: Claude Code, first draft", ASSISTED) + "\nCo-Authored-By: Claude <noreply@anthropic.com>\n"
    found = pr_text.check(body)
    assert len(found) == 1
    assert "pull request text" in found[0]


def test_main_reads_env_and_skips_dependabot(monkeypatch, capsys):
    monkeypatch.setenv("PR_BODY", "bump")
    monkeypatch.delenv("PR_AUTHOR", raising=False)
    assert pr_text.main([]) == 1
    monkeypatch.setenv("PR_AUTHOR", "dependabot[bot]")
    assert pr_text.main([]) == 0
    monkeypatch.setenv("PR_AUTHOR", "someone")
    monkeypatch.setenv("PR_BODY", text("AI use: none"))
    assert pr_text.main([]) == 0
    assert "ok" in capsys.readouterr().out


def closing(title: str, tail: str, line: str = "AI use: none") -> list[str]:
    return pr_text.check(text(line, tail), title)


@pytest.mark.parametrize("keyword", ["Closes", "fixes", "Resolves:", "CLOSES"])
def test_a_closing_keyword_with_the_number_of_the_title_passes(keyword):
    assert closing("fix(server): stop the stall (#12)", f"\n{keyword} #12\n") == []


def test_feat_fix_perf_and_breaking_need_a_closing_keyword():
    for title in ("feat: add x (#3)", "fix: y (#3)", "perf(gpu): z (#3)", "refactor!: w (#3)"):
        assert any("Closes #3" in p for p in closing(title, "")), title


def test_other_types_need_no_closing_keyword():
    for title in ("docs: fix a typo", "ci: tweak (#3)", "test: add (#3)", "chore: x", "build(deps): y", "revert: z"):
        assert closing(title, "") == [], title


def test_the_number_must_match_the_title():
    assert any("does not close #3" in p for p in closing("fix: y (#3)", "\nCloses #4\n"))


def test_the_template_line_without_a_number_does_not_count():
    assert closing("fix: y (#3)", "\nCloses #\n")


def test_a_keyword_inside_a_comment_does_not_count():
    assert closing("fix: y (#3)", "\n<!-- Closes #3 -->\n")


def test_main_reads_the_title(monkeypatch):
    monkeypatch.delenv("PR_AUTHOR", raising=False)
    monkeypatch.setenv("PR_TITLE", "feat: add x (#3)")
    monkeypatch.setenv("PR_BODY", text("AI use: none"))
    assert pr_text.main([]) == 1
    monkeypatch.setenv("PR_BODY", text("AI use: none", "\nCloses #3\n"))
    assert pr_text.main([]) == 0


class Response:
    def __init__(self, labels):
        self.payload = json.dumps({"labels": [{"name": n} for n in labels]}).encode()

    def __enter__(self):
        return io.BytesIO(self.payload)

    def __exit__(self, *exc):
        return False


def fake_api(monkeypatch, outcome):
    def urlopen(request, timeout):
        if isinstance(outcome, Exception):
            raise outcome
        return Response(outcome)

    monkeypatch.setattr(pr_text, "_open_url", urlopen)


def accepted(title="feat: add x (#3)", association="NONE"):
    return pr_text.accepted_problems(title, association, "o/r", "token")


def test_an_outside_feat_needs_the_accepted_label(monkeypatch):
    fake_api(monkeypatch, ["bug"])
    found, warnings = accepted()
    assert warnings == [] and "no label `accepted`" in found[0]
    fake_api(monkeypatch, ["bug", "accepted"])
    assert accepted() == ([], [])
    assert accepted("perf: faster (#3)") == ([], [])


def test_maintainers_and_other_types_skip_the_label_check(monkeypatch):
    fake_api(monkeypatch, [])
    for association in ("OWNER", "MEMBER", "COLLABORATOR"):
        assert accepted(association=association) == ([], [])
    assert accepted("fix: y (#3)") == ([], [])
    assert accepted("docs: z") == ([], [])


def test_a_missing_issue_is_a_finding_and_a_network_error_a_warning(monkeypatch):
    fake_api(monkeypatch, urllib.error.HTTPError("u", 404, "nf", {}, None))
    assert "does not exist" in accepted()[0][0]
    fake_api(monkeypatch, urllib.error.HTTPError("u", 403, "rate", {}, None))
    found, warnings = accepted()
    assert found == [] and "HTTP 403" in warnings[0]
    fake_api(monkeypatch, urllib.error.URLError("offline"))
    assert accepted()[0] == []


def test_main_online_reports_a_missing_label(monkeypatch):
    fake_api(monkeypatch, [])
    monkeypatch.delenv("PR_AUTHOR", raising=False)
    monkeypatch.setenv("PR_AUTHOR_ASSOCIATION", "NONE")
    monkeypatch.setenv("PR_TITLE", "feat: add x (#3)")
    monkeypatch.setenv("PR_BODY", text("AI use: none", "\nCloses #3\n"))
    assert pr_text.main(["--online"]) == 1
    assert pr_text.main([]) == 0


@pytest.mark.parametrize("section", ["n/a", "N/A.", "| Model | File | Measured |\n|---|---|---|\n| m | q | decode |"])
def test_a_models_section_with_content_passes(section):
    body = text("AI use: none").replace("n/a\n\n## AI use", f"{section}\n\n## AI use")
    assert pr_text.check(body) == []


@pytest.mark.parametrize("section", ["", "| Model | File | Measured |\n|---|---|---|\n| | | |", "<!-- n/a -->"])
def test_an_empty_models_section_fails(section):
    body = text("AI use: none").replace("n/a\n\n## AI use", f"{section}\n\n## AI use")
    assert any("Models" in p for p in pr_text.check(body))


def test_a_missing_models_section_fails():
    body = text("AI use: none").replace("## Models\n\nn/a\n\n", "")
    assert any("`## Models` is missing" in p for p in pr_text.check(body))


def test_change_type_none_may_omit_models_section():
    body = "## What and why\n\nFix typo.\n\nChange type: none\n\n## AI use\n\nAI use: none\n"
    assert pr_text.check(body) == []
    template_none = TEMPLATE.read_text(encoding="utf-8").replace("Change type: <!--", "Change type: none <!--", 1)
    template_none = template_none.replace("\nAI use:\n", "\nAI use: none\n")
    assert pr_text.check(template_none) == []


def test_engine_change_type_still_requires_models_section():
    body = "## What and why\n\nFaster kernel.\n\nChange type: technique\n\n## AI use\n\nAI use: none\n"
    assert any("`## Models` is missing" in p for p in pr_text.check(body))


def test_redirect_handler_and_open_url(monkeypatch):
    import urllib.request

    handler = pr_text._SameOriginAuthRedirectHandler()
    req = urllib.request.Request(
        "https://api.github.com/repos/o/r/issues/1",
        headers={"Authorization": "Bearer gh-tok", "Cookie": "sid=1"},
    )
    same = handler.redirect_request(req, None, 302, "Found", {}, "https://api.github.com:443/repos/o/r/issues/2")
    assert same is not None and same.get_header("Authorization") == "Bearer gh-tok"

    cross = handler.redirect_request(req, None, 302, "Found", {}, "https://other.example/issues/2")
    assert cross is not None
    assert "authorization" not in {k.lower() for k in (*cross.headers, *cross.unredirected_hdrs)}
    assert "cookie" not in {k.lower() for k in (*cross.headers, *cross.unredirected_hdrs)}

    with pytest.raises(urllib.error.HTTPError, match="refused redirect"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://api.github.com/repos/o/r/issues/2")

    class _FakeOpener:
        def open(self, r, timeout=0):
            assert r is req and timeout == 7
            return Response(["accepted"])

    monkeypatch.setattr(pr_text.urllib.request, "build_opener", lambda *h: _FakeOpener())
    with pr_text._open_url(req, timeout=7) as resp:
        assert json.load(resp)["labels"] == [{"name": "accepted"}]


def test_accepted_problems_checks_all_refs_in_multi_issue_title(monkeypatch):
    seen: list[str] = []
    outcomes = {
        "10": ["accepted"],
        "20": ["accepted", "enhancement"],
        "999": ["bug"],
        "404": urllib.error.HTTPError("u", 404, "not found", {}, None),
        "500": urllib.error.HTTPError("u", 500, "server error", {}, None),
    }

    def fake_open(request, timeout):
        seen.append(request.full_url)
        issue = request.full_url.rsplit("/", 1)[-1]
        outcome = outcomes[issue]
        if isinstance(outcome, Exception):
            raise outcome
        return Response(outcome)

    monkeypatch.setattr(pr_text, "_open_url", fake_open)

    found, warnings = accepted("feat(engine): add feature (#10) (#999)")
    assert warnings == []
    assert len(found) == 1 and "#999" in found[0] and "no label `accepted`" in found[0]

    found, warnings = accepted("feat(engine): add feature (#10) (#404)")
    assert warnings == []
    assert len(found) == 1 and "#404" in found[0] and "does not exist" in found[0]

    found, warnings = accepted("perf(engine): speed up (#10) (#999) (#500)")
    assert len(found) == 1 and "#999" in found[0]
    assert len(warnings) == 1 and "#500" in warnings[0]

    seen.clear()
    assert accepted("feat(engine): add feature (#10) (#20) (#10)") == ([], [])
    assert [u.rsplit("/", 1)[-1] for u in seen] == ["10", "20"]


MODEL_WORK = (
    "Model work: #1700\nCloses points: gpu-cross-check/cuda-linux, tool-calls/cuda-linux\n"
    "Open points: gpu-cross-check/metal (needs a Mac)\n"
)


def test_the_template_carries_a_one_line_model_work_entry():
    visible = pr_text.COMMENT.sub("", TEMPLATE.read_text(encoding="utf-8"))
    assert [line for line in visible.splitlines() if line.startswith("Model work:")] == ["Model work: n/a "]


def test_model_work_lines_and_the_old_template_both_pass():
    old = text("AI use: none")  # a pull request written before the Model work line
    assert pr_text.check(old) == []
    filled = TEMPLATE.read_text(encoding="utf-8").replace("\nAI use:\n", "\nAI use: none\n")
    filled = filled.replace("\n| | | |\n", "\n| qwen3-8b | Q4_K_M | decode |\n")
    assert pr_text.check(filled.replace("Model work: n/a ", MODEL_WORK + "<!--", 1)) == []
    row = "| Model | File | Measured |\n|---|---|---|\n| m | q | decode |"
    assert pr_text.check(old.replace("n/a\n\n## AI use", f"{row}\n\n{MODEL_WORK}\n## AI use")) == []
