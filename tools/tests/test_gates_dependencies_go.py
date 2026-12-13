# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import dependencies
import pytest
from conftest import write


def test_go_mod_backtick_and_adjacent_quoted_tokens(tmp_path):
    mod = (
        "module example.org/app\n\ngo 1.27.0\n\n"
        "require (\n"
        "\t`golang.org/x/net` v0.40.0\n"
        "\texample.com/ver `v1.2.3`\n"
        "\t`example.com/both``v2.0.0`\n"
        '\t"example.com/dquote""v3.0.0"\n'
        ")\n"
        "require `example.com/single` `v4.0.0`\n"
        "replace `example.com/single`=>`example.com/fork``v4.0.1`\n"
    )
    write(
        tmp_path,
        "app/go.sum",
        "golang.org/x/net v0.40.0 h1:abc=\nexample.com/fork v4.0.1 h1:def=\n",
    )
    names, problems = dependencies.go_mod_file("app/go.mod", mod, tmp_path)
    for mod_name in (
        "golang.org/x/net",
        "example.com/ver",
        "example.com/both",
        "example.com/dquote",
        "example.com/fork",
    ):
        assert mod_name in names
    assert not any("golang.org/x/net" in p for p in problems)
    assert not any("example.com/single" in p for p in problems)
    assert not any("example.com/fork" in p for p in problems)
    assert any("example.com/ver v1.2.3" in p for p in problems)
    assert any("example.com/both v2.0.0" in p for p in problems)
    assert any("example.com/dquote v3.0.0" in p for p in problems)


@pytest.mark.parametrize(
    "bad_mod",
    [
        "module example.org/app\nrequire example.com/onlymod\n",
        "module example.org/app\nrequire example.com/badver 1.0.0\n",
        "module example.org/app\nrequire example.com/extra v1.0.0 extra\n",
        "module example.org/app\nrequire (\n\tnot-a-domain v1.0.0\n)\n",
        "module example.org/app\nrequire (\n\t`unclosed v1.0.0\n)\n",
        'module example.org/app\nrequire (\n\t"example.com/a" "\\x761.0.0"\n)\n',
        "module example.org/app\nrequire\n",
        "module example.org/app\nrequire ( example.com/a v1.0.0 ) trailing\n",
    ],
)
def test_go_mod_malformed_require_fails_closed(tmp_path, bad_mod):
    write(tmp_path, "app/go.sum", "")
    _, problems = dependencies.go_mod_file("app/go.mod", bad_mod, tmp_path)
    assert any("malformed" in p for p in problems)


def test_go_mod_empty_require_block_and_comments_pass(tmp_path):
    mod = "module example.org/app\n\ngo 1.27.0\n\nrequire (\n\t// comment only\n)\nrequire ( )\n"
    write(tmp_path, "app/go.sum", "")
    assert dependencies.go_mod_file("app/go.mod", mod, tmp_path) == ([], [])


@pytest.mark.parametrize("path", ["go.work", "go.work.sum", "app/go.work", "app/go.work.sum"])
def test_dependencies_rejects_tracked_go_work_files(repo, capsys, path):
    from conftest import commit_all

    write(repo, "docs/contribute/licenses.md", "MIT\n")
    write(repo, path, "go 1.27.0\n\nuse ./app\nreplace example.com/a => ./evil\n")
    commit_all(repo)
    assert dependencies.main() == 1
    err = capsys.readouterr().err
    assert path in err
    assert "Go workspace files" in err


def test_dependencies_ignores_non_go_work_suffix_collision():
    assert dependencies.handler("docs/not_go.work") is None
