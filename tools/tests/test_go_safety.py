# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for tools/gates/go_safety.py."""

import go_safety
from conftest import commit_all, write


def test_rule_a_flags_raw_body_reads_without_deadline():
    cases = [
        (
            "package server\nfunc h(w http.ResponseWriter, r *http.Request) {\n"
            "\t_ = json.NewDecoder(r.Body).Decode(&v)\n}\n"
        ),
        "package server\nfunc h(w http.ResponseWriter, r *http.Request) {\n\t_, _ = io.ReadAll(r.Body)\n}\n",
        (
            "package server\nfunc h(w http.ResponseWriter, r *http.Request) {\n"
            "\t_ = json.NewDecoder(io.LimitReader(r.Body, 4096)).Decode(&v)\n}\n"
        ),
        (
            "package server\nfunc h(w http.ResponseWriter, r *http.Request) {\n"
            "\tbody := http.MaxBytesReader(w, r.Body, 4096)\n\t_, _ = io.ReadAll(body)\n}\n"
        ),
        ("package server\nfunc h(w http.ResponseWriter, req *http.Request) {\n\t_, _ = io.ReadAll(req.Body)\n}\n"),
        (
            "package server\n"
            "func h(w http.ResponseWriter, req *http.Request, opt struct{ A int }) struct{ OK bool } {\n"
            "\t_ = json.NewDecoder(req.Body).Decode(&v)\n\treturn struct{ OK bool }{}\n}\n"
        ),
        (
            "package server\nfunc h(w http.ResponseWriter, r *http.Request) interface{ Close() error } {\n"
            "\t_, _ = io.ReadAll(r.Body)\n\treturn nil\n}\n"
        ),
        (
            "package server\nvar h = func(w http.ResponseWriter, req *http.Request) {\n"
            "\t_, _ = io.ReadAll(req.Body)\n}\n"
        ),
        (
            "package server\nfunc h(w http.ResponseWriter, r *http.Request) {\n"
            "\t_, _ = io.ReadAll(\n\t\tr.Body,\n\t)\n}\n"
        ),
        (
            "package server\nfunc h(w http.ResponseWriter, r *http.Request) {\n"
            "\tbody := http.MaxBytesReader(\n\t\tw,\n\t\tr.Body,\n\t\t4096,\n\t)\n"
            "\t_, _ = io.ReadAll(\n\t\tbody,\n\t)\n}\n"
        ),
        (
            "package server\nfunc register(mux *http.ServeMux) {\n"
            '\tmux.HandleFunc("/ok", func(w http.ResponseWriter, r *http.Request) {\n'
            "\t\tdefer httpx.WithReadDeadline(w, time.Minute)()\n"
            "\t\t_, _ = io.ReadAll(r.Body)\n"
            "\t})\n"
            '\tmux.HandleFunc("/bad", func(w http.ResponseWriter, req *http.Request) {\n'
            "\t\t_, _ = io.ReadAll(req.Body)\n"
            "\t})\n"
            "}\n"
        ),
        (
            "package server\nfunc outer(w http.ResponseWriter, r *http.Request) http.HandlerFunc {\n"
            "\tdefer httpx.WithReadDeadline(w, time.Minute)()\n"
            "\treturn func(w2 http.ResponseWriter, r2 *http.Request) {\n"
            "\t\t_, _ = io.ReadAll(r2.Body)\n"
            "\t}\n"
            "}\n"
        ),
        (
            "package server\nfunc outer(w http.ResponseWriter, r *http.Request) {\n"
            "\t_ = func(w2 http.ResponseWriter, r2 *http.Request) {\n"
            "\t\tdefer httpx.WithReadDeadline(w2, time.Minute)()\n"
            "\t\t_, _ = io.ReadAll(r2.Body)\n"
            "\t}\n"
            "\t_, _ = io.ReadAll(r.Body)\n"
            "}\n"
        ),
    ]
    for src in cases:
        problems = go_safety.check_file("app/internal/server/handler.go", src)
        assert len(problems) == 1, f"expected 1 violation for:\n{src}\ngot: {problems}"
        assert "httpx.WithReadDeadline" in problems[0]


def test_rule_a_allows_httpx_helpers_and_explicit_deadline():
    clean_cases = [
        (
            "package server\nfunc h(w http.ResponseWriter, r *http.Request) {\n"
            "\tvar v struct{}\n\tif !httpx.ReadOptionalJSON(w, r, &v, 4096) { return }\n}\n"
        ),
        (
            "package server\nfunc h(w http.ResponseWriter, r *http.Request) {\n"
            "\tvar v struct{}\n\tif !readJSON(w, r, &v) { return }\n}\n"
        ),
        (
            "package server\nfunc h(w http.ResponseWriter, r *http.Request) {\n"
            "\tdefer httpx.WithReadDeadline(w, time.Minute)()\n"
            "\tbody := http.MaxBytesReader(w, r.Body, 4096)\n\t_, _ = io.ReadAll(body)\n}\n"
        ),
        ("package server\nfunc h(f io.Reader) {\n\t_, _ = io.ReadAll(io.LimitReader(f, 4096))\n}\n"),
    ]
    for src in clean_cases:
        assert go_safety.check_file("app/internal/server/handler.go", src) == []


def test_rule_a_ignores_comments_strings_and_tests():
    src = """\
package server
// json.NewDecoder(r.Body).Decode(&v)
/* io.ReadAll(r.Body) */
const note = "io.ReadAll(r.Body)"
"""
    assert go_safety.check_file("app/internal/server/handler.go", src) == []
    bad = "package server\nfunc TestH(t *testing.T) { _, _ = io.ReadAll(r.Body) }\n"
    assert go_safety.check_file("app/internal/server/handler_test.go", bad) == []


def test_rule_b_flags_unescaped_parameterized_like():
    cases = [
        'package documents\nconst q = "SELECT * FROM docs WHERE LOWER(sender) LIKE LOWER(?)"\n',
        "package knowledge\nconst q = `SELECT k, v FROM meta WHERE k LIKE ?`\n",
        "package knowledge\nconst q = `SELECT * FROM s WHERE a LIKE ? ESCAPE '\\' OR b LIKE ?`\n",
        "package documents\nconst q = `SELECT * FROM docs WHERE name LIKE '%' || ? || '%'`\n",
        "package documents\nconst q = `SELECT * FROM docs WHERE LOWER(name) LIKE LOWER('%' || ? || '%')`\n",
        "package documents\nconst q = `SELECT * FROM docs WHERE name LIKE TRIM(LOWER('%' || ? || '%'))`\n",
        "package documents\nconst q = `SELECT * FROM docs WHERE name LIKE '%' || LOWER(?) || '%'`\n",
    ]
    for src in cases:
        problems = go_safety.check_file("app/internal/documents/query.go", src)
        assert len(problems) == 1, f"expected 1 violation for:\n{src}\ngot: {problems}"
        assert "ESCAPE" in problems[0]


def test_rule_b_allows_escaped_and_static_like_patterns():
    clean_cases = [
        r"""package documents
const q = `SELECT * FROM docs WHERE LOWER(sender) LIKE LOWER(?) ESCAPE '\'`
""",
        r"""package documents
const q = `SELECT * FROM docs WHERE LOWER(sender) LIKE LOWER('%' || ? || '%') ESCAPE '\'`
""",
        r"""package knowledge
const q = `SELECT * FROM s WHERE LOWER(a) LIKE ? ESCAPE '\' OR LOWER(b) LIKE ? ESCAPE '\'`
""",
        "package documents\nconst q = \"SELECT * FROM docs WHERE name LIKE 'prefix%'\"\n",
        "package documents\n// LOWER(sender) LIKE LOWER(?)\n",
    ]
    for src in clean_cases:
        assert go_safety.check_file("app/internal/documents/query.go", src) == []


def test_cli_runs_on_repo(repo):
    write(
        repo,
        "app/internal/server/ok.go",
        "package server\nfunc h(w http.ResponseWriter, r *http.Request) { _ = readJSON(w, r, &v) }\n",
    )
    write(
        repo,
        "app/internal/documents/ok.go",
        "package documents\nconst q = `SELECT 1 FROM docs WHERE sender LIKE ? ESCAPE '\\'`\n",
    )
    commit_all(repo)
    assert go_safety.main([]) == 0

    write(
        repo,
        "app/internal/documents/bad.go",
        'package documents\nconst q = "SELECT 1 FROM docs WHERE sender LIKE LOWER(?)"\n',
    )
    commit_all(repo)
    assert go_safety.main([]) == 1
