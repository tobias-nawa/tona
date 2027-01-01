# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for tools/gates/go_safety.py."""

import re
from pathlib import Path

import go_safety
from conftest import commit_all, write

ROOT = Path(__file__).resolve().parents[2]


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


def test_rule_c_flags_uncoalesced_sqlite_sum():
    cases = [
        'package documents\nconst q = "SELECT SUM(amount) FROM invoices"\n',
        "package documents\nconst q = `SELECT COUNT(*),\n\tSUM(f.value_num)\nFROM fields f`\n",
        'package documents\nconst q = "SELECT SUM(COALESCE(x, 0)) FROM t"\n',
        'package documents\nconst q = "SELECT COALESCE(a, 0), SUM(b) FROM t"\n',
        (
            "package documents\nfunc total(db *sql.DB) (int64, error) {\n"
            '\tvar n int64\n\terr := db.QueryRow("SELECT SUM(size) FROM files").Scan(&n)\n\treturn n, err\n}\n'
        ),
    ]
    for src in cases:
        problems = go_safety.check_file("app/internal/documents/query.go", src)
        assert len(problems) == 1, f"expected 1 violation for:\n{src}\ngot: {problems}"
        assert "uncoalesced SQLite SUM" in problems[0]


def test_rule_c_allows_coalesced_ifnull_and_sql_null_scans():
    clean_cases = [
        'package documents\nconst q = "SELECT COALESCE(SUM(amount), 0) FROM invoices"\n',
        'package documents\nconst q = "SELECT IFNULL(SUM(amount), 0) FROM invoices"\n',
        'package documents\nconst q = "SELECT COALESCE(ROUND(SUM(amount), 2), 0) FROM invoices"\n',
        "package documents\nconst q = `SELECT COALESCE(SUM(CASE WHEN s = 'a(b)' THEN 1 ELSE 0 END), 0) FROM t`\n",
        (
            "package documents\nfunc total(db *sql.DB) (int64, error) {\n"
            '\tvar n sql.NullInt64\n\terr := db.QueryRow("SELECT SUM(size) FROM files").Scan(&n)\n'
            "\treturn n.Int64, err\n}\n"
        ),
        (
            "package documents\nfunc total(db *sql.DB) (float64, error) {\n"
            '\tvar v sql.NullFloat64\n\terr := db.QueryRow("SELECT SUM(amount) FROM invoices").Scan(&v)\n'
            "\treturn v.Float64, err\n}\n"
        ),
        'package documents\nconst note = "calculator formula SUM(a, b)"\n',
        "package documents\nfunc digest(h hash.Hash) []byte { return h.Sum(nil) }\n",
        "package documents\n// SELECT SUM(amount) FROM invoices\n",
    ]
    for src in clean_cases:
        assert go_safety.check_file("app/internal/documents/query.go", src) == []


def test_scan_go_source_preserves_offsets_across_comments():
    src = (
        "// Copyright the Tona contributors.\n"
        "// SPDX-License-Identifier: MIT\n"
        "/* Multi-line block comment\n"
        "   with extra text and braces { } */\n"
        "package documents\n"
        "const r = 'x'\n"
        'const a = "first"\n'
        "const b = `second\nline`\n"
        "// trailing comment without newline"
    )
    code, strings = go_safety._scan_go_source(src)
    assert len(code) == len(src)
    assert code.count("\n") == src.count("\n")
    assert [val for _, _, val in strings] == ["first", "second\nline"]
    for line, offset, _ in strings:
        assert src[offset] in ('"', "`")
        assert src.count("\n", 0, offset) + 1 == line


def test_rule_c_preserves_offsets_with_header_comments():
    valid_null_int = (
        "// Copyright the Tona contributors.\n"
        "// SPDX-License-Identifier: MIT\n"
        "// Package documents queries aggregate file sizes.\n"
        "// Totals can be NULL when no rows match.\n"
        "package documents\n"
        "func total(db *sql.DB) (int64, error) {\n"
        "\tvar n sql.NullInt64\n"
        '\terr := db.QueryRow("SELECT SUM(size) FROM files").Scan(&n)\n'
        "\treturn n.Int64, err\n"
        "}\n"
    )
    assert go_safety.check_file("app/internal/documents/query.go", valid_null_int) == []

    valid_null_float = (
        "/* Copyright the Tona contributors.\n"
        " * SPDX-License-Identifier: MIT\n"
        " * Aggregate totals helper.\n"
        " */\n"
        "package documents\n"
        "func amount(db *sql.DB) (float64, error) {\n"
        "\tvar v sql.NullFloat64\n"
        '\terr := db.QueryRow("SELECT SUM(amount) FROM invoices").Scan(&v)\n'
        "\treturn v.Float64, err\n"
        "}\n"
    )
    assert go_safety.check_file("app/internal/documents/query.go", valid_null_float) == []

    bypass_attempt = (
        "// Copyright the Tona contributors.\n"
        "// SPDX-License-Identifier: MIT\n"
        "/* Package documents computes totals.\n"
        "   First function scans into plain int64. */\n"
        "package documents\n"
        "func badTotal(db *sql.DB) (int64, error) {\n"
        "\tvar n int64\n"
        '\terr := db.QueryRow("SELECT SUM(size) FROM files").Scan(&n)\n'
        "\treturn n, err\n"
        "}\n"
        "func unrelated(db *sql.DB) (int64, error) {\n"
        "\tvar ok sql.NullInt64\n"
        "\t_ = ok\n"
        "\treturn 0, nil\n"
        "}\n"
    )
    problems = go_safety.check_file("app/internal/documents/query.go", bypass_attempt)
    assert len(problems) == 1
    assert "app/internal/documents/query.go:8:" in problems[0]
    assert "uncoalesced SQLite SUM" in problems[0]


def test_rule_d_flags_unbounded_json_indent():
    cases = [
        (
            "app/internal/extract/fmt.go",
            (
                "package extract\nfunc f(src []byte) {\n"
                '\tvar buf bytes.Buffer\n\t_ = json.Indent(&buf, src, "", "  ")\n}\n'
            ),
        ),
        (
            "app/parse/internal/doc/fmt.go",
            'package doc\nfunc f(src []byte) {\n\t_ = json.Indent(\n\t\t&buf, src, "", "\\t",\n\t)\n}\n',
        ),
    ]
    for path, src in cases:
        problems = go_safety.check_file(path, src)
        assert len(problems) == 1, f"expected 1 violation for {path}: {problems}"
        assert "json.Indent" in problems[0]


def test_rule_d_allows_bounded_formatters_comments_strings_and_tests():
    clean_cases = [
        (
            "app/internal/extract/fmt.go",
            "package extract\nfunc f(b []byte) { _, _ = indentJSONBounded(b, 64, 1024) }\n",
        ),
        ("app/internal/extract/fmt.go", 'package extract\n// json.Indent(&buf, src, "", "  ")\n'),
        ("app/internal/extract/fmt.go", 'package extract\n/* json.Indent(&buf, src, "", "  ") */\n'),
        ("app/internal/extract/fmt.go", 'package extract\nconst note = `json.Indent(&buf, src, "", "  ")`\n'),
        (
            "app/internal/extract/fmt_test.go",
            'package extract\nfunc TestF(t *testing.T) { _ = json.Indent(nil, nil, "", "  ") }\n',
        ),
        (
            "app/parse/internal/doc/fmt_test.go",
            'package doc\nfunc TestF(t *testing.T) { _ = json.Indent(nil, nil, "", "  ") }\n',
        ),
        ("tools/other/main.go", 'package main\nfunc f() { _ = json.Indent(nil, nil, "", "  ") }\n'),
    ]
    for path, src in clean_cases:
        assert go_safety.check_file(path, src) == [], f"unexpected violation for {path}"


def test_rule_e_flags_non_context_backup_sql():
    cases = [
        'package backup\nfunc f(db *sql.DB) { _, _ = db.Exec("VACUUM INTO ?", dst) }\n',
        'package backup\nfunc f(db *sql.DB) { _, _ = db.Query("PRAGMA integrity_check") }\n',
        'package backup\nfunc f(db *sql.DB) { _ = db.QueryRow("SELECT value FROM sync_meta") }\n',
        "package backup\nfunc f(tx *sql.Tx, q string) { _, _ = tx.Query(q) }\n",
        "package backup\nfunc f(st *sql.Stmt) { _, _ = st.Exec() }\n",
    ]
    for src in cases:
        problems = go_safety.check_file("app/internal/backup/sqlite.go", src)
        assert len(problems) == 1, f"expected 1 violation for:\n{src}\ngot: {problems}"
        assert "non-context SQLite" in problems[0]


def test_rule_e_allows_context_sql_url_query_comments_tests_and_other_packages():
    clean_cases = [
        (
            "app/internal/backup/sqlite.go",
            (
                "package backup\nfunc f(ctx context.Context, db *sql.DB) {\n"
                '\t_, _ = db.ExecContext(ctx, "PRAGMA trusted_schema = OFF")\n'
                '\t_, _ = db.QueryContext(ctx, "PRAGMA integrity_check")\n'
                '\t_ = db.QueryRowContext(ctx, "SELECT 1")\n'
                "}\n"
            ),
        ),
        (
            "app/internal/backup/remote_s3_sigv4.go",
            "package backup\nfunc f(req *http.Request) { _ = req.URL.Query(); _ = req.URL.Query(/* empty */) }\n",
        ),
        (
            "app/internal/backup/sqlite.go",
            'package backup\n// db.Exec("PRAGMA x")\n/* db.Query("SELECT 1") */\nconst s = "db.QueryRow(q)"\n',
        ),
        (
            "app/internal/backup/sqlite_test.go",
            'package backup\nfunc TestS(t *testing.T) { _, _ = db.Exec("CREATE TABLE t(id INT)") }\n',
        ),
        (
            "app/internal/documents/store.go",
            'package documents\nfunc f(db *sql.DB) { _, _ = db.Exec("DELETE FROM docs") }\n',
        ),
    ]
    for path, src in clean_cases:
        assert go_safety.check_file(path, src) == [], f"unexpected violation for {path}"


def test_rule_f_flags_direct_engine_with_session_id_outside_engine():
    cases = [
        (
            "app/internal/server/stream.go",
            'package server\nfunc f(ctx context.Context) { _ = engine.WithSessionID(ctx, "tona-chat-1") }\n',
        ),
        (
            "app/internal/batchjobs/runner.go",
            (
                "package batchjobs\n"
                'func f(ctx context.Context, id string) { _ = engine.WithSessionID(ctx, "tona-agent-"+id) }\n'
            ),
        ),
        (
            "app/parse/internal/doc/run.go",
            'package doc\nfunc f(ctx context.Context) { _ = engine.WithSessionID(ctx, "sid") }\n',
        ),
    ]
    for path, src in cases:
        problems = go_safety.check_file(path, src)
        assert len(problems) == 1, f"expected 1 violation for {path}: {problems}"
        assert "engine.WithScopedSessionID" in problems[0]


def test_rule_f_allows_scoped_helpers_engine_package_comments_and_tests():
    clean_cases = [
        (
            "app/internal/server/stream.go",
            (
                "package server\nfunc f(ctx context.Context, local bool) {\n"
                '\t_ = engine.WithScopedSessionID(ctx, "tona-chat-1", local)\n'
                "\t_ = engine.WithoutSessionID(ctx)\n"
                "}\n"
            ),
        ),
        (
            "app/internal/engine/client.go",
            (
                "package engine\nfunc f(ctx context.Context, sid string) {\n"
                "\t_ = WithSessionID(ctx, sid)\n\t_ = engine.WithSessionID(ctx, sid)\n}\n"
            ),
        ),
        (
            "app/internal/server/stream.go",
            'package server\n// engine.WithSessionID(ctx, "a")\nconst note = "engine.WithSessionID(ctx, sid)"\n',
        ),
        (
            "app/internal/server/stream_test.go",
            'package server\nfunc TestS(t *testing.T) { _ = engine.WithSessionID(context.Background(), "x") }\n',
        ),
    ]
    for path, src in clean_cases:
        assert go_safety.check_file(path, src) == [], f"unexpected violation for {path}"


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
    write(
        repo,
        "app/parse/internal/doc/ok.go",
        "package doc\nfunc clean() {}\n",
    )
    commit_all(repo)
    assert go_safety.main([]) == 0

    write(
        repo,
        "app/parse/internal/doc/bad.go",
        'package doc\nfunc bad(b []byte) { _ = json.Indent(nil, b, "", "  ") }\n',
    )
    commit_all(repo)
    assert go_safety.main([]) == 1


def test_pre_commit_go_safety_hook_covers_internal_parse_and_cmd_and_excludes_tests():
    cfg = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    m = re.search(r"- id: go-safety\n((?:[ \t]+.*\n)+)", cfg)
    assert m, "go-safety hook not found in .pre-commit-config.yaml"
    block = m.group(1)
    files_m = re.search(r"^\s+files:\s*(.+)$", block, re.MULTILINE)
    exclude_m = re.search(r"^\s+exclude:\s*(.+)$", block, re.MULTILINE)
    assert files_m and exclude_m
    files_re = re.compile(files_m.group(1).strip())
    exclude_re = re.compile(exclude_m.group(1).strip())

    for path in (
        "app/internal/server/handler.go",
        "app/internal/extract/fmt.go",
        "app/parse/cmd/tona-parse/main.go",
        "app/parse/internal/doc/fmt.go",
        "app/cmd/tona-app/main.go",
        "app/cmd/tona-agent/main.go",
    ):
        assert files_re.search(path), f"go-safety files regex missed {path}"
        assert not exclude_re.search(path), f"go-safety exclude regex unexpectedly excluded {path}"

    for test_path in (
        "app/internal/server/handler_test.go",
        "app/parse/internal/doc/fmt_test.go",
        "app/cmd/tona-agent/main_test.go",
    ):
        assert exclude_re.search(test_path), f"go-safety exclude regex missed {test_path}"

    bad_cmd = 'package main\nfunc bad(b []byte) { _ = json.Indent(nil, b, "", "  ") }\n'
    assert len(go_safety.check_file("app/cmd/tona-app/main.go", bad_cmd)) == 1
    assert go_safety.check_file("app/cmd/tona-app/main_test.go", bad_cmd) == []
