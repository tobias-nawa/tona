# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for tools/gates/sqlite_open.py."""

import sqlite_open
from conftest import commit_all, write


def test_flags_raw_sql_open_in_production_packages():
    src = 'package foo\nfunc open(p string) { _, _ = sql.Open("sqlite", p) }\n'
    problems = sqlite_open.check_file("app/internal/foo/store.go", src)
    assert len(problems) == 1
    assert "raw sql.Open" in problems[0]


def test_flags_sqlite3_and_backtick_driver_names():
    src = 'package foo\nvar _ = func() { sql.Open("sqlite3", p); sql.Open(`sqlite`, p) }\n'
    problems = sqlite_open.check_file("app/internal/foo/store.go", src)
    assert len(problems) == 2


def test_allows_migrate_package_and_open_sqlite_helper():
    migrate_src = 'package migrate\nfunc f() { sql.Open("sqlite", "file::memory:?_pragma=busy_timeout(5000)") }\n'
    assert sqlite_open.check_file("app/internal/migrate/open.go", migrate_src) == []

    store_src = "package todos\nfunc f(p string) { migrate.OpenSQLite(p, migrate.OpenOptions{}, nil) }\n"
    assert sqlite_open.check_file("app/internal/todos/schema.go", store_src) == []


def test_backup_sqlite_may_call_sql_open_but_not_hand_build_file_dsn():
    ok_src = 'package backup\nfunc f(p string) { sql.Open("sqlite", migrate.SQLiteDSN(p, "mode=ro")) }\n'
    assert sqlite_open.check_file("app/internal/backup/sqlite.go", ok_src) == []

    bad_src = 'package backup\nfunc f(p string) { sql.Open("sqlite", fmt.Sprintf("file:%s?mode=ro", p)) }\n'
    problems = sqlite_open.check_file("app/internal/backup/sqlite.go", bad_src)
    assert len(problems) == 1
    assert "raw file: SQLite DSN" in problems[0]


def test_flags_raw_file_dsn_patterns():
    cases = [
        'dsn := fmt.Sprintf("file:%s?_pragma=busy_timeout(5000)", p)',
        'dsn := "file:" + p + "?mode=ro"',
        'dsn := "file:" /* comment */ + p',
        'dsn := "file://" + p',
        'dsn := "file:///" + p',
        'dsn := "file:///var/data/" + p + ".db"',
        'dsn := "file::memory:?_pragma=foreign_keys(ON)"',
        "dsn := `file:/tmp/test.db?_pragma=journal_mode(WAL)`",
        'dsn := "file:/var/lib/app.sqlite"',
        'dsn := "file:/var/lib/app.sqlite3?mode=ro"',
        'u := url.URL{Scheme: "file", Path: p}',
        'u.Scheme = "file"',
    ]
    for case in cases:
        problems = sqlite_open.check_file("app/internal/foo/dsn.go", f"package foo\nfunc f(p string) {{ {case} }}\n")
        assert problems, f"expected violation for: {case}"


def test_allows_scheme_equality_comparison():
    src = 'package foo\nfunc isFile(u url.URL) bool { return u.Scheme == "file" }\n'
    assert sqlite_open.check_file("app/internal/foo/check.go", src) == []


def test_ignores_comments_and_non_sqlite_file_urls_or_errors():
    src = """\
package foo
// sql.Open("sqlite", "file:%s?_pragma=busy_timeout(5000)")
/* fmt.Sprintf("file:%s?mode=ro", p) */
var cases = []string{
    "file:///etc/passwd",
    "file: %v %v",
    "not a zip file: %w",
}
"""
    assert sqlite_open.check_file("app/internal/foo/foo_test.go", src) == []
    assert sqlite_open.check_file("app/internal/foo/foo.go", src) == []


def test_tests_allow_sql_open_but_still_reject_raw_file_dsn():
    ok_test = 'package foo\nfunc TestX(t *testing.T) { sql.Open("sqlite", migrate.SQLiteDSN(p, "")) }\n'
    assert sqlite_open.check_file("app/internal/foo/store_test.go", ok_test) == []

    bad_test = (
        'package foo\nfunc TestX(t *testing.T) { sql.Open("sqlite", "file::memory:?_pragma=foreign_keys(ON)") }\n'
    )
    problems = sqlite_open.check_file("app/internal/foo/store_test.go", bad_test)
    assert len(problems) == 1
    assert "raw file: SQLite DSN" in problems[0]


def test_cli_runs_on_repo(repo):
    write(repo, "app/internal/foo/store.go", "package foo\nfunc f(p string) { migrate.OpenSQLite(p, o, nil) }\n")
    commit_all(repo)
    assert sqlite_open.main([]) == 0

    write(repo, "app/internal/foo/bad.go", 'package foo\nfunc f(p string) { sql.Open("sqlite", p) }\n')
    commit_all(repo)
    assert sqlite_open.main([]) == 1
