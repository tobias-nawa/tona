# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for backup os.Remove and extractor/parseclient strings.Split/Fields rules in tools/gates/go_safety.py."""

import go_safety


def test_rule_g_flags_discarded_backup_remove():
    cases = [
        (
            "package backup\nfunc scrub(dir string) error {\n"
            '\tfor _, name := range []string{"devices.db"} {\n'
            "\t\t_ = os.Remove(filepath.Join(dir, name))\n\t}\n\treturn nil\n}\n"
        ),
        ("package backup\nfunc scrub(dir string) error {\n\t_ = os.RemoveAll(dir)\n\treturn os.Rename(src, dir)\n}\n"),
        "package backup\nfunc scrub(dst string) error {\n\t_ = os.Remove(dst)\n\treturn nil\n}\n",
        "package backup\nfunc scrub(dst string) (bool, error) {\n\t_ = os.Remove(dst)\n\treturn false, nil\n}\n",
        "package backup\nfunc scrub(dst string) {\n\t_ = os.Remove(dst)\n\treturn\n}\n",
        "package backup\nfunc scrub(dst string) {\n\tos.RemoveAll(dst)\n}\n",
    ]
    for src in cases:
        problems = go_safety.check_file("app/internal/backup/verify_restore.go", src)
        assert len(problems) == 1, f"expected 1 violation for:\n{src}\ngot: {problems}"
        assert "discarded os.Remove" in problems[0]


def test_rule_g_allows_checked_defer_cleanup_closures_error_rollbacks_and_other_packages():
    clean_cases = [
        (
            "app/internal/backup/verify_restore.go",
            (
                "package backup\nfunc ok(dir, stage string) error {\n"
                "\tdefer os.RemoveAll(stage)\n"
                "\tif err := os.RemoveAll(dir); err != nil {\n\t\treturn err\n\t}\n"
                "\treturn nil\n}\n"
            ),
        ),
        (
            "app/internal/backup/crypto.go",
            (
                "package backup\nfunc writeAtomic(tmpPath string) {\n"
                "\tok := false\n"
                "\tdefer func() {\n\t\tif !ok {\n\t\t\t_ = os.Remove(tmpPath)\n\t\t}\n\t}()\n"
                "}\n"
            ),
        ),
        (
            "app/internal/backup/remote.go",
            "package backup\nfunc dl(tmpDir string) func() {\n\treturn func() { _ = os.RemoveAll(tmpDir) }\n}\n",
        ),
        (
            "app/internal/backup/sqlite.go",
            (
                "package backup\nfunc snap(dst string, execErr error) error {\n"
                "\tif execErr != nil {\n\t\t_ = os.Remove(dst)\n"
                '\t\treturn fmt.Errorf("snap: %w", execErr)\n\t}\n\treturn nil\n}\n'
            ),
        ),
        (
            "app/internal/backup/archive.go",
            (
                "package backup\nfunc mk(dir string, err error) (string, error) {\n"
                '\tif err != nil {\n\t\t_ = os.RemoveAll(dir)\n\t\treturn "", err\n\t}\n'
                "\treturn dir, nil\n}\n"
            ),
        ),
        (
            "app/internal/backup/verify_restore.go",
            'package backup\n// _ = os.Remove(dst)\nconst note = "_ = os.RemoveAll(dst)"\n',
        ),
        (
            "app/internal/backup/verify_restore_test.go",
            "package backup\nfunc TestR(t *testing.T) { _ = os.Remove(dst) }\n",
        ),
        (
            "app/internal/documents/store.go",
            "package documents\nfunc clean(dst string) { _ = os.Remove(dst) }\n",
        ),
    ]
    for path, src in clean_cases:
        assert go_safety.check_file(path, src) == [], f"unexpected violation for {path}"


def test_rule_h_flags_unbounded_strings_split_and_fields():
    cases = [
        (
            "app/internal/extract/structured.go",
            'package extract\nfunc f(s string) []string { return strings.Split(s, "\\n") }\n',
        ),
        (
            "app/internal/extract/rtf.go",
            'package extract\nfunc f(s string) []string { return strings.SplitAfter(s, "\\n") }\n',
        ),
        (
            "app/internal/parseclient/result.go",
            "package parseclient\nfunc f(s string) []string { return strings.Fields(s) }\n",
        ),
        (
            "app/internal/parseclient/result.go",
            "package parseclient\nfunc f(s string) []string { return strings.FieldsFunc(s, unicode.IsSpace) }\n",
        ),
    ]
    for path, src in cases:
        problems = go_safety.check_file(path, src)
        assert len(problems) == 1, f"expected 1 violation for {path}: {problems}"
        assert "unbounded strings." in problems[0]


def test_rule_h_allows_bounded_helpers_comments_tests_and_other_packages():
    clean_cases = [
        (
            "app/internal/extract/structured.go",
            (
                "package extract\nfunc f(s string) {\n"
                '\t_ = strings.SplitN(s, "\\n", 64)\n'
                '\t_ = strings.SplitAfterN(s, "\\n", 64)\n'
                '\t_, _, _ = strings.Cut(s, ":")\n'
                "}\n"
            ),
        ),
        (
            "app/internal/parseclient/result.go",
            'package parseclient\n// strings.Split(s, "\\n")\nconst note = "strings.Fields(s)"\n',
        ),
        (
            "app/internal/extract/structured_test.go",
            'package extract\nfunc TestS(t *testing.T) { _ = strings.Split("a\\nb", "\\n") }\n',
        ),
        (
            "app/internal/parseclient/result_test.go",
            'package parseclient\nfunc TestF(t *testing.T) { _ = strings.Fields("a b") }\n',
        ),
        (
            "app/internal/server/routes.go",
            'package server\nfunc f(s string) []string { return strings.Split(s, ",") }\n',
        ),
    ]
    for path, src in clean_cases:
        assert go_safety.check_file(path, src) == [], f"unexpected violation for {path}"
