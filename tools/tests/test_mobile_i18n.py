# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for tools/gates/mobile_i18n.py."""

import mobile_i18n
from conftest import commit_all, write


def test_ios_parser_handles_comments_urls_escapes_duplicates_and_empty():
    text = """\
/* Block comment */
// Line comment
"url" = "http://192.168.1.50:8667/#token=example";
"greeting" = "Hello \\"{name}\\"!";
"greeting" = "Duplicate";
"blank" = "   ";
"""
    entries, problems = mobile_i18n.parse_ios_strings("en.lproj/Localizable.strings", text)
    assert entries["url"].value == "http://192.168.1.50:8667/#token=example"
    assert any("duplicate key 'greeting'" in p for p in problems)
    assert any("empty value for key 'blank'" in p for p in problems)


def test_android_parser_handles_translatable_duplicates_and_empty():
    xml = """\
<?xml version="1.0" encoding="utf-8"?>
<resources>
    <string name="app_name" translatable="false">tona</string>
    <string name="ok">OK</string>
    <string name="ok">Again</string>
    <string name="empty"></string>
</resources>
"""
    entries, problems = mobile_i18n.parse_android_xml("values/strings.xml", xml)
    assert entries["app_name"].translatable is False
    assert entries["ok"].translatable is True
    assert any("duplicate key 'ok'" in p for p in problems)
    assert any("empty value for key 'empty'" in p for p in problems)


def test_placeholder_parity_allows_reordered_positional_and_named_but_rejects_mismatch():
    base = {
        "pos": mobile_i18n.Entry("pos", "%1$s has %2$d items (100%%)"),
        "named": mobile_i18n.Entry("named", "Paired with {name} at {host}"),
        "seq": mobile_i18n.Entry("seq", "%@: %lld bytes"),
    }
    good = {
        "pos": mobile_i18n.Entry("pos", "%2$d items for %1$s (100%%)"),
        "named": mobile_i18n.Entry("named", "{host} ({name})"),
        "seq": mobile_i18n.Entry("seq", "%@ (%lld Bytes)"),
    }
    assert mobile_i18n._compare_catalogs("en", base, "de", good) == []

    bad = {
        "pos": mobile_i18n.Entry("pos", "%1$s has %2$s items"),
        "named": mobile_i18n.Entry("named", "Paired with {name}"),
        "seq": mobile_i18n.Entry("seq", "%lld bytes: %@"),
    }
    problems = mobile_i18n._compare_catalogs("en", base, "de", bad)
    assert len(problems) == 3
    assert all("format placeholder mismatch" in p for p in problems)


def test_repo_check_passes_and_catches_missing_extra_and_translatable_false(repo):
    write(
        repo,
        "mobile/ios/Sources/App/Resources/en.lproj/Localizable.strings",
        '"a" = "Hello {name}";\n"b" = "Count %lld";\n',
    )
    write(
        repo,
        "mobile/ios/Sources/App/Resources/de.lproj/Localizable.strings",
        '"a" = "Hallo {name}";\n"b" = "Anzahl %lld";\n',
    )
    write(
        repo,
        "mobile/android/app/src/main/res/values/strings.xml",
        '<resources><string name="brand" translatable="false">tona</string>'
        '<string name="hi">Hi %1$s</string></resources>\n',
    )
    write(
        repo,
        "mobile/android/app/src/main/res/values-de/strings.xml",
        '<resources><string name="hi">Hallo %1$s</string></resources>\n',
    )
    commit_all(repo)
    assert mobile_i18n.main() == 0

    write(
        repo,
        "mobile/ios/Sources/App/Resources/de.lproj/Localizable.strings",
        '"a" = "Hallo {name}";\n"extra" = "Oops";\n',
    )
    write(
        repo,
        "mobile/android/app/src/main/res/values-fr/strings.xml",
        '<resources><string name="hi">Bonjour %1$d</string></resources>\n',
    )
    commit_all(repo)
    problems, _ = mobile_i18n.check_repo(repo)
    assert any("missing key 'b'" in p for p in problems)
    assert any("extra key 'extra'" in p for p in problems)
    assert any("values-fr/strings.xml" in p and "format placeholder mismatch" in p for p in problems)
    assert mobile_i18n.main() == 1


def test_ios_tona_app_and_tona_core_parity(repo):
    en_base = '"a" = "Hello {name}";\n"b" = "Count %lld";\n'
    de_base = '"a" = "Hallo {name}";\n"b" = "Anzahl %lld";\n'
    write(repo, "mobile/ios/Sources/TonaApp/Resources/en.lproj/Localizable.strings", en_base)
    write(repo, "mobile/ios/Sources/TonaApp/Resources/de.lproj/Localizable.strings", de_base)
    write(repo, "mobile/ios/Sources/TonaCore/Resources/en.lproj/Localizable.strings", en_base)
    write(repo, "mobile/ios/Sources/TonaCore/Resources/de.lproj/Localizable.strings", de_base)
    commit_all(repo)
    assert mobile_i18n.main() == 0

    write(
        repo,
        "mobile/ios/Sources/TonaApp/Resources/en.lproj/Localizable.strings",
        en_base + '"only_app" = "App only";\n',
    )
    write(
        repo,
        "mobile/ios/Sources/TonaApp/Resources/de.lproj/Localizable.strings",
        de_base + '"only_app" = "Nur App";\n',
    )
    commit_all(repo)
    problems, _ = mobile_i18n.check_repo(repo)
    assert any("TonaCore/Resources/en.lproj" in p and "missing key 'only_app'" in p for p in problems)
    assert any("TonaCore/Resources/de.lproj" in p and "missing key 'only_app'" in p for p in problems)
    assert mobile_i18n.main() == 1
