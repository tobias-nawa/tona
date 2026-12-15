# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for tools/gates/mobile_i18n.py."""

import plistlib
import re
from pathlib import Path

import ios_privacy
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


def test_ui_literal_check_flags_hardcoded_english_in_swift_and_kotlin():
    swift_bad = """\
struct DemoView: View {
    var body: some View {
        VStack {
            Text("Save changes")
            Text("Loading...")
            Text("Failed to load \\(count) items")
        }
    }
}
"""
    swift_probs = mobile_i18n.check_ui_literals("mobile/ios/Sources/TonaApp/Views/DemoView.swift", swift_bad)
    assert len(swift_probs) == 3
    assert all("L10n.t" in p for p in swift_probs)

    kt_bad = """\
@Composable
fun DemoScreen(count: Int) {
    Text("Save changes")
    Text(text = "Delete selected item")
    Text("Error!")
    Text("Found $count items")
}
"""
    kt_probs = mobile_i18n.check_ui_literals(
        "mobile/android/app/src/main/java/dev/tona/mobile/ui/DemoScreen.kt", kt_bad
    )
    assert len(kt_probs) == 4
    assert all("stringResource" in p for p in kt_probs)


def test_ui_literal_check_allows_symbols_verbatim_interpolations_and_comments():
    swift_ok = """\
// Text("Commented English prose")
/* nested /* Text("Also ignored") */ Text("Still ignored") */
struct OkView: View {
    var body: some View {
        Text(L10n.t("common.ok"))
        Text(verbatim: "Literal verbatim prose")
        Text("tona")
        Text("QR")
        Text("=")
        Text("\\u{2022}")
        Text("\\(doc.name) \\u{00B7} \\(doc.date)")
        Text("= \\(row.result)")
    }
}
"""
    assert mobile_i18n.check_ui_literals("mobile/ios/Sources/TonaApp/Views/OkView.swift", swift_ok) == []

    kt_ok = """\
// Text("Commented English prose")
/* Text("Block comment prose") */
fun ok(a: String, b: String) {
    Text(stringResource(R.string.ok))
    Text("=")
    Text("1/1")
    Text("$a:$b")
    Text("${a} · ${b}")
    ClipData.newPlainText("Clipboard label text", a)
}
"""
    assert mobile_i18n.check_ui_literals("mobile/android/app/src/main/java/dev/tona/mobile/ui/Ok.kt", kt_ok) == []
    assert mobile_i18n.check_ui_literals("other/Demo.swift", 'Text("Hardcoded prose")\n') == []


def test_check_repo_runs_ui_literal_check_alongside_bundles(repo):
    write(repo, "mobile/ios/Sources/App/Resources/en.lproj/Localizable.strings", '"ok" = "OK";\n')
    write(repo, "mobile/ios/Sources/App/Views/Bad.swift", 'let v = Text("Hardcoded UI sentence")\n')
    commit_all(repo)
    problems, _ = mobile_i18n.check_repo(repo)
    assert any("Bad.swift:1" in p and "Hardcoded UI sentence" in p for p in problems)


def _plist_xml(obj: object) -> str:
    return plistlib.dumps(obj).decode("utf-8")


def _full_privacy_plist(ud_reasons: list[str] | None = None, ts_reasons: list[str] | None = None) -> str:
    api_types = []
    if ud_reasons is not None:
        api_types.append(
            {
                "NSPrivacyAccessedAPIType": "NSPrivacyAccessedAPICategoryUserDefaults",
                "NSPrivacyAccessedAPITypeReasons": ud_reasons,
            }
        )
    if ts_reasons is not None:
        api_types.append(
            {
                "NSPrivacyAccessedAPIType": "NSPrivacyAccessedAPICategoryFileTimestamp",
                "NSPrivacyAccessedAPITypeReasons": ts_reasons,
            }
        )
    return _plist_xml({"NSPrivacyTracking": False, "NSPrivacyAccessedAPITypes": api_types})


def _seed_valid_ios_privacy_repo(repo):
    write(repo, "mobile/ios/Sources/TonaApp/Resources/en.lproj/Localizable.strings", '"ok" = "OK";\n')
    write(repo, "mobile/ios/Sources/TonaApp/Resources/de.lproj/Localizable.strings", '"ok" = "OK";\n')
    write(repo, "mobile/ios/Sources/TonaCore/Resources/en.lproj/Localizable.strings", '"ok" = "OK";\n')
    write(repo, "mobile/ios/Sources/TonaCore/Resources/de.lproj/Localizable.strings", '"ok" = "OK";\n')
    write(
        repo,
        "mobile/ios/Sources/TonaCore/Storage/Policy.swift",
        'func load(std: UserDefaults = .standard) { _ = UserDefaults(suiteName: "group.tona") }\n'
        "let keys = [.contentModificationDateKey, .creationDateKey]\n",
    )
    for target, import_line in (
        ("TonaApp", "import LocalAuthentication\nlet d = UserDefaults.standard\n"),
        ("TonaShareExtension", "@preconcurrency import LocalAuthentication\n"),
    ):
        write(repo, f"mobile/ios/Sources/{target}/Main.swift", import_line)
        write(
            repo,
            f"mobile/ios/Sources/{target}/PrivacyInfo.xcprivacy",
            _full_privacy_plist(["CA92.1", "1C8F.1"], ["C617.1"]),
        )
        write(
            repo,
            f"mobile/ios/Sources/{target}/Info.plist",
            _plist_xml({"NSFaceIDUsageDescription": "Unlock with Face ID."}),
        )
        write(
            repo,
            f"mobile/ios/Sources/{target}/Resources/en.lproj/InfoPlist.strings",
            '"NSFaceIDUsageDescription" = "Unlock with Face ID.";\n',
        )
        write(
            repo,
            f"mobile/ios/Sources/{target}/Resources/de.lproj/InfoPlist.strings",
            '"NSFaceIDUsageDescription" = "Mit Face ID entsperren.";\n',
        )


def test_ios_privacy_strips_swift_comments_and_strings():
    src = (
        "// UserDefaults.standard\n"
        "/* outer /* import LocalAuthentication */ contentModificationDateKey */\n"
        'let a = "UserDefaults(suiteName: \\"g\\")"\n'
        'let b = """\nimport LocalAuthentication\n\\"\\"\\"\ncreationDateKey\n"""\n'
        'let c = "unterminated\n'
        'let d = """unterminated\n'
    )
    stripped = ios_privacy._strip_swift_comments_and_strings(src)
    assert "UserDefaults" not in stripped
    assert "LocalAuthentication" not in stripped
    assert "contentModificationDateKey" not in stripped
    assert "creationDateKey" not in stripped


def test_ios_privacy_passes_valid_targets_and_flags_missing_reasons(repo):
    _seed_valid_ios_privacy_repo(repo)
    commit_all(repo)
    assert mobile_i18n.main() == 0

    write(
        repo,
        "mobile/ios/Sources/TonaApp/PrivacyInfo.xcprivacy",
        _full_privacy_plist(["CA92.1"], []),
    )
    commit_all(repo)
    problems, _ = mobile_i18n.check_repo(repo)
    assert any("1C8F.1" in p and "TonaApp/PrivacyInfo.xcprivacy" in p for p in problems)
    assert any("C617.1" in p and "TonaApp/PrivacyInfo.xcprivacy" in p for p in problems)

    (repo / "mobile/ios/Sources/TonaShareExtension/PrivacyInfo.xcprivacy").unlink()
    commit_all(repo)
    problems, _ = mobile_i18n.check_repo(repo)
    assert any("missing PrivacyInfo.xcprivacy" in p and "TonaShareExtension" in p for p in problems)


def test_ios_privacy_flags_invalid_plists_and_missing_face_id_entries(repo):
    _seed_valid_ios_privacy_repo(repo)
    write(repo, "mobile/ios/Sources/TonaApp/PrivacyInfo.xcprivacy", "<not-valid-plist")
    write(repo, "mobile/ios/Sources/TonaShareExtension/Info.plist", _plist_xml({}))
    (repo / "mobile/ios/Sources/TonaShareExtension/Resources/de.lproj/InfoPlist.strings").unlink()
    write(
        repo,
        "mobile/ios/Sources/TonaShareExtension/Resources/en.lproj/InfoPlist.strings",
        '"OtherKey" = "Value";\n',
    )
    commit_all(repo)
    problems, _ = mobile_i18n.check_repo(repo)
    assert any("TonaApp/PrivacyInfo.xcprivacy: invalid plist" in p for p in problems)
    assert any("TonaShareExtension/Info.plist: missing or empty NSFaceIDUsageDescription" in p for p in problems)
    assert any("de.lproj/InfoPlist.strings: missing InfoPlist.strings" in p for p in problems)
    assert any("en.lproj/InfoPlist.strings: missing or empty NSFaceIDUsageDescription" in p for p in problems)


def test_ios_privacy_handles_non_dict_plists_bad_arrays_and_minimal_targets(repo):
    write(repo, "mobile/ios/Sources/MinimalTarget/Resources/en.lproj/Localizable.strings", '"ok" = "OK";\n')
    write(repo, "mobile/ios/Sources/MinimalTarget/Resources/de.lproj/Localizable.strings", '"ok" = "OK";\n')
    write(repo, "mobile/ios/Sources/MinimalTarget/Info.plist", _plist_xml({"CFBundleName": "Minimal"}))
    write(repo, "mobile/ios/Sources/MinimalTarget/Main.swift", "let x = 1\n")
    commit_all(repo)
    assert mobile_i18n.main() == 0

    write(
        repo,
        "mobile/ios/Sources/MinimalTarget/Main.swift",
        "import LocalAuthentication\nlet d = UserDefaults.standard\n",
    )
    write(repo, "mobile/ios/Sources/MinimalTarget/PrivacyInfo.xcprivacy", _plist_xml(["not-a-dict"]))
    write(repo, "mobile/ios/Sources/MinimalTarget/Info.plist", _plist_xml(["not-a-dict"]))
    commit_all(repo)
    problems, _ = mobile_i18n.check_repo(repo)
    assert any("PrivacyInfo.xcprivacy: plist top-level object must be a dictionary" in p for p in problems)
    assert any("Info.plist: plist top-level object must be a dictionary" in p for p in problems)

    write(
        repo, "mobile/ios/Sources/MinimalTarget/PrivacyInfo.xcprivacy", _plist_xml({"NSPrivacyAccessedAPITypes": "bad"})
    )
    write(repo, "mobile/ios/Sources/MinimalTarget/Info.plist", _plist_xml({"NSFaceIDUsageDescription": "Unlock"}))
    write(repo, "mobile/ios/Sources/MinimalTarget/Resources/en.lproj/InfoPlist.strings", '"broken')
    write(
        repo,
        "mobile/ios/Sources/MinimalTarget/Resources/de.lproj/InfoPlist.strings",
        '"NSFaceIDUsageDescription" = "OK";\n',
    )
    commit_all(repo)
    problems, _ = mobile_i18n.check_repo(repo)
    assert any("missing or invalid NSPrivacyAccessedAPITypes" in p for p in problems)
    assert any("en.lproj/InfoPlist.strings" in p and "unterminated string literal" in p for p in problems)

    write(
        repo,
        "mobile/ios/Sources/MinimalTarget/PrivacyInfo.xcprivacy",
        _plist_xml(
            {
                "NSPrivacyAccessedAPITypes": [
                    "skip-non-dict",
                    {
                        "NSPrivacyAccessedAPIType": "NSPrivacyAccessedAPICategoryUserDefaults",
                        "NSPrivacyAccessedAPITypeReasons": ["CA92.1"],
                    },
                ]
            }
        ),
    )
    write(
        repo,
        "mobile/ios/Sources/MinimalTarget/Resources/en.lproj/InfoPlist.strings",
        '"NSFaceIDUsageDescription" = "OK";\n',
    )
    commit_all(repo)
    problems, _ = mobile_i18n.check_repo(repo)
    assert problems == []
    assert ios_privacy.check_ios_targets(repo, ["other/Bad.swift"], mobile_i18n.parse_ios_strings)[0] == []


def test_pre_commit_mobile_i18n_hook_matches_ios_plists_and_privacy_manifests():
    cfg = (Path(__file__).resolve().parents[2] / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    block_m = re.search(r"- id: mobile-i18n\n((?:[ \t]+.*\n)+)", cfg)
    assert block_m, "mobile-i18n hook not found in .pre-commit-config.yaml"
    files_m = re.search(r"^\s+files:\s*(.+)$", block_m.group(1), re.MULTILINE)
    assert files_m, "mobile-i18n hook missing files regex"
    hook_re = re.compile(files_m.group(1).strip())

    for path in (
        "mobile/ios/Sources/TonaApp/Info.plist",
        "mobile/ios/Sources/TonaApp/PrivacyInfo.xcprivacy",
        "mobile/ios/Sources/TonaShareExtension/Info.plist",
        "mobile/ios/Sources/TonaShareExtension/PrivacyInfo.xcprivacy",
        "mobile/ios/Sources/TonaApp/Views/HomeView.swift",
        "mobile/ios/Sources/TonaApp/Resources/en.lproj/Localizable.strings",
        "mobile/ios/Sources/TonaApp/Resources/de.lproj/InfoPlist.strings",
        "mobile/android/app/src/main/java/dev/tona/mobile/ui/HomeScreen.kt",
        "mobile/android/app/src/main/res/values/strings.xml",
        "mobile/android/app/src/main/res/values-de/strings.xml",
    ):
        assert hook_re.search(path), f"mobile-i18n files regex missed {path}"

    for unrelated in (
        "mobile/ios/project.yml",
        "mobile/android/build.gradle.kts",
        "engine/core/backend.cpp",
    ):
        assert not hook_re.search(unrelated), f"mobile-i18n files regex unexpectedly matched {unrelated}"
