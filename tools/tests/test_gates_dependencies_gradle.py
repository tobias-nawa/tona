# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import dependencies
import pytest

HASH = "b" * 64

GRADLE_TOML = """[versions]
agp = "9.3.1"
composeBom = "2026.02.01"
okhttp = "4.12.0"

[libraries]
androidx-compose-bom = { group = "androidx.compose", name = "compose-bom", version.ref = "composeBom" }
androidx-compose-ui = { group = "androidx.compose.ui", name = "ui" }
okhttp = { group = "com.squareup.okhttp3", name = "okhttp", version.ref = "okhttp" }

[plugins]
android-application = { id = "com.android.application", version.ref = "agp" }
"""


def test_gradle_catalog_pins_pass_and_report_coordinates():
    names, problems = dependencies.gradle_catalog_file("mobile/android/gradle/libs.versions.toml", GRADLE_TOML)
    assert names == [
        "androidx.compose:compose-bom",
        "androidx.compose.ui:ui",
        "com.squareup.okhttp3:okhttp",
        "com.android.application",
    ]
    assert problems == []


@pytest.mark.parametrize(
    ("old", "new", "fragment"),
    [
        ('okhttp = "4.12.0"', 'okhttp = "latest"', "not a release number"),
        ('version.ref = "okhttp"', 'version.ref = "missing"', "unknown version"),
        ('version.ref = "okhttp"', 'version = "4.+"', "not a release number"),
        (', version.ref = "okhttp"', "", "no pinned version"),
        ('version.ref = "agp"', 'version.ref = "nope"', "unknown version"),
    ],
)
def test_gradle_catalog_unpinned_or_broken_ref_fails(old, new, fragment):
    _, problems = dependencies.gradle_catalog_file(
        "mobile/android/gradle/libs.versions.toml", GRADLE_TOML.replace(old, new)
    )
    assert any(fragment in p for p in problems)


def test_gradle_catalog_bom_module_form_and_malformed_plugins():
    bom_mod = """[versions]
composeBom = "2026.02.01"

[libraries]
compose-bom = { module = "androidx.compose:compose-bom", version.ref = "composeBom" }
compose-ui = { module = "androidx.compose.ui:ui" }
"""
    names, problems = dependencies.gradle_catalog_file("libs.versions.toml", bom_mod)
    assert names == ["androidx.compose:compose-bom", "androidx.compose.ui:ui"]
    assert problems == []

    bad_plugins = """[plugins]
missing-id = { version = "1.2.3" }
bad-str = "no-colon"
bad-type = 42
"""
    _, problems = dependencies.gradle_catalog_file("libs.versions.toml", bad_plugins)
    assert len(problems) == 3


def test_gradle_wrapper_properties_requires_sha256():
    good = (
        f"distributionUrl=https\\://services.gradle.org/distributions/gradle-9.5.0-bin.zip\n"
        f"distributionSha256Sum={HASH}\n"
    )
    assert dependencies.gradle_wrapper_file("gradle-wrapper.properties", good) == (["gradle"], [])
    no_hash = "distributionUrl=https\\://services.gradle.org/distributions/gradle-9.5.0-bin.zip\n"
    assert any("distributionSha256Sum" in p for p in dependencies.gradle_wrapper_file("p", no_hash)[1])
    bad_hash = no_hash + "distributionSha256Sum=deadbeef\n"
    assert any("distributionSha256Sum" in p for p in dependencies.gradle_wrapper_file("p", bad_hash)[1])


def test_gradle_unversioned_bom_and_sibling_both_fail():
    unversioned = """[libraries]
evil-bom = { group = "com.evil", name = "evil-bom" }
evil-lib = { group = "com.evil.sub", name = "lib" }
"""
    _, problems = dependencies.gradle_catalog_file("libs.versions.toml", unversioned)
    assert any("`evil-bom`" in p for p in problems)
    assert any("`evil-lib`" in p for p in problems)

    second_bom = """[versions]
goodBom = "1.2.3"

[libraries]
good-bom = { group = "com.good", name = "good-bom", version.ref = "goodBom" }
unpinned-bom = { group = "com.good", name = "other-bom" }
"""
    _, problems = dependencies.gradle_catalog_file("libs.versions.toml", second_bom)
    assert any("`unpinned-bom`" in p for p in problems)
