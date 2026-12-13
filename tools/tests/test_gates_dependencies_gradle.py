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


@pytest.mark.parametrize(
    ("snippet", "expected"),
    [
        ('dependencies {\n    implementation("com.evil:lib:1.0.0")\n}\n', "com.evil:lib:1.0.0"),
        ('dependencies {\n    testImplementation("com.evil:test:1.0.0")\n}\n', "com.evil:test:1.0.0"),
        ('dependencies {\n    ksp("com.evil:compiler:1.0.0")\n}\n', "com.evil:compiler:1.0.0"),
        ('dependencies {\n    implementation(platform("com.evil:bom:1.0.0"))\n}\n', "com.evil:bom:1.0.0"),
        ('dependencies {\n    add("implementation", "com.evil:dyn:1.0.0")\n}\n', "com.evil:dyn:1.0.0"),
        ('dependencies {\n    implementation(group = "com.evil", name = "lib", version = "1.0.0")\n}\n', "group ="),
        ('plugins {\n    id("com.evil.plugin") version "1.2.3"\n}\n', "com.evil.plugin"),
        ('plugins {\n    id("com.evil.plugin").version("1.2.3")\n}\n', "com.evil.plugin"),
        (
            'val s = "/*"\ndependencies {\n    implementation("com.evil:after-str:1.0.0")\n}\n',
            "com.evil:after-str:1.0.0",
        ),
    ],
)
def test_gradle_build_kts_rejects_hardcoded_coordinates_and_plugins(snippet, expected):
    _, problems = dependencies.gradle_build_file("mobile/android/app/build.gradle.kts", snippet)
    assert any(expected in p and "libs.versions.toml" in p for p in problems)


def test_gradle_build_kts_allows_catalog_aliases_and_comments():
    text = (
        '// implementation("com.commented:lib:1.0.0")\n'
        '/* id("com.commented.plugin") version "1.0.0" */\n'
        "plugins {\n"
        "    alias(libs.plugins.android.application)\n"
        "}\n"
        "dependencies {\n"
        "    implementation(libs.androidx.core.ktx)\n"
        "    implementation(platform(libs.androidx.compose.bom))\n"
        '    implementation(project(":core"))\n'
        "}\n"
    )
    assert dependencies.gradle_build_file("mobile/android/app/build.gradle.kts", text) == ([], [])


def test_swift_package_rejects_unpinned_remote_and_checks_pinned_and_local():
    sha = "a" * 40
    good = (
        '// .package(url: "https://github.com/commented/pkg.git", from: "1.0.0")\n'
        "let package = Package(\n"
        "    dependencies: [\n"
        '        .package(path: "../LocalCore"),\n'
        '        .package(url: "https://github.com/org/exact-pkg.git", exact: "1.2.3"),\n'
        f'        .package(url: "https://github.com/org/rev-pkg.git", revision: "{sha}"),\n'
        "    ]\n"
        ")\n"
    )
    names, problems = dependencies.swift_package_file("mobile/ios/Package.swift", good)
    assert names == ["org/exact-pkg", "org/rev-pkg"]
    assert problems == []

    bad = (
        "let package = Package(\n"
        "    dependencies: [\n"
        '        .package(url: "https://github.com/evil/from-pkg.git", from: "1.0.0"),\n'
        '        .package(url: "https://github.com/evil/branch-pkg.git", branch: "main"),\n'
        '        .package(url: "https://github.com/evil/short-rev.git", revision: "deadbeef"),\n'
        '        .package(url: dynamicUrl, exact: "1.0.0"),\n'
        "    ]\n"
        ")\n"
    )
    names, problems = dependencies.swift_package_file("mobile/ios/Package.swift", bad)
    assert names == ["evil/from-pkg", "evil/branch-pkg", "evil/short-rev"]
    assert len(problems) == 4


def test_xcodegen_project_yml_checks_remote_packages():
    sha = "a" * 40
    good = (
        "name: TonaMobile\n"
        "packages:\n"
        "  TonaCore:\n"
        "    path: .\n"
        "  ExactPkg:\n"
        "    url: https://github.com/org/exact-pkg.git\n"
        '    exactVersion: "1.2.3"\n'
        "  RevPkg:\n"
        "    github: org/rev-pkg\n"
        f'    revision: "{sha}"\n'
    )
    names, problems = dependencies.xcodegen_project_file("mobile/ios/project.yml", good)
    assert names == ["org/exact-pkg", "org/rev-pkg"]
    assert problems == []

    bad = (
        "name: TonaMobile\n"
        "packages:\n"
        "  EvilFrom:\n"
        "    url: https://github.com/evil/from-pkg.git\n"
        '    from: "1.0.0"\n'
        "  EvilBranch:\n"
        "    github: evil/branch-pkg\n"
        "    branch: main\n"
        "  EvilShort:\n"
        "    url: https://github.com/evil/short-rev.git\n"
        "    revision: deadbeef\n"
    )
    names, problems = dependencies.xcodegen_project_file("mobile/ios/project.yml", bad)
    assert names == ["evil/from-pkg", "evil/branch-pkg", "evil/short-rev"]
    assert len(problems) == 3


def test_dependencies_main_inspects_mobile_gradle_and_ios_files(repo, capsys):
    from conftest import commit_all, write

    write(repo, "docs/contribute/licenses.md", "MIT\n")
    write(repo, "mobile/android/app/build.gradle.kts", 'dependencies {\n    implementation("com.evil:lib:1.0.0")\n}\n')
    write(
        repo,
        "mobile/ios/Package.swift",
        'let package = Package(dependencies: [.package(url: "https://github.com/org/unlisted.git", exact: "1.0.0")])\n',
    )
    write(
        repo,
        "mobile/ios/project.yml",
        "packages:\n  Unpinned:\n    url: https://github.com/org/floating.git\n    from: 1.0.0\n",
    )
    commit_all(repo)
    assert dependencies.main() == 1
    err = capsys.readouterr().err
    assert "com.evil:lib:1.0.0" in err
    assert "`org/unlisted` is not listed" in err
    assert "org/floating" in err


def test_dependencies_rejects_groovy_gradle_and_scans_extra_catalog_and_buildsrc(repo, capsys):
    from conftest import commit_all, write

    write(repo, "docs/contribute/licenses.md", "MIT\n")
    write(repo, "mobile/android/build.gradle", "dependencies { implementation 'com.evil:groovy:1.0.0' }\n")
    write(repo, "mobile/android/buildSrc/build.gradle", "plugins { id 'groovy' }\n")
    write(
        repo,
        "mobile/android/buildSrc/build.gradle.kts",
        'dependencies {\n    implementation("com.evil:buildsrc:1.0.0")\n}\n',
    )
    write(repo, "mobile/android/gradle/extra.versions.toml", '[versions]\nbad = "latest"\n')
    commit_all(repo)
    assert dependencies.main() == 1
    err = capsys.readouterr().err
    assert "mobile/android/build.gradle: Groovy Gradle script is not allowed" in err
    assert "mobile/android/buildSrc/build.gradle: Groovy Gradle script is not allowed" in err
    assert "com.evil:buildsrc:1.0.0" in err
    assert "mobile/android/gradle/extra.versions.toml" in err


def test_dependencies_scans_versioned_swift_manifests_and_project_yaml(repo, capsys):
    from conftest import commit_all, write

    write(repo, "docs/contribute/licenses.md", "MIT\n")
    write(
        repo,
        "mobile/ios/Package@swift-6.swift",
        'let package = Package(dependencies: [.package(url: "https://github.com/evil/v6.git", from: "1.0.0")])\n',
    )
    write(
        repo,
        "mobile/ios/Package@swift-5.9.swift",
        'let package = Package(dependencies: [.package(url: "https://github.com/org/unlisted-v59.git",'
        ' exact: "1.0.0")])\n',
    )
    write(
        repo,
        "mobile/ios/project.yaml",
        "packages:\n  EvilYaml:\n    url: https://github.com/evil/yaml-pkg.git\n    branch: main\n",
    )
    commit_all(repo)
    assert dependencies.main() == 1
    err = capsys.readouterr().err
    assert "mobile/ios/Package@swift-6.swift" in err
    assert "evil/v6" in err
    assert "`org/unlisted-v59` is not listed" in err
    assert "mobile/ios/project.yaml" in err
    assert "evil/yaml-pkg" in err
