# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import dependencies
import pytest
from conftest import commit_all, git, write

SHA = "a" * 40
HASH = "b" * 64


def test_hashed_pinned_requirements_pass():
    text = (
        f"# c\nfoo==1.0 \\\n    --hash=sha256:{HASH} \\\n    --hash=sha256:{HASH}\n    # via x\n"
        f"bar_baz==2 --hash=sha256:{HASH}\n"
    )
    names, problems = dependencies.pip_file("r.txt", text)
    assert names == ["foo", "bar_baz"]
    assert problems == []


@pytest.mark.parametrize(
    ("line", "fragment"),
    [
        ("foo>=1.0 --hash=sha256:" + HASH, "not pinned"),
        ("foo --hash=sha256:" + HASH, "not pinned"),
        ("foo==1.0", "no `--hash"),
        ("foo~=1.0", "not pinned"),
        (f"foo==1.0 # --hash=sha256:{HASH}", "no `--hash"),
        ("foo==1.0 --hash=sha256:short", "no `--hash"),
        ("foo==1.0 --hash=sha256:" + "z" * 64, "no `--hash"),
        ("./evil-1.0-py3-none-any.whl", "unpinned or unsupported"),
        ("/tmp/evil.whl", "unpinned or unsupported"),
    ],
)
def test_unpinned_or_unhashed_requirement_fails(line, fragment):
    _, problems = dependencies.pip_file("r.txt", line + "\n")
    assert any(fragment in p for p in problems)


@pytest.mark.parametrize(
    "line",
    [
        "-e .",
        "--editable git+https://example.org/repo.git",
        "-r other.txt",
        "--requirement=other.txt",
        "-c constraints.txt",
        "--constraint constraints.txt",
        "--extra-index-url https://example.org/simple",
        "--index-url https://example.org/simple",
        "-i https://example.org/simple",
        "--find-links ./wheels",
        "-f ./wheels",
        "--trusted-host evil.example",
        "--trusted-host=evil.example",
        "--pre",
    ],
)
def test_unsafe_pip_options_are_flagged(line):
    names, problems = dependencies.pip_file("r.lock", line + "\n")
    assert names == []
    assert len(problems) == 1
    assert "unsafe or unpinned pip option" in problems[0]


def test_allowed_pip_options_and_rocm_lock_index_pass():
    rocm_idx = "--index-url https://stable.repo.amd.com/rocm/whl-next/\n"
    assert dependencies.pip_file("toolchain/rocm-10.1.lock", rocm_idx) == ([], [])
    assert dependencies.pip_file("r.lock", "--require-hashes\n--only-binary=:all:\n") == ([], [])


PRE_COMMIT = f"""repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.17.3
    hooks:
      - id: ruff
  - repo: https://github.com/example/tool
    rev: {SHA}
  - repo: local
    hooks:
      - id: x
        additional_dependencies: ["clang-format==22.1.8", "github.com/a/b/v8@v8.30.1"]
"""


def test_pre_commit_pins_pass_and_names_are_collected():
    names, problems = dependencies.pre_commit_file(".pre-commit-config.yaml", PRE_COMMIT)
    assert names == ["astral-sh/ruff-pre-commit", "example/tool", "clang-format", "github.com/a/b/v8"]
    assert problems == []


@pytest.mark.parametrize("rev", ["main", "master", "v1", "latest", "stable"])
def test_pre_commit_branch_or_floating_rev_fails(rev):
    text = f"repos:\n  - repo: https://github.com/x/y\n    rev: {rev}\n"
    assert dependencies.pre_commit_file("c", text)[1]


def test_pre_commit_unpinned_additional_dependency_fails():
    text = (
        "repos:\n  - repo: local\n    hooks:\n"
        "      - additional_dependencies: [lizard, 'foo>=1', 'evil==*', 'evil==1.*']\n"
    )
    assert len(dependencies.pre_commit_file("c", text)[1]) == 4


def test_pre_commit_block_sequence_additional_dependencies():
    good = (
        "repos:\n"
        "  - repo: local\n"
        "    hooks:\n"
        "      - id: x\n"
        "        additional_dependencies:\n"
        "          - clang-format==22.1.8\n"
        "          - 'github.com/a/b/v8@v8.30.1'\n"
        "        entry: clang-format\n"
    )
    names, problems = dependencies.pre_commit_file(".pre-commit-config.yaml", good)
    assert names == ["clang-format", "github.com/a/b/v8"]
    assert problems == []

    bad = (
        "repos:\n"
        "  - repo: local\n"
        "    hooks:\n"
        "      - id: x\n"
        "        additional_dependencies:\n"
        "          - lizard\n"
        "          - 'foo>=1.0'\n"
        "      - id: y\n"
    )
    names, problems = dependencies.pre_commit_file(".pre-commit-config.yaml", bad)
    assert names == ["lizard", "foo>=1.0"]
    assert len(problems) == 2


def test_pre_commit_multiline_flow_additional_dependencies():
    good = (
        "repos:\n"
        "  - repo: local\n"
        "    hooks:\n"
        "      - id: x\n"
        "        additional_dependencies: [\n"
        '          "clang-format==22.1.8", # pinned\n'
        '          "github.com/a/b/v8@v8.30.1",\n'
        "        ]\n"
    )
    names, problems = dependencies.pre_commit_file(".pre-commit-config.yaml", good)
    assert names == ["clang-format", "github.com/a/b/v8"]
    assert problems == []

    bad = (
        "repos:\n"
        "  - repo: local\n"
        "    hooks:\n"
        "      - id: x\n"
        "        additional_dependencies: [\n"
        '          "clang-format==22.1.8",\n'
        '          "lizard",\n'
        "        ]\n"
    )
    names, problems = dependencies.pre_commit_file(".pre-commit-config.yaml", bad)
    assert names == ["clang-format", "lizard"]
    assert len(problems) == 1
    assert "lizard" in problems[0]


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


def test_workflow_actions_must_be_pinned_to_a_sha():
    text = (
        f"      - uses: actions/checkout@{SHA} # v7\n"
        "      - uses: actions/cache@v4\n"
        "      - uses: ./.github/actions/local\n"
        f"      - uses: github/codeql-action/init@{SHA}\n"
        "      - uses: docker://alpine:3\n"
    )
    names, problems = dependencies.workflow_file("w.yml", text)
    assert names == ["actions/checkout", "actions/cache", "github/codeql-action"]
    assert len(problems) == 2
    assert "w.yml:2" in problems[0] and "digest" in problems[1]


def test_cmake_fetch_needs_a_sha_or_a_url_hash():
    good = f"FetchContent_Declare(a\n    GIT_REPOSITORY https://x\n    GIT_TAG {SHA}  # v1\n    SYSTEM)\n"
    by_hash = f"FetchContent_Declare(b URL https://x/y.tgz URL_HASH SHA256={HASH})\n"
    tag = "FetchContent_Declare(c GIT_REPOSITORY https://x GIT_TAG v1.2.3)\n"
    branch = "ExternalProject_Add(d GIT_REPOSITORY https://x GIT_TAG main)\n"
    spaced_lower = "fetchcontent_declare (e GIT_REPOSITORY https://x GIT_TAG main)\n"
    assert dependencies.cmake_file("C", good + by_hash) == (["a", "b"], [])
    assert len(dependencies.cmake_file("C", tag + branch + spaced_lower)[1]) == 3


def test_models_need_revision_sha_hashes_and_a_license():
    good = f'[m]\nlicense = "MIT"\nrevision = "{SHA}"\nfiles = [ {{ path = "a", sha256 = "{HASH}" }} ]\n'
    assert dependencies.models_file("m.toml", good)[1] == []
    bad = '[m]\nrevision = "main"\nfiles = [ { path = "a", sha256 = "abc" } ]\n'
    assert len(dependencies.models_file("m.toml", bad)[1]) == 3
    unpublished = '[m]\nrevision = "UNPUBLISHED"\nfiles = []\n'
    assert dependencies.models_file("m.toml", unpublished)[1] == []


def test_vendored_entries_must_be_in_the_readme(tmp_path):
    write(tmp_path, "engine/third_party/README.md", "| `lib.h` | x |\nLICENSE-lib\n")
    write(tmp_path, "engine/third_party/lib.h")
    write(tmp_path, "engine/third_party/LICENSE-lib")
    assert dependencies.vendored(tmp_path) == (["LICENSE-lib"], [])
    write(tmp_path, "engine/third_party/sneaky.h")
    assert "sneaky.h" in dependencies.vendored(tmp_path)[1][0]


def test_listed_is_a_word_match():
    doc = "| pytest, pluggy | Actions/Checkout | MIT |"
    assert dependencies.listed("pytest", doc)
    assert dependencies.listed("actions/checkout", doc)
    assert not dependencies.listed("pytes", doc)
    assert not dependencies.listed("plug", doc)


def test_main_reports_an_unlisted_dependency(repo, capsys):
    write(repo, "docs/contribute/licenses.md", "pytest MIT\n")
    write(repo, "tools/requirements.txt", f"pytest==9 --hash=sha256:{HASH}\nslopsquat==1 --hash=sha256:{HASH}\n")
    commit_all(repo)
    assert dependencies.main() == 1
    err = capsys.readouterr().err
    assert "`slopsquat` is not listed" in err
    assert "pytest`" not in err
    write(repo, "docs/contribute/licenses.md", "pytest slopsquat\n")
    assert dependencies.main() == 0


GO_TOML = f"""[go]
version = "1.27.4"
license = "BSD-3-Clause"

[go.sha256]
"go1.27.4.linux-amd64.tar.gz" = "{HASH}"

[tools]
govulncheck = "golang.org/x/vuln/cmd/govulncheck@v1.9.0"
"""


def test_go_toolchain_pins_pass_and_name_go_and_the_tools():
    names, problems = dependencies.go_toolchain_file("toolchain/go.toml", GO_TOML)
    assert names == ["go", "golang.org/x/vuln/cmd/govulncheck"]
    assert problems == []


@pytest.mark.parametrize(
    ("old", "new", "fragment"),
    [
        ('version = "1.27.4"', 'version = "latest"', "not a release number"),
        ('license = "BSD-3-Clause"', 'license = ""', "no `license`"),
        (f'= "{HASH}"', '= "abc"', "64-digit sha256"),
        ('"go1.27.4.linux', '"go1.26.0.linux', "not an archive of go1.27.4"),
        ("@v1.9.0", "@latest", "not pinned to a release"),
    ],
)
def test_go_toolchain_pins_fail(old, new, fragment):
    _, problems = dependencies.go_toolchain_file("toolchain/go.toml", GO_TOML.replace(old, new))
    assert any(fragment in p for p in problems)


def test_go_modules_need_their_go_sum_hash(tmp_path):
    mod = "module example.org/app\n\ngo 1.27.0\n\nrequire (\n\tgolang.org/x/net v0.40.0\n"
    mod += "\texample.com/b v1.2.3 // indirect\n)\n"
    write(tmp_path, "app/go.sum", "golang.org/x/net v0.40.0 h1:abc=\ngolang.org/x/net v0.40.0/go.mod h1:def=\n")
    names, problems = dependencies.go_mod_file("app/go.mod", mod, tmp_path)
    assert names == ["golang.org/x/net", "example.com/b"]
    assert problems == ["app/go.mod: `example.com/b v1.2.3` has no hash in go.sum"]
    names, problems = dependencies.go_mod_file("app/go.mod", "module x/app\n\ngo 1.27.0\n", tmp_path)
    assert names == [] and problems == []


def test_pdfium_browser_container_and_workflow_images():
    pdf = f'[pdfium]\ncommit = "{SHA}"\nlicense = "BSD-3-Clause"\n[pdfium.sha256]\n"a.tgz" = "{HASH}"\n'
    assert dependencies.pdfium_file("toolchain/pdfium.toml", pdf) == (["PDFium"], [])
    assert dependencies.pdfium_file("toolchain/pdfium.toml", pdf.replace(SHA, "bad"))[1]

    br = f'version = "159.0.8154.6"\nsha256 = "{HASH}"\nsize = 1234\n'
    assert dependencies.browser_lock_file("app/uitest/browser.lock.toml", br) == (["Chrome for Testing"], [])
    assert dependencies.browser_lock_file("app/uitest/browser.lock.toml", br.replace(HASH, "bad"))[1]

    assert dependencies.containerfile("bench/Containerfile", f"FROM debian:trixie@sha256:{HASH}\n") == ([], [])
    assert dependencies.containerfile("bench/Containerfile", "FROM debian:trixie\n")[1]
    assert dependencies.workflow_file("ci.yml", f"  container:\n    image: ubuntu:24.04@sha256:{HASH}\n") == ([], [])
    assert dependencies.workflow_file("ci.yml", "  container: ubuntu:24.04\n")[1]


def test_cmake_comments_cannot_fake_git_tag_or_url_hash():
    commented_sha = f"FetchContent_Declare(evil\n    GIT_REPOSITORY https://x\n    # GIT_TAG {SHA}\n    GIT_TAG main)\n"
    commented_hash = f"FetchContent_Declare(evil2\n    URL https://x/y.tgz\n    # URL_HASH SHA256={HASH}\n)\n"
    names, problems = dependencies.cmake_file("CMakeLists.txt", commented_sha + commented_hash)
    assert names == ["evil", "evil2"]
    assert len(problems) == 2


def test_go_mod_replace_directives_require_hashes_and_reject_local_paths(tmp_path):
    mod_unhashed = (
        "module example.org/app\n\ngo 1.27.0\n\n"
        "require golang.org/x/net v0.40.0\n"
        "replace golang.org/x/net => example.com/fork v0.40.1\n"
        "replace (\n\texample.com/a v1.0.0 => example.com/b v1.2.3\n\texample.com/c => ./local\n)\n"
    )
    write(tmp_path, "app/go.sum", "example.com/fork v0.40.1 h1:abc=\n")
    names, problems = dependencies.go_mod_file("app/go.mod", mod_unhashed, tmp_path)
    assert "example.com/fork" in names and "example.com/b" in names
    assert any("example.com/b v1.2.3" in p and "go.sum" in p for p in problems)
    assert any("./local" in p for p in problems)
    assert not any("golang.org/x/net" in p for p in problems)


def test_non_ascii_workflow_path_is_checked_with_quotepath_enabled(repo, capsys):
    git(repo, "config", "core.quotePath", "true")
    write(repo, "docs/contribute/licenses.md", "actions/checkout MIT\n")
    write(repo, ".github/workflows/evilé.yml", "steps:\n  - uses: actions/checkout@v4\n")
    commit_all(repo)
    assert dependencies.main() == 1
    assert ".github/workflows/evilé.yml" in capsys.readouterr().err


@pytest.mark.parametrize(
    "text",
    [
        "# comment \\\nevil-unpinned-pkg\n",
        "    # indented comment \\\nevil-unpinned-pkg\n",
        "# comment \\\n--extra-index-url https://evil.example/simple/\n",
    ],
)
def test_pip_comment_trailing_backslash_does_not_swallow_next_line(text):
    _, problems = dependencies.pip_file("r.txt", text)
    assert problems


@pytest.mark.parametrize(
    "line",
    [
        "--require-hashes --extra-index-url https://evil.example/simple/",
        "--no-index -f ./wheels",
        "--prefer-binary --trusted-host evil.example --pre",
        "--no-binary :all: -r evil.txt",
        "--no-binary :all: -e git+https://evil.example/repo.git",
        f"foo==1.0 --hash=sha256:{HASH} --extra-index-url https://evil.example/simple/",
        f'foo==1.0 --hash=sha256:{HASH} "unclosed',
        "--require-hashes 'unclosed",
    ],
)
def test_pip_multi_option_and_inline_unsafe_flags_are_rejected(line):
    _, problems = dependencies.pip_file("r.lock", line + "\n")
    assert any("unsafe or unpinned pip option" in p for p in problems)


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


def test_cmake_bracket_comments_and_git_repo_cannot_bypass_pinning():
    bracket = (
        f"FetchContent_Declare(evil_bracket\n    URL https://x/y.tgz\n    #[[\n    URL_HASH SHA256={HASH}\n    ]]\n)\n"
    )
    bracket_eq = (
        f"FetchContent_Declare(evil_eq\n    URL https://x/y.tgz\n    #[=[\n    URL_HASH SHA256={HASH}\n    ]=]\n)\n"
    )
    mixed_git = (
        "FetchContent_Declare(evil_git\n    GIT_REPOSITORY https://x\n"
        f"    GIT_TAG main\n    URL_HASH SHA256={HASH}\n)\n"
    )
    no_tag_git = f"FetchContent_Declare(evil_notag\n    GIT_REPOSITORY https://x\n    URL_HASH SHA256={HASH}\n)\n"
    names, problems = dependencies.cmake_file("CMakeLists.txt", bracket + bracket_eq + mixed_git + no_tag_git)
    assert names == ["evil_bracket", "evil_eq", "evil_git", "evil_notag"]
    assert len(problems) == 4
