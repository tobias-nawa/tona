# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for tools/gates/error_handling.py."""

import error_handling
from conftest import commit_all, write


def test_empty_catch_cpp_flagged_and_commented_allowed():
    bad = "void f() {\n    try { work(); } catch (const std::exception&) {}\n}\n"
    assert len(error_handling.check_file("engine/core/a.cpp", bad)) == 1

    commented = "void f() {\n    try { work(); } catch (...) { /* best-effort cleanup */ }\n}\n"
    assert error_handling.check_file("engine/core/a.cpp", commented) == []

    in_string = 'const char* s = "catch (...) {}";\n'
    assert error_handling.check_file("engine/core/a.cpp", in_string) == []


def test_empty_catch_js_flagged_and_commented_allowed():
    bad = "try { f(); } catch (e) {   }\n"
    assert len(error_handling.check_file("app/web/js/a.js", bad)) == 1

    bare_bad = "try { f(); } catch {}\n"
    assert len(error_handling.check_file("app/web/js/a.js", bare_bad)) == 1

    commented = "try { f(); } catch {\n  // ignore missing storage\n}\n"
    assert error_handling.check_file("app/web/js/a.js", commented) == []


def test_python_bare_except_and_silent_pass():
    bare = "try:\n    work()\nexcept:\n    log()\n"
    assert any("bare `except:`" in p for p in error_handling.check_file("tools/a.py", bare))

    silent = "try:\n    work()\nexcept OSError:\n    pass\n"
    assert any("silent `except ...: pass`" in p for p in error_handling.check_file("scripts/a.py", silent))

    commented = "try:\n    work()\nexcept OSError:\n    pass  # process exited\n"
    assert error_handling.check_file("scripts/a.py", commented) == []

    suppressed = "import contextlib\nwith contextlib.suppress(OSError):\n    work()\n"
    assert error_handling.check_file("scripts/a.py", suppressed) == []


def test_go_http_body_close_and_return():
    leaked = (
        "package p\n"
        "func bad(c *http.Client, req *http.Request) error {\n"
        "\tresp, err := c.Do(req)\n"
        "\tif err != nil { return err }\n"
        "\t_ = resp.StatusCode\n"
        "\treturn nil\n"
        "}\n"
    )
    assert len(error_handling.check_file("app/internal/x/a.go", leaked)) == 1

    closed = (
        "package p\n"
        "func good(url string) error {\n"
        "\tresp, err := http.Get(url)\n"
        "\tif err != nil { return err }\n"
        "\tdefer resp.Body.Close()\n"
        "\treturn nil\n"
        "}\n"
    )
    assert error_handling.check_file("app/internal/x/a.go", closed) == []

    returned = (
        "package p\n"
        "func passThrough(c *http.Client, req *http.Request) (*http.Response, error) {\n"
        "\tresp, err := c.Do(req)\n"
        "\tif err != nil { return nil, err }\n"
        "\treturn resp, nil\n"
        "}\n"
    )
    assert error_handling.check_file("app/internal/x/a.go", returned) == []


def test_main_cli_pass_and_fail(repo):
    write(repo, "tools/ok.py", "import contextlib\nwith contextlib.suppress(OSError):\n    pass\n")
    commit_all(repo)
    assert error_handling.main([]) == 0

    write(repo, "tools/bad.py", "try:\n    x = 1\nexcept ValueError:\n    pass\n")
    commit_all(repo)
    assert error_handling.main([]) == 1
