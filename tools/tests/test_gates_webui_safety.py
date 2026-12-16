# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for tools/gates/webui_safety.py."""

import pytest
import webui_safety
from conftest import commit_all, write


@pytest.mark.parametrize(
    ("src", "sink"),
    [
        ("el.innerHTML = data;\n", "innerHTML"),
        ("el.outerHTML = data;\n", "outerHTML"),
        ("el.insertAdjacentHTML('beforeend', data);\n", "insertAdjacentHTML"),
        ("document.write('<p>x</p>');\n", "document.write("),
        ("document.writeln('<p>x</p>');\n", "document.writeln("),
        ("eval(userCode);\n", "eval("),
        ("window.eval(userCode);\n", "eval("),
        ("const fn = new Function('a', body);\n", "new Function("),
        ("const fn = Function('a', body);\n", "Function("),
        ("const fn = window.Function('a', body);\n", "Function("),
        ("const s = `${el.innerHTML = x}`;\n", "innerHTML"),
        ("const s = `prefix ${eval(x)} suffix`;\n", "eval("),
        ("const s = `${a ? `inner ${eval(y)}` : ''}`;\n", "eval("),
        ("const s = `${/}/} ${el.innerHTML = x}`;\n", "innerHTML"),
        ("const s = `${/}/ + eval(x)}`;\n", "eval("),
        ("const s = fn`${/}/}`;\nel.innerHTML = x;\n", "innerHTML"),
        ("const p = new DOMParser();\n", "DOMParser"),
        ("frame.srcdoc = html;\n", ".srcdoc"),
    ],
)
def test_rule1_flags_xss_sinks(src, sink):
    problems = webui_safety.check_file("app/web/js/view.js", src)
    assert len(problems) == 1
    assert sink in problems[0]


def test_rule1_ignores_comments_strings_and_regexes():
    src = """\
// Strict CSP: zero innerHTML, zero eval(, zero DOMParser, zero .srcdoc
/* document.write("x"); document.writeln("x"); new Function("a"); Function("a"); insertAdjacentHTML; outerHTML */
const doc = "never use innerHTML or eval() or new Function() or Function() or DOMParser";
const tpl = `static innerHTML and eval() and Function() text`;
const re = /innerHTML|outerHTML|["'`]/g;
const ok = calc.eval("1+1");
function foo() { return myFunction(1) + Function.prototype.length; }
const safeObj = obj.Function("x");
"""
    assert webui_safety.check_file("app/web/js/safe.js", src) == []


def test_rule1_template_expr_preserves_line_numbers():
    src = "const s = `line1\nline2\n${eval(x)}`;\n"
    problems = webui_safety.check_file("app/web/js/view.js", src)
    assert len(problems) == 1
    assert "app/web/js/view.js:3:" in problems[0]


def test_scanner_division_keywords_escapes_braces_comments_and_non_aria():
    safe = """\
function check(a, b) {
  const ratio = a / b;
  const grouped = (a) / 2;
  const tpl = `escaped \\` quote ${(() => { const o = {k: 1}; return o.k; })()}`;
  btn.setAttribute("data-id", "Save changes");
  btn.setAttribute("aria-label", t("ok"));
  return /innerHTML/g;
}
"""
    assert webui_safety.check_file("app/web/js/safe.js", safe) == []
    with_comment = 'el.textContent = /* inline */ "Save changes";\n'
    assert len(webui_safety.check_file("app/web/js/view.js", with_comment)) == 1


@pytest.mark.parametrize(
    "src",
    [
        'el.textContent = "Save changes";\n',
        "el.placeholder = 'Enter your name';\n",
        'btn.title = "Close dialog";\n',
        'btn.setAttribute("aria-label", "Delete selected item");\n',
        "btn.setAttribute('aria-label', 'Open settings');\n",
        'throw new Error("Failed to save document");\n',
        'return Promise.reject(new Error("Clipboard unavailable"));\n',
        'el.textContent = "Loading...";\n',
        'el.textContent = "Error!";\n',
        'el.textContent = "Done?";\n',
        "el.textContent = `Failed to load ${name}`;\n",
    ],
)
def test_rule2_flags_hardcoded_english_ui_prose(src):
    problems = webui_safety.check_file("app/web/js/view.js", src)
    assert len(problems) == 1
    assert "hardcoded English UI string" in problems[0]


@pytest.mark.parametrize(
    "src",
    [
        'el.textContent = t("common.save", null, "Save changes");\n',
        'el.textContent = tr("todos.empty_view");\n',
        'el.textContent = "";\n',
        'el.textContent = "—";\n',
        'kbd.textContent = "\\u2318K";\n',
        'dot.textContent = "\\u00b7";\n',
        'el.textContent = "Tona";\n',
        'el.textContent = "HTTPS";\n',
        'el.textContent = "123";\n',
        'el.title = "https://example.com/hello world";\n',
        'el.title = "text/plain; charset=utf-8";\n',
        "el.textContent = `${ver} · ${lic}`;\n",
        "btn.title = `${s.title} (${s.url})`;\n",
        'const s = `${a ? `/${b}` : ""}`;\n',
        '// el.textContent = "Commented out English text";\n',
        "const doc = \"el.textContent = 'Hello world'\";\n",
        'const doc2 = \'btn.setAttribute("aria-label", "Delete selected item")\';\n',
        "const doc3 = 'new Error(\"Failed to save document\")';\n",
        'if (el.textContent === "Hello world") {}\n',
        'const re = /[/\\\\:*?"<>|#`]/g;\nel.textContent = "";\n',
    ],
)
def test_rule2_allows_localized_and_non_prose_strings(src):
    assert webui_safety.check_file("app/web/js/view.js", src) == []


def test_ignores_files_outside_webui_js():
    assert webui_safety.check_file("app/other/file.js", 'el.innerHTML = "<b>x</b>";\n') == []


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        ("await navigator.clipboard?.writeText(text);\n", "navigator.clipboard?.writeText("),
        ("navigator?.clipboard?.writeText(text);\n", "navigator?.clipboard?.writeText("),
        ("navigator?.clipboard.writeText(text);\n", "navigator?.clipboard.writeText("),
        ("navigator.clipboard.writeText?.(text);\n", "navigator.clipboard.writeText?.("),
        ("const s = `${navigator.clipboard?.writeText(x)}`;\n", "navigator.clipboard?.writeText("),
    ],
)
def test_rule3_flags_silent_optional_clipboard_calls(src, expected):
    problems = webui_safety.check_file("app/web/js/view.js", src)
    assert len(problems) == 1
    assert "silent optional-chaining clipboard call" in problems[0]
    assert expected in problems[0]


@pytest.mark.parametrize(
    "src",
    [
        "if (navigator.clipboard?.writeText) {\n  await navigator.clipboard.writeText(text);\n}\n",
        (
            "if (navigator.clipboard && navigator.clipboard.writeText) {\n"
            "  return navigator.clipboard.writeText(text);\n}\n"
        ),
        "// Avoid navigator.clipboard?.writeText(text) on HTTP LAN.\n",
        'const note = "navigator.clipboard?.writeText(text)";\n',
        "const re = /navigator\\.clipboard\\?\\.writeText\\(/;\n",
    ],
)
def test_rule3_allows_explicit_clipboard_checks_and_non_code(src):
    assert webui_safety.check_file("app/web/js/view.js", src) == []


def test_cli_runs_on_repo(repo):
    write(repo, "app/web/js/ok.js", 'el.textContent = t("ok.key", null, "All good");\n')
    commit_all(repo)
    assert webui_safety.main([]) == 0
    assert webui_safety.main(["app/web/js/ok.js"]) == 0

    write(repo, "app/web/js/bad.js", "el.innerHTML = x;\n")
    commit_all(repo)
    assert webui_safety.main([]) == 1


@pytest.mark.parametrize(
    "src",
    [
        "frag.append(...blocks(lines));\n",
        "out.push(...step.nodes);\n",
        "node.prepend(...nodes);\n",
        "list.unshift(first,\n  ...rest);\n",
        "box.append(...inner, ' ', open);\n",
    ],
)
def test_rule4_flags_spread_arguments(src):
    problems = webui_safety.check_file("app/web/js/view.js", src)
    assert len(problems) == 1
    assert "RangeError" in problems[0]


def test_rule4_reports_line_and_allows_safe_forms():
    src = """\
const a = [...xs, ...ys];
node.append(a, b);
appendAll(node, items);
node.append(wrap(...parts));
out.push(f(1, [...rest]));
Math.max(...values);
// node.append(...commented)
const s = "node.append(...text)";
unclosed.append(...
"""
    problems = webui_safety.check_file("app/web/js/view.js", src.rsplit("unclosed", 1)[0])
    assert problems == []
    flagged = webui_safety.check_file("app/web/js/view.js", "const x = 1;\nnode.append(...many);\n")
    assert flagged[0].startswith("app/web/js/view.js:2:")


def test_rule4_unterminated_call_is_ignored():
    assert webui_safety.check_file("app/web/js/view.js", "node.append(a, b") == []
