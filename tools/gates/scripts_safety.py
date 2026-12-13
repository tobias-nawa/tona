# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Scripts safety gate: forbid shell -c string interpolation and enforce release script UTF-8/LF hygiene.

Usage: scripts_safety.py [FILE...]  (no arguments: all tracked non-test Python files under tools/ and scripts/)

Rules:
1. No `bash -c` / `sh -c` dynamic string interpolation (tools/**/*.py, scripts/**/*.py, non-test):
   `subprocess.run`, `Popen`, `check_output`, and `check_call` must not pass an f-string, `%`, `.format()`,
   or dynamic `+` string concatenation as the script argument to `bash -c` or `sh -c`. Pass a direct argv
   list or positional `"$1"` arguments instead.
2. Release script Windows UTF-8/LF hygiene (scripts/release_*.py):
   - Reject raw `sys.stdin.read()` / `readline()` / `readlines()` (use `sys.stdin.buffer.read().decode("utf-8")`).
   - Reject text-mode `open(...)` / `.open(...)` and `.read_text(...)` / `.write_text(...)` without explicit
     `encoding="utf-8"` (and `newline="\\n"` on text writes).
   - Reject text-mode `print(...)` to stdout and `sys.stdout.write(...)` (use `file=sys.stderr` for status
     messages or `sys.stdout.buffer.write(...encode("utf-8"))` for stdout output).
"""

import ast
import sys
from pathlib import PurePosixPath

from common import fail_if_empty, gate_files, repo_root, report

TARGET_PREFIXES = ("tools/", "scripts/")
SUBPROCESS_FUNCS = frozenset({"run", "Popen", "check_output", "check_call"})
SHELL_BINS = frozenset({"bash", "sh", "/bin/bash", "/bin/sh", "/usr/bin/bash", "/usr/bin/sh"})
SHORT_SHELL_FLAGS = frozenset("euxlci")
UTF8_NAMES = frozenset({"utf-8", "utf8"})


def _is_test_script(rel: str) -> bool:
    name = PurePosixPath(rel).name
    return rel.startswith("tools/tests/") or name.startswith("test_") or name.endswith("_test.py")


def _is_release_script(rel: str) -> bool:
    p = PurePosixPath(rel)
    return p.parent.as_posix() == "scripts" and p.name.startswith("release_") and p.suffix == ".py"


def _str_const(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _is_static_str(node: ast.AST) -> bool:
    if _str_const(node) is not None:
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _is_static_str(node.left) and _is_static_str(node.right)
    return False


def _is_dynamic_str(node: ast.AST) -> bool:
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return not _is_static_str(node)
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format"


def _is_c_flag(tok: str) -> bool:
    return tok == "-c" or (
        tok.startswith("-")
        and not tok.startswith("--")
        and len(tok) >= 2
        and tok.endswith("c")
        and set(tok[1:]).issubset(SHORT_SHELL_FLAGS)
    )


def _collect_imports(tree: ast.Module) -> tuple[set[str], set[str], set[str]]:
    """Return (subprocess_module_aliases, direct_subprocess_func_names, sys_module_aliases)."""
    sub_mods: set[str] = set()
    sub_funcs: set[str] = set()
    sys_mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name
                if alias.name == "subprocess":
                    sub_mods.add(local)
                elif alias.name == "sys":
                    sys_mods.add(local)
        elif isinstance(node, ast.ImportFrom) and node.module == "subprocess":
            for alias in node.names:
                if alias.name in SUBPROCESS_FUNCS:
                    sub_funcs.add(alias.asname or alias.name)
    return sub_mods, sub_funcs, sys_mods


def _is_subprocess_call(call: ast.Call, sub_mods: set[str], sub_funcs: set[str]) -> bool:
    fn = call.func
    if isinstance(fn, ast.Attribute) and fn.attr in SUBPROCESS_FUNCS:
        return isinstance(fn.value, ast.Name) and fn.value.id in sub_mods
    return isinstance(fn, ast.Name) and fn.id in sub_funcs


def _call_cmd_arg(call: ast.Call) -> ast.expr | None:
    if call.args:
        return call.args[0]
    for kw in call.keywords:
        if kw.arg == "args":
            return kw.value
    return None


def _check_shell_cmd(rel: str, call: ast.Call, bindings: dict[str, ast.expr]) -> list[str]:
    cmd_node = _call_cmd_arg(call)
    if isinstance(cmd_node, ast.Name) and cmd_node.id in bindings:
        cmd_node = bindings[cmd_node.id]
    if not isinstance(cmd_node, (ast.List, ast.Tuple)):
        return []
    elts = cmd_node.elts
    problems: list[str] = []
    for idx, elt in enumerate(elts):
        shell = _str_const(elt)
        if shell not in SHELL_BINS:
            continue
        for j in range(idx + 1, len(elts) - 1):
            tok = _str_const(elts[j])
            if tok is not None and _is_c_flag(tok):
                script_node = elts[j + 1]
                if isinstance(script_node, ast.Name) and script_node.id in bindings:
                    script_node = bindings[script_node.id]
                if _is_dynamic_str(script_node):
                    problems.append(
                        f"{rel}:{call.lineno}: dynamic string interpolation passed to `{shell} {tok}` "
                        '(use direct argv list or positional "$1" arguments instead)'
                    )
                break
    return problems


def _expr_calls(node: ast.AST) -> list[ast.Call]:
    """Collect Call nodes within an expression or simple statement without entering nested defs."""
    calls: list[ast.Call] = []
    stack: list[ast.AST] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(cur, ast.Call):
            calls.append(cur)
        stack.extend(ast.iter_child_nodes(cur))
    return calls


def _stmt_sub_blocks(stmt: ast.stmt) -> list[list[ast.stmt]]:
    blocks: list[list[ast.stmt]] = []
    for attr in ("body", "orelse", "finalbody"):
        sub = getattr(stmt, attr, None)
        if isinstance(sub, list) and sub:
            blocks.append(sub)
    if isinstance(stmt, ast.Try):
        for handler in stmt.handlers:
            blocks.append(handler.body)
    if isinstance(stmt, ast.Match):
        for case in stmt.cases:
            blocks.append(case.body)
    return blocks


def _walk_scope(
    stmts: list[ast.stmt],
    rel: str,
    sub_mods: set[str],
    sub_funcs: set[str],
    inherited: dict[str, ast.expr],
) -> list[str]:
    bindings = dict(inherited)
    problems: list[str] = []
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            problems.extend(_walk_scope(stmt.body, rel, sub_mods, sub_funcs, bindings))
            continue
        if isinstance(stmt, ast.ClassDef):
            problems.extend(_walk_scope(stmt.body, rel, sub_mods, sub_funcs, bindings))
            continue
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            bindings[stmt.targets[0].id] = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            bindings[stmt.target.id] = stmt.value
        for call in _expr_calls(stmt):
            if _is_subprocess_call(call, sub_mods, sub_funcs):
                problems.extend(_check_shell_cmd(rel, call, bindings))
        for block in _stmt_sub_blocks(stmt):
            problems.extend(_walk_scope(block, rel, sub_mods, sub_funcs, bindings))
    return problems


def _kwarg(call: ast.Call, name: str) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _is_sys_stream(node: ast.AST, sys_mods: set[str], stream: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == stream
        and isinstance(node.value, ast.Name)
        and node.value.id in sys_mods
    )


def _is_utf8_arg(node: ast.expr | None) -> bool:
    val = _str_const(node)
    return val is not None and val.lower() in UTF8_NAMES


def _is_lf_newline(node: ast.expr | None) -> bool:
    return _str_const(node) == "\n"


def _check_open_call(rel: str, call: ast.Call, *, is_method: bool) -> list[str]:
    mode_arg = _kwarg(call, "mode")
    if mode_arg is None:
        pos_idx = 0 if is_method else 1
        mode_arg = call.args[pos_idx] if len(call.args) > pos_idx else None
    mode = _str_const(mode_arg) if mode_arg is not None else "r"
    if mode is not None and "b" in mode:
        return []
    problems: list[str] = []
    if not _is_utf8_arg(_kwarg(call, "encoding")):
        problems.append(f'{rel}:{call.lineno}: text-mode open() must pass encoding="utf-8"')
    is_write = mode is None or any(ch in mode for ch in ("w", "a", "x", "+"))
    if is_write and not _is_lf_newline(_kwarg(call, "newline")):
        problems.append(f'{rel}:{call.lineno}: text-mode write open() must pass newline="\\n"')
    return problems


def _check_release_name_call(rel: str, call: ast.Call, name: str, sys_mods: set[str]) -> list[str]:
    if name == "print":
        file_arg = _kwarg(call, "file")
        if file_arg is None or not _is_sys_stream(file_arg, sys_mods, "stderr"):
            return [
                f"{rel}:{call.lineno}: release script print() to stdout is forbidden on Windows "
                '(use file=sys.stderr for status or sys.stdout.buffer.write(...encode("utf-8")) for data)'
            ]
        return []
    if name == "open":
        return _check_open_call(rel, call, is_method=False)
    return []


def _check_path_text_call(rel: str, call: ast.Call, attr: str) -> list[str]:
    if attr == "read_text":
        enc = _kwarg(call, "encoding") or (call.args[0] if call.args else None)
        return [] if _is_utf8_arg(enc) else [f'{rel}:{call.lineno}: read_text() must pass encoding="utf-8"']
    problems: list[str] = []
    enc = _kwarg(call, "encoding") or (call.args[1] if len(call.args) > 1 else None)
    if not _is_utf8_arg(enc):
        problems.append(f'{rel}:{call.lineno}: write_text() must pass encoding="utf-8"')
    nl = _kwarg(call, "newline") or (call.args[3] if len(call.args) > 3 else None)
    if not _is_lf_newline(nl):
        problems.append(f'{rel}:{call.lineno}: write_text() must pass newline="\\n"')
    return problems


def _check_release_call(rel: str, call: ast.Call, sys_mods: set[str]) -> list[str]:
    fn = call.func
    if isinstance(fn, ast.Name):
        return _check_release_name_call(rel, call, fn.id, sys_mods)
    if not isinstance(fn, ast.Attribute):
        return []
    if fn.attr in ("read", "readline", "readlines") and _is_sys_stream(fn.value, sys_mods, "stdin"):
        return [
            f"{rel}:{call.lineno}: raw sys.stdin.{fn.attr}() uses platform locale encoding "
            '(use sys.stdin.buffer.read().decode("utf-8"))'
        ]
    if fn.attr in ("write", "writelines") and _is_sys_stream(fn.value, sys_mods, "stdout"):
        return [
            f"{rel}:{call.lineno}: text-mode sys.stdout.{fn.attr}() translates LF to CRLF on Windows "
            '(use sys.stdout.buffer.write(...encode("utf-8")))'
        ]
    if fn.attr == "open":
        return _check_open_call(rel, call, is_method=True)
    if fn.attr in ("read_text", "write_text"):
        return _check_path_text_call(rel, call, fn.attr)
    return []


def check_file(rel: str, source: str) -> list[str]:
    """Return all script-safety and release UTF-8/LF hygiene violations for one Python file."""
    if not rel.startswith(TARGET_PREFIXES) or not rel.endswith(".py") or _is_test_script(rel):
        return []
    try:
        tree = ast.parse(source, filename=rel)
    except SyntaxError as exc:
        return [f"{rel}:{exc.lineno or 1}: syntax error: {exc.msg}"]
    sub_mods, sub_funcs, sys_mods = _collect_imports(tree)
    problems = _walk_scope(tree.body, rel, sub_mods, sub_funcs, {})
    if _is_release_script(rel):
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                problems.extend(_check_release_call(rel, node, sys_mods))
    return problems


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = repo_root()
    files, explicit = gate_files(args, (".py",))
    files = [f for f in files if f.startswith(TARGET_PREFIXES) and not _is_test_script(f)]
    if not explicit:
        fail_if_empty(files, "scripts-safety")
    problems: list[str] = []
    for rel in files:
        text = (root / rel).read_text(encoding="utf-8", errors="replace")
        problems.extend(check_file(rel, text))
    return report(
        "scripts-safety",
        problems,
        len(files),
        "Avoid dynamic string interpolation in bash/sh -c and enforce UTF-8/LF binary I/O in scripts/release_*.py.",
    )


if __name__ == "__main__":
    sys.exit(main())
