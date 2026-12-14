# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Scripts safety gate: forbid shell -c interpolation, auth-header urlopen, and enforce release UTF-8/LF hygiene.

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
3. No `urllib.request.urlopen()` in files that set an `Authorization` header (tools/**/*.py, scripts/**/*.py,
   non-test): `urlopen()` forwards `Authorization` across cross-origin redirects; use
   `urllib.request.build_opener()` with a same-origin redirect handler instead.
"""

import ast
import sys
from dataclasses import dataclass
from pathlib import PurePosixPath

from common import fail_if_empty, gate_files, repo_root, report

TARGET_PREFIXES = ("tools/", "scripts/")
SUBPROCESS_FUNCS = frozenset({"run", "Popen", "check_output", "check_call"})
SHELL_BINS = frozenset({"bash", "sh", "/bin/bash", "/bin/sh", "/usr/bin/bash", "/usr/bin/sh"})
SHORT_SHELL_FLAGS = frozenset("euxlci")
UTF8_NAMES = frozenset({"utf-8", "utf8"})
TRY_TYPES = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
Bindings = dict[str, list[ast.expr]]


@dataclass(frozen=True)
class _Imports:
    sub_mods: frozenset[str]
    sub_funcs: frozenset[str]
    sys_mods: frozenset[str]
    urllib_mods: frozenset[str]
    req_mods: frozenset[str]
    urlopen_funcs: frozenset[str]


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


def _record_import(node: ast.Import, buckets: dict[str, set[str]]) -> None:
    for alias in node.names:
        local = alias.asname or alias.name
        if alias.name == "subprocess":
            buckets["sub_mods"].add(local)
        elif alias.name == "sys":
            buckets["sys_mods"].add(local)
        elif alias.name == "urllib":
            buckets["urllib_mods"].add(local)
        elif alias.name == "urllib.request":
            buckets["req_mods" if alias.asname else "urllib_mods"].add(alias.asname or "urllib")


def _record_import_from(node: ast.ImportFrom, buckets: dict[str, set[str]]) -> None:
    for alias in node.names:
        local = alias.asname or alias.name
        if node.module == "subprocess" and alias.name in SUBPROCESS_FUNCS:
            buckets["sub_funcs"].add(local)
        elif node.module == "urllib" and alias.name == "request":
            buckets["req_mods"].add(local)
        elif node.module == "urllib.request" and alias.name == "urlopen":
            buckets["urlopen_funcs"].add(local)


def _collect_imports(tree: ast.Module) -> _Imports:
    """Collect subprocess, sys, and urllib.request import aliases across the module."""
    buckets: dict[str, set[str]] = {
        k: set() for k in ("sub_mods", "sub_funcs", "sys_mods", "urllib_mods", "req_mods", "urlopen_funcs")
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            _record_import(node, buckets)
        elif isinstance(node, ast.ImportFrom):
            _record_import_from(node, buckets)
    return _Imports(**{k: frozenset(v) for k, v in buckets.items()})


def _is_subprocess_call(call: ast.Call, imports: _Imports) -> bool:
    fn = call.func
    if isinstance(fn, ast.Attribute) and fn.attr in SUBPROCESS_FUNCS:
        return isinstance(fn.value, ast.Name) and fn.value.id in imports.sub_mods
    return isinstance(fn, ast.Name) and fn.id in imports.sub_funcs


def _is_urlopen_call(call: ast.Call, imports: _Imports) -> bool:
    fn = call.func
    if isinstance(fn, ast.Name):
        return fn.id in imports.urlopen_funcs
    if isinstance(fn, ast.Attribute) and fn.attr == "urlopen":
        val = fn.value
        if isinstance(val, ast.Name) and val.id in imports.req_mods:
            return True
        if (
            isinstance(val, ast.Attribute)
            and val.attr == "request"
            and isinstance(val.value, ast.Name)
            and val.value.id in imports.urllib_mods
        ):
            return True
    return False


def _has_authorization_header(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value.strip().lower()
            if val == "authorization" or val.startswith("authorization:"):
                return True
    return False


def _check_auth_urlopen(rel: str, tree: ast.Module, imports: _Imports) -> list[str]:
    if not _has_authorization_header(tree):
        return []
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_urlopen_call(node, imports):
            problems.append(
                f"{rel}:{node.lineno}: urllib.request.urlopen() in a file that sets an Authorization header "
                "(use urllib.request.build_opener() with a same-origin redirect handler instead)"
            )
    return problems


def _call_cmd_arg(call: ast.Call) -> ast.expr | None:
    if call.args:
        return call.args[0]
    for kw in call.keywords:
        if kw.arg == "args":
            return kw.value
    return None


def _resolve_exprs(node: ast.expr, bindings: Bindings) -> list[ast.expr]:
    if isinstance(node, ast.Name) and node.id in bindings:
        return bindings[node.id]
    return [node]


def _find_dynamic_shell(cmd_node: ast.expr, bindings: Bindings) -> tuple[str, str] | None:
    if not isinstance(cmd_node, (ast.List, ast.Tuple)):
        return None
    elts = cmd_node.elts
    for idx, elt in enumerate(elts):
        shell = _str_const(elt)
        if shell not in SHELL_BINS:
            continue
        for j in range(idx + 1, len(elts) - 1):
            tok = _str_const(elts[j])
            if tok is not None and _is_c_flag(tok):
                if any(_is_dynamic_str(cand) for cand in _resolve_exprs(elts[j + 1], bindings)):
                    return shell, tok
                break
    return None


def _check_shell_cmd(rel: str, call: ast.Call, bindings: Bindings) -> list[str]:
    cmd_node = _call_cmd_arg(call)
    if cmd_node is None:
        return []
    for cand in _resolve_exprs(cmd_node, bindings):
        hit = _find_dynamic_shell(cand, bindings)
        if hit is not None:
            shell, tok = hit
            return [
                f"{rel}:{call.lineno}: dynamic string interpolation passed to `{shell} {tok}` "
                '(use direct argv list or positional "$1" arguments instead)'
            ]
    return []


def _arg_names(args: ast.arguments) -> set[str]:
    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)
    return names


def _shadow_bindings(bindings: Bindings, names: set[str]) -> Bindings:
    return {k: list(v) for k, v in bindings.items() if k not in names}


def _merge_bindings(maps: list[Bindings]) -> Bindings:
    merged: Bindings = {}
    for m in maps:
        for name, exprs in m.items():
            cur = merged.setdefault(name, [])
            seen = {id(e) for e in cur}
            for expr in exprs:
                if id(expr) not in seen and len(cur) < 16:
                    cur.append(expr)
                    seen.add(id(expr))
    return merged


def _check_expr_calls(node: ast.AST, rel: str, imports: _Imports, bindings: Bindings) -> list[str]:
    """Check subprocess calls in expressions/headers without descending into sub-statements."""
    problems: list[str] = []
    stack: list[tuple[ast.AST, Bindings]] = [(node, bindings)]
    while stack:
        cur, cur_bindings = stack.pop()
        if isinstance(cur, ast.Lambda):
            for default in (*cur.args.defaults, *(d for d in cur.args.kw_defaults if d is not None)):
                stack.append((default, cur_bindings))
            stack.append((cur.body, _shadow_bindings(cur_bindings, _arg_names(cur.args))))
            continue
        if isinstance(cur, ast.Call) and _is_subprocess_call(cur, imports):
            problems.extend(_check_shell_cmd(rel, cur, cur_bindings))
        for child in ast.iter_child_nodes(cur):
            if not isinstance(child, ast.stmt):
                stack.append((child, cur_bindings))
    return problems


def _walk_try(stmt: ast.Try, rel: str, imports: _Imports, bindings: Bindings) -> tuple[list[str], Bindings]:
    problems, b_body = _walk_scope(stmt.body, rel, imports, bindings)
    branch_outs = [bindings, b_body]
    if stmt.orelse:
        p_else, b_else = _walk_scope(stmt.orelse, rel, imports, b_body)
        problems.extend(p_else)
        branch_outs.append(b_else)
    handler_in = _merge_bindings([bindings, b_body])
    for handler in stmt.handlers:
        p_h, b_h = _walk_scope(handler.body, rel, imports, handler_in)
        problems.extend(p_h)
        branch_outs.append(b_h)
    merged = _merge_bindings(branch_outs)
    if stmt.finalbody:
        p_fin, merged = _walk_scope(stmt.finalbody, rel, imports, merged)
        problems.extend(p_fin)
    return problems, merged


def _walk_compound(stmt: ast.stmt, rel: str, imports: _Imports, bindings: Bindings) -> tuple[list[str], Bindings]:
    if isinstance(stmt, ast.If):
        p1, b1 = _walk_scope(stmt.body, rel, imports, bindings)
        if stmt.orelse:
            p2, b2 = _walk_scope(stmt.orelse, rel, imports, bindings)
            return p1 + p2, _merge_bindings([b1, b2])
        return p1, _merge_bindings([bindings, b1])
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return _walk_scope(stmt.body, rel, imports, bindings)
    if isinstance(stmt, TRY_TYPES):
        return _walk_try(stmt, rel, imports, bindings)
    blocks: list[list[ast.stmt]] = []
    if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
        blocks.extend(b for b in (stmt.body, stmt.orelse) if b)
    elif isinstance(stmt, ast.Match):
        blocks.extend(case.body for case in stmt.cases if case.body)
    if not blocks:
        return [], bindings
    problems: list[str] = []
    outs = [bindings]
    for block in blocks:
        p_b, b_b = _walk_scope(block, rel, imports, bindings)
        problems.extend(p_b)
        outs.append(b_b)
    return problems, _merge_bindings(outs)


def _walk_scope(stmts: list[ast.stmt], rel: str, imports: _Imports, inherited: Bindings) -> tuple[list[str], Bindings]:
    bindings: Bindings = {k: list(v) for k, v in inherited.items()}
    problems: list[str] = []
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            problems.extend(_check_expr_calls(stmt, rel, imports, bindings))
            fn_probs, _ = _walk_scope(stmt.body, rel, imports, _shadow_bindings(bindings, _arg_names(stmt.args)))
            problems.extend(fn_probs)
            continue
        if isinstance(stmt, ast.ClassDef):
            problems.extend(_check_expr_calls(stmt, rel, imports, bindings))
            cls_probs, _ = _walk_scope(stmt.body, rel, imports, bindings)
            problems.extend(cls_probs)
            continue
        problems.extend(_check_expr_calls(stmt, rel, imports, bindings))
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            bindings[stmt.targets[0].id] = [stmt.value]
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            bindings[stmt.target.id] = [stmt.value]
        sub_probs, bindings = _walk_compound(stmt, rel, imports, bindings)
        problems.extend(sub_probs)
    return problems, bindings


def _kwarg(call: ast.Call, name: str) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _is_sys_stream(node: ast.AST, sys_mods: frozenset[str], stream: str) -> bool:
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


def _check_release_name_call(rel: str, call: ast.Call, name: str, sys_mods: frozenset[str]) -> list[str]:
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


def _check_release_call(rel: str, call: ast.Call, sys_mods: frozenset[str]) -> list[str]:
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
    """Return all script-safety, auth-urlopen, and release UTF-8/LF hygiene violations for one Python file."""
    if not rel.startswith(TARGET_PREFIXES) or not rel.endswith(".py") or _is_test_script(rel):
        return []
    try:
        tree = ast.parse(source, filename=rel)
    except SyntaxError as exc:
        return [f"{rel}:{exc.lineno or 1}: syntax error: {exc.msg}"]
    imports = _collect_imports(tree)
    problems, _ = _walk_scope(tree.body, rel, imports, {})
    problems.extend(_check_auth_urlopen(rel, tree, imports))
    if _is_release_script(rel):
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                problems.extend(_check_release_call(rel, node, imports.sys_mods))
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
        "Avoid dynamic shell -c interpolation, urlopen() with Authorization, and text I/O in scripts/release_*.py.",
    )


if __name__ == "__main__":
    sys.exit(main())
