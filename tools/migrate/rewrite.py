"""Text rewriting of the layout migration: includes, CMake paths, Markdown links and plain `engine/...` paths.

All resolution happens in OLD coordinates (`origin` gives a file's old path, the identity when it has not moved); the
output is written for the NEW location. A reference that already resolves in the new tree maps to itself, which makes
every function idempotent.
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass, field

from tools.migrate.rules import Layout

INCLUDE = re.compile(r'^(\s*#\s*include\s+")([^"]+)(")', re.MULTILINE)
CODE_SUFFIX = {".h", ".hpp", ".cpp", ".hip", ".mm", ".metal", ".cu", ".inc", ".c", ".cc"}
CMAKE_TOKEN = re.compile(
    r"(?<![\w.+/{$-])(?P<pre>\$\{(?P<var>\w+)\}/|(?:\.\./)+)?(?P<tok>[A-Za-z0-9_.+-]+(?:/[A-Za-z0-9_.+*-]+)*/?)"
)
MD_LINK = re.compile(r"(\]\(|\]:\s*)(?P<dest>[^)\s#]+)(?P<rest>[#)\s])")
PLAIN = re.compile(
    r"(?<![\w.-])(?<![\w.-]/)(?P<pre>(?:\$\{?\w+\}?/|\.\./|\./)*)(?P<tok>engine/[A-Za-z0-9_./+*-]*[A-Za-z0-9_/*])"
)
SOURCE_EXT = (".cpp", ".h", ".hip", ".mm", ".metal", ".cu", ".inc", ".cmake", ".txt", ".py", ".json", ".toml")


@dataclass
class Context:
    layout: Layout
    known: set[str]
    origin: dict[str, str] = field(default_factory=dict)
    unresolved: set[str] = field(default_factory=set)
    flagged: set[str] = field(default_factory=set)
    dirs: set[str] = field(init=False)

    def __post_init__(self) -> None:
        self.dirs = set()
        for path in self.known:
            while "/" in path:
                path = path.rsplit("/", 1)[0]
                self.dirs.add(path)

    def old_of(self, path: str) -> str:
        return self.origin.get(path, path)

    def new_target(self, old: str) -> str:
        """New path of an existing file or directory in old coordinates."""
        if old in self.known:
            return self.layout.map_file(old)
        return self.layout.map_dir(old)


def _norm(path: str) -> str:
    return posixpath.normpath(path)


def _rel(target: str, base_dir: str) -> str:
    return posixpath.relpath(target, base_dir or ".")


def _root_form(new_target: str, roots: list[str], preferred: str | None) -> str | None:
    for root in ([preferred] if preferred else []) + roots:
        if root and new_target.startswith(root + "/"):
            return new_target[len(root) + 1 :]
    return None


def rewrite_includes(text: str, old_path: str, new_path: str, ctx: Context) -> str:
    roots = ctx.layout.include_roots
    old_dir, new_dir = posixpath.dirname(old_path), posixpath.dirname(new_path)

    def repl(match: re.Match[str]) -> str:
        inc = match.group(2)
        candidates = [("sibling", _norm(posixpath.join(old_dir, inc)))] + [("root", f"{r}/{inc}") for r in roots]
        for kind, cand in candidates:
            if cand not in ctx.known:
                continue
            new_target = ctx.layout.map_file(cand)
            preferred = cand.split("/", 1)[0] if kind == "root" else None
            new_inc = _include_text(kind, new_target, new_dir, roots, preferred)
            if new_inc is None:
                ctx.unresolved.add(f"{old_path}: {inc} -> {new_target} (no include root)")
                return match.group(0)
            return match.group(1) + new_inc + match.group(3)
        ctx.unresolved.add(f"{old_path}: {inc}")
        return match.group(0)

    return INCLUDE.sub(repl, text)


def _include_text(kind: str, new_target: str, new_dir: str, roots: list[str], preferred: str | None) -> str | None:
    if kind == "sibling":
        rel = _rel(new_target, new_dir)
        if not rel.startswith(".."):
            return rel
    return _root_form(new_target, roots, preferred)


def _cmake_base(var: str | None, pre: str | None, old_dir: str, ctx: Context) -> str | None:
    if var in (None, "CMAKE_CURRENT_SOURCE_DIR", "CMAKE_CURRENT_LIST_DIR"):
        return _norm(posixpath.join(old_dir, pre)) if pre and not var else old_dir
    return ctx.layout.cmake_vars.get(var)


def _cmake_target(match: re.Match[str], old_dir: str, ctx: Context) -> tuple[str, str, bool] | None:
    """(old target, base directory, is glob) of a path-like CMake token, None when it names no repository path."""
    tok, pre, var = match.group("tok"), match.group("pre"), match.group("var")
    if "/" not in tok and var is None and not tok.endswith(SOURCE_EXT):
        return None
    base = _cmake_base(var, pre, old_dir, ctx)
    if base is None:
        return None
    glob = "*" in tok
    target = _norm(posixpath.join(base, tok.rstrip("/").split("*")[0]))
    if glob:
        target = posixpath.dirname(target)
    return (target, base, glob) if target in ctx.known or target in ctx.dirs else None


def rewrite_cmake(text: str, old_path: str, new_path: str, ctx: Context) -> str:
    old_dir, new_dir = posixpath.dirname(old_path), posixpath.dirname(new_path)

    def repl(match: re.Match[str]) -> str:
        found = _cmake_target(match, old_dir, ctx)
        if found is None:
            return match.group(0)
        old_target, base, glob = found
        tok, pre, var = match.group("tok"), match.group("pre"), match.group("var")
        new_target = ctx.new_target(old_target)
        local = var is None or var in ("CMAKE_CURRENT_SOURCE_DIR", "CMAKE_CURRENT_LIST_DIR")
        out_base = new_dir if local else base
        if new_target == old_target and out_base == (old_dir if local else base) and not (pre and not var):
            return match.group(0)
        rel = _rel(new_target, out_base)
        if glob:
            rel = posixpath.join(rel, tok.rsplit("/", 1)[-1])
        if tok.endswith("/"):
            rel += "/"
        if var is None and pre and not rel.startswith(".."):
            return rel
        return (f"${{{var}}}/" if var else "") + rel

    return CMAKE_TOKEN.sub(repl, text)


def rewrite_markdown(text: str, old_path: str, new_path: str, ctx: Context) -> str:
    old_dir, new_dir = posixpath.dirname(old_path), posixpath.dirname(new_path)

    def repl(match: re.Match[str]) -> str:
        dest = match.group("dest")
        if re.match(r"^([a-z]+:|/|#|mailto)", dest):
            return match.group(0)
        old_target = _norm(posixpath.join(old_dir, dest))
        if old_target not in ctx.known and old_target not in ctx.dirs:
            return match.group(0)
        new_dest = _rel(ctx.new_target(old_target), new_dir)
        if dest.endswith("/"):
            new_dest += "/"
        return match.group(1) + new_dest + match.group("rest")

    return MD_LINK.sub(repl, text)


def rewrite_plain(text: str, old_path: str, ctx: Context) -> str:
    def repl(match: re.Match[str]) -> str:
        pre, tok = match.group("pre"), match.group("tok")
        if "*" in tok:
            head, _, _tail = tok.partition("*")
            base = head.rsplit("/", 1)[0] + "/"
            new_base = ctx.layout.map_dir(base)
            if new_base != base:
                ctx.flagged.add(f"{old_path}: glob {tok}")
            return pre + new_base + tok[len(base) :]
        if tok.endswith("/") or tok in ctx.dirs:
            new = ctx.layout.map_dir(tok)
            if new != tok and (tok.rstrip("/") + "/") in ctx.layout.ambiguous_dirs:
                ctx.flagged.add(f"{old_path}: directory {tok} has no single target")
            return pre + new
        return pre + ctx.layout.map_file(tok)

    return PLAIN.sub(repl, text)


def rewrite_text(path: str, text: str, ctx: Context) -> str:
    """The new content of the file at `path` (its old coordinates come from the context)."""
    old_path = ctx.old_of(path)
    new_path = ctx.layout.map_file(old_path)
    suffix = posixpath.splitext(path)[1]
    name = posixpath.basename(path)
    if suffix in CODE_SUFFIX:
        text = rewrite_includes(text, old_path, new_path, ctx)
    if suffix == ".cmake" or name == "CMakeLists.txt":
        text = rewrite_cmake(text, old_path, new_path, ctx)
    if suffix == ".md":
        text = rewrite_markdown(text, old_path, new_path, ctx)
    return rewrite_plain(text, old_path, ctx)
