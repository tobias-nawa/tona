# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Static gate for the paired-browser contract: a control whose click handler reaches a desktop-only API method must
carry `data-desktop-only` in index.html or the handler chain must check `isPaired()`. Both lists are derived: the
desktop-only routes from the `HandleDesktop(` registrations (see paired_views), the API methods from the `json(`,
`call(`, `postForm(` and `stream(` calls in the api modules. The walk is conservative: it follows `this.name(` calls
inside one file and `x.name(` calls to every file that defines that name (an over-approximation), so a control is
reported only when it is on screen at load. The Playwright sweep in paired_views covers what a static read cannot."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from harness import ROOT, expect
from paired_views import desktop_only_routes, is_desktop_only, is_scoped_override

WEB = ROOT / "app" / "web"
API_FILES = ("api.js", "api-documents.js")
ENTRY = re.compile(r"^  (?:async )?(\w+)\s*(?::|\()", re.M)
CALL = re.compile(
    r"\b(?:json|call|postForm|postRaw|stream)\(\s*(?:\"(GET|POST|PUT|PATCH|DELETE)\",\s*)?([`\"])(/api/[^`\"]*)\2"
)
METHOD_IN_CALL = re.compile(r"\"(GET|POST|PUT|PATCH|DELETE)\"")
HANDLER = re.compile(r"\$\(\s*\"([\w-]+)\"\s*\)\??\.addEventListener\(\s*\"(?:click|submit|change)\",\s*(.*)")
DEF = re.compile(r"^  (?:async )?(\w+)\s*\([^)]*\)\s*\{", re.M)
API_REF = re.compile(r"\b(\w*Api|api)\.(\w+)\(")


def api_methods(web: Path = WEB) -> dict[str, tuple[str, str]]:
    """`notesApi.undoTask` -> (method, path) for every entry of the api modules, read from its source."""
    out: dict[str, tuple[str, str]] = {}
    for name in API_FILES:
        text = (web / "js" / name).read_text()
        for obj in re.finditer(r"^export const (\w+) = \{\n(.*?)^\};", text, re.M | re.S):
            body = obj.group(2)
            starts = list(ENTRY.finditer(body))
            for i, m in enumerate(starts):
                chunk = body[m.start() : starts[i + 1].start() if i + 1 < len(starts) else len(body)]
                call = re.search(r"\b(?:json|call|postForm|postRaw|stream)\(([^)]*)", chunk)
                path = re.search(r"[`\"](/api/[^`\"?]*)", chunk)
                verb = METHOD_IN_CALL.search(chunk)
                if not path:
                    continue
                url = re.sub(r"\$\{[^}]*\}", "x", path.group(1))
                out[f"{obj.group(1)}.{m.group(1)}"] = (
                    verb.group(1) if verb else ("POST" if call and "postForm" in chunk else "GET"),
                    url,
                )
    return out


def desktop_only_methods(web: Path = WEB, routes=None) -> set[str]:
    routes = routes or desktop_only_routes()
    return {
        key
        for key, (verb, path) in api_methods(web).items()
        if is_desktop_only(routes, verb, path) and not is_scoped_override(verb, path)
    }


def _bodies(web: Path) -> dict[str, dict[str, str]]:
    """file -> method name -> source of that class method (up to the next method at the same indent)."""
    out: dict[str, dict[str, str]] = {}
    for src in sorted((web / "js").glob("*.js")):
        text = src.read_text()
        defs = list(DEF.finditer(text))
        out[src.name] = {
            m.group(1): text[m.start() : defs[i + 1].start() if i + 1 < len(defs) else len(text)]
            for i, m in enumerate(defs)
        }
    return out


def _candidates(file: str, owners: list[str]) -> list[str]:
    """Files a `x.name(` call may reach: those of the same module family (todos.js -> todos-plan.js), else a name that
    only one or two files define. Generic names such as open() are not followed across unrelated modules."""
    stem = file.removesuffix(".js").split("-")[0]
    family = [o for o in owners if o.removesuffix(".js").split("-")[0] == stem]
    return family or (owners if len(owners) <= 2 else [])


def _reach(file: str, source: str, bodies, limit: int = 4) -> tuple[set[str], bool]:
    """(API methods reached, whether isPaired() guards somewhere on the way) for a handler source, breadth first so a
    method is expanded at its shallowest depth."""
    owners: dict[str, list[str]] = {}
    for f, methods in bodies.items():
        for name in methods:
            owners.setdefault(name, []).append(f)
    apis: set[str] = set()
    guarded = False
    seen: set[tuple[str, str]] = set()
    level = [(file, source)]
    for _ in range(limit + 1):
        nxt = []
        for where, text in level:
            # An `onX: ...` option callback runs from the widget that owns that control, which is its own element.
            text = re.sub(r"^\s*on[A-Z]\w*:.*$", "", text, flags=re.M)
            apis |= {f"{o}.{m}" for o, m in API_REF.findall(text)}
            guarded = guarded or "isPaired()" in text or "dataset.desktopOnly" in text
            for name in set(re.findall(r"\b(\w+)\(", text)):
                own = [where] if name in bodies.get(where, {}) and re.search(rf"this\.{name}\(", text) else []
                for dest in own or _candidates(where, owners.get(name, [])):
                    if (dest, name) not in seen and name not in {"if", "for", "while", "catch", "switch", "function"}:
                        seen.add((dest, name))
                        nxt.append((dest, bodies[dest][name]))
        level = nxt
    return apis, guarded


def unguarded_controls(web: Path = WEB, desktop: set[str] | None = None) -> list[str]:
    """Controls (by id) whose handler reaches a desktop-only method without data-desktop-only or an isPaired() check."""
    desktop = desktop if desktop is not None else desktop_only_methods(web)
    html = (web / "index.html").read_text()
    bodies = _bodies(web)
    off = _off_screen_ids(html, _unreachable_views(web))
    bad = []
    for src in sorted((web / "js").glob("*.js")):
        for line in src.read_text().splitlines():
            m = HANDLER.search(line)
            if not m:
                continue
            ident, handler = m.groups()
            apis, guarded = _reach(src.name, handler, bodies)
            hit = sorted(apis & desktop)
            if not hit or guarded:
                continue
            if off.get(ident, True):
                continue
            bad.append(f"#{ident} ({src.name}) reaches {hit}")
    return bad


def ident_of(attrs) -> str:
    return dict(attrs).get("id") or ""


class _OnScreen(HTMLParser):
    """Maps each element id to whether it is data-desktop-only, `hidden`, or inside a closed dialog or such a part."""

    VOID = frozenset({"input", "br", "img", "meta", "link", "hr", "source", "area", "base", "col", "embed", "wbr"})

    def __init__(self, unreachable: set[str]) -> None:
        super().__init__()
        self.unreachable = unreachable
        self.stack: list[tuple[str, bool]] = []
        self.off: dict[str, bool] = {}

    def handle_starttag(self, tag, attrs) -> None:
        names = {k for k, _ in attrs}
        # Views (app, section, main) start hidden and are revealed by navigation, so only smaller parts count as off.
        ident = dict(attrs).get("id") or ""
        revealed_by_nav = tag == "main" or ident == "app" or ident.startswith("view-")
        flag = (
            "data-desktop-only" in names
            or tag == "dialog"
            or ident in self.unreachable
            or ("hidden" in names and not revealed_by_nav)
        )
        if ident:
            self.off[ident] = flag or any(f for _, f in self.stack)
        if tag not in self.VOID:
            self.stack.append((tag, flag))

    def handle_startendtag(self, tag, attrs) -> None:
        names = {k for k, _ in attrs}
        ident = dict(attrs).get("id")
        if ident:
            self.off[ident] = bool(names & {"data-desktop-only", "hidden"}) or any(f for _, f in self.stack)

    def handle_endtag(self, tag) -> None:
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                return


def _unreachable_views(web: Path) -> set[str]:
    """`<stem>-main` views whose entry buttons main.js hides for a paired device (PAIRED_HIDDEN_NAV)."""
    nav = re.search(r"PAIRED_HIDDEN_NAV = \[(.*?)\]", (web / "js" / "main.js").read_text(), re.S)
    return {f"{i.split('-open')[0]}-main" for i in re.findall(r"\"([\w-]+)\"", nav.group(1) if nav else "")}


def _off_screen_ids(html: str, unreachable: set[str]) -> dict[str, bool]:
    parser = _OnScreen(unreachable)
    parser.feed(html)
    return parser.off


def test_handlers_of_desktop_only_methods_are_guarded() -> None:
    """Every control wired to a desktop-only API method is hidden for a paired browser or checks isPaired()."""
    desktop = desktop_only_methods()
    expect(len(desktop) > 40, f"only {len(desktop)} desktop-only API methods found")
    expect("notesApi.undoTask" in desktop or "api.undoTask" in desktop, "undoTask is desktop-only")
    bad = unguarded_controls(desktop=desktop)
    expect(not bad, f"controls that call desktop-only routes without data-desktop-only or isPaired(): {bad}")


def _static_test(env) -> None:
    test_handlers_of_desktop_only_methods_are_guarded()


STATIC = [_static_test]
