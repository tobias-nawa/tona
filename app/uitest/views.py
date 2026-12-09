# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""The views of tona-app in a browser: what a person sees and does at a desktop and at a phone width. Each test gets
a fresh fixture (same seeded chats and pages) and one browser page; `phone` says which width."""

from __future__ import annotations

from audio_views import AUDIO
from batch_jobs_views import BATCH_JOBS
from calc_views import CALC
from canvas_views import CANVAS
from chart_views import CHARTS
from citations_views import CITATIONS
from clock_views import CLOCK
from compact_views import COMPACT
from dropzone_views import DROPZONE
from harness import Checker, expect, settle, shot, wait_until
from history_views import HISTORY
from knowledge_views import KNOWLEDGE
from live_views import LIVE
from scheduled_jobs_views import SCHEDULED_JOBS
from scheduler_views import SCHEDULER
from scope_updates_views import SCOPE_UPDATES
from sources_views import SOURCES
from theme_views import THEME
from thinking_views import THINKING
from ux_polish_views import UX_POLISH
from web_search_views import WEB_SEARCH

WAIT = 15000  # ms: a view that does not appear in this time is broken


class Env:
    """One test's world: the fixture, a browser context at one width, the checker for screenshots."""

    def __init__(self, fx, ctx, checker: Checker, phone: bool):
        self.fx, self.ctx, self.checker, self.phone = fx, ctx, checker, phone
        self.tag = "phone" if phone else "desktop"
        self.base = f"http://127.0.0.1:{fx.port}"

    def name(self, view: str) -> str:
        return f"{view}-{self.tag}"

    def open(self):
        """A page signed in with the link, the app shown."""
        page = self.ctx.new_page()
        page.goto(self.fx.link)
        page.wait_for_selector("#app:not([hidden])", timeout=WAIT)
        page.wait_for_selector("#chat-list li", state="attached", timeout=WAIT)
        return page

    def shot(self, page, view: str, mask: list | None = None) -> None:
        no_hscroll(page, view)
        shot(page, self.checker, self.name(view), mask)

    def to_list(self, page) -> None:
        """The phone shows one screen at a time: back to the list of chats."""
        if self.phone and page.locator("#back").is_visible():
            page.click("#back")


def wait_text(page, selector: str, text: str) -> None:
    wait_until(lambda: text in page.inner_text(selector), f"{text!r} in {selector}")


# Scroll containers (overflow-x auto or scroll) with content wider than the box: they show a sideways scrollbar.
# Code, preformatted text and tables may scroll sideways on purpose.
SIDEWAYS_JS = """
() => [...document.querySelectorAll("body *")]
  .filter((e) => /auto|scroll/.test(getComputedStyle(e).overflowX) && e.scrollWidth > e.clientWidth + 1)
  .filter((e) => !e.closest("pre, code, table"))
  .map((e) => `${e.tagName.toLowerCase()}${e.id ? "#" + e.id : ""}.${e.className} ${e.scrollWidth} in ${e.clientWidth}`)
"""


def no_hscroll(page, view: str) -> None:
    wide = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    expect(wide <= 0, f"{view}: the page scrolls sideways by {wide}px")
    inner = page.evaluate(SIDEWAYS_JS)
    expect(not inner, f"{view}: scrolls sideways inside: {inner}")


# Controls a thumb has to hit, visible now: at least 44 x 44 px.
# Links inside running text (page text, answers) are exempt.
SMALL_TARGETS_JS = """
() => [...document.querySelectorAll("button, a[href], summary, select, input, textarea")]
  .filter((e) => !e.closest("[hidden], .sr, .md, .msg") && getComputedStyle(e).visibility !== "hidden")
  .map((e) => [e, e.getBoundingClientRect()])
  .filter(([e, r]) => r.width > 0 && r.height > 0 && (r.width < 43.5 || r.height < 43.5))
  .map(([e, r]) => `${e.tagName.toLowerCase()}${e.id ? "#" + e.id : ""}.${e.className}`
    + ` ${Math.round(r.width)}x${Math.round(r.height)}`)
"""

# Phone widths from a small Android to a large iPhone; every screen fits without sideways scroll.
PHONE_WIDTHS = (360, 375, 412, 430)


def touch_targets(page, view: str, found: list[str]) -> None:
    """Adds the too small controls of the screen shown to `found` (a test reports every screen at once)."""
    small = page.evaluate(SMALL_TARGETS_JS)
    if small:
        found.append(f"{view}: controls under 44 px: {small}")


def titles(page) -> list[str]:
    return page.locator("#chat-list .item").all_text_contents()


def test_signin(env: Env) -> None:
    page = env.ctx.new_page()
    page.goto(env.base + "/")
    page.wait_for_selector("#signin:not([hidden])", timeout=WAIT)
    expect("Open the link that tona-app printed" in page.inner_text("#signin"), "the sign-in page says what to do")
    expect(page.locator("#app").is_hidden(), "the app stays hidden without a session")
    for button in ("#scheduled-open", "#search-open", "#settings-open"):
        expect(page.get_attribute(button, "hidden") is not None, f"{button} leads to a 401: hidden until signed in")
    page.keyboard.press("Control+k")
    expect(not page.locator("#view-search").is_visible(), "Ctrl+K opens nothing before sign-in")
    env.shot(page, "signin")
    page = env.ctx.new_page()  # a hash change alone does not reload the page
    page.goto(env.base + "/#token=" + "cd" * 32)
    page.wait_for_selector("#signin:not([hidden])", timeout=WAIT)
    expect(page.locator("#app").is_hidden(), "a wrong token does not sign in")
    expect("#token" not in page.url, "the token leaves the address bar")
    signed_in = env.open()
    for button in ("#scheduled-open", "#search-open", "#settings-open"):
        expect(signed_in.get_attribute(button, "hidden") is None, f"{button} is there once signed in")


def test_chats(env: Env) -> None:
    page = env.open()
    expect(page.inner_text("#chat-title") == "New chat", "a new chat is open first")
    expect(page.locator("#input").is_visible(), "the message field is there")
    expect(env.phone or page.locator("#send").is_visible(), "Send is there (a phone shows it once there is text)")
    env.shot(page, "chat-new")
    env.to_list(page)
    expect(titles(page) == ["Garden plan", "Rust lifetimes", "Month-end close"], f"the chat list: {titles(page)}")
    env.shot(page, "chat-list")
    page.click("#chat-list .item >> text=Rust lifetimes")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
    expect(page.inner_text("#chat-title") == "Rust lifetimes", "the chosen chat opens")
    expect("Move the value into a longer scope" in page.inner_text("#messages"), "its answer is shown")
    env.shot(page, "chat-open")


def test_ask_and_answer(env: Env) -> None:
    page = env.open()
    page.fill("#input", "Where does the quokka live?")
    page.click("#send")
    wait_text(page, "#messages", "Western Australia")
    wait_until(lambda: page.locator("#stop").is_hidden(), "the answer has ended")
    expect(page.locator("#messages details.thinking").count() == 1, "the reasoning is folded away")
    expect(page.input_value("#input") == "", "the field is empty after sending")
    expect(page.inner_text("#chat-title") == "Where does the quokka live?", "the first question names the chat")
    env.shot(page, "chat-answer")
    env.to_list(page)
    expect(titles(page)[0] == "Where does the quokka live?", "the new chat is first in the list")


def test_rename_and_delete(env: Env) -> None:
    page = env.open()
    env.to_list(page)
    page.click("#chat-list .item >> text=Garden plan")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
    if env.phone:
        page.click("#more")
        expect(page.locator("#chat-sheet").is_visible(), "the options sheet opens")
        env.shot(page, "chat-sheet")
        page.click("#sheet-rename")
    else:
        page.click("#chat-more-btn")
        page.click("#rename")
    expect(page.locator("#rename-dialog").is_visible(), "the rename dialog opens")
    page.fill("#rename-input", "Vegetable garden")
    page.press("#rename-input", "Enter")
    wait_text(page, "#chat-title", "Vegetable garden")
    expect("Vegetable garden" in titles(page), "the list shows the new name")
    if env.phone:
        page.click("#more")
        page.click("#sheet-delete")
    else:
        page.click("#chat-more-btn")
        page.click("#delete")
    expect(page.locator("#delete-dialog").is_visible(), "delete asks first")
    env.shot(page, "delete-dialog")
    page.click("#delete-confirm")
    wait_until(lambda: "Vegetable garden" not in page.inner_text("#chat-list"), "the deleted chat leaves the list")
    expect(len(titles(page)) == 2, "the chat is gone from the list")


LONG_TITLE = "A chat whose title is far too long for the list because it keeps going and going and going until the end"


def test_long_title_in_the_list(env: Env) -> None:
    """A long title is cut with an ellipsis; the list never scrolls sideways."""
    page = env.open()
    env.to_list(page)
    page.click("#chat-list .item >> text=Garden plan")
    page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
    if env.phone:
        page.click("#more")
        page.click("#sheet-rename")
    else:
        page.click("#chat-more-btn")
        page.click("#rename")
    page.fill("#rename-input", LONG_TITLE)
    page.press("#rename-input", "Enter")
    wait_text(page, "#chat-title", "A chat whose title")
    env.to_list(page)
    box = page.evaluate(
        """() => { const l = document.getElementById("chat-list"), i = l.querySelector(".item");
        const r = i.getBoundingClientRect().right;
        return { list: [l.scrollWidth, l.clientWidth], item: [i.scrollWidth, i.clientWidth, r],
                 right: l.getBoundingClientRect().right, ellipsis: getComputedStyle(i).textOverflow }; }"""
    )
    expect(box["list"][0] <= box["list"][1], f"the chat list scrolls sideways: {box['list']}")
    expect(box["item"][2] <= box["right"] + 1, f"the item sticks out of the list: {box}")
    expect(
        box["item"][0] > box["item"][1] and box["ellipsis"] == "ellipsis", f"the long title is not cut with ...: {box}"
    )
    env.shot(page, "chat-list-long-title")


def test_notes(env: Env) -> None:
    page = env.open()
    env.to_list(page)
    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)
    expect(page.locator("#note-tree >> text=Home").count() >= 1, "the page tree lists Home")
    env.shot(page, "notes-tree")
    page.click("#note-tree >> text=Reading list")
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    expect("Designing Data-Intensive Applications" in page.inner_text("#note-main"), "the page text is shown")
    env.shot(page, "notes-page")


def test_documents(env: Env) -> None:
    page = env.open()
    env.to_list(page)
    page.click("#tab-documents")
    page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
    inbox_text = page.inner_text("#doc-rows")
    expect("Electricity Invoice March 2025" in inbox_text, f"seeded invoice in inbox: {inbox_text!r}")
    expect("Needs you" in inbox_text and "?" in inbox_text, "uncertain field carries '?'")
    expect("Failed" in inbox_text and "Try again" in inbox_text, "failed document shows Try again")
    expect(page.inner_text("#doc-count-inbox") == "2", "inbox counts needs_you + failed")
    expect(page.inner_text("#doc-count-all") == "3", "all count includes filed tax document")
    no_hscroll(page, "documents-inbox")

    # Open invoice detail, verify page text, edit sender, save, and file it
    page.click("#doc-rows .doc-row >> text=Electricity Invoice March 2025")
    page.wait_for_selector("#doc-detail-body:not([hidden])", timeout=WAIT)
    expect("148.50 EUR" in page.inner_text("#doc-pages"), "extracted page text is shown")
    no_hscroll(page, "documents-detail")
    page.fill("#doc-f-sender", "Stadtwerke")
    page.click("#doc-detail-save")
    wait_text(page, "#doc-detail-ver", "v2")
    page.click("#doc-detail-file")
    wait_until(lambda: page.inner_text("#doc-count-inbox") == "1", "filing moves document out of inbox")

    # Switch to All documents and verify the filed invoice is there
    if env.phone and page.locator("#doc-back").is_visible():
        page.click("#doc-back")
    page.click("[data-doc-view='all']")
    wait_text(page, "#doc-rows", "Income Tax Assessment 2025")
    expect("Filed" in page.inner_text("#doc-rows"), "filed state is shown")


def test_search(env: Env) -> None:
    page = env.open()
    if env.phone:
        env.to_list(page)
        page.click("#search-open-phone")
    else:
        page.keyboard.press("Control+k")
    page.wait_for_selector("#view-search", state="visible", timeout=WAIT)
    expect(page.evaluate("document.activeElement.id") == "search-input", "the field has the focus")
    page.keyboard.type("zucchini")
    page.wait_for_selector("#search-results .hit", timeout=WAIT)
    found = page.inner_text("#search-results")
    expect("Garden" in found and "zucchini" in found.lower(), f"the hits name the page and the chat: {found!r}")
    expect(page.locator("#search-results .hit").count() >= 2, "a note and a chat are found")
    page.click('#search-filters [data-search-kind="chat"]')
    wait_until(lambda: page.locator("#search-results .hit").count() == 1, "chat filter narrows search hits")
    page.click('#search-filters [data-search-kind="all"]')
    wait_until(lambda: page.locator("#search-results .hit").count() >= 2, "all filter restores hits")
    settle()
    env.shot(page, "search")
    page.keyboard.press("Escape")
    wait_until(lambda: not page.locator("#view-search").is_visible(), "one Escape closes the search, text or not")
    page.keyboard.press("Control+k") if not env.phone else page.click("#search-open-phone")
    page.wait_for_selector("#view-search", state="visible", timeout=WAIT)
    page.keyboard.type("zucchini")
    page.wait_for_selector("#search-results .hit", timeout=WAIT)
    page.click("#search-results .hit >> nth=0")
    wait_until(lambda: not page.locator("#view-search").is_visible(), "the search closes on a hit")
    wait_until(
        lambda: page.inner_text("#chat-title") != "New chat" or page.locator("#note-body").is_visible(), "the hit opens"
    )


def test_settings(env: Env) -> None:
    page = env.open()
    env.to_list(page)
    page.click("#settings-open-phone" if env.phone else "#settings-open")
    page.wait_for_selector("#view-settings", state="visible", timeout=WAIT)
    wait_text(page, "#engine-state", "ready")
    expect("131072" in page.inner_text("#engine-state"), "the engine state is shown")
    env.shot(page, "settings", mask=[page.locator("#engine-url")])
    if env.phone:
        page.click("#settings-close")
    else:
        page.click("#new-chat")


def test_engine_banner(env: Env) -> None:
    env.fx.engine("down")
    page = env.open()
    page.wait_for_selector("#engine-banner:not([hidden])", timeout=WAIT)
    expect("not running" in page.inner_text("#engine-banner-text"), "the banner says the engine is off")
    expect(page.locator("#engine-start").is_visible(), "Start is offered")
    env.shot(page, "banner-down")
    page.click("#engine-start")
    wait_until(
        lambda: any(w in page.inner_text("#engine-banner-text") for w in ("Starting", "loading")), "the start shows"
    )
    wait_until(lambda: page.locator("#engine-banner").is_hidden(), "the banner goes when the engine answers", 40)
    page.fill("#input", "hello")
    page.click("#send")
    wait_text(page, "#messages", "Western Australia")


def test_phone_touch_targets(env: Env) -> None:
    """On a phone every screen has controls of at least 44 px and fits 360 to 430 px without sideways scroll."""
    if not env.phone:
        return
    page = env.open()
    found: list[str] = []
    for width in PHONE_WIDTHS:
        page.set_viewport_size({"width": width, "height": 800})
        env.to_list(page)
        page.click("#tab-chats")
        touch_targets(page, f"chat list at {width}", found)
        no_hscroll(page, f"chat list at {width}")
        page.click("#chat-list .item >> text=Rust lifetimes")
        page.wait_for_selector("#messages li >> nth=1", timeout=WAIT)
        touch_targets(page, f"chat at {width}", found)
        no_hscroll(page, f"chat at {width}")
        page.click("#back")
        page.click("#tab-documents")
        page.wait_for_selector("#doc-rows .doc-row", timeout=WAIT)
        touch_targets(page, f"documents at {width}", found)
        no_hscroll(page, f"documents at {width}")
        page.click("#tab-sources")
        touch_targets(page, f"sources at {width}", found)
        no_hscroll(page, f"sources at {width}")
        page.click("#tab-notes")
        page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)
        touch_targets(page, f"note tree at {width}", found)
        no_hscroll(page, f"note tree at {width}")
        page.click("#note-tree >> text=Reading list")
        page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
        touch_targets(page, f"note at {width}", found)
        no_hscroll(page, f"note at {width}")
        page.click("#note-ask")
        touch_targets(page, f"chat about the notes at {width}", found)
        no_hscroll(page, f"chat about the notes at {width}")
        page.click("#note-chat-back")
        page.click("#note-back")
        page.click("#settings-open-notes")
        page.wait_for_selector("#view-settings", state="visible", timeout=WAIT)
        touch_targets(page, f"settings at {width}", found)
        no_hscroll(page, f"settings at {width}")
        page.click("#settings-close")
    expect(not found, "; ".join(found))


def test_notes_chat_stays_on_screen(env: Env) -> None:
    """On a phone the chat about the notes shows Send once there is text, and the answer does not take the phone away
    from the chat to the page."""
    if not env.phone:
        return
    page = env.open()
    env.to_list(page)
    page.click("#tab-notes")
    page.wait_for_selector("#note-tree >> text=Reading list", timeout=WAIT)
    page.click("#note-tree >> text=Reading list")
    page.wait_for_selector("#note-body:not([hidden])", timeout=WAIT)
    page.click("#note-ask")
    expect(page.locator("#note-chat-send").is_hidden(), "Send waits for text")
    page.fill("#note-chat-input", "Summarize this page.")
    expect(page.locator("#note-chat-send").is_visible(), "Send shows once there is text")
    page.click("#note-chat-send")
    wait_text(page, "#note-chat-msgs", "Western Australia")
    wait_until(lambda: page.locator("#note-chat-stop").is_hidden(), "the answer has ended")
    settle()
    expect(page.get_attribute("#app", "data-screen") == "notechat", "the answer leaves the chat where it is")
    expect(page.locator("#note-chat-input").is_visible(), "the message field stays on screen")


def test_scheduled(env: Env) -> None:
    """Scheduled list, filters, plain-words quick add preview, and pause/done at desktop and phone widths."""
    page = env.open()
    if env.phone:
        env.to_list(page)
        page.click("#scheduled-open-phone")
    else:
        page.click("#scheduled-open")
    page.wait_for_selector("#scheduled-main", state="visible", timeout=WAIT)
    page.wait_for_selector("#sched-list li", timeout=WAIT)
    no_hscroll(page, "scheduled")
    expect("Weekly deadlines" in page.inner_text("#sched-list"), "seeded agent job appears")
    expect("Electricity direct debit" in page.inner_text("#sched-list"), "seeded document deadline appears")
    page.click('#sched-filters [data-filter="document"]')
    wait_until(lambda: page.locator("#sched-list li").count() == 1, "document filter shows 1 entry")
    page.click('#sched-filters [data-filter="all"]')
    wait_until(lambda: page.locator("#sched-list li").count() >= 5, "all filter shows seeded entries")
    page.click("#btn-sched-notif")
    page.wait_for_selector("#sched-notif-pop:not([hidden])", timeout=WAIT)
    page.click("#btn-sched-new")
    page.wait_for_selector("#sched-drawer:not([hidden])", timeout=WAIT)
    page.fill("#sched-add-title", "Pay quarterly tax")
    page.fill("#sched-add-when", "every first Monday 9:00")
    wait_text(page, "#sched-add-preview", "FREQ=MONTHLY;BYDAY=1MO")
    page.click("#sched-add-submit")
    wait_until(lambda: page.locator("#sched-drawer").is_hidden(), "drawer closes after adding reminder")
    wait_text(page, "#sched-list", "Pay quarterly tax")
    no_hscroll(page, "scheduled-after-add")


def test_model_download_card(env: Env) -> None:
    """Missing model shows an inline chat card with size, licence, rate and Download / Not now (#244)."""
    env.fx.models("missing")
    env.fx.engine("down")
    page = env.open()
    page.fill("#input", "Write a Rust parser")
    page.click("#send")
    page.wait_for_selector(".model-card", timeout=WAIT)
    wait_text(page, ".model-card", "NVIDIA Open Model License")
    card_text = page.inner_text(".model-card")
    expect("41.2 GB" in card_text, f"size missing: {card_text!r}")
    expect("55–72 tok/s" in card_text, f"rate missing: {card_text!r}")
    no_hscroll(page, "model-card")
    if env.phone:
        found: list[str] = []
        touch_targets(page, "model-card", found)
        expect(not found, "; ".join(found))
    page.click(".model-card .ghost")
    wait_text(page, ".model-card", "Not now")
    page.fill("#input", "Try again")
    page.click("#send")
    page.wait_for_selector(".model-card >> nth=1", timeout=WAIT)
    second = page.locator(".model-card >> nth=1")
    wait_until(lambda: second.locator(".send").is_enabled(), "Download enables after licence preview")
    second.locator(".send").click()
    wait_until(lambda: "Installed. Ready to use." in second.inner_text(), "model finishes installing")


ALL = [
    test_signin,
    test_chats,
    test_ask_and_answer,
    test_rename_and_delete,
    test_long_title_in_the_list,
    test_notes,
    test_documents,
    test_search,
    test_settings,
    test_phone_touch_targets,
    test_notes_chat_stays_on_screen,
    test_engine_banner,
    test_scheduled,
    test_model_download_card,
    *THEME,
    *LIVE,
    *COMPACT,
    *SOURCES,
    *CANVAS,
    *CALC,
    *CHARTS,
    *CLOCK,
    *AUDIO,
    *WEB_SEARCH,
    *SCHEDULED_JOBS,
    *SCHEDULER,
    *THINKING,
    *KNOWLEDGE,
    *UX_POLISH,
    *DROPZONE,
    *BATCH_JOBS,
    *SCOPE_UPDATES,
    *CITATIONS,
    *HISTORY,
]
