# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Behavioral Node test: the document form sends only dates the server accepts (round 36)."""

from test_webui_a21_behaviors import DOCS_PHONE_RESET_TEST, _run_node

SETUP = DOCS_PHONE_RESET_TEST.split("const { createRouter }")[0]

DATE_FIELDS_TEST = (
    SETUP
    + r"""
const { createRouter } = await import(u("router.js"));
const { Documents } = await import(u("documents.js"));
globalThis.window.innerWidth = 1280;
const router = createRouter();
const docs = new Documents(router.screenFor("documents"));
router.pickTab("documents");
await docs.show();

const fill = (deadline) => {
  el("doc-f-title").value = "Bill A";
  el("doc-f-sender").value = "";
  el("doc-f-date").value = "";
  el("doc-f-amount").value = "";
  el("doc-f-deadline").value = deadline;
  el("doc-f-tags").value = "";
};

// A stored value in another format reads back empty in a date input; saving must not wipe it.
docsData[0].deadline = "31.12.2025";
await docs.open("d1", false);
fill("");
await docs.detail.saveFields({ preventDefault() {} });
assert.equal(docsData[0].deadline, "31.12.2025", "non-ISO stored deadline survives an untouched save");

// Picking a date sends it.
await docs.open("d1", false);
fill("2026-07-01");
await docs.detail.saveFields({ preventDefault() {} });
assert.equal(docsData[0].deadline, "2026-07-01");

// Clearing an ISO deadline still clears it.
await docs.open("d1", false);
fill("");
await docs.detail.saveFields({ preventDefault() {} });
assert.equal(docsData[0].deadline, "");
console.log("OK");
"""
)


def test_document_date_fields_send_only_picked_or_cleared_iso_values() -> None:
    _run_node(DATE_FIELDS_TEST)
