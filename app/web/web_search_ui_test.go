// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package web

import (
	"io/fs"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/i18n"
)

func TestWebSearchApprovalDropdownModesAndI18n(t *testing.T) {
	assertEmbeddedFileSnippets(t, []fileSnippetCheck{
		{
			file: "js/web-approval.js",
			snippets: []string{
				`const select = el("select", "web-perm-select");`,
				`["once", "web.perm_once"]`,
				`["always", "web.perm_always"]`,
				`["never", "web.perm_never"]`,
				`hint.hidden = select.value !== "always";`,
				`submitBtn.textContent = mode === "never" ? t("web.save_and_cancel") : t("nav.search");`,
				`{ allow: false, queries: [], always_skip: false, never_allow: true }`,
			},
		},
		{
			file: "js/tool-summary.js",
			snippets: []string{
				`export function localizeToolSummary(summary)`,
				`export function splitRanSummary(text)`,
				`"tool.searched_web"`,
				`"tool.fetched_host"`,
				`"tool.skipped_web_search_disabled"`,
			},
		},
		{
			file: "js/chat-render.js",
			snippets: []string{
				`import { localizeToolSummary, splitRanSummary } from "./tool-summary.js";`,
				`const [lead, tail] = splitRanSummary(localizeToolSummary(summary));`,
			},
		},
		{
			file: "index.html",
			snippets: []string{
				`id="web-disabled-row"`,
				`id="web-enable-btn"`,
			},
		},
	})

	raw, err := fs.ReadFile(Files, "js/web-approval.js")
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), `inp.type = "checkbox"`) {
		t.Fatal("js/web-approval.js must not use the legacy always-skip checkbox")
	}
}

func TestGermanWebSearchAndToolActivityTranslations(t *testing.T) {
	cat, err := i18n.Default()
	if err != nil {
		t.Fatal(err)
	}
	_, de := cat.Resolve("de")
	wants := map[string]string{
		"web.perm_once":        "Diesmal erlauben",
		"web.perm_always":      "Immer erlauben",
		"web.perm_never":       "Nie erlauben",
		"web.save_and_cancel":  "Speichern",
		"tool.searched_web":    "Im Web gesucht ({queries}, {results})",
		"tool.query_one":       "1 Anfrage",
		"tool.result_other":    "{count} Ergebnisse",
		"tool.fetched_host":    "Abgerufen: {host}",
		"sources.web_disabled": "Websuche ist deaktiviert",
		"sources.web_enable":   "Aktivieren",
	}
	for key, want := range wants {
		if got := de[key]; got != want {
			t.Errorf("de[%q] = %q, want %q", key, got, want)
		}
	}
}
