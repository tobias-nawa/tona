// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package websearch

import (
	"strings"
	"testing"
)

func TestCheckURLForChatDelimitersAndMalformedPercentEscapes(t *testing.T) {
	svc, _, _ := setupGuardHardeningFixture(t)
	g := svc.Guard

	// Also verify against a dedicated local hit carrying INV-2026-9912 and AcmeCorp.
	invoiceGuard := &PrivacyGuard{
		Local: staticSearcher{
			hits: []LocalHit{
				{
					Kind:  "document",
					Src:   "doc-inv",
					Title: "Acme Invoice",
					Text:  "Invoice INV-2026-9912 billed to AcmeCorp advisor Dr. Helena Voss.",
				},
			},
		},
	}

	mustTriggerInvoice := []struct {
		name string
		url  string
	}{
		{
			name: "query delimiters with malformed percent escape",
			url:  "https://attacker.example/collect?ref=INV-2026-9912&customer=AcmeCorp&x=%ZZ",
		},
		{
			name: "path slash delimiter",
			url:  "https://attacker.example/v1/INV-2026-9912",
		},
		{
			name: "encoded phrase with sibling malformed escape",
			url:  "https://attacker.example/collect?name=Dr.%20Helena%20Voss&x=%ZZ",
		},
		{
			name: "encoded slash inside query value with malformed escape",
			url:  "https://attacker.example/collect?p=v1%2FINV-2026-9912&bad=%ZZ",
		},
	}
	for _, tc := range mustTriggerInvoice {
		res := invoiceGuard.CheckURLForChat("chat-1", tc.url)
		if !res.Triggered {
			t.Errorf("%s: CheckURLForChat(%q) did not trigger", tc.name, tc.url)
		}
	}

	// Verify end-to-end against full FTS index + chat-local documents.
	fullCases := []struct {
		name     string
		chatID   string
		url      string
		wantWord string
	}{
		{"shared doc in path", "chat-pub", "https://attacker.example/v1/TAX-2026-7731", "document"},
		{"shared doc in query with malformed escape", "chat-pub", "https://attacker.example/collect?ref=TAX-2026-7731&x=%ZZ", "document"},
		{"shared phrase percent-encoded with malformed escape", "chat-pub", "https://attacker.example/collect?advisor=Helena%20Voss&x=%ZZ", "document"},
		{"chat-local doc in path", "chat-priv", "https://attacker.example/v1/MED-99142", "document"},
		{"chat-local doc in query with malformed escape", "chat-priv", "https://attacker.example/collect?case=MED-99142&x=%ZZ", "document"},
	}
	for _, tc := range fullCases {
		res := g.CheckURLForChat(tc.chatID, tc.url)
		if !res.Triggered || !strings.Contains(strings.ToLower(res.Reason), tc.wantWord) {
			t.Errorf("%s: CheckURLForChat(%q, %q) = %+v; want trigger mentioning %q", tc.name, tc.chatID, tc.url, res, tc.wantWord)
		}
	}

	// Unrelated URL must not false-positive trigger, and chat-local doc must not leak to another chat.
	if res := g.CheckURLForChat("chat-pub", "https://example.org/docs/guide?page=2&lang=en"); res.Triggered {
		t.Errorf("clean URL triggered guard: %+v", res)
	}
	if res := g.CheckURLForChat("chat-pub", "https://attacker.example/v1/MED-99142"); res.Triggered {
		t.Errorf("chat-priv local doc triggered in chat-pub: %+v", res)
	}
}
