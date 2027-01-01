// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

func TestExtractionPromptKeepsSystemStaticAcrossFilingHints(t *testing.T) {
	schemas := []TypeSchema{
		{DocType: "invoice", Fields: []FieldSpec{{Key: "amount", Kind: "currency"}}},
	}
	req1 := ExtractRequest{
		OrigName:          "a.pdf",
		Pages:             []parseclient.Page{{N: 1, Text: "Invoice 10.00"}},
		Schemas:           schemas,
		KnownFolders:      []string{"Finance/2025"},
		KnownSenders:      []string{"Acme GmbH"},
		FilingPreferences: "Group invoices by year.",
	}
	req2 := ExtractRequest{
		OrigName:     "b.pdf",
		Pages:        []parseclient.Page{{N: 1, Text: "Invoice 20.00"}},
		Schemas:      schemas,
		KnownFolders: []string{"Finance/2025", "Finance/2026"},
		KnownSenders: []string{"Acme GmbH", "Beta AG"},
	}
	sys1 := extractionSystemPrompt(req1.Schemas)
	sys2 := extractionSystemPrompt(req2.Schemas)
	if sys1 != sys2 {
		t.Fatalf("extraction system prompt changed across batch docs:\n1=%q\n2=%q", sys1, sys2)
	}
	if strings.Contains(sys1, "Acme GmbH") || strings.Contains(sys1, "Finance/2025") {
		t.Fatalf("dynamic folders/senders leaked into system prompt: %q", sys1)
	}
	u1 := formatExtractUserPrompt(req1)
	for _, want := range []string{"Finance/2025", "Acme GmbH", "Group invoices by year.", "Filename: a.pdf", "Invoice 10.00"} {
		if !strings.Contains(u1, want) {
			t.Errorf("user prompt missing %q:\n%s", want, u1)
		}
	}
}
