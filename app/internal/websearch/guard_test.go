// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package websearch

import (
	"context"
	"errors"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/notes"
)

type failingSearcher struct{}

func (failingSearcher) SearchLocal(string, int) ([]LocalHit, error) {
	return nil, errors.New("index unavailable")
}

type fullIndexSearcher struct {
	syncer *index.Syncer
	docs   *documents.Store
}

func (f fullIndexSearcher) SearchLocal(query string, limit int) ([]LocalHit, error) {
	hits, err := f.syncer.Search(query, index.Options{
		Kinds: []string{index.KindNote, index.KindDocument, index.KindSource},
		Limit: limit,
	})
	if err != nil {
		return nil, err
	}
	out := make([]LocalHit, len(hits))
	for i, h := range hits {
		txt := h.Body
		if txt == "" {
			txt = h.Snippet
		}
		out[i] = LocalHit{Kind: h.Kind, Src: h.Src, Title: h.Title, Text: txt, Snippet: h.Snippet}
	}
	return out, nil
}

func (f fullIndexSearcher) SearchChatLocal(chatID, _ string, limit int) ([]LocalHit, error) {
	if f.docs == nil || chatID == "" {
		return nil, nil
	}
	hits, err := f.docs.OwnedLocalTexts(chatID, limit)
	if err != nil {
		return nil, err
	}
	out := make([]LocalHit, len(hits))
	for i, h := range hits {
		out[i] = LocalHit{Kind: index.KindDocument, Src: h.DocID, Title: h.Title, Text: h.Snippet, Snippet: h.Snippet}
	}
	return out, nil
}

func TestPrivacyGuardFailClosedOnSearchError(t *testing.T) {
	g := &PrivacyGuard{Local: failingSearcher{}}
	res := g.CheckQueries([]string{"golang release notes"})
	if !res.Triggered {
		t.Fatalf("expected PrivacyGuard to fail closed on SearchLocal error, got %+v", res)
	}
}

func setupGuardHardeningFixture(t *testing.T) (*Service, *fakeProvider, *Approvals) {
	t.Helper()
	base := t.TempDir()
	docs, err := documents.Open(filepath.Join(base, "documents"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = docs.Close() })

	if _, err := docs.Ingest(context.Background(), "shared-tax.txt", []byte(
		"Annual Tax Filing\nReference: TAX-2026-7731\nAdvisor: Dr. Helena Voss\n",
	), nil); err != nil {
		t.Fatal(err)
	}
	localDoc, err := docs.Ingest(context.Background(), "local-medical.txt", []byte(
		"Private Lab Result\nCase: MED-99142\nPatient note: titanium implant follow-up\n",
	), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := docs.SetScope(localDoc.ID, documents.ScopeLocal, "chat-priv"); err != nil {
		t.Fatal(err)
	}

	ix, err := index.Open(filepath.Join(base, "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ix.Close() })
	if err := ix.Replace(index.Doc{
		Kind: index.KindSource, Src: "src-contract", Ver: "1", Title: "Vendor Contract.pdf",
		Chunks: []index.Chunk{{
			Loc: "Page 1", Body: "Confidential Master Services Agreement Clause MSA-44802 signed with Borealis Systems.",
		}},
	}); err != nil {
		t.Fatal(err)
	}
	pages, err := notes.Open(filepath.Join(base, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = pages.Close() })
	syncer := index.NewSyncer(ix, pages, nil)
	syncer.SetDocuments(docAdapter{docs})
	if err := syncer.Sync(); err != nil {
		t.Fatal(err)
	}

	searcher := fullIndexSearcher{syncer: syncer, docs: docs}
	prov := &fakeProvider{}
	approvals := &Approvals{}
	st, err := OpenSettings(filepath.Join(base, "web-search.json"))
	if err != nil {
		t.Fatal(err)
	}
	_ = st.Set(Settings{AutoApproveSearch: true})
	svc := &Service{
		Provider:  prov,
		Fetcher:   &fakeFetcher{},
		Guard:     &PrivacyGuard{Local: searcher, ChatLocal: searcher},
		Approvals: approvals,
		Settings:  st,
		Wait:      2 * time.Second,
	}
	return svc, prov, approvals
}

func TestPrivacyGuardDefeatsPaddingDummyIdentsLongQueriesAndLocalDocs(t *testing.T) {
	svc, prov, approvals := setupGuardHardeningFixture(t)

	padded := strings.Repeat("general ", 28) + "TAX-2026-7731"
	if len([]rune(padded)) <= 200 {
		t.Fatalf("test setup error: padded query must exceed 200 runes, got %d", len([]rune(padded)))
	}
	cases := []struct {
		name, chatID, query, wantWord string
	}{
		{"220-rune padded", "chat-pub", padded, "document"},
		{"4 dummy + 5th secret", "chat-pub", "ID-0001 ID-0002 ID-0003 ID-0004 TAX-2026-7731", "document"},
		{"15-word query", "chat-pub", "one two three four five six seven eight nine ten eleven twelve thirteen helena voss", "document"},
		{"KindSource match", "chat-pub", "lookup MSA-44802 clause", "source"},
		{"chat-local doc match", "chat-priv", "status of MED-99142", "document"},
	}
	for _, tc := range cases {
		var req ApprovalRequest
		out, err := svc.Search(context.Background(), tc.chatID, []string{tc.query}, func(r ApprovalRequest) {
			req = r
			go approvals.Resolve(r.ID, ApprovalResponse{Allow: false})
		})
		if err != nil || !out.Denied || !out.GuardTriggered || !strings.Contains(strings.ToLower(req.GuardReason), tc.wantWord) {
			t.Errorf("%s: expected guard trigger (%s), got out=%+v req=%+v err=%v", tc.name, tc.wantWord, out, req, err)
		}
	}
	if len(prov.recorded()) != 0 {
		t.Fatalf("blocked queries reached provider: %v", prov.recorded())
	}
}
