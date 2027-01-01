// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package websearch

import (
	"context"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

type fakeProvider struct {
	mu      sync.Mutex
	queries []string
	results map[string][]SearchResult
}

func (f *fakeProvider) Name() string { return "FakeSearch" }
func (f *fakeProvider) Host() string { return "search.example.test" }

func (f *fakeProvider) Search(_ context.Context, query string, _ int) ([]SearchResult, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.queries = append(f.queries, query)
	if res, ok := f.results[query]; ok {
		return res, nil
	}
	return []SearchResult{{
		Title:   "Result for " + query,
		URL:     "https://docs.example.org/guide",
		Snippet: "Reference snippet for " + query,
	}}, nil
}

func (f *fakeProvider) recorded() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.queries...)
}

type fakeFetcher struct {
	mu   sync.Mutex
	urls []string
	page map[string]Page
}

func (f *fakeFetcher) Fetch(_ context.Context, rawURL string) (Page, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.urls = append(f.urls, rawURL)
	if p, ok := f.page[rawURL]; ok {
		return p, nil
	}
	return Page{
		URL:         rawURL,
		Title:       "Example Guide",
		ContentType: "text/html",
		Text:        "Verified page text from " + rawURL,
		Raw:         []byte("<html><title>Example Guide</title><body>Verified page text</body></html>"),
	}, nil
}

func (f *fakeFetcher) recorded() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.urls...)
}

type indexLocalSearcher struct{ s *index.Syncer }

func (l indexLocalSearcher) SearchLocal(query string, limit int) ([]LocalHit, error) {
	hits, err := l.s.Search(query, index.Options{Kinds: []string{index.KindNote, index.KindDocument}, Limit: limit})
	if err != nil {
		return nil, err
	}
	out := make([]LocalHit, len(hits))
	for i, h := range hits {
		out[i] = LocalHit{Kind: h.Kind, Src: h.Src, Title: h.Title, Text: h.Snippet, Snippet: h.Snippet}
	}
	return out, nil
}

type docAdapter struct{ s *documents.Store }

func (d docAdapter) DocStamps() ([]index.DocStamp, error) {
	stamps, err := d.s.Stamps()
	if err != nil {
		return nil, err
	}
	out := make([]index.DocStamp, len(stamps))
	for i, st := range stamps {
		out[i] = index.DocStamp{ID: st.ID, Rev: st.Rev, Title: st.Title}
	}
	return out, nil
}

func (d docAdapter) PageTexts(id string) ([]string, error) { return d.s.PageTexts(id) }
func (d docAdapter) Gen() uint64                           { return d.s.Gen() }

func TestValidateURLAndPublicIP(t *testing.T) {
	blocked := []string{
		"",
		"http://127.0.0.1:8662/health",
		"http://127.0.0.1:8667/",
		"http://[::1]/",
		"http://0.0.0.0/",
		"http://localhost/secret",
		"https://sub.localhost/secret",
		"http://10.0.0.1/admin",
		"http://172.16.0.5/",
		"http://192.168.1.1/",
		"http://169.254.169.254/latest/meta-data/",
		"http://100.64.0.1/",
		"http://[fd00:ec2::254]/",
		"http://[::ffff:127.0.0.1]/",
		"file:///etc/passwd",
		"ftp://example.org/a",
		"javascript:alert(1)",
		"https://user:pass@example.org/",
		"https://example.org:8443/path",
		"http://example.org:8080/path",
		"https://example.org/bad\nheader",
	}
	for _, raw := range blocked {
		if _, err := ValidateURL(raw); err == nil {
			t.Errorf("ValidateURL(%q) succeeded, expected error", raw)
		}
	}
	allowed := []string{
		"https://example.org/docs?q=go",
		"https://example.org:443/page#section",
		"http://example.org/plain",
		"https://93.184.216.34/index.html",
	}
	for _, raw := range allowed {
		u, err := ValidateURL(raw)
		if err != nil {
			t.Errorf("ValidateURL(%q) failed: %v", raw, err)
		}
		if u != nil && u.Fragment != "" {
			t.Errorf("ValidateURL(%q) kept fragment %q", raw, u.Fragment)
		}
	}
	for _, badIP := range []string{
		"127.0.0.1", "::1", "0.0.0.0", "10.1.2.3", "172.20.0.1", "192.168.0.1",
		"169.254.169.254", "100.64.1.1", "fe80::1", "fc00::1", "fd12::1",
		"::ffff:127.0.0.1", "::ffff:169.254.169.254", "224.0.0.1", "2001:db8::1",
	} {
		if IsPublicIP(netip.MustParseAddr(badIP)) {
			t.Errorf("IsPublicIP(%s) = true, want false", badIP)
		}
	}
	for _, goodIP := range []string{"1.1.1.1", "93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"} {
		if !IsPublicIP(netip.MustParseAddr(goodIP)) {
			t.Errorf("IsPublicIP(%s) = false, want true", goodIP)
		}
	}
}

func TestSafeClientBlocksLoopbackAtConnect(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte("secret loopback"))
	}))
	defer srv.Close()

	client := NewSafeClient(5 * time.Second)
	if _, err := client.Get(srv.URL); err == nil {
		t.Fatal("NewSafeClient connected to loopback httptest server, expected ErrPrivateIP")
	}
}

func TestSearchRequiresApprovalAndSendsExactEditedList(t *testing.T) {
	prov := &fakeProvider{}
	approvals := &Approvals{}
	st, err := OpenSettings(filepath.Join(t.TempDir(), "web-search.json"))
	if err != nil {
		t.Fatal(err)
	}
	svc := &Service{Provider: prov, Fetcher: &fakeFetcher{}, Approvals: approvals, Settings: st, Wait: 2 * time.Second}

	// 1. Declining search sends zero requests.
	out, err := svc.Search(context.Background(), "chat1", []string{"model original query"}, func(req ApprovalRequest) {
		go approvals.Resolve(req.ID, ApprovalResponse{Allow: false})
	})
	if err != nil {
		t.Fatal(err)
	}
	if !out.Denied || len(prov.recorded()) != 0 {
		t.Fatalf("denied search must not hit provider: out=%+v calls=%v", out, prov.recorded())
	}

	// 2. Canceled context sends zero requests.
	ctx, cancel := context.WithCancel(context.Background())
	out, err = svc.Search(ctx, "chat1", []string{"canceled query"}, func(_ ApprovalRequest) {
		cancel()
	})
	if err != nil {
		t.Fatal(err)
	}
	if !out.Denied || len(prov.recorded()) != 0 {
		t.Fatalf("canceled search must not hit provider: out=%+v calls=%v", out, prov.recorded())
	}

	// 3. Approving with edited, removed, and added queries sends ONLY the exact approved list.
	var gotReq ApprovalRequest
	out, err = svc.Search(context.Background(), "chat1", []string{"model draft 1", "model draft 2"}, func(req ApprovalRequest) {
		gotReq = req
		go approvals.Resolve(req.ID, ApprovalResponse{
			Allow:   true,
			Queries: []string{"user edited query", "user added query"},
		})
	})
	if err != nil {
		t.Fatal(err)
	}
	if out.Denied || out.AutoApproved {
		t.Fatalf("expected approved search, got %+v", out)
	}
	if gotReq.Kind != KindSearch || gotReq.Host != "search.example.test" {
		t.Fatalf("unexpected approval request: %+v", gotReq)
	}
	want := []string{"user edited query", "user added query"}
	if !reflect.DeepEqual(prov.recorded(), want) {
		t.Fatalf("provider received %v, want exact approved list %v", prov.recorded(), want)
	}
}

func newFetchTestService(t *testing.T) (*Service, *sources.Store, *fakeFetcher, *Approvals) {
	t.Helper()
	base := t.TempDir()
	srcStore, err := sources.Open(filepath.Join(base, "sources"))
	if err != nil {
		t.Fatal(err)
	}
	prov := &fakeProvider{
		results: map[string][]SearchResult{
			"quokka habitat": {{
				Title:   "Quokka Habitat Guide",
				URL:     "https://wildlife.example.org/quokka",
				Snippet: "Rottnest Island off Western Australia.",
			}},
		},
	}
	fetcher := &fakeFetcher{
		page: map[string]Page{
			"https://wildlife.example.org/quokka": {
				URL:         "https://wildlife.example.org/quokka",
				Title:       "Quokka Habitat Guide",
				ContentType: "text/html",
				Text:        "Quokkas live on Rottnest Island off Western Australia.",
				Raw:         []byte("<html><body>Quokkas live on Rottnest Island.</body></html>"),
			},
			"https://papers.example.org/report.pdf": {
				URL:         "https://papers.example.org/report.pdf",
				Title:       "report.pdf",
				ContentType: "application/pdf",
				Raw:         []byte("%PDF-1.4\n%sample\n"),
				IsBinary:    true,
			},
		},
	}
	approvals := &Approvals{}
	st, _ := OpenSettings(filepath.Join(base, "web-search.json"))
	svc := &Service{
		Provider: prov, Fetcher: fetcher, Approvals: approvals, Settings: st, Sources: srcStore,
		ChatTitle: func(string) string { return "Quokka research" }, Wait: 2 * time.Second,
	}
	return svc, srcStore, fetcher, approvals
}

func TestFetchResultLinkUnchanged(t *testing.T) {
	svc, srcStore, _, approvals := newFetchTestService(t)
	_, err := svc.Search(context.Background(), "chat1", []string{"quokka habitat"}, func(req ApprovalRequest) {
		go approvals.Resolve(req.ID, ApprovalResponse{Allow: true, Queries: req.Queries})
	})
	if err != nil {
		t.Fatal(err)
	}
	prompted := false
	fout, err := svc.Fetch(context.Background(), "chat1", "https://wildlife.example.org/quokka", func(_ ApprovalRequest) {
		prompted = true
	})
	if err != nil || prompted || fout.Denied || fout.NeededApproval {
		t.Fatalf("approved result URL should fetch unchanged without prompt: %+v prompted=%v err=%v", fout, prompted, err)
	}
	saved, err := srcStore.Get(fout.Source.ID)
	if err != nil || fout.Source.Kind != sources.Web || len(saved.UsedIn) != 1 {
		t.Fatalf("saved source metadata: %+v err=%v", saved, err)
	}
}

func TestFetchArbitraryURLRequiresApproval(t *testing.T) {
	svc, _, fetcher, approvals := newFetchTestService(t)
	_, _ = svc.Search(context.Background(), "chat1", []string{"quokka habitat"}, func(req ApprovalRequest) {
		go approvals.Resolve(req.ID, ApprovalResponse{Allow: true, Queries: req.Queries})
	})
	var fetchReq ApprovalRequest
	fout, err := svc.Fetch(context.Background(), "chat1", "https://wildlife.example.org/quokka?leak=secret", func(req ApprovalRequest) {
		fetchReq = req
		go approvals.Resolve(req.ID, ApprovalResponse{Allow: false})
	})
	if err != nil || !fout.Denied || !fout.NeededApproval || fetchReq.Kind != KindFetch || len(fetcher.recorded()) != 0 {
		t.Fatalf("modified result URL must require approval: out=%+v req=%+v calls=%v", fout, fetchReq, fetcher.recorded())
	}
	fout, err = svc.Fetch(context.Background(), "chat1", "https://papers.example.org/report.pdf", func(req ApprovalRequest) {
		go approvals.Resolve(req.ID, ApprovalResponse{Allow: true})
	})
	if err != nil || fout.Denied || !fout.NeededApproval || fout.Source == nil || fout.Source.Kind != sources.Fetched {
		t.Fatalf("approved arbitrary PDF fetch: %+v err=%v", fout, err)
	}
}

func newGuardTestService(t *testing.T) (*Service, *fakeProvider, *Approvals, *SettingsStore) {
	t.Helper()
	base := t.TempDir()
	pages, err := notes.Open(filepath.Join(base, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { pages.Close() })
	if _, err := pages.Create("", "Garden", "# Garden\n\nPlant the zucchini seedlings in May near the south fence.\n"); err != nil {
		t.Fatal(err)
	}
	docs, err := documents.Open(filepath.Join(base, "documents"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { docs.Close() })
	if _, err := docs.Ingest(context.Background(), "electricity-bill-march.txt", []byte(
		"Electricity Invoice March 2025\nReference: INV-2025-8841\nAccount: DE89370400440532013000\nTotal: 148.50 EUR\n",
	), nil); err != nil {
		t.Fatal(err)
	}
	ix, err := index.Open(filepath.Join(base, "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ix.Close() })
	syncer := index.NewSyncer(ix, pages, nil)
	syncer.SetDocuments(docAdapter{docs})
	if err := syncer.Sync(); err != nil {
		t.Fatal(err)
	}
	prov := &fakeProvider{}
	approvals := &Approvals{}
	st, _ := OpenSettings(filepath.Join(base, "web-search.json"))
	svc := &Service{
		Provider: prov, Fetcher: &fakeFetcher{}, Guard: &PrivacyGuard{Local: indexLocalSearcher{syncer}},
		Approvals: approvals, Settings: st, Wait: 2 * time.Second,
	}
	return svc, prov, approvals, st
}

func TestAutoApproveOverriddenByLocalNotesAndDocsGuard(t *testing.T) {
	svc, prov, approvals, st := newGuardTestService(t)
	_, err := svc.Search(context.Background(), "chat1", []string{"golang release schedule"}, func(req ApprovalRequest) {
		go approvals.Resolve(req.ID, ApprovalResponse{Allow: true, Queries: req.Queries, AlwaysSkip: true})
	})
	if err != nil || !st.Get().AutoApproveSearch {
		t.Fatalf("failed to enable auto-approve: err=%v st=%+v", err, st.Get())
	}
	prompted := false
	out, err := svc.Search(context.Background(), "chat1", []string{"Rust async traits overview"}, func(_ ApprovalRequest) {
		prompted = true
	})
	if err != nil || prompted || !out.AutoApproved || out.GuardTriggered {
		t.Fatalf("clean query should auto-approve without prompt: %+v prompted=%v err=%v", out, prompted, err)
	}
	cases := []struct{ query, wantWord string }{
		{"INV-2025-8841 payment status", "document"},
		{"zucchini seedlings south fence", "note"},
		{"lookup U2VjcmV0SW52b2ljZURhdGEyMDI1ODg0MQ==", "encoded"},
	}
	for _, tc := range cases {
		var leakReq ApprovalRequest
		out, err = svc.Search(context.Background(), "chat1", []string{tc.query}, func(req ApprovalRequest) {
			leakReq = req
			go approvals.Resolve(req.ID, ApprovalResponse{Allow: false})
		})
		if err != nil || !out.Denied || !out.GuardTriggered || !strings.Contains(strings.ToLower(leakReq.GuardReason), tc.wantWord) {
			t.Fatalf("query %q must trigger guard (%s): out=%+v req=%+v err=%v", tc.query, tc.wantWord, out, leakReq, err)
		}
	}
	if len(prov.recorded()) != 2 {
		t.Fatalf("blocked leak queries reached provider: %v", prov.recorded())
	}
}

func TestNeverAllowPersistsDisabledAndSkipsFutureSearches(t *testing.T) {
	svc, prov, approvals, st := newGuardTestService(t)
	out, err := svc.Search(context.Background(), "chat1", []string{"weather berlin"}, func(req ApprovalRequest) {
		go approvals.Resolve(req.ID, ApprovalResponse{Allow: false, NeverAllow: true})
	})
	if err != nil || !out.Denied || !out.Disabled {
		t.Fatalf("NeverAllow search = (%+v, %v), want denied+disabled", out, err)
	}
	if !st.Get().Disabled || st.Get().AutoApproveSearch {
		t.Fatalf("settings after NeverAllow = %+v, want disabled=true auto=false", st.Get())
	}
	if len(prov.recorded()) != 0 {
		t.Fatalf("NeverAllow reached provider: %v", prov.recorded())
	}

	prompted := false
	out2, err := svc.Search(context.Background(), "chat1", []string{"weather munich"}, func(_ ApprovalRequest) {
		prompted = true
	})
	if err != nil || prompted || !out2.Denied || !out2.Disabled || len(prov.recorded()) != 0 {
		t.Fatalf("disabled search must fail closed without prompt: out=%+v prompted=%v err=%v calls=%v", out2, prompted, err, prov.recorded())
	}
}

func TestDDGProviderAndHTTPFetcher(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/html/":
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			_, _ = w.Write([]byte(`<html><body>
				<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fgo">Go &amp; Docs</a>
				<a class="result__snippet">Official <b>Go</b> documentation.</a>
				<a class="result__a" href="javascript:alert(1)">Bad Script</a>
				<a class="result__snippet">Should be skipped</a>
			</body></html>`))
		case "/article":
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			_, _ = w.Write([]byte(`<html><head><title>Article Title</title><style>body{color:red}</style></head>
				<body><script>evil()</script><h1>Hello</h1><p>Clean paragraph.</p></body></html>`))
		case "/huge":
			w.Header().Set("Content-Type", "text/plain")
			_, _ = w.Write([]byte(strings.Repeat("a", 2048)))
		}
	}))
	defer srv.Close()

	ddg := &DDGProvider{Endpoint: srv.URL + "/html/", Client: srv.Client(), AllowLocal: true}
	res, err := ddg.Search(context.Background(), "golang", 5)
	if err != nil {
		t.Fatal(err)
	}
	if len(res) != 1 || res[0].URL != "https://example.org/go" || res[0].Title != "Go & Docs" || res[0].Snippet != "Official Go documentation." {
		t.Fatalf("unexpected DDG parsed results: %+v", res)
	}

	fetcher := &HTTPFetcher{Client: srv.Client(), MaxBytes: 1024, AllowLocal: true}
	page, err := fetcher.Fetch(context.Background(), srv.URL+"/article")
	if err != nil {
		t.Fatal(err)
	}
	if page.Title != "Article Title" || strings.Contains(page.Text, "evil") || strings.Contains(page.Text, "color:red") || !strings.Contains(page.Text, "Clean paragraph.") {
		t.Fatalf("unexpected fetched page: %+v", page)
	}
	if _, err := fetcher.Fetch(context.Background(), srv.URL+"/huge"); err == nil {
		t.Fatal("expected ErrTooLarge on oversized response")
	}
}
