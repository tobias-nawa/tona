// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package websearch

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"net/url"
	"path"
	"strings"
	"sync"
	"time"
	"unicode"

	"github.com/tobias-nawa/tona/app/internal/sources"
)

type localScopeCtxKey struct{}

// WithLocalScope marks ctx as local-only so web_fetch saves fetched pages as local sources scoped to the owning chat.
// Once marked local, subsequent calls with local=false preserve the local marker.
func WithLocalScope(ctx context.Context, local bool) context.Context {
	if !local || LocalScopeFromContext(ctx) {
		return ctx
	}
	return context.WithValue(ctx, localScopeCtxKey{}, true)
}

// LocalScopeFromContext reports whether ctx is marked local-only for web source persistence.
func LocalScopeFromContext(ctx context.Context) bool {
	if ctx == nil {
		return false
	}
	v, _ := ctx.Value(localScopeCtxKey{}).(bool)
	return v
}

// CitedSource identifies a fetched web page or file stored in Sources for citation in chat.
type CitedSource struct {
	ID    string `json:"id,omitempty"`
	Title string `json:"title"`
	URL   string `json:"url"`
	Host  string `json:"host"`
	Kind  string `json:"kind"`
}

// SearchOutcome summarizes one web_search tool execution.
type SearchOutcome struct {
	Queries        []string
	Results        []SearchResult
	AutoApproved   bool
	Denied         bool
	Disabled       bool
	GuardTriggered bool
	GuardReason    string
}

// FetchOutcome summarizes one web_fetch tool execution.
type FetchOutcome struct {
	Page           Page
	Source         *CitedSource
	Denied         bool
	NeededApproval bool
	GuardTriggered bool
	GuardReason    string
}

// Service enforces approval, privacy guard, result-link tracking, and source storage for web_search and web_fetch.
type Service struct {
	Provider   SearchProvider
	Fetcher    PageFetcher
	Guard      *PrivacyGuard
	Approvals  *Approvals
	Settings   *SettingsStore
	Sources    *sources.Store
	ChatTitle  func(chatID string) string
	Wait       time.Duration // approval timeout; DefaultApprovalWait when zero
	AllowLocal bool          // tests only: allows loopback URLs in ValidateURL

	mu           sync.Mutex
	approvedURLs map[string]map[string]bool // chatID -> canonical URLs returned by approved searches
}

// IsDisabled reports whether the user disabled web search in settings.
func (s *Service) IsDisabled() bool {
	return s != nil && s.Settings.Get().Disabled
}

// SettingsView returns the current settings and active provider details for the API.
func (s *Service) SettingsView() map[string]any {
	st := s.Settings.Get()
	name, host := "DuckDuckGo", "html.duckduckgo.com"
	if s.Provider != nil {
		name, host = s.Provider.Name(), s.Provider.Host()
	}
	return map[string]any{
		"auto_approve_search": st.AutoApproveSearch,
		"disabled":            st.Disabled,
		"provider":            name,
		"host":                host,
	}
}

// Search requests approval (unless auto_approve_search is on and the privacy guard passes), runs exactly the approved
// queries through Provider, and remembers every returned result URL for unchanged fetching in the same chat.
func (s *Service) Search(ctx context.Context, chatID string, proposed []string, announce func(ApprovalRequest)) (SearchOutcome, error) {
	if s.Provider == nil {
		return SearchOutcome{}, errors.New("web search provider is not configured")
	}
	if s.Settings.Get().Disabled {
		return SearchOutcome{Denied: true, Disabled: true}, nil
	}
	clean := CleanQueries(proposed)
	if len(clean) == 0 {
		return SearchOutcome{}, errors.New("provide at least one non-empty search query")
	}
	guard := GuardResult{}
	if s.Guard != nil {
		guard = s.Guard.CheckQueriesForChat(chatID, clean)
	}
	finalQueries, autoApproved, denied := s.approveSearch(ctx, clean, guard, announce)
	if denied != nil {
		return *denied, nil
	}
	results, err := s.runQueries(ctx, chatID, finalQueries)
	if err != nil {
		return SearchOutcome{}, err
	}
	return SearchOutcome{
		Queries:        finalQueries,
		Results:        results,
		AutoApproved:   autoApproved,
		GuardTriggered: guard.Triggered,
		GuardReason:    guard.Reason,
	}, nil
}

func (s *Service) approveSearch(ctx context.Context, clean []string, guard GuardResult, announce func(ApprovalRequest)) ([]string, bool, *SearchOutcome) {
	auto := s.Settings.Get().AutoApproveSearch
	if auto && !guard.Triggered {
		return clean, true, nil
	}
	if s.Approvals == nil {
		return nil, false, &SearchOutcome{Denied: true, GuardTriggered: guard.Triggered, GuardReason: guard.Reason}
	}
	req := ApprovalRequest{
		Kind:           KindSearch,
		Queries:        clean,
		Provider:       s.Provider.Name(),
		Host:           s.Provider.Host(),
		AutoApprove:    auto,
		GuardTriggered: guard.Triggered,
		GuardReason:    guard.Reason,
		GuardMatches:   guard.Matches,
	}
	resp := s.Approvals.Ask(ctx, req, announce, s.Wait)
	if !resp.Allow {
		if resp.NeverAllow && s.Settings != nil {
			_ = s.Settings.Set(Settings{Disabled: true})
		}
		return nil, false, &SearchOutcome{
			Denied:         true,
			Disabled:       resp.NeverAllow,
			GuardTriggered: guard.Triggered,
			GuardReason:    guard.Reason,
		}
	}
	finalQueries := CleanQueries(resp.Queries)
	if len(finalQueries) == 0 {
		return nil, false, &SearchOutcome{Denied: true, GuardTriggered: guard.Triggered, GuardReason: guard.Reason}
	}
	if resp.AlwaysSkip && s.Settings != nil {
		_ = s.Settings.Set(Settings{AutoApproveSearch: true})
	}
	return finalQueries, false, nil
}

func (s *Service) runQueries(ctx context.Context, chatID string, queries []string) ([]SearchResult, error) {
	var all []SearchResult
	seen := map[string]bool{}
	for _, q := range queries {
		res, err := s.Provider.Search(ctx, q, DefaultMaxResults)
		if err != nil {
			return nil, err
		}
		for _, item := range res {
			u, err := validateURL(item.URL, s.AllowLocal)
			if err != nil {
				continue
			}
			item.URL = u.String()
			if seen[item.URL] {
				continue
			}
			seen[item.URL] = true
			all = append(all, item)
			s.rememberResultURL(chatID, item.URL)
		}
	}
	return all, nil
}

// Fetch downloads rawURL. Links returned unchanged by an approved search in chatID fetch immediately; any other URL
// pauses for explicit user approval first. Fetched pages are saved to Sources and linked to chatID.
func (s *Service) Fetch(ctx context.Context, chatID, rawURL string, announce func(ApprovalRequest)) (FetchOutcome, error) {
	if s.Fetcher == nil {
		return FetchOutcome{}, errors.New("web fetcher is not configured")
	}
	u, err := validateURL(rawURL, s.AllowLocal)
	if err != nil {
		return FetchOutcome{}, err
	}
	canon := u.String()
	neededApproval := !s.isApprovedResultURL(chatID, canon)
	var guard GuardResult
	if neededApproval {
		if s.Approvals == nil {
			return FetchOutcome{Denied: true, NeededApproval: true}, nil
		}
		if s.Guard != nil {
			guard = s.Guard.CheckURLForChat(chatID, canon)
		}
		req := ApprovalRequest{
			Kind:           KindFetch,
			URL:            canon,
			Host:           u.Hostname(),
			Reason:         "This link was not returned by an approved search in this chat.",
			GuardTriggered: guard.Triggered,
			GuardReason:    guard.Reason,
			GuardMatches:   guard.Matches,
		}
		resp := s.Approvals.Ask(ctx, req, announce, s.Wait)
		if !resp.Allow {
			return FetchOutcome{
				Denied:         true,
				NeededApproval: true,
				GuardTriggered: guard.Triggered,
				GuardReason:    guard.Reason,
			}, nil
		}
	}
	page, err := s.Fetcher.Fetch(ctx, canon)
	if err != nil {
		return FetchOutcome{}, err
	}
	cited := s.saveFetchedSource(ctx, chatID, u, page)
	return FetchOutcome{
		Page:           page,
		Source:         cited,
		NeededApproval: neededApproval,
		GuardTriggered: guard.Triggered,
		GuardReason:    guard.Reason,
	}, nil
}

func (s *Service) rememberResultURL(chatID, canonURL string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.approvedURLs == nil {
		s.approvedURLs = map[string]map[string]bool{}
	}
	if s.approvedURLs[chatID] == nil {
		s.approvedURLs[chatID] = map[string]bool{}
	}
	s.approvedURLs[chatID][canonURL] = true
}

func (s *Service) isApprovedResultURL(chatID, canonURL string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.approvedURLs[chatID][canonURL]
}

func (s *Service) saveFetchedSource(ctx context.Context, chatID string, u *url.URL, page Page) *CitedSource {
	cited := &CitedSource{
		Title: page.Title,
		URL:   page.URL,
		Host:  u.Hostname(),
		Kind:  sources.Web,
	}
	if page.IsBinary {
		cited.Kind = sources.Fetched
	}
	if s.Sources == nil {
		return cited
	}
	name, kind, body := sourcePayload(u, page)
	var (
		src sources.Source
		err error
	)
	if LocalScopeFromContext(ctx) {
		src, err = s.Sources.AddScoped(name, kind, page.URL, bytes.NewReader(body), sources.ScopeLocal, chatID)
	} else {
		src, err = s.Sources.Add(name, kind, page.URL, bytes.NewReader(body))
	}
	if err != nil {
		return cited
	}
	cited.ID = src.ID
	cited.Kind = src.Kind
	title := "Chat"
	if s.ChatTitle != nil {
		if t := strings.TrimSpace(s.ChatTitle(chatID)); t != "" {
			title = t
		}
	}
	_ = s.Sources.RecordUse(src.ID, sources.Use{Kind: "chat", Ref: chatID, Title: title})
	return cited
}

func sourcePayload(u *url.URL, page Page) (name, kind string, body []byte) {
	if page.IsBinary {
		ext := strings.ToLower(path.Ext(u.Path))
		if ext == "" && page.ContentType == "application/pdf" {
			ext = ".pdf"
		}
		base := slugName(page.Title, u.Hostname())
		if ext != "" && !strings.HasSuffix(strings.ToLower(base), ext) {
			base += ext
		}
		return base, sources.Fetched, page.Raw
	}
	var md strings.Builder
	fmt.Fprintf(&md, "# %s\n\nSource: %s\n\n%s\n", page.Title, page.URL, page.Text)
	return slugName(page.Title, u.Hostname()) + ".md", sources.Web, []byte(md.String())
}

func slugName(title, fallback string) string {
	s := strings.TrimSpace(title)
	if s == "" {
		s = fallback
	}
	var b strings.Builder
	for _, r := range s {
		switch {
		case unicode.IsLetter(r) || unicode.IsDigit(r) || r == '-' || r == '_' || r == '.' || r == ' ':
			b.WriteRune(r)
		default:
			b.WriteByte(' ')
		}
	}
	out := strings.Join(strings.Fields(b.String()), " ")
	runes := []rune(out)
	if len(runes) > 80 {
		out = strings.TrimSpace(string(runes[:80]))
	}
	if out == "" {
		return "web-page"
	}
	return out
}
