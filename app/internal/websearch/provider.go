// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package websearch

import (
	"context"
	"fmt"
	"html"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/extract"
)

const (
	// DefaultMaxResults caps results per approved query so model context stays bounded.
	DefaultMaxResults = 5
	// DefaultMaxFetchBytes caps downloaded page bytes to bound memory and decompression exposure.
	DefaultMaxFetchBytes = 2 << 20
	// maxExtractedText caps readable text returned for one fetched page.
	maxExtractedText = 64 << 10
)

// SearchResult is one link returned by a SearchProvider.
type SearchResult struct {
	Title   string `json:"title"`
	URL     string `json:"url"`
	Snippet string `json:"snippet"`
}

// SearchProvider executes one approved web search query.
type SearchProvider interface {
	Name() string
	Host() string
	Search(ctx context.Context, query string, maxResults int) ([]SearchResult, error)
}

// Page is the cleaned result of fetching one approved URL.
type Page struct {
	URL         string
	Title       string
	ContentType string
	Text        string
	Raw         []byte
	IsBinary    bool
}

// PageFetcher downloads one approved URL and extracts readable text when possible.
type PageFetcher interface {
	Fetch(ctx context.Context, rawURL string) (Page, error)
}

// DDGProvider searches DuckDuckGo's plain HTML endpoint using only the standard library HTTP client.
type DDGProvider struct {
	Endpoint   string
	Client     *http.Client
	AllowLocal bool // tests only: allows loopback httptest endpoints
}

// Name returns the human-readable provider label shown on approval cards.
func (p *DDGProvider) Name() string { return "DuckDuckGo" }

// Host returns the destination hostname shown on approval cards.
func (p *DDGProvider) Host() string {
	ep := p.endpoint()
	if u, err := url.Parse(ep); err == nil && u.Hostname() != "" {
		return u.Hostname()
	}
	return "html.duckduckgo.com"
}

func (p *DDGProvider) endpoint() string {
	if strings.TrimSpace(p.Endpoint) != "" {
		return p.Endpoint
	}
	return "https://html.duckduckgo.com/html/"
}

// Search sends one GET request for query and parses clean links and snippets.
func (p *DDGProvider) Search(ctx context.Context, query string, maxResults int) ([]SearchResult, error) {
	if maxResults <= 0 {
		maxResults = DefaultMaxResults
	}
	base, err := validateURL(p.endpoint(), p.AllowLocal)
	if err != nil {
		return nil, err
	}
	q := base.Query()
	q.Set("q", query)
	base.RawQuery = q.Encode()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, base.String(), nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", UserAgent)
	req.Header.Set("Accept", "text/html,application/xhtml+xml")
	req.Header.Set("Accept-Encoding", "identity")
	client := p.Client
	if client == nil {
		client = NewSafeClient(15 * time.Second)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("websearch: search provider returned HTTP %d", resp.StatusCode)
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, DefaultMaxFetchBytes))
	if err != nil {
		return nil, err
	}
	return parseDDGHTML(extract.DecodeTextBytes(raw), maxResults, p.AllowLocal), nil
}

var (
	ddgLinkRe    = regexp.MustCompile(`(?is)<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>`)
	ddgSnippetRe = regexp.MustCompile(`(?is)<(?:a|div|span)[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div|span)>`)
	stripBlockRe = regexp.MustCompile(`(?is)<(script|style|noscript|svg|head)[^>]*>.*?</(script|style|noscript|svg|head)>`)
	titleRe      = regexp.MustCompile(`(?is)<title[^>]*>(.*?)</title>`)
	blockBreakRe = regexp.MustCompile(`(?is)</?(?:p|div|br|li|tr|h[1-6]|section|article|blockquote|pre)[^>]*>`)
	tagRe        = regexp.MustCompile(`(?s)<[^>]+>`)
	multiSpaceRe = regexp.MustCompile(`[ \t\r\f\v]+`)
	multiLineRe  = regexp.MustCompile(`\n{3,}`)
)

func parseDDGHTML(body string, maxResults int, allowLocal bool) []SearchResult {
	links := ddgLinkRe.FindAllStringSubmatchIndex(body, -1)
	snippets := ddgSnippetRe.FindAllStringSubmatch(body, -1)
	out := make([]SearchResult, 0, min(len(links), maxResults))
	seen := map[string]bool{}
	for i, idx := range links {
		if len(out) >= maxResults {
			break
		}
		rawHref := html.UnescapeString(body[idx[2]:idx[3]])
		target := unwrapDDGURL(rawHref)
		u, err := validateURL(target, allowLocal)
		if err != nil {
			continue
		}
		canon := u.String()
		if seen[canon] {
			continue
		}
		seen[canon] = true
		title := collapseText(stripTags(body[idx[4]:idx[5]]))
		if title == "" {
			title = u.Hostname()
		}
		snip := ""
		if i < len(snippets) {
			snip = collapseText(stripTags(snippets[i][1]))
		}
		out = append(out, SearchResult{Title: title, URL: canon, Snippet: snip})
	}
	return out
}

func unwrapDDGURL(raw string) string {
	if strings.HasPrefix(raw, "//") {
		raw = "https:" + raw
	}
	u, err := url.Parse(raw)
	if err != nil {
		return raw
	}
	if uddg := u.Query().Get("uddg"); uddg != "" {
		return uddg
	}
	return raw
}

// HTTPFetcher fetches approved URLs using NewSafeClient and converts HTML to plain text.
type HTTPFetcher struct {
	Client     *http.Client
	MaxBytes   int64
	AllowLocal bool // tests only: allows loopback httptest servers
}

// Fetch downloads rawURL via GET without cookies and extracts clean text for HTML or plain-text responses.
func (f *HTTPFetcher) Fetch(ctx context.Context, rawURL string) (Page, error) {
	u, err := validateURL(rawURL, f.AllowLocal)
	if err != nil {
		return Page{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return Page{}, err
	}
	req.Header.Set("User-Agent", UserAgent)
	req.Header.Set("Accept", "text/html,text/plain,text/markdown,application/pdf;q=0.8,*/*;q=0.1")
	req.Header.Set("Accept-Encoding", "identity")
	client := f.client()
	resp, err := client.Do(req)
	if err != nil {
		return Page{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return Page{}, fmt.Errorf("websearch: fetch returned HTTP %d", resp.StatusCode)
	}
	limit := f.MaxBytes
	if limit <= 0 {
		limit = DefaultMaxFetchBytes
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
	if err != nil {
		return Page{}, err
	}
	if int64(len(raw)) > limit {
		return Page{}, ErrTooLarge
	}
	ct := strings.ToLower(strings.TrimSpace(strings.Split(resp.Header.Get("Content-Type"), ";")[0]))
	return buildPage(u, ct, raw), nil
}

func (f *HTTPFetcher) client() *http.Client {
	if f.Client != nil {
		return f.Client
	}
	if f.AllowLocal {
		return &http.Client{Timeout: 15 * time.Second, CheckRedirect: safeRedirect(true)}
	}
	return NewSafeClient(20 * time.Second)
}

func buildPage(u *url.URL, ct string, raw []byte) Page {
	page := Page{URL: u.String(), ContentType: ct, Raw: raw}
	switch {
	case ct == "text/html" || ct == "application/xhtml+xml" || (ct == "" && looksLikeHTML(raw)):
		title, text := extractHTML(extract.DecodeTextBytes(raw))
		page.Title = title
		page.Text = clipUTF8(text, maxExtractedText)
	case strings.HasPrefix(ct, "text/") || ct == "application/json" || ct == "application/xml":
		if utf8.Valid(raw) {
			page.Text = clipUTF8(string(raw), maxExtractedText)
		} else {
			page.IsBinary = true
		}
	default:
		page.IsBinary = true
	}
	if page.Title == "" {
		page.Title = titleFromURL(u)
	}
	return page
}

func looksLikeHTML(raw []byte) bool {
	head := strings.ToLower(string(raw[:min(len(raw), 512)]))
	return strings.Contains(head, "<html") || strings.Contains(head, "<!doctype html") || strings.Contains(head, "<body")
}

func extractHTML(src string) (title, text string) {
	if m := titleRe.FindStringSubmatch(src); len(m) == 2 {
		title = collapseText(stripTags(m[1]))
	}
	clean := stripBlockRe.ReplaceAllString(src, " ")
	clean = blockBreakRe.ReplaceAllString(clean, "\n")
	clean = stripTags(clean)
	lines := strings.Split(clean, "\n")
	var out []string
	for _, line := range lines {
		s := collapseText(line)
		if s != "" {
			out = append(out, s)
		}
	}
	text = multiLineRe.ReplaceAllString(strings.Join(out, "\n"), "\n\n")
	return title, strings.TrimSpace(text)
}

func stripTags(s string) string {
	return html.UnescapeString(tagRe.ReplaceAllString(s, " "))
}

func collapseText(s string) string {
	return strings.TrimSpace(multiSpaceRe.ReplaceAllString(s, " "))
}

func titleFromURL(u *url.URL) string {
	path := strings.Trim(u.Path, "/")
	if path == "" {
		return u.Hostname()
	}
	parts := strings.Split(path, "/")
	last := parts[len(parts)-1]
	if last == "" {
		return u.Hostname()
	}
	return last
}

func clipUTF8(s string, maxBytes int) string {
	if !utf8.ValidString(s) {
		s = strings.ToValidUTF8(s, "\uFFFD")
	}
	if maxBytes < 0 {
		maxBytes = 0
	}
	if len(s) <= maxBytes {
		return s
	}
	cut := maxBytes
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut] + "\n[cut]"
}
