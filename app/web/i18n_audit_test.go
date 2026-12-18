// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package web

import (
	"io/fs"
	"os"
	"regexp"
	"sort"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/i18n"
)

var (
	htmlI18nAttrRe = regexp.MustCompile(`data-i18n(?:-[a-z]+)?="([^"]+)"`)
	jsCallKeyRe    = regexp.MustCompile(`\b(?:t|tr)\(\s*["']([a-z]+\.[a-z0-9_]+)["']`)
	jsQuotedKeyRe  = regexp.MustCompile(`["']([a-z]+\.[a-z0-9_]+)["']`)
	hardLocaleRe   = regexp.MustCompile(`["'](?:en-US|en-GB|de-DE)["']|toLocale(?:Date|Time)?String\(\s*\[\s*\]`)
	htmlTagRe      = regexp.MustCompile(`(?s)<(/?)([a-zA-Z][a-zA-Z0-9-]*)([^>]*)>`)
	htmlAttrRe     = regexp.MustCompile(`([a-zA-Z][a-zA-Z0-9:-]*)(?:="([^"]*)")?`)
	pureNumericRe  = regexp.MustCompile(`^[0-9v.,:%+\-·/×\s]+$`)
	// Catches hardcoded English UI strings assigned to textContent, title, placeholder, aria-label, or el()/node() text args.
	jsHardTextRe = regexp.MustCompile(`(?:\.(?:textContent|title|placeholder)\s*=\s*|setAttribute\(\s*["']aria-label["']\s*,\s*)(?:"([A-Z][a-z]{2,}[^"]*)"|'([A-Z][a-z]{2,}[^']*)'|` + "`([A-Z][a-z]{2,}[^`]*)`" + `)`)
	jsHardElRe   = regexp.MustCompile(`\b(?:el|node|buildButton)\(\s*["'](?:button|p|h[1-6]|span|b|dt|dd|option|a|li|summary)["']\s*,\s*["'][^"']*["']\s*,\s*(?:"([A-Za-z][a-z]{2,}[^"]*)"|'([A-Za-z][a-z]{2,}[^']*)')`)
	jsBritishRe  = regexp.MustCompile(`(?:"[^"\n]*\b[Ll]icence\b[^"\n]*"|'[^'\n]*\b[Ll]icence\b[^'\n]*')`)
	jsI18nImpRe  = regexp.MustCompile(`from\s+["'](?:\./|\.\./)+i18n\.js["']`)
)

// Void HTML5 elements never push onto the element stack.
var voidTags = map[string]bool{
	"area": true, "base": true, "br": true, "col": true, "embed": true, "hr": true, "img": true,
	"input": true, "link": true, "meta": true, "param": true, "source": true, "track": true, "wbr": true,
}

// Non-translatable literal attribute values (brand, ISO/numeric format hints).
var allowedHTMLAttrValues = map[string]bool{
	"tona": true, "YYYY-MM-DD": true, "0.00": true,
}

// Element IDs whose attributes or text are exclusively rendered dynamically via JS t().
var dynamicHTMLElementIDs = map[string]bool{
	"think-btn":           true,
	"note-versions-count": true,
	"note-history-label":  true,
	"doc-ver-attach":      true,
	"doc-ver-download":    true,
	"doc-vw-page-label":   true,
}

// Non-translatable static literal text nodes (shortcuts, format badges, license token, default option).
var allowedHTMLTextLiterals = map[string]bool{
	"Esc": true, "MIT": true, "PDF": true, "English": true, "tona": true,
}

func readAllJS(t *testing.T) map[string]string {
	t.Helper()
	out := make(map[string]string)
	err := fs.WalkDir(Files, "js", func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(path, ".js") {
			return err
		}
		data, err := fs.ReadFile(Files, path)
		if err != nil {
			return err
		}
		out[path] = string(data)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func TestI18nAllHTMLAndJSKeysExistInEveryLocale(t *testing.T) {
	cat, err := i18n.Default()
	if err != nil {
		t.Fatal(err)
	}
	htmlData, err := fs.ReadFile(Files, "index.html")
	if err != nil {
		t.Fatal(err)
	}
	jsFiles := readAllJS(t)
	refs := make(map[string]string)
	for _, m := range htmlI18nAttrRe.FindAllStringSubmatch(string(htmlData), -1) {
		refs[m[1]] = "index.html"
	}
	for path, src := range jsFiles {
		for _, m := range jsCallKeyRe.FindAllStringSubmatch(src, -1) {
			refs[m[1]] = path
		}
	}
	if len(refs) == 0 {
		t.Fatal("no i18n keys found in index.html or js/")
	}
	for _, loc := range cat.Locales() {
		doc := cat.Document(loc.Code)
		present := make(map[string]bool, len(doc.Units))
		for _, u := range doc.Units {
			present[u.ID] = true
		}
		for key, where := range refs {
			if !present[key] {
				t.Errorf("%s references i18n key %q missing from %s.xlf", where, key, loc.Code)
			}
		}
	}
}

func TestI18nNoOrphanCatalogKeys(t *testing.T) {
	cat, err := i18n.Default()
	if err != nil {
		t.Fatal(err)
	}
	htmlData, err := fs.ReadFile(Files, "index.html")
	if err != nil {
		t.Fatal(err)
	}
	used := make(map[string]bool)
	for _, m := range htmlI18nAttrRe.FindAllStringSubmatch(string(htmlData), -1) {
		used[m[1]] = true
	}
	for _, src := range readAllJS(t) {
		for _, m := range jsQuotedKeyRe.FindAllStringSubmatch(src, -1) {
			used[m[1]] = true
		}
	}
	var orphans []string
	for _, u := range cat.Document(i18n.DefaultLocale).Units {
		if !used[u.ID] {
			orphans = append(orphans, u.ID)
		}
	}
	sort.Strings(orphans)
	if len(orphans) > 0 {
		t.Errorf("en.xlf has %d orphan/unused keys: %v", len(orphans), orphans)
	}
}

func TestI18nNoHardcodedLocaleStringsInJS(t *testing.T) {
	for path, src := range readAllJS(t) {
		if m := hardLocaleRe.FindString(src); m != "" {
			t.Errorf("%s uses hardcoded locale/formatter %q; use formatDateTime/formatDate/getLocale from i18n.js", path, m)
		}
	}
}

func firstNonEmpty(groups []string) string {
	for _, g := range groups {
		if g != "" {
			return g
		}
	}
	return ""
}

func TestI18nAllJSModulesHaveNoHardcodedEnglishUI(t *testing.T) {
	jsFiles := readAllJS(t)
	if len(jsFiles) == 0 {
		t.Fatal("no JS modules found in embedded web FS under js/")
	}
	paths := make([]string, 0, len(jsFiles))
	for path := range jsFiles {
		paths = append(paths, path)
	}
	sort.Strings(paths)
	for _, path := range paths {
		src := jsFiles[path]
		if path != "js/i18n.js" && jsCallKeyRe.MatchString(src) && !jsI18nImpRe.MatchString(src) {
			t.Errorf("%s calls t()/tr() without importing ./i18n.js", path)
		}
		for _, m := range jsHardTextRe.FindAllStringSubmatch(src, -1) {
			t.Errorf("%s assigns hardcoded English UI text %q; move to app/locales/*.xlf and use t()", path, firstNonEmpty(m[1:]))
		}
		for _, m := range jsHardElRe.FindAllStringSubmatch(src, -1) {
			t.Errorf("%s constructs DOM element with hardcoded English UI text %q; move to app/locales/*.xlf and use t()", path, firstNonEmpty(m[1:]))
		}
		for _, m := range jsBritishRe.FindAllString(src, -1) {
			if !strings.Contains(m, "licence_") {
				t.Errorf("%s contains British spelling %s; use US English via i18n", path, m)
			}
		}
	}
}

type htmlFrame struct {
	tag       string
	id        string
	hasI18n   bool
	skipInner bool
}

func parseTagAttrs(raw string) map[string]string {
	attrs := make(map[string]string)
	for _, m := range htmlAttrRe.FindAllStringSubmatch(raw, -1) {
		attrs[strings.ToLower(m[1])] = m[2]
	}
	return attrs
}

func unwiredTagAttrErrors(tag string, attrs map[string]string) []string {
	id := attrs["id"]
	if dynamicHTMLElementIDs[id] {
		return nil
	}
	pairs := [][2]string{
		{"placeholder", "data-i18n-placeholder"},
		{"aria-label", "data-i18n-aria"},
		{"title", "data-i18n-title"},
		{"data-prompt", "data-i18n-prompt"},
	}
	var errs []string
	for _, pair := range pairs {
		val := strings.TrimSpace(attrs[pair[0]])
		if val == "" || allowedHTMLAttrValues[val] {
			continue
		}
		if _, ok := attrs[pair[1]]; !ok {
			errs = append(errs, pair[0]+"="+val+" without "+pair[1]+" on <"+tag+">")
		}
	}
	return errs
}

func checkTagAttrs(t *testing.T, tag string, attrs map[string]string) {
	t.Helper()
	for _, msg := range unwiredTagAttrErrors(tag, attrs) {
		t.Errorf("index.html %s (id=%q)", msg, attrs["id"])
	}
}

func checkTextChunk(t *testing.T, chunk string, stack []htmlFrame) {
	t.Helper()
	if len(stack) == 0 {
		return
	}
	text := strings.TrimSpace(chunk)
	if text == "" || strings.HasPrefix(text, "<!--") || pureNumericRe.MatchString(text) || allowedHTMLTextLiterals[text] {
		return
	}
	for _, f := range stack {
		if f.skipInner || f.hasI18n || dynamicHTMLElementIDs[f.id] {
			return
		}
	}
	top := stack[len(stack)-1]
	t.Errorf("index.html <%s id=%q> has unwired visible text %q (add data-i18n)", top.tag, top.id, text)
}

func TestI18nIndexHTMLTextAndAttrsAreWired(t *testing.T) {
	raw, err := fs.ReadFile(Files, "index.html")
	if err != nil {
		t.Fatal(err)
	}
	src := string(raw)
	locs := htmlTagRe.FindAllStringSubmatchIndex(src, -1)
	var stack []htmlFrame
	cursor := 0
	for _, loc := range locs {
		if loc[0] > cursor {
			checkTextChunk(t, src[cursor:loc[0]], stack)
		}
		closing := src[loc[2]:loc[3]] == "/"
		tag := strings.ToLower(src[loc[4]:loc[5]])
		attrStr := src[loc[6]:loc[7]]
		if closing {
			stack = popHTMLFrame(stack, tag)
		} else {
			attrs := parseTagAttrs(attrStr)
			checkTagAttrs(t, tag, attrs)
			if !voidTags[tag] && !strings.HasSuffix(strings.TrimSpace(attrStr), "/") {
				_, hasI18n := attrs["data-i18n"]
				skip := tag == "script" || tag == "style" || tag == "svg" || tag == "code" || tag == "kbd" || tag == "title"
				stack = append(stack, htmlFrame{tag: tag, id: attrs["id"], hasI18n: hasI18n, skipInner: skip})
			}
		}
		cursor = loc[1]
	}
}

func popHTMLFrame(stack []htmlFrame, tag string) []htmlFrame {
	for i := len(stack) - 1; i >= 0; i-- {
		if stack[i].tag == tag {
			return stack[:i]
		}
	}
	return stack
}

// The server stores "New chat" as the title of a chat nobody named. list.js swaps exactly that text for the translated
// label, so the two must not drift apart (#1416).
func TestI18nStoredDefaultChatTitleIsTranslatedByTheList(t *testing.T) {
	store, err := os.ReadFile("../internal/chats/store.go")
	if err != nil {
		t.Fatal(err)
	}
	m := regexp.MustCompile(`DefaultTitle\s*=\s*"([^"]+)"`).FindSubmatch(store)
	if m == nil {
		t.Fatal("chats.DefaultTitle not found")
	}
	list, err := fs.ReadFile(Files, "js/list.js")
	if err != nil {
		t.Fatal(err)
	}
	want := `STORED_DEFAULT_TITLE = "` + string(m[1]) + `"`
	if !strings.Contains(string(list), want) {
		t.Errorf("js/list.js must contain %s so the sidebar shows the default title in the interface language", want)
	}
}
