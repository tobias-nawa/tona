// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package i18n

import (
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"path"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/tobias-nawa/tona/app/locales"
)

// DefaultLocale is the canonical fallback locale when a key or language is unavailable.
const DefaultLocale = "en"

// PseudoLocale is a test-only locale code that wraps every resolved string in U+27E6..U+27E7 markers
// while keeping {placeholder} tokens intact, exposing any unwired UI strings during automated audits.
const PseudoLocale = "qps"

// LocaleInfo describes one available UI language.
type LocaleInfo struct {
	Code       string `json:"code"`
	Name       string `json:"name"`
	NativeName string `json:"nativeName"`
}

// Catalog holds all loaded XLIFF 2.0 locales and resolves string maps with English fallback.
type Catalog struct {
	order   []LocaleInfo
	strings map[string]map[string]string
	docs    map[string]*Document
}

var (
	defaultOnce sync.Once
	defaultCat  *Catalog
	defaultErr  error
)

// knownLocaleNames supplies display names when a catalog file omits locale-name notes.
var knownLocaleNames = map[string][2]string{
	"en": {"English", "English"},
	"de": {"German", "Deutsch"},
	"fr": {"French", "Fran\u00e7ais"},
	"es": {"Spanish", "Espa\u00f1ol"},
	"it": {"Italian", "Italiano"},
	"ja": {"Japanese", "\u65e5\u672c\u8a9e"},
	"nl": {"Dutch", "Nederlands"},
	"pl": {"Polish", "Polski"},
	"pt": {"Portuguese", "Portugu\u00eas"},
}

// Default returns the embedded locale catalog loaded once from app/locales/*.xlf.
func Default() (*Catalog, error) {
	defaultOnce.Do(func() {
		defaultCat, defaultErr = Load(locales.Files)
	})
	return defaultCat, defaultErr
}

// Load parses every *.xlf file at the root of fsys into an immutable Catalog.
func Load(fsys fs.FS) (*Catalog, error) {
	entries, err := fs.ReadDir(fsys, ".")
	if err != nil {
		return nil, fmt.Errorf("i18n read dir: %w", err)
	}
	cat := &Catalog{
		strings: make(map[string]map[string]string),
		docs:    make(map[string]*Document),
	}
	infos := make(map[string]LocaleInfo)
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".xlf") {
			continue
		}
		if err := cat.loadFile(fsys, entry.Name(), infos); err != nil {
			return nil, err
		}
	}
	if _, ok := cat.strings[DefaultLocale]; !ok {
		return nil, errors.New("i18n: missing base English catalog (en.xlf)")
	}
	cat.order = sortLocales(infos)
	return cat, nil
}

func (c *Catalog) loadFile(fsys fs.FS, name string, infos map[string]LocaleInfo) error {
	data, err := fs.ReadFile(fsys, name)
	if err != nil {
		return fmt.Errorf("i18n read %s: %w", name, err)
	}
	doc, err := ParseXLIFF(data)
	if err != nil {
		return fmt.Errorf("i18n parse %s: %w", name, err)
	}
	code := localeCode(name, doc)
	if code == "" {
		return fmt.Errorf("i18n %s: empty locale code", name)
	}
	if _, exists := c.strings[code]; exists {
		return fmt.Errorf("i18n duplicate locale %q", code)
	}
	vals := make(map[string]string, len(doc.Units))
	for _, u := range doc.Units {
		if code == DefaultLocale {
			vals[u.ID] = u.Source
		} else if u.Target != "" {
			vals[u.ID] = u.Target
		}
	}
	c.strings[code] = vals
	c.docs[code] = doc
	infos[code] = localeInfoFor(code, doc)
	return nil
}

func localeCode(filename string, doc *Document) string {
	base := strings.TrimSuffix(path.Base(filename), ".xlf")
	code := strings.ToLower(strings.TrimSpace(doc.TrgLang))
	if code == "" {
		code = strings.ToLower(strings.TrimSpace(doc.SrcLang))
	}
	if code == "" {
		code = strings.ToLower(strings.TrimSpace(base))
	}
	return code
}

func localeInfoFor(code string, doc *Document) LocaleInfo {
	name := doc.LocaleName
	native := doc.NativeName
	if known, ok := knownLocaleNames[code]; ok {
		if name == "" {
			name = known[0]
		}
		if native == "" {
			native = known[1]
		}
	}
	if name == "" {
		name = strings.ToUpper(code)
	}
	if native == "" {
		native = name
	}
	return LocaleInfo{Code: code, Name: name, NativeName: native}
}

func sortLocales(infos map[string]LocaleInfo) []LocaleInfo {
	out := make([]LocaleInfo, 0, len(infos))
	for _, info := range infos {
		out = append(out, info)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Code == DefaultLocale {
			return true
		}
		if out[j].Code == DefaultLocale {
			return false
		}
		return out[i].Code < out[j].Code
	})
	return out
}

// Locales returns a copy of the supported locales, with English first.
func (c *Catalog) Locales() []LocaleInfo {
	out := make([]LocaleInfo, len(c.order))
	copy(out, c.order)
	return out
}

// HasLocale reports whether code matches a loaded locale directly or via its primary language subtag.
func (c *Catalog) HasLocale(code string) bool {
	_, ok := c.match(code)
	return ok
}

// Normalize maps a BCP-47 tag (for example "de-DE") to a supported locale code, falling back to "en".
func (c *Catalog) Normalize(code string) string {
	if matched, ok := c.match(code); ok {
		return matched
	}
	return DefaultLocale
}

func (c *Catalog) match(raw string) (string, bool) {
	clean := strings.ToLower(strings.TrimSpace(strings.ReplaceAll(raw, "_", "-")))
	if clean == "" {
		return "", false
	}
	if _, ok := c.strings[clean]; ok {
		return clean, true
	}
	if primary, _, ok := strings.Cut(clean, "-"); ok {
		if _, exists := c.strings[primary]; exists {
			return primary, true
		}
	}
	return "", false
}

// Resolve returns the active locale code and a fresh string map with automatic English fallback for missing keys.
// Requesting PseudoLocale ("qps") returns wrapped English strings for automated UI wiring audits.
func (c *Catalog) Resolve(code string) (string, map[string]string) {
	if strings.EqualFold(strings.TrimSpace(code), PseudoLocale) {
		out := make(map[string]string, len(c.strings[DefaultLocale]))
		for k, v := range c.strings[DefaultLocale] {
			out[k] = PseudoLocalize(v)
		}
		return PseudoLocale, out
	}
	active := c.Normalize(code)
	out := make(map[string]string, len(c.strings[DefaultLocale]))
	maps.Copy(out, c.strings[DefaultLocale])
	if active != DefaultLocale {
		for k, v := range c.strings[active] {
			if v != "" {
				out[k] = v
			}
		}
	}
	return active, out
}

// PseudoLocalize wraps text in mathematical white square brackets while leaving {placeholder} tokens intact.
func PseudoLocalize(s string) string {
	if s == "" {
		return ""
	}
	return "\u27e6" + s + "\u27e7"
}

type langPreference struct {
	tag string
	q   float64
	idx int
}

// MatchAcceptLanguage parses an HTTP Accept-Language header (with RFC 9110 q-weights) and returns the best
// supported locale code.
func (c *Catalog) MatchAcceptLanguage(header string) (string, bool) {
	prefs := parseAcceptLanguage(header)
	for _, pref := range prefs {
		if pref.tag == "*" {
			continue
		}
		if matched, ok := c.match(pref.tag); ok {
			return matched, true
		}
	}
	return "", false
}

func parseAcceptLanguage(header string) []langPreference {
	if strings.TrimSpace(header) == "" {
		return nil
	}
	parts := strings.Split(header, ",")
	prefs := make([]langPreference, 0, len(parts))
	for idx, raw := range parts {
		pref, ok := parseLangEntry(raw, idx)
		if ok {
			prefs = append(prefs, pref)
		}
	}
	sort.SliceStable(prefs, func(i, j int) bool {
		return prefs[i].q > prefs[j].q
	})
	return prefs
}

func parseLangEntry(raw string, idx int) (langPreference, bool) {
	segs := strings.Split(strings.TrimSpace(raw), ";")
	tag := strings.TrimSpace(segs[0])
	if tag == "" {
		return langPreference{}, false
	}
	q := 1.0
	for _, param := range segs[1:] {
		k, v, ok := strings.Cut(strings.TrimSpace(param), "=")
		if !ok || !strings.EqualFold(strings.TrimSpace(k), "q") {
			continue
		}
		parsed, err := strconv.ParseFloat(strings.TrimSpace(v), 64)
		if err != nil || parsed < 0 || parsed > 1 {
			return langPreference{}, false
		}
		q = parsed
	}
	if q <= 0 {
		return langPreference{}, false
	}
	return langPreference{tag: tag, q: q, idx: idx}, true
}

// MatchEnvLocale checks POSIX locale environment variables (LC_ALL, LC_MESSAGES, LANG) in standard priority
// order and returns the first supported locale code.
func (c *Catalog) MatchEnvLocale(getenv func(string) string) (string, bool) {
	if getenv == nil {
		return "", false
	}
	for _, key := range []string{"LC_ALL", "LC_MESSAGES", "LANG"} {
		raw := strings.TrimSpace(getenv(key))
		if raw == "" {
			continue
		}
		base, _, _ := strings.Cut(raw, "@")
		base, _, _ = strings.Cut(base, ".")
		lower := strings.ToLower(strings.TrimSpace(base))
		if lower == "" || lower == "c" || lower == "posix" {
			continue
		}
		if matched, ok := c.match(lower); ok {
			return matched, true
		}
	}
	return "", false
}

// Document returns the raw parsed XLIFF document for a locale, or nil when absent.
func (c *Catalog) Document(code string) *Document {
	matched, ok := c.match(code)
	if !ok {
		return nil
	}
	return c.docs[matched]
}
