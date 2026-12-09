// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package i18n

import (
	"slices"
	"testing"
	"testing/fstest"
)

func TestEmbeddedCatalogParityAndIntegrity(t *testing.T) {
	cat, err := Default()
	if err != nil {
		t.Fatalf("Default() failed: %v", err)
	}
	locs := cat.Locales()
	if len(locs) < 2 {
		t.Fatalf("expected at least 2 locales (en, de), got %d", len(locs))
	}
	if locs[0].Code != "en" {
		t.Fatalf("expected en first, got %q", locs[0].Code)
	}
	if !cat.HasLocale("de") || !cat.HasLocale("de-DE") {
		t.Fatal("expected German locale to be available")
	}

	enDoc := cat.Document("en")
	if enDoc == nil || len(enDoc.Units) == 0 {
		t.Fatal("en.xlf has no units")
	}
	enUnits := make(map[string]Unit, len(enDoc.Units))
	for _, u := range enDoc.Units {
		if u.Context == "" {
			t.Errorf("en.xlf unit %q missing <note category=\"context\">", u.ID)
		}
		if u.Source == "" {
			t.Errorf("en.xlf unit %q has empty <source>", u.ID)
		}
		enUnits[u.ID] = u
	}

	for _, loc := range locs {
		if loc.Code == DefaultLocale {
			continue
		}
		if loc.Name == "" || loc.NativeName == "" {
			t.Errorf("locale %q missing name or nativeName: %+v", loc.Code, loc)
		}
		verifyTargetCatalog(t, loc.Code, cat.Document(loc.Code), enUnits)
	}
}

func verifyTargetCatalog(t *testing.T, code string, doc *Document, enUnits map[string]Unit) {
	t.Helper()
	if doc == nil {
		t.Fatalf("%s.xlf missing", code)
	}
	if doc.SrcLang != "en" || doc.TrgLang != code {
		t.Errorf("%s.xlf srcLang=%q trgLang=%q, want en/%s", code, doc.SrcLang, doc.TrgLang, code)
	}
	seen := make(map[string]bool, len(doc.Units))
	for _, u := range doc.Units {
		seen[u.ID] = true
		if u.Context == "" {
			t.Errorf("%s.xlf unit %q missing <note category=\"context\">", code, u.ID)
		}
		enUnit, ok := enUnits[u.ID]
		if !ok {
			t.Errorf("%s.xlf has extra unit %q not in en.xlf", code, u.ID)
			continue
		}
		if u.Source != enUnit.Source {
			t.Errorf("%s.xlf unit %q source mismatch: got %q, want %q", code, u.ID, u.Source, enUnit.Source)
		}
		if u.Target == "" {
			t.Errorf("%s.xlf unit %q has empty <target>", code, u.ID)
		}
		srcPH := Placeholders(enUnit.Source)
		trgPH := Placeholders(u.Target)
		if !slices.Equal(srcPH, trgPH) {
			t.Errorf("%s.xlf unit %q placeholder mismatch: source=%v target=%v", code, u.ID, srcPH, trgPH)
		}
	}
	for id := range enUnits {
		if !seen[id] {
			t.Errorf("%s.xlf missing unit %q from en.xlf", code, id)
		}
	}
}

func TestGermanIdiomaticTerminology(t *testing.T) {
	cat, err := Default()
	if err != nil {
		t.Fatal(err)
	}
	active, de := cat.Resolve("de-AT")
	if active != "de" {
		t.Fatalf("Resolve(de-AT) active=%q, want de", active)
	}
	checks := map[string]string{
		"nav.settings":                 "Einstellungen",
		"notes.version_history_aria":   "Versionsverlauf",
		"notes.restore_version":        "Diese Version wiederherstellen",
		"docs.reorganize":              "Neu ordnen",
		"nav.knowledge":                "Wissen",
		"nav.scheduled":                "Geplant",
		"nav.new_chat":                 "Neuer Chat",
		"nav.search":                   "Suchen",
		"settings.cat_appearance":      "Erscheinungsbild",
		"settings.theme_system":        "System",
		"settings.theme_light":         "Hell",
		"settings.theme_dark":          "Dunkel",
		"settings.sign_out_all":        "Alle Ger\u00e4te abmelden",
		"onboarding.continue":          "Weiter",
		"nav.todos":                    "Aufgaben",
		"todos.today":                  "Heute",
		"todos.upcoming":               "Demn\u00e4chst",
		"todos.all_open":               "Alle offenen",
		"todos.completed":              "Erledigt",
		"todos.plan_my_day":            "Meinen Tag planen",
		"docs.ver_history":             "Versionsverlauf",
		"docs.replace_file":            "Datei ersetzen",
		"docs.ver_restore":             "Diese Version wiederherstellen",
		"docs.viewer_page_of":          "Seite {page} von {total}",
		"backup.heading":               "Backup & Wiederherstellung",
		"backup.download_btn":          "Backup herunterladen",
		"backup.verify_restore_btn":    "Pr\u00fcfen & wiederherstellen\u2026",
		"backup.sched_daily":           "T\u00e4glich",
		"backup.sched_weekly":          "W\u00f6chentlich",
		"backup.restore_workspace_btn": "Arbeitsbereich wiederherstellen",
	}
	for k, want := range checks {
		if got := de[k]; got != want {
			t.Errorf("de[%q] = %q, want %q", k, got, want)
		}
	}
}

func TestFallbackAndInvalidXML(t *testing.T) {
	mem := fstest.MapFS{
		"en.xlf": {Data: []byte(`<?xml version="1.0" encoding="UTF-8"?>
<xliff version="2.0" xmlns="urn:oasis:names:tc:xliff:document:2.0" srcLang="en">
  <file id="test">
    <unit id="a"><notes><note category="context">first</note></notes><segment><source>Alpha</source></segment></unit>
    <unit id="b"><notes><note category="context">second</note></notes><segment><source>Beta</source></segment></unit>
  </file>
</xliff>`)},
		"de.xlf": {Data: []byte(`<?xml version="1.0" encoding="UTF-8"?>
<xliff version="2.0" xmlns="urn:oasis:names:tc:xliff:document:2.0" srcLang="en" trgLang="de">
  <file id="test">
    <notes>
      <note category="locale-name">German</note>
      <note category="locale-native-name">Deutsch</note>
    </notes>
    <unit id="a"><notes><note category="context">first</note></notes><segment><source>Alpha</source><target>Eins</target></segment></unit>
  </file>
</xliff>`)},
	}
	cat, err := Load(mem)
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	active, m := cat.Resolve("de")
	if active != "de" || m["a"] != "Eins" || m["b"] != "Beta" {
		t.Fatalf("unexpected fallback resolution: active=%q a=%q b=%q", active, m["a"], m["b"])
	}
	fbActive, fb := cat.Resolve("zz")
	if fbActive != "en" || fb["a"] != "Alpha" {
		t.Fatalf("unexpected unknown locale fallback: active=%q a=%q", fbActive, fb["a"])
	}
	if _, err := ParseXLIFF([]byte(`<xliff version="1.2" srcLang="en"></xliff>`)); err == nil {
		t.Fatal("expected error for non-2.0 XLIFF namespace/version")
	}
}

func TestPseudoLocaleAndDetection(t *testing.T) {
	cat, err := Default()
	if err != nil {
		t.Fatal(err)
	}
	if cat.HasLocale(PseudoLocale) {
		t.Fatal("pseudo-locale qps must never be accepted as a persistable locale")
	}
	for _, loc := range cat.Locales() {
		if loc.Code == PseudoLocale {
			t.Fatal("pseudo-locale qps must never appear in user-facing Locales()")
		}
	}
	active, qps := cat.Resolve(PseudoLocale)
	if active != PseudoLocale {
		t.Fatalf("Resolve(qps) active=%q, want %q", active, PseudoLocale)
	}
	wantPage := "\u27e6Page {page} of {total}\u27e7"
	if got := qps["docs.viewer_page_of"]; got != wantPage {
		t.Fatalf("qps[docs.viewer_page_of] = %q, want %q", got, wantPage)
	}
	assertAcceptLanguageCases(t, cat)
	assertEnvLocaleCases(t, cat)
}

func assertAcceptLanguageCases(t *testing.T, cat *Catalog) {
	t.Helper()
	cases := []struct {
		header string
		want   string
		ok     bool
	}{
		{"de-DE,de;q=0.9,en-US;q=0.8", "de", true},
		{"fr-FR,en-GB;q=0.5,de-AT;q=0.8", "de", true},
		{"de-CH;q=0.9,en;q=0.4", "de", true},
		{"de;q=0,en-US;q=0.5", "en", true},
		{"fr-FR,ja;q=0.9,*;q=0.5", "", false},
		{"", "", false},
	}
	for _, tc := range cases {
		got, ok := cat.MatchAcceptLanguage(tc.header)
		if got != tc.want || ok != tc.ok {
			t.Errorf("MatchAcceptLanguage(%q) = (%q, %v), want (%q, %v)", tc.header, got, ok, tc.want, tc.ok)
		}
	}
}

func assertEnvLocaleCases(t *testing.T, cat *Catalog) {
	t.Helper()
	mkEnv := func(m map[string]string) func(string) string {
		return func(k string) string { return m[k] }
	}
	if got, ok := cat.MatchEnvLocale(mkEnv(map[string]string{"LANG": "de_DE.UTF-8"})); !ok || got != "de" {
		t.Errorf("LANG=de_DE.UTF-8 -> (%q, %v), want (de, true)", got, ok)
	}
	if got, ok := cat.MatchEnvLocale(mkEnv(map[string]string{"LC_ALL": "de_AT.UTF-8@euro", "LANG": "en_US.UTF-8"})); !ok || got != "de" {
		t.Errorf("LC_ALL precedence -> (%q, %v), want (de, true)", got, ok)
	}
	if got, ok := cat.MatchEnvLocale(mkEnv(map[string]string{"LC_ALL": "C.UTF-8", "LANG": "fr_FR.UTF-8"})); ok || got != "" {
		t.Errorf("unsupported env -> (%q, %v), want ('', false)", got, ok)
	}
}
