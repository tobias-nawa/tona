// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package notes

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestUnicodeNFCNormalizationAndParentCollisions(t *testing.T) {
	nfd := "Cafe\u0301"
	nfc := "Caf\u00e9"
	assertNFCNameAndPath(t, nfd, nfc)

	s, err := Open(filepath.Join(t.TempDir(), "notes"))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	pg, err := s.Create("", nfd, "Espresso")
	if err != nil {
		t.Fatalf("Create NFD: %v", err)
	}
	if pg.Name != nfc || pg.Path != nfc {
		t.Fatalf("created page = (%q, %q); want NFC %q", pg.Path, pg.Name, nfc)
	}
	if _, err := s.Create("", "CAF\u00c9", "Dup"); !errors.Is(err, ErrExists) {
		t.Fatalf("expected ErrExists for NFC+case sibling, got %v", err)
	}
	if _, err := s.CreatePathAs(Actor{}, "projects/Plan", "v1"); err != nil {
		t.Fatal(err)
	}
	if _, err := s.CreatePathAs(Actor{}, "Projects/Other", "v2"); !errors.Is(err, ErrExists) {
		t.Fatalf("expected ErrExists for case-colliding parent dir, got %v", err)
	}
	if _, err := s.CreatePathAs(Actor{}, "projects/Other", "v2"); err != nil {
		t.Fatalf("expected exact-case parent to allow child, got %v", err)
	}
}

func assertNFCNameAndPath(t *testing.T, nfd, nfc string) {
	t.Helper()
	clean, err := CleanName(nfd)
	if err != nil || clean != nfc {
		t.Fatalf("CleanName(%q) = (%q, %v); want (%q, nil)", nfd, clean, err, nfc)
	}
	segs, err := ParsePath("U\u0308ber/" + nfd)
	if err != nil || len(segs) != 2 || segs[0] != "\u00dcber" || segs[1] != nfc {
		t.Fatalf("ParsePath NFD = (%v, %v); want NFC segments", segs, err)
	}
	if got := NormalizeNFC("\u1100\u1161\u11a8"); got != "\uac01" {
		t.Fatalf("NormalizeNFC(Hangul) = %q, want %q", got, "\uac01")
	}
}

func TestReadSharedTextSkipsLocalAndVirtual(t *testing.T) {
	s, err := Open(filepath.Join(t.TempDir(), "notes"))
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	if _, err := s.Create("", "Public", "- [ ] Shared task"); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Create("", "PrivateFM", "---\nscope: local\n---\n- [ ] Secret"); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Create("", "PrivateSidecar", "- [ ] Secret2"); err != nil {
		t.Fatal(err)
	}
	if _, err := s.SetScope("PrivateSidecar", ScopeLocal); err != nil {
		t.Fatal(err)
	}

	got, err := s.ReadSharedText("Public")
	if err != nil || got != "- [ ] Shared task" {
		t.Fatalf("ReadSharedText(Public) = (%q, %v)", got, err)
	}
	for _, hidden := range []string{"PrivateFM", "PrivateSidecar", "Missing"} {
		if _, err := s.ReadSharedText(hidden); !errors.Is(err, ErrNotFound) {
			t.Errorf("ReadSharedText(%q) err = %v; want ErrNotFound", hidden, err)
		}
	}
}

func assertSingleSyncPage(t *testing.T, s *Store, wantRev string, minVer int) {
	t.Helper()
	list, err := s.SyncPages()
	if err != nil || len(list) != 1 || list[0].ContentRev != wantRev || list[0].VersionCount < minVer {
		t.Fatalf("SyncPages = (%+v, %v); want rev=%q minVer=%d", list, err, wantRev, minVer)
	}
}

func TestSyncPagesIncrementalCacheAndCorruptScopesFailClosed(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "notes")
	s, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	pg, err := s.Create("", "Alpha", "v1")
	if err != nil {
		t.Fatal(err)
	}
	assertSingleSyncPage(t, s, pg.Rev, 1)
	assertSingleSyncPage(t, s, pg.Rev, 1)
	pg2, err := s.Save("Alpha", "v2 updated", pg.Rev)
	if err != nil {
		t.Fatal(err)
	}
	assertSingleSyncPage(t, s, pg2.Rev, 2)

	// Corrupt scopes.json must fail closed both on Open and on runtime IsLocal.
	if err := os.WriteFile(filepath.Join(dir, scopesFile), []byte("{corrupt"), 0o600); err != nil {
		t.Fatal(err)
	}
	if !s.IsLocal("Alpha") {
		t.Fatal("expected IsLocal to fail closed when scopes.json becomes corrupt")
	}
	if _, err := Open(dir); err == nil {
		t.Fatal("expected Open to fail closed on corrupt scopes.json")
	}
}

func TestMultiProcessJournalAndScopesReloadOnChange(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "notes")
	appStore, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer appStore.Close()
	agentStore, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer agentStore.Close()

	if _, err := appStore.Create("", "FromApp", "one"); err != nil {
		t.Fatal(err)
	}
	if _, err := agentStore.Create("", "FromAgent", "two"); err != nil {
		t.Fatal(err)
	}
	if got := appStore.Journal(); len(got) != 2 {
		t.Fatalf("expected both journal entries preserved across processes, got %d: %+v", len(got), got)
	}

	if _, err := appStore.SetScope("FromApp", ScopeLocal); err != nil {
		t.Fatal(err)
	}
	if !agentStore.IsLocal("FromApp") {
		t.Fatal("expected second process to reload updated scopes.json")
	}
}
