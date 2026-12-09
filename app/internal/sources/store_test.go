// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sources

import (
	"bytes"
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

type fakeIndex struct{ put, purged []string }

func (f *fakeIndex) Put(id, _, _ string) error { f.put = append(f.put, id); return nil }
func (f *fakeIndex) Purge(id string) error     { f.purged = append(f.purged, id); return nil }

func open(t *testing.T) (*Store, string) {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "sources")
	s, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	return s, dir
}

func add(t *testing.T, s *Store, name, text string) Source {
	t.Helper()
	src, err := s.Add(name, Uploaded, "Uploaded from this PC", strings.NewReader(text))
	if err != nil {
		t.Fatal(err)
	}
	return src
}

func TestAddListAndTextVersion(t *testing.T) {
	s, dir := open(t)
	md := add(t, s, "Interview 03.md", "Bank matching takes three days.")
	pdf := add(t, s, "Offer.pdf", "%PDF-1.7 binary")
	if !md.HasText || pdf.HasText {
		t.Errorf("text versions: md %v pdf %v", md.HasText, pdf.HasText)
	}
	if got, err := s.Text(md.ID); err != nil || got != "Bank matching takes three days." {
		t.Errorf("text: %q %v", got, err)
	}
	if _, err := s.Text(pdf.ID); !errors.Is(err, ErrNotFound) {
		t.Errorf("a PDF has no text version yet: %v", err)
	}
	f, src, err := s.Original(pdf.ID)
	if err != nil {
		t.Fatal(err)
	}
	b := new(bytes.Buffer)
	_, _ = b.ReadFrom(f)
	f.Close()
	if b.String() != "%PDF-1.7 binary" || src.Size != 15 {
		t.Errorf("original: %q %+v", b.String(), src)
	}
	info, err := os.Stat(filepath.Join(dir, md.ID, "original"))
	if err != nil {
		t.Fatal(err)
	}
	if runtime.GOOS != "windows" && info.Mode().Perm() != 0o600 {
		t.Errorf("mode %v", info.Mode())
	}
	if all, _ := s.List(Filter{}); len(all) != 2 {
		t.Errorf("list: %+v", all)
	}
}

func TestSearchAndFilter(t *testing.T) {
	s, _ := open(t)
	add(t, s, "Notes.txt", "The ERP guide matches payments by reference.")
	add(t, s, "Other.md", "Nothing here.")
	if _, err := s.Add("Page.md", Fetched, "docs.example.com", strings.NewReader("x")); err != nil {
		t.Fatal(err)
	}
	for q, want := range map[string]int{"erp": 1, "OTHER": 1, "example.com": 1, "zzz": 0, "": 3} {
		if got, _ := s.List(Filter{Query: q}); len(got) != want {
			t.Errorf("query %q: %d, want %d", q, len(got), want)
		}
	}
	if got, _ := s.List(Filter{Kind: Fetched}); len(got) != 1 {
		t.Errorf("fetched: %+v", got)
	}
	if got, _ := s.List(Filter{Kind: Uploaded}); len(got) != 2 {
		t.Errorf("uploaded: %+v", got)
	}
}

func TestNamesAndLimits(t *testing.T) {
	s, dir := open(t)
	cases := map[string]string{"../../etc/passwd": "passwd", `C:\x\y.txt`: "y.txt", "a\x00b\nc.md": "abc.md", "  spaced.md ": "spaced.md"}
	for in, want := range cases {
		if got, err := CleanName(in); err != nil || got != want {
			t.Errorf("CleanName(%q) = %q, %v; want %q", in, got, err, want)
		}
	}
	for _, bad := range []string{"", "..", ".", "/", "\x00"} {
		if _, err := CleanName(bad); !errors.Is(err, ErrInvalid) {
			t.Errorf("CleanName(%q): %v", bad, err)
		}
	}
	src := add(t, s, "../../escape.md", "x")
	if src.Name != "escape.md" {
		t.Errorf("name %q", src.Name)
	}
	entries, _ := os.ReadDir(filepath.Dir(dir))
	if len(entries) != 1 {
		t.Errorf("something outside the sources folder: %v", entries)
	}
	if _, err := s.Add("big.bin", Uploaded, "", zeroReader{n: MaxFileBytes + 1}); !errors.Is(err, ErrTooLarge) {
		t.Errorf("too large: %v", err)
	}
	if all, _ := s.List(Filter{}); len(all) != 1 {
		t.Errorf("a refused upload left a source: %+v", all)
	}
	for _, e := range mustDirs(t, dir) {
		if e != src.ID {
			t.Errorf("a refused upload left a folder: %s", e)
		}
	}
}

type zeroReader struct{ n int }

func (z zeroReader) Read(p []byte) (int, error) { return min(len(p), z.n), nil }

func mustDirs(t *testing.T, dir string) []string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, e := range entries {
		if e.IsDir() {
			out = append(out, e.Name())
		}
	}
	return out
}

func TestTextVersionOnlyForValidText(t *testing.T) {
	s, _ := open(t)
	if add(t, s, "bin.txt", "a\x00b").HasText {
		t.Error("binary file with NUL byte got a text version")
	}
	latin := add(t, s, "latin.txt", "caf\xe9")
	if !latin.HasText {
		t.Fatal("Windows-1252 / Latin-1 text has no text version")
	}
	got, err := s.Text(latin.ID)
	if err != nil || got != "café" {
		t.Errorf("latin.txt decoded to %q (%v), want %q", got, err, "café")
	}
	if !add(t, s, "ok.MD", "caf\u00e9").HasText {
		t.Error("UTF-8 Markdown has no text version")
	}
	if add(t, s, "bundle.zip", "PK\x03\x04not-extracted").HasText {
		t.Error("archive got a text version instead of staying read-only")
	}
	mk := add(t, s, "Makefile", "all:\n\techo hello\n")
	if !mk.HasText {
		t.Error("Makefile did not get a text version via text sniffing")
	}
}

func TestIDsAreNotPaths(t *testing.T) {
	s, _ := open(t)
	for _, id := range []string{"", "..", "../x", "a/b", strings.Repeat("g", 32), strings.Repeat("a", 31)} {
		if _, err := s.Get(id); !errors.Is(err, ErrNotFound) {
			t.Errorf("Get(%q): %v", id, err)
		}
		if err := s.Delete(id); !errors.Is(err, ErrNotFound) {
			t.Errorf("Delete(%q): %v", id, err)
		}
	}
}

// The purge test of #103: after a delete nothing of the source is left on disk, and the index was told.
func TestDeletePurgesEverything(t *testing.T) {
	s, dir := open(t)
	idx := &fakeIndex{}
	s.Index = idx
	marker := "UNIQUE-MARKER-9f3a"
	src := add(t, s, "secret.md", marker+" text")
	keep := add(t, s, "other.md", "stay")
	if len(idx.put) != 2 {
		t.Fatalf("index put: %v", idx.put)
	}
	if err := s.RecordUse(src.ID, Use{Kind: "chat", Ref: "abc", Title: "Offer"}); err != nil {
		t.Fatal(err)
	}
	if err := s.Delete(src.ID); err != nil {
		t.Fatal(err)
	}
	if len(idx.purged) != 1 || idx.purged[0] != src.ID {
		t.Errorf("index purge: %v", idx.purged)
	}
	if _, err := s.Get(src.ID); !errors.Is(err, ErrNotFound) {
		t.Errorf("still there: %v", err)
	}
	_ = filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if strings.Contains(p, src.ID) {
			t.Errorf("left on disk: %s", p)
		}
		if !d.IsDir() {
			if b, _ := os.ReadFile(p); bytes.Contains(b, []byte(marker)) || bytes.Contains(b, []byte("secret.md")) {
				t.Errorf("content left in %s", p)
			}
		}
		return nil
	})
	if _, err := s.Get(keep.ID); err != nil {
		t.Errorf("another source was hurt: %v", err)
	}
	if err := s.Delete(src.ID); !errors.Is(err, ErrNotFound) {
		t.Errorf("second delete: %v", err)
	}
}

func TestDeleteDoesNotFollowALink(t *testing.T) {
	s, dir := open(t)
	outside := t.TempDir()
	_ = os.WriteFile(filepath.Join(outside, "keep.txt"), []byte("x"), 0o600)
	id := strings.Repeat("a", 32)
	if err := os.Symlink(outside, filepath.Join(dir, id)); err != nil {
		t.Skip("no symlinks here")
	}
	if err := s.Delete(id); !errors.Is(err, ErrNotFound) {
		t.Errorf("delete of a link: %v", err)
	}
	if _, err := os.Stat(filepath.Join(outside, "keep.txt")); err != nil {
		t.Error("the delete followed the link")
	}
}

func TestInterruptedUploadIsRemovedAtOpen(t *testing.T) {
	s, dir := open(t)
	id := strings.Repeat("b", 32)
	_ = os.Mkdir(filepath.Join(dir, id), 0o700)
	_ = os.WriteFile(filepath.Join(dir, id, "original"), []byte("half"), 0o600)
	s2, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, id)); err == nil {
		t.Error("the half upload is still there")
	}
	_ = s
	_ = s2
}

func TestForgetting(t *testing.T) {
	s, _ := open(t)
	idx := &fakeIndex{}
	s.Index = idx
	now := time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)
	s.now = func() time.Time { return now.AddDate(0, 0, -100) }
	old := add(t, s, "old.md", "o")
	kept := add(t, s, "kept.md", "k")
	s.now = func() time.Time { return now.AddDate(0, 0, -85) }
	soon := add(t, s, "soon.md", "s")
	s.now = func() time.Time { return now.AddDate(0, 0, -10) }
	fresh := add(t, s, "fresh.md", "f")
	s.now = func() time.Time { return now }
	if _, err := s.SetKeep(kept.ID, true); err != nil {
		t.Fatal(err)
	}
	if n, _ := s.Sweep(); n != 0 {
		t.Errorf("the default is off, but %d were swept", n)
	}
	if st := s.Settings(); st.ForgetDays != 0 {
		t.Errorf("default: %+v", st)
	}
	if err := s.SetSettings(Settings{ForgetDays: 30}); !errors.Is(err, ErrInvalid) {
		t.Errorf("30 days: %v", err)
	}
	if err := s.SetSettings(Settings{ForgetDays: ForgetDays}); err != nil {
		t.Fatal(err)
	}
	checkForgetting(t, s, idx, [4]Source{old, kept, soon, fresh})
	// A use restarts the clock.
	if err := s.RecordUse(soon.ID, Use{Kind: "note", Ref: "Keller GmbH", Title: "Keller GmbH"}); err != nil {
		t.Fatal(err)
	}
	if got, _ := s.Get(soon.ID); s.ForgottenSoon(got) || len(got.UsedIn) != 1 {
		t.Errorf("after a use: %+v", got)
	}
	if err := s.RecordUse(soon.ID, Use{Kind: "note", Ref: "Keller GmbH"}); err != nil {
		t.Fatal(err)
	}
	if got, _ := s.Get(soon.ID); len(got.UsedIn) != 1 {
		t.Error("the same use was listed twice")
	}
}

func checkForgetting(t *testing.T, s *Store, idx *fakeIndex, srcs [4]Source) {
	t.Helper()
	old, kept, soon, fresh := srcs[0], srcs[1], srcs[2], srcs[3]
	for src, want := range map[string]bool{old.ID: true, kept.ID: false, soon.ID: true, fresh.ID: false} {
		got, _ := s.Get(src)
		if s.ForgottenSoon(got) != want {
			t.Errorf("%s forgotten soon = %v, want %v", got.Name, !want, want)
		}
	}
	if n, err := s.Sweep(); err != nil || n != 1 {
		t.Fatalf("sweep: %d %v", n, err)
	}
	if _, err := s.Get(old.ID); !errors.Is(err, ErrNotFound) {
		t.Error("the old source was not forgotten")
	}
	for _, id := range []string{kept.ID, soon.ID, fresh.ID} {
		if _, err := s.Get(id); err != nil {
			t.Errorf("%s was swept: %v", id, err)
		}
	}
	if len(idx.purged) != 1 {
		t.Errorf("index purge: %v", idx.purged)
	}
}

func TestLimitOfSources(t *testing.T) {
	s, _ := open(t)
	s.max = 5
	for i := 0; i < 5; i++ {
		if _, err := s.Add("a.md", Uploaded, "", strings.NewReader("")); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := s.Add("a.md", Uploaded, "", strings.NewReader("")); !errors.Is(err, ErrFull) {
		t.Errorf("one too many: %v", err)
	}
}

type blockingReader struct {
	started chan struct{}
	release chan struct{}
	done    bool
}

func (b *blockingReader) Read(p []byte) (int, error) {
	if b.done {
		return 0, io.EOF
	}
	select {
	case <-b.started:
	default:
		close(b.started)
	}
	<-b.release
	b.done = true
	return copy(p, "delayed upload body"), nil
}

func TestAddDoesNotBlockConcurrentReadsAndUsesMetaCache(t *testing.T) {
	s, dir := open(t)
	existing := add(t, s, "existing.md", "cached metadata")
	// Remove meta.json on disk to verify List/Get serve from the in-memory metadata cache.
	if err := os.Remove(filepath.Join(dir, existing.ID, "meta.json")); err != nil {
		t.Fatal(err)
	}
	if list, err := s.List(Filter{}); err != nil || len(list) != 1 || list[0].ID != existing.ID {
		t.Fatalf("cached List failed: %+v err=%v", list, err)
	}

	br := &blockingReader{started: make(chan struct{}), release: make(chan struct{})}
	done := make(chan error, 1)
	go func() {
		_, err := s.Add("slow.md", Uploaded, "Uploaded from this PC", br)
		done <- err
	}()
	<-br.started

	readOK := make(chan struct{})
	go func() {
		if _, err := s.Get(existing.ID); err == nil {
			close(readOK)
		}
	}()
	select {
	case <-readOK:
	case <-time.After(2 * time.Second):
		close(br.release)
		t.Fatal("Get blocked while Add was reading upload body")
	}
	close(br.release)
	if err := <-done; err != nil {
		t.Fatalf("slow Add failed: %v", err)
	}
}
