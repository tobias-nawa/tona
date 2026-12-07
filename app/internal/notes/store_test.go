// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

func open(t *testing.T) (*Store, string) {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "notes")
	s, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	tick := time.Date(2026, 11, 30, 10, 0, 0, 0, time.UTC)
	s.now = func() time.Time { tick = tick.Add(time.Second); return tick }
	return s, dir
}

// must returns v or fails the test with a panic, which keeps the call sites short.
func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}

func read(t *testing.T, dir, rel string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(dir, filepath.FromSlash(rel)))
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func paths(nodes []Node) []string {
	var out []string
	for _, n := range nodes {
		out = append(out, n.Path)
		out = append(out, paths(n.Children)...)
	}
	return out
}

func treeOf(t *testing.T, s *Store) string {
	t.Helper()
	return strings.Join(paths(s.mustTree()), ",")
}

func (s *Store) mustTree() []Node { n, _ := s.Tree(); return n }

func TestCreateSaveAndFiles(t *testing.T) {
	s, dir := open(t)
	must(s.Create("", "Home", "# Home\n"))
	must(s.Create("Home", "Plan", "plan"))
	must(s.Create("Home/Plan", "Step 1", ""))
	if got := treeOf(t, s); got != "Home,Home/Plan,Home/Plan/Step 1" {
		t.Errorf("tree: %s", got)
	}
	if read(t, dir, "Home.md") != "# Home\n" || read(t, dir, "Home/Plan/Step 1.md") != "" {
		t.Error("files are not plain Markdown at Page.md and Page/Child.md")
	}
	pg := must(s.Page("Home/Plan"))
	if _, err := s.Save("Home/Plan", "plan v2", "stale"); !errors.Is(err, ErrChanged) {
		t.Errorf("stale save: %v", err)
	}
	pg2 := must(s.Save("Home/Plan", "plan v2", pg.Rev))
	if pg2.Text != "plan v2" || pg2.Rev == pg.Rev {
		t.Errorf("save: %+v", pg2)
	}
	vs := must(s.Versions("Home/Plan"))
	if len(vs) != 2 {
		t.Fatalf("versions: %v", vs)
	}
	if txt := must(s.Version("Home/Plan", vs[1].ID)); txt != "plan" {
		t.Errorf("oldest version: %q", txt)
	}
	// Saving the same text again makes no version.
	must(s.Save("Home/Plan", "plan v2", pg2.Rev))
	if len(must(s.Versions("Home/Plan"))) != 2 {
		t.Error("an unchanged save made a version")
	}
	must(s.RestoreVersion("Home/Plan", vs[1].ID))
	if read(t, dir, "Home/Plan.md") != "plan" || len(must(s.Versions("Home/Plan"))) != 3 {
		t.Error("restore")
	}
}

func TestModesAndHiddenFolder(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("modes")
	}
	s, dir := open(t)
	must(s.Create("", "A", "x"))
	must(s.Create("A", "B", "y"))
	must(s.Delete("A/B", false))
	err := filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		info, _ := d.Info()
		want := fs.FileMode(0o600)
		if d.IsDir() {
			want = 0o700
		}
		if info.Mode().Perm() != want {
			t.Errorf("%s has mode %v, want %v", p, info.Mode().Perm(), want)
		}
		if strings.Contains(d.Name(), ".tmp-") {
			t.Errorf("temp file left: %s", p)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := treeOf(t, s); got != "A" {
		t.Errorf("the hidden folder shows in the tree: %s", got)
	}
	for _, p := range []string{".tona-history", "A/.tona-history", ".tona-history/trash"} {
		if _, err := s.Page(p); err == nil {
			t.Errorf("Page(%q) reached the hidden folder", p)
		}
		if _, err := s.Create(p, "x", ""); err == nil {
			t.Errorf("Create below %q", p)
		}
	}
}

func TestNameRules(t *testing.T) {
	s, _ := open(t)
	must(s.Create("", "Notes", ""))
	for _, name := range []string{"notes", "NOTES"} {
		if _, err := s.Create("", name, ""); !errors.Is(err, ErrExists) {
			t.Errorf("%s: %v", name, err)
		}
	}
	for _, name := range []string{"..", "a/b", "CON", ""} {
		if _, err := s.Create("", name, ""); !errors.Is(err, ErrInvalid) {
			t.Errorf("%q: %v", name, err)
		}
	}
	if _, err := s.Create("Missing", "x", ""); !errors.Is(err, ErrNotFound) {
		t.Errorf("missing parent: %v", err)
	}
	if _, err := s.Create("", "Big", strings.Repeat("x", MaxNoteBytes+1)); !errors.Is(err, ErrTooLarge) {
		t.Errorf("big: %v", err)
	}
	if _, err := s.Create("", "Bad", "a\x00"); !errors.Is(err, ErrInvalid) {
		t.Errorf("NUL: %v", err)
	}
	deep := ""
	for i := 0; i < MaxDepth; i++ {
		pg, err := s.Create(deep, "d", "")
		if err != nil {
			t.Fatalf("level %d: %v", i, err)
		}
		deep = pg.Path
	}
	if _, err := s.Create(deep, "d", ""); !errors.Is(err, ErrInvalid) {
		t.Errorf("too deep: %v", err)
	}
}

func TestBacklinksAndRenameRewritesLinks(t *testing.T) {
	s, dir := open(t)
	must(s.Create("", "Home", "[plan](Home/Plan.md) [ext](https://example.org/Plan.md)"))
	must(s.Create("Home", "Plan", "[home](../Home.md#top) [sib](Other.md) [kid](Plan/Step.md)"))
	must(s.Create("Home", "Other", "[plan](Plan.md \"t\") `[x](Plan.md)`"))
	must(s.Create("Home/Plan", "Step", "[up](../Plan.md) [far](../Other.md)"))
	if bl := must(s.Page("Home/Plan")).Backlinks; len(bl) != 3 {
		t.Errorf("backlinks: %v", bl)
	}
	to := must(s.Rename("Home/Plan", "Big plan"))
	if to != "Home/Big plan" {
		t.Fatal(to)
	}
	if got := read(t, dir, "Home.md"); got != "[plan](Home/Big%20plan.md) [ext](https://example.org/Plan.md)" {
		t.Errorf("Home: %q", got)
	}
	if got := read(t, dir, "Home/Other.md"); got != "[plan](Big%20plan.md \"t\") `[x](Plan.md)`" {
		t.Errorf("Other: %q", got)
	}
	if got := read(t, dir, "Home/Big plan.md"); got != "[home](../Home.md#top) [sib](Other.md) [kid](Big%20plan/Step.md)" {
		t.Errorf("moved page: %q", got)
	}
	if got := read(t, dir, "Home/Big plan/Step.md"); got != "[up](../Big%20plan.md) [far](../Other.md)" {
		t.Errorf("child: %q", got)
	}
	// Versions moved along, and the rewrite is a version of its own.
	if len(must(s.Versions("Home/Big plan"))) < 2 || len(must(s.Versions("Home/Big plan/Step"))) < 2 {
		t.Error("versions did not follow the rename")
	}
	if bl := must(s.Page("Home/Big plan")).Backlinks; len(bl) != 3 {
		t.Errorf("backlinks after rename: %v", bl)
	}
}

func TestMoveRewritesLinksIntoAndOutOfThePage(t *testing.T) {
	s, dir := open(t)
	must(s.Create("", "A", "[b](A/B.md)"))
	must(s.Create("A", "B", "[a](../A.md) [c](../C.md)"))
	must(s.Create("", "C", "[b](A/B.md)"))
	must(s.Create("", "D", ""))
	if _, err := s.Move("A", "A/B"); !errors.Is(err, ErrInvalid) {
		t.Errorf("into itself: %v", err)
	}
	if _, err := s.Move("A", "D"); err != nil {
		t.Fatal(err)
	}
	if got := read(t, dir, "D/A/B.md"); got != "[a](../A.md) [c](../../C.md)" {
		t.Errorf("B: %q", got)
	}
	if got := read(t, dir, "D/A.md"); got != "[b](A/B.md)" {
		t.Errorf("A: %q", got)
	}
	if got := read(t, dir, "C.md"); got != "[b](D/A/B.md)" {
		t.Errorf("C: %q", got)
	}
	if _, err := s.Move("D/A", ""); err != nil {
		t.Fatal(err)
	}
	if got := read(t, dir, "C.md"); got != "[b](A/B.md)" {
		t.Errorf("C back: %q", got)
	}
	if _, err := s.Move("A", "C"); err != nil {
		t.Fatal(err)
	}
	must(s.Create("", "A", ""))
	if _, err := s.Move("C/A", ""); !errors.Is(err, ErrExists) {
		t.Errorf("name taken: %v", err)
	}
}

func TestRenameCaseOnlyAndSameName(t *testing.T) {
	s, _ := open(t)
	must(s.Create("", "note", ""))
	if _, err := s.Rename("note", "note"); err == nil {
		t.Error("rename to the same name")
	}
	if _, err := s.Rename("note", "Note"); err != nil {
		t.Errorf("case-only rename: %v", err)
	}
	if got := treeOf(t, s); got != "Note" {
		t.Errorf("tree: %s", got)
	}
}

func TestDeleteConfirmationUndoAndRestore(t *testing.T) {
	s, dir := open(t)
	must(s.Create("", "A", "a"))
	must(s.Create("A", "B", "b"))
	must(s.Create("", "L", "[a](A.md)"))
	var hc *HasChildrenError
	if _, err := s.Delete("A", false); !errors.As(err, &hc) || hc.Count != 1 {
		t.Fatalf("delete with children: %v", err)
	}
	e := must(s.Delete("A", true))
	if treeOf(t, s) != "L" || e.Pages != 2 {
		t.Errorf("after delete: %s %+v", treeOf(t, s), e)
	}
	if _, err := os.Stat(filepath.Join(dir, "A.md")); err == nil {
		t.Error("file still there")
	}
	// A new page takes the name; restoring is refused, not forced.
	must(s.Create("", "A", "new"))
	if err := s.RestoreDeleted(e.ID); !errors.Is(err, ErrConflict) {
		t.Errorf("restore onto a taken name: %v", err)
	}
	must(s.Delete("A", false))
	if err := s.RestoreDeleted(e.ID); err != nil { // the name is free again
		t.Fatal(err)
	}
	if got := treeOf(t, s); got != "A,A/B,L" {
		t.Errorf("after restore: %s", got)
	}
	if _, err := s.Undo(); !errors.Is(err, ErrConflict) { // would bring the new A back onto the old one
		t.Errorf("undo onto a taken name: %v", err)
	}
	if err := s.RestoreDeleted("nope"); !errors.Is(err, ErrNotFound) {
		t.Errorf("unknown entry: %v", err)
	}
}

func TestRestoreDeletedBringsBackPagesAndVersions(t *testing.T) {
	s, dir := open(t)
	must(s.Create("", "A", "a"))
	must(s.Create("A", "B", "b"))
	pg := must(s.Page("A"))
	must(s.Save("A", "a2", pg.Rev))
	e := must(s.Delete("A", true))
	must(s.Create("", "Z", ""))
	if err := s.RestoreDeleted(e.ID); err != nil {
		t.Fatal(err)
	}
	if read(t, dir, "A.md") != "a2" || read(t, dir, "A/B.md") != "b" || len(must(s.Versions("A"))) != 2 {
		t.Error("not restored whole")
	}
	if _, err := os.Stat(filepath.Join(dir, histTrash, e.Trash)); err == nil {
		t.Error("trash folder kept")
	}
}

func TestUndoAcrossPages(t *testing.T) {
	s, dir := open(t)
	must(s.Create("", "A", "a"))
	must(s.Create("", "B", "[a](A.md)"))
	must(s.Save("A", "a2", must(s.Page("A")).Rev))
	must(s.Rename("A", "A2"))
	must(s.Move("A2", "B"))
	steps := []struct{ op, check string }{
		{"move", "A2.md"}, {"rename", "A.md"}, {"save", "A.md"}, {"create", ""}, {"create", ""},
	}
	for i, st := range steps {
		e, err := s.Undo()
		if err != nil || e.Op != st.op {
			t.Fatalf("step %d: %+v %v", i, e, err)
		}
		if st.check != "" {
			if _, err := os.Stat(filepath.Join(dir, st.check)); err != nil {
				t.Errorf("step %d: %v", i, err)
			}
		}
		if i == 1 && read(t, dir, "B.md") != "[a](A.md)" {
			t.Errorf("link not rewritten back: %q", read(t, dir, "B.md"))
		}
		if i == 2 && read(t, dir, "A.md") != "a" {
			t.Errorf("save not undone: %q", read(t, dir, "A.md"))
		}
	}
	if treeOf(t, s) != "" {
		t.Errorf("created pages not undone: %s", treeOf(t, s))
	}
	if _, err := s.Undo(); !errors.Is(err, ErrNotFound) {
		t.Errorf("nothing left: %v", err)
	}
}

func TestUndoSaveRefusedAfterOtherEdit(t *testing.T) {
	s, _ := open(t)
	must(s.Create("", "A", "a"))
	must(s.Save("A", "a2", must(s.Page("A")).Rev))
	if _, err := s.Undo(); err != nil {
		t.Fatal(err)
	}
	// An edit outside tona-app (here: through the store with an external file write) is not overwritten by undo.
	must(s.Create("", "B", "b"))
	must(s.Save("B", "b2", must(s.Page("B")).Rev))
	if err := os.WriteFile(filepath.Join(s.dir, "B.md"), []byte("edited elsewhere"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Undo(); !errors.Is(err, ErrConflict) {
		t.Errorf("undo over an outside edit: %v", err)
	}
}

func TestJournalSurvivesReopenAndIsBounded(t *testing.T) {
	s, dir := open(t)
	for i := 0; i < MaxJournal+5; i++ {
		must(s.Create("", "P"+string(rune('a'+i%26))+strings.Repeat("x", i/26), ""))
	}
	if n := len(s.Journal()); n != MaxJournal {
		t.Errorf("journal has %d entries", n)
	}
	s.Close()
	s2, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer s2.Close()
	if len(s2.Journal()) != MaxJournal {
		t.Error("journal lost on reopen")
	}
}

func TestVersionsAreBounded(t *testing.T) {
	s, _ := open(t)
	must(s.Create("", "A", "0"))
	for i := 1; i < MaxVersions+10; i++ {
		must(s.Save("A", strings.Repeat("x", i), must(s.Page("A")).Rev))
	}
	if n := len(must(s.Versions("A"))); n != MaxVersions {
		t.Errorf("%d versions", n)
	}
	if _, err := s.Version("A", "../../x"); !errors.Is(err, ErrNotFound) {
		t.Errorf("version id: %v", err)
	}
}

func TestOutsideEditShowsInBacklinks(t *testing.T) {
	s, dir := open(t)
	must(s.Create("", "A", ""))
	must(s.Create("", "B", ""))
	if len(must(s.Page("A")).Backlinks) != 0 {
		t.Fatal("backlinks")
	}
	time.Sleep(10 * time.Millisecond)
	os.WriteFile(filepath.Join(dir, "B.md"), []byte("[a](A.md) and more text"), 0o600)
	if bl := must(s.Page("A")).Backlinks; len(bl) != 1 || bl[0].Path != "B" {
		t.Errorf("backlinks: %v", bl)
	}
}

func TestLinksPreview(t *testing.T) {
	s, _ := open(t)
	must(s.Create("", "A", ""))
	li := must(s.Links("A", "[x](A.md) [y](Missing.md) [z](https://e.org) [x](A.md)"))
	if len(li) != 3 || !li[0].Exists || li[0].Path != "A" || li[1].Exists || li[1].Path != "Missing" || li[2].Path != "" {
		t.Errorf("links: %+v", li)
	}
}
