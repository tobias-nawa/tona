// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package index

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
)

func TestRankingAndSubstring(t *testing.T) {
	r := newRig(t)
	r.note("Bank", "# Bank\n\nAccount numbers and the monthly statement.\n")
	r.note("Garden", "# Garden\n\nI paid the bank for the shed. Zebrafinken sing in the morning.\n")
	r.note("Kitchen", "# Kitchen\n\n## Recipes\n\nSoup, bread and a long list of other things to cook.\n")
	hits := r.search("bank")
	if len(hits) != 2 || hits[0].Src != "Bank" {
		t.Fatalf("the page named Bank comes first: %v", srcs(hits))
	}
	if got := srcs(r.search("brafin")); !slices.Equal(got, []string{"Garden"}) {
		t.Errorf("a substring of a word finds it: %v", got)
	}
	if h := r.search("recipes"); len(h) != 1 || h[0].Loc != "Recipes" {
		t.Errorf("the locator names the heading: %+v", h)
	}
	if h := r.search("cooking soups"); len(h) == 0 || h[0].Src != "Kitchen" {
		t.Errorf("stemming finds soup/cook: %+v", h)
	}
}

func TestShortWordsAndPrefix(t *testing.T) {
	r := newRig(t)
	r.note("Alpha", "We go to the lake.\n")
	r.note("Beta", "Nothing here.\n")
	if got := srcs(r.search("go")); !slices.Equal(got, []string{"Alpha"}) {
		t.Errorf("a two-letter word: %v", got)
	}
	if got := srcs(r.search("lake go")); !slices.Equal(got, []string{"Alpha"}) {
		t.Errorf("a short word beside a long one: %v", got)
	}
	if got := srcs(r.search("noth")); !slices.Equal(got, []string{"Beta"}) {
		t.Errorf("a prefix as typed: %v", got)
	}
}

func TestQuoting(t *testing.T) {
	r := newRig(t)
	r.note("Syntax", "NEAR(a b) AND OR NOT * \"quoted\" -minus col:umn (paren) foo.bar_baz\n")
	r.note("Other", "plain words only\n")
	for _, q := range []string{"NEAR(a b)", `"`, `""`, `a"b`, "*", "AND", "OR NOT", "col:umn", "(", "-minus", "foo.bar_baz", "^x", "{a}", "title:x", `"unclosed phrase`} {
		if _, err := r.sync.Search(q, Options{}); err != nil && err != ErrInvalid {
			t.Errorf("query %q must not reach the FTS grammar: %v", q, err)
		}
	}
	if got := srcs(r.search("foo.bar_baz")); !slices.Equal(got, []string{"Syntax"}) {
		t.Errorf("an identifier with a dot: %v", got)
	}
	if got := srcs(r.search(`"words only"`)); !slices.Equal(got, []string{"Other"}) {
		t.Errorf("a quoted phrase: %v", got)
	}
	if got := r.search(`"only words"`); len(got) != 0 {
		t.Errorf("a quoted phrase keeps its word order: %v", srcs(got))
	}
	for _, q := range []string{"", "   ", `""`, strings.Repeat("x", 201)} {
		if _, err := r.sync.Search(q, Options{}); err != ErrInvalid {
			t.Errorf("query %q: %v", q, err)
		}
	}
}

func TestUpdateReplacesText(t *testing.T) {
	r := newRig(t)
	r.note("Plan", "first version with xqzvjk inside\n")
	if len(r.search("xqzvjk")) != 1 {
		t.Fatal("not found before the edit")
	}
	pg, _ := r.notes.Page("Plan")
	if _, err := r.notes.Save("Plan", "second version about lanterns\n", pg.Rev); err != nil {
		t.Fatal(err)
	}
	if got := r.search("xqzvjk"); len(got) != 0 {
		t.Errorf("old text still found: %v", got)
	}
	if got := srcs(r.search("lanterns")); !slices.Equal(got, []string{"Plan"}) {
		t.Errorf("new text: %v", got)
	}
	if n, _ := r.ix.Count(); n != 1 {
		t.Errorf("the edit left %d chunks", n)
	}
	// the background purge that every save starts: the old text is out of all files within the purge time
	deadline := time.Now().Add(5 * time.Second)
	for len(r.leftovers("xqzvjk")) > 0 {
		if time.Now().After(deadline) {
			t.Fatalf("replaced text stays in the files: %v", r.leftovers("xqzvjk"))
		}
		time.Sleep(20 * time.Millisecond)
	}
}

var secret = []string{"xqzvjk-needle", "xqz", "qzv", "zvj", "vjk"}

func TestDeleteLeavesNoBytes(t *testing.T) {
	r := newRig(t)
	r.note("Secret", "the code is xqzvjk-needle, do not share\n")
	r.note("Keep", "harmless\n")
	if len(r.search("xqzvjk-needle")) != 1 {
		t.Fatal("not found before the delete")
	}
	if _, err := r.notes.Delete("Secret", false); err != nil {
		t.Fatal(err)
	}
	if got := r.search("xqzvjk-needle"); len(got) != 0 {
		t.Fatalf("deleted note still found: %v", got)
	}
	if got := r.search("zvj"); len(got) != 0 {
		t.Fatalf("a piece of the deleted note still found: %v", got)
	}
	if left := r.leftovers(secret...); len(left) > 0 {
		t.Errorf("deleted text stays in the files: %v", left)
	}
	if len(r.search("harmless")) != 1 {
		t.Error("the other page is gone")
	}
}

func TestDeleteWhileAppWasStopped(t *testing.T) {
	r := newRig(t)
	r.note("Secret", "the code is xqzvjk-needle, do not share\n")
	r.note("Keep", "harmless\n")
	if len(r.search("xqzvjk-needle")) != 1 {
		t.Fatal("not found before the delete")
	}
	r.close()
	// the app is not running: the page disappears outside of it
	if err := os.Remove(filepath.Join(r.dir, "notes", "Secret.md")); err != nil {
		t.Fatal(err)
	}
	r.open() // the start-up pass reconciles
	if got := r.search("xqzvjk-needle"); len(got) != 0 {
		t.Fatalf("a page deleted while the app was stopped is still found: %v", got)
	}
	if left := r.leftovers(secret...); len(left) > 0 {
		t.Errorf("text deleted while the app was stopped stays in the files: %v", left)
	}
	if len(r.search("harmless")) != 1 {
		t.Error("the other page is gone")
	}
}

func TestRenameAndMove(t *testing.T) {
	r := newRig(t)
	r.note("Old", "a lantern festival\n")
	if _, err := r.notes.Rename("Old", "New"); err != nil {
		t.Fatal(err)
	}
	if got := srcs(r.search("lantern")); !slices.Equal(got, []string{"New"}) {
		t.Errorf("after the rename: %v", got)
	}
}

func TestChats(t *testing.T) {
	r := newRig(t)
	c, err := r.chats.Create("")
	if err != nil {
		t.Fatal(err)
	}
	now := c.Created
	if _, err := r.chats.Append(c.ID, chats.Message{Role: "user", Content: "How do I bake sourdough?", Time: now},
		chats.Message{Role: "assistant", Content: "Feed the starter with rye flour overnight.", Time: now}); err != nil {
		t.Fatal(err)
	}
	h := r.search("starter rye", KindChat)
	if len(h) != 1 || h[0].Src != c.ID || h[0].Loc != "assistant" {
		t.Fatalf("chat hit: %+v", h)
	}
	if len(r.search("starter", KindNote)) != 0 {
		t.Error("kind filter")
	}
	if err := r.chats.Delete(c.ID); err != nil {
		t.Fatal(err)
	}
	if got := r.search("starter"); len(got) != 0 {
		t.Errorf("deleted chat still found: %v", got)
	}
	if left := r.leftovers("sourdough", "starter"); len(left) > 0 {
		t.Errorf("deleted chat stays in the files: %v", left)
	}
}

func TestSchemaVersionRebuild(t *testing.T) {
	r := newRig(t)
	r.note("Page", "some words\n")
	path := filepath.Join(r.dir, "index.db")
	info, err := os.Stat(path)
	if err != nil || (runtime.GOOS != "windows" && info.Mode().Perm() != 0o600) {
		t.Fatalf("index file mode: %v %v", info, err)
	}
	if _, err := r.ix.db.Exec("PRAGMA user_version = 99"); err != nil {
		t.Fatal(err)
	}
	r.close()
	r.open()
	if got := srcs(r.search("words")); !slices.Equal(got, []string{"Page"}) {
		t.Errorf("rebuilt index: %v", got)
	}
	var v int
	if err := r.ix.db.QueryRow("PRAGMA user_version").Scan(&v); err != nil || v != schemaVersion {
		t.Errorf("version %d %v", v, err)
	}
}

func TestDamagedFileRebuilds(t *testing.T) {
	r := newRig(t)
	r.note("Page", "some words\n")
	r.close()
	if err := os.WriteFile(filepath.Join(r.dir, "index.db"), []byte("this is not a database at all, just text"), 0o600); err != nil {
		t.Fatal(err)
	}
	r.open()
	if got := srcs(r.search("words")); !slices.Equal(got, []string{"Page"}) {
		t.Errorf("rebuilt index: %v", got)
	}
}

func TestChunks(t *testing.T) {
	got := NoteChunks("intro\n# One\ntext one\n```\n# not a heading\n```\n## Two\ntext two\n")
	var locs []string
	for _, c := range got {
		locs = append(locs, c.Loc)
	}
	if !slices.Equal(locs, []string{"", "One", "Two"}) {
		t.Errorf("locators %q", locs)
	}
	if c := NoteChunks(""); len(c) != 1 {
		t.Errorf("an empty page has one chunk: %v", c)
	}
	long := strings.Repeat("word ", 1000)
	for _, c := range NoteChunks(long) {
		if len([]rune(c.Body)) > maxChunkRunes {
			t.Errorf("chunk of %d runes", len([]rune(c.Body)))
		}
	}
}

func TestRouter(t *testing.T) {
	for q, want := range map[string]Shape{"how do I bake bread": ShapeQuestion, "bread?": ShapeQuestion, "how": ShapeLookup,
		"parseQuery": ShapeLookup, "is_valid": ShapeLookup, "bank account": ShapeLookup} {
		if got := QueryShape(q); got != want {
			t.Errorf("%q: %v", q, got)
		}
	}
}

func TestSentenceQueryUsesThePorterArm(t *testing.T) {
	r := newRig(t)
	r.note("Garden", "We plant beans and compost the beds in spring near the old shed\n")
	defer func(m int) { maxTriTerms = m }(maxTriTerms)
	maxTriTerms = 3
	if got := srcs(r.search("where do we plant beans and compost beds near the shed")); len(got) != 1 {
		t.Errorf("a long query is answered by the porter arm: %v", got)
	}
	if got := srcs(r.search("lant bean")); len(got) != 1 {
		t.Errorf("a short query still matches parts of words: %v", got)
	}
}

func TestPurgesAreCoalesced(t *testing.T) {
	r := newRig(t)
	r.note("Plan", "version zero\n")
	for i := 1; i <= 20; i++ {
		pg, _ := r.notes.Page("Plan")
		if _, err := r.notes.Save("Plan", fmt.Sprintf("version qwvbn%d\n", i), pg.Rev); err != nil {
			t.Fatal(err)
		}
		if _, err := r.sync.Search("version", Options{}); err != nil { // each search syncs the save
			t.Fatal(err)
		}
	}
	deadline := time.Now().Add(10 * time.Second)
	for r.ix.Dirty() || r.ix.purgeRunning() {
		if time.Now().After(deadline) {
			t.Fatal("the purge never finished")
		}
		time.Sleep(20 * time.Millisecond)
	}
	if left := r.leftovers("qwvbn1", "qwvbn19"); len(left) > 0 {
		t.Errorf("old versions stay in the files: %v", left)
	}
}

func TestSnippetDoesNotRepeatTheHeading(t *testing.T) {
	r := newRig(t)
	r.note("Keller", "# Keller\n\nKeller pays through the bank.\n")
	h := r.search("keller")
	if len(h) != 1 || strings.HasPrefix(h[0].Snippet, "Keller Keller") || !strings.HasPrefix(h[0].Snippet, "Keller pays") {
		t.Errorf("snippet %q", h[0].Snippet)
	}
	r.note("Only", "# Only heading\n")
	if h := r.search("heading"); len(h) != 1 || h[0].Snippet != "Only heading" {
		t.Errorf("a body that is only the heading stays: %+v", h)
	}
}

func TestDebouncedReplaceAndImmediateRemove(t *testing.T) {
	r := newRig(t)
	// Wait for the initial startup purge to finish before measuring counts.
	deadline := time.Now().Add(3 * time.Second)
	for r.ix.Dirty() || r.ix.purgeRunning() {
		if time.Now().After(deadline) {
			t.Fatal("startup purge did not finish")
		}
		time.Sleep(10 * time.Millisecond)
	}
	r.ix.mu.Lock()
	r.ix.purgeDelay = 500 * time.Millisecond
	r.ix.mu.Unlock()

	before := r.ix.purges()
	for i := range 8 {
		if err := r.ix.Replace(Doc{
			Kind: KindNote, Src: "Draft", Ver: fmt.Sprintf("v%d", i), Title: "Draft",
			Chunks: []Chunk{{Body: fmt.Sprintf("draft revision %d", i)}},
		}); err != nil {
			t.Fatal(err)
		}
	}
	// Right after the burst, the debounced purge has not run yet.
	if got := r.ix.purges() - before; got != 0 {
		t.Fatalf("expected debounced purge to defer during burst, got %d purges", got)
	}
	deadline = time.Now().Add(3 * time.Second)
	for r.ix.Dirty() || r.ix.purgeRunning() {
		if time.Now().After(deadline) {
			t.Fatal("debounced purge never completed")
		}
		time.Sleep(15 * time.Millisecond)
	}
	if got := r.ix.purges() - before; got != 1 {
		t.Fatalf("8 rapid Replaces triggered %d purges, want 1", got)
	}

	// Remove must purge immediately without waiting for the debounce timer.
	beforeRemove := r.ix.purges()
	if err := r.ix.Remove(KindNote, "Draft"); err != nil {
		t.Fatal(err)
	}
	if got := r.ix.purges() - beforeRemove; got != 1 || r.ix.Dirty() {
		t.Fatalf("Remove must purge synchronously: purges=%d dirty=%v", got, r.ix.Dirty())
	}
}

func TestOpenEnforcesOwnerOnlyDirAndDBPerms(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX permission bits not enforced on Windows")
	}
	dir := filepath.Join(t.TempDir(), "nested-index")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.Chmod(dir, 0o755)
	dbPath := filepath.Join(dir, "search.db")
	ix, err := Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer ix.Close()
	if info, err := os.Stat(dir); err != nil || info.Mode().Perm() != 0o700 {
		t.Fatalf("index dir perm want 0700, got %v err=%v", info, err)
	}
	for _, suffix := range []string{"", "-wal", "-shm"} {
		info, err := os.Stat(dbPath + suffix)
		if err != nil {
			continue
		}
		if info.Mode().Perm() != 0o600 {
			t.Fatalf("%s perm want 0600, got %o", dbPath+suffix, info.Mode().Perm())
		}
	}
}

type stubSemanticArm struct {
	ids []int64
}

func (a stubSemanticArm) Name() string { return "stub" }

func (a stubSemanticArm) Rank(string, []string, int) ([]int64, error) { return a.ids, nil }

func TestSetSemanticFusesArmForQuestion(t *testing.T) {
	r := newRig(t)
	r.note("Alpha", "# Alpha\n\nFirst document about orchards.\n")
	if err := r.sync.Sync(); err != nil {
		t.Fatal(err)
	}
	var cid int64
	if err := r.ix.db.QueryRow(`SELECT id FROM chunks WHERE src = 'Alpha' LIMIT 1`).Scan(&cid); err != nil {
		t.Fatal(err)
	}
	r.ix.SetSemantic(stubSemanticArm{ids: []int64{cid}})
	hits, err := r.ix.Search("what is the answer?", Options{Limit: 5})
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) != 1 || hits[0].Src != "Alpha" {
		t.Fatalf("expected semantic hit Alpha, got %+v", hits)
	}
}
