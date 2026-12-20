// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package index

import (
	"fmt"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

// TestLatency measures the lexical path on real text: TONA_SEARCH_BENCH=<git checkout> go test -run Latency -v.
// It is skipped otherwise. The plan and the results are in research/measurements/2026-11-30-search-lexical-latency.md.
func TestLatency(t *testing.T) {
	dir := os.Getenv("TONA_SEARCH_BENCH")
	if dir == "" {
		t.Skip("set TONA_SEARCH_BENCH to a folder of Markdown files")
	}
	const target = 10000
	ix, err := Open(filepath.Join(t.TempDir(), "bench.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer ix.Close()
	corpus := loadCorpus(t, ix, dir, target)
	qs := makeQueries(corpus, 200)
	t.Logf("chunks %d, files %d, db %d MB", corpus.chunks, len(corpus.docs), dbSize(ix)>>20)
	for round := 1; round <= 5; round++ {
		for _, class := range sortedKeys(qs) {
			lat := timeQueries(t, ix, qs[class])
			t.Logf("round %d %-10s n=%d p50 %6.2f ms p95 %6.2f ms max %6.2f ms", round, class, len(lat), pct(lat, 50), pct(lat, 95), pct(lat, 100))
		}
	}
	typoRecall(t, ix, qs["typo"])
	maintenance(t, ix, corpus)
}

// typoRecall asks the swapped-letter queries with and without correction and counts those whose top 5 hits contain
// the word the query was made from.
func typoRecall(t *testing.T, ix *Index, qs []string) {
	t.Helper()
	defer func() { correctionOn = true }()
	for _, on := range []bool{false, true} {
		correctionOn = on
		found := 0
		for _, q := range qs {
			p := []rune(q)
			p[2], p[3] = p[3], p[2]
			hits, err := ix.Search(q, Options{Kinds: []string{KindNote}})
			if err != nil {
				t.Fatal(err)
			}
			for _, h := range hits {
				if strings.Contains(strings.ToLower(h.Body), strings.ToLower(string(p))) {
					found++
					break
				}
			}
		}
		t.Logf("typo recall@5 with correction %v: %d of %d", on, found, len(qs))
	}
}

type benchCorpus struct {
	docs   []Doc
	chunks int
}

func loadCorpus(t *testing.T, ix *Index, dir string, target int) benchCorpus {
	t.Helper()
	out, err := exec.Command("git", "-C", dir, "ls-files", "*.md", "*.py", "*.go", "*.cpp", "*.h", "*.hip", "*.cu", "*.sh", "*.toml", "*.yml").Output()
	if err != nil {
		t.Fatal(err)
	}
	var c benchCorpus
	start := time.Now()
	for _, f := range strings.Fields(string(out)) {
		if c.chunks >= target {
			break
		}
		data, err := os.ReadFile(filepath.Join(dir, f))
		if err != nil || len(data) > 256<<10 || !utf8.Valid(data) {
			continue
		}
		d := Doc{Kind: KindNote, Src: strings.TrimSuffix(f, ".md"), Ver: "1", Title: strings.TrimSuffix(f, ".md"), Chunks: NoteChunks(string(data))}
		if c.chunks+len(d.Chunks) > target {
			d.Chunks = d.Chunks[:target-c.chunks]
		}
		if err := ix.replace(d, false); err != nil {
			t.Fatal(err)
		}
		c.docs = append(c.docs, d)
		c.chunks += len(d.Chunks)
	}
	ix.Settle()
	t.Logf("indexed %d chunks of %d files in %v", c.chunks, len(c.docs), time.Since(start).Round(time.Millisecond))
	return c
}

var wordRe = regexp.MustCompile(`[\p{L}\p{N}_]{3,}`)
var identRe = regexp.MustCompile(`[A-Za-z]+[_.][A-Za-z_.]+`)

func makeQueries(c benchCorpus, n int) map[string][]string {
	r := rand.New(rand.NewPCG(1, 2)) // fixed: every run asks the same questions
	qs := map[string][]string{}
	for len(qs["heading"]) < n {
		d := c.docs[r.IntN(len(c.docs))]
		if ch := d.Chunks[r.IntN(len(d.Chunks))]; ch.Loc != "" {
			qs["heading"] = append(qs["heading"], ch.Loc)
		}
	}
	for len(qs["words"]) < n || len(qs["ident"]) < n || len(qs["typed"]) < n || len(qs["short"]) < n || len(qs["typo"]) < n {
		d := c.docs[r.IntN(len(c.docs))]
		ch := d.Chunks[r.IntN(len(d.Chunks))]
		w := wordRe.FindAllString(ch.Body, -1)
		if len(w) < 8 {
			continue
		}
		i := r.IntN(len(w) - 3)
		qs["words"] = append(qs["words"], strings.Join(w[i:i+3], " "))
		if id := identRe.FindString(ch.Body); id != "" {
			qs["ident"] = append(qs["ident"], id)
		}
		if p := w[i]; len(p) > 5 {
			qs["typed"] = append(qs["typed"], p[:3+r.IntN(len(p)-4)]) // what the field holds after some keystrokes
		}
		qs["short"] = append(qs["short"], "to "+w[i])
		if p := []rune(w[i]); len(p) >= 6 {
			p[2], p[3] = p[3], p[2] // two neighbouring letters swapped: a typing slip of a word that is in the corpus
			qs["typo"] = append(qs["typo"], string(p))
		}
	}
	for k := range qs {
		qs[k] = qs[k][:min(n, len(qs[k]))]
	}
	return qs
}

func timeQueries(t *testing.T, ix *Index, qs []string) []float64 {
	t.Helper()
	lat := make([]float64, 0, len(qs))
	for _, q := range qs {
		s := time.Now()
		if _, err := ix.Search(q, Options{Limit: 5}); err != nil && err != ErrInvalid {
			t.Fatalf("%q: %v", q, err)
		}
		lat = append(lat, float64(time.Since(s).Microseconds())/1000)
	}
	return lat
}

// maintenance times what a save and a delete cost on the full index.
func maintenance(t *testing.T, ix *Index, c benchCorpus) {
	t.Helper()
	d := c.docs[len(c.docs)/2]
	for i := 1; i <= 3; i++ {
		d.Ver = fmt.Sprint(i + 1)
		s := time.Now()
		if err := ix.replace(d, false); err != nil {
			t.Fatal(err)
		}
		rep := time.Since(s)
		s = time.Now()
		if err := ix.Purge(); err != nil {
			t.Fatal(err)
		}
		t.Logf("save of one page (%d chunks): replace %v, purge %v", len(d.Chunks), rep.Round(time.Millisecond), time.Since(s).Round(time.Millisecond))
	}
	s := time.Now()
	if err := ix.Remove(KindNote, d.Src); err != nil {
		t.Fatal(err)
	}
	t.Logf("delete of one page with purge: %v; db %d MB", time.Since(s).Round(time.Millisecond), dbSize(ix)>>20)
}

func dbSize(ix *Index) int64 {
	info, err := os.Stat(ix.path)
	if err != nil {
		return 0
	}
	return info.Size()
}

func sortedKeys[V any](m map[string]V) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func pct(v []float64, p int) float64 {
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	i := min(len(s)-1, (len(s)*p+99)/100-1)
	return s[max(i, 0)]
}
