// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package index

import (
	"bufio"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"testing"
	"time"
)

// TestYardstick runs the queries of bench/retrieval against this index and compares the settings of the latency
// shortcut: TONA_SEARCH_ROUNDS=<timing rounds> TONA_SEARCH_YARDSTICK=<folder with corpus.jsonl, queries.jsonl, paraphrase.jsonl> go test -run Yardstick -v.
// Corpus and queries come from bench/retrieval (rcorpus.load_corpus, make_queries.py, data/paraphrase-queries.jsonl) at one commit.
func TestYardstick(t *testing.T) {
	dir := os.Getenv("TONA_SEARCH_YARDSTICK")
	if dir == "" {
		t.Skip("set TONA_SEARCH_YARDSTICK")
	}
	ix, err := Open(filepath.Join(t.TempDir(), "yard.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer ix.Close()
	var files, chunks int
	readJSONL(t, filepath.Join(dir, "corpus.jsonl"), func(line []byte) {
		var f struct{ Path, Text string }
		must(t, json.Unmarshal(line, &f))
		c := NoteChunks(f.Text)
		must(t, ix.replace(Doc{Kind: KindNote, Src: f.Path, Ver: "1", Title: f.Path, Chunks: c}, false))
		files++
		chunks += len(c)
	})
	t.Logf("corpus: %d files, %d chunks", files, chunks)
	var qs []yq
	for _, name := range []string{"queries.jsonl", "paraphrase.jsonl"} {
		readJSONL(t, filepath.Join(dir, name), func(line []byte) {
			var q yq
			must(t, json.Unmarshal(line, &q))
			if q.Split == "dev" {
				qs = append(qs, q)
			}
		})
	}
	variants := []struct {
		name  string
		terms int
	}{{"none", 1 << 30}}
	for _, n := range []int{6, 8, 10} {
		variants = append(variants, struct {
			name  string
			terms int
		}{fmt.Sprintf("%d-words", n), n})
	}
	rounds, _ := strconv.Atoi(os.Getenv("TONA_SEARCH_ROUNDS"))
	rounds = max(rounds, 1)
	defer func(m int) { maxTriTerms = m }(maxTriTerms)
	rr := map[string][]float64{}
	for _, v := range variants {
		maxTriTerms = v.terms
		var lat [][]float64
		for round := 0; round < rounds; round++ {
			var l []float64
			for i, q := range qs {
				s := time.Now()
				hits, err := ix.Search(q.Query, Options{Limit: 10})
				if err != nil && err != ErrInvalid {
					t.Fatal(err)
				}
				l = append(l, float64(time.Since(s).Microseconds())/1000)
				if round == 0 {
					rr[v.name] = append(rr[v.name], reciprocal(hits, q.Answers))
					_ = i
				}
			}
			lat = append(lat, l)
		}
		report(t, v.name, qs, rr[v.name], rr["none"], lat)
	}
}

type yq struct {
	Kind    string   `json:"kind"`
	Query   string   `json:"query"`
	Split   string   `json:"split"`
	Answers []string `json:"answers"`
}

func reciprocal(hits []Hit, answers []string) float64 {
	for i, h := range hits {
		if i >= 10 {
			break
		}
		for _, a := range answers {
			if h.Src == a {
				return 1 / float64(i+1)
			}
		}
	}
	return 0
}

func report(t *testing.T, name string, qs []yq, rr, base []float64, lat [][]float64) {
	t.Helper()
	classes := map[string][]int{}
	for i, q := range qs {
		classes[q.Kind] = append(classes[q.Kind], i)
	}
	for _, k := range sortedKeys(classes) {
		idx := classes[k]
		var m, hit float64
		diff := make([]float64, len(idx))
		var l []float64
		for j, i := range idx {
			m += rr[i]
			if rr[i] > 0 {
				hit++
			}
			diff[j] = rr[i] - base[i]
			for _, round := range lat {
				l = append(l, round[i])
			}
		}
		n := float64(len(idx))
		lo, hi := bootstrap(diff)
		t.Logf("%-14s %-16s n=%4d MRR@10 %.3f hit@10 %.3f | diff to none %+.4f [%+.4f, %+.4f] | p50 %.1f p95 %.1f ms",
			name, k, len(idx), m/n, hit/n, mean(diff), lo, hi, pct(l, 50), pct(l, 95))
	}
}

func mean(v []float64) float64 {
	var s float64
	for _, x := range v {
		s += x
	}
	return s / float64(len(v))
}

// bootstrap gives the 95 % interval of the mean of paired differences (1,000 resamples, fixed seed).
func bootstrap(diff []float64) (float64, float64) {
	r := rand.New(rand.NewPCG(7, 8))
	means := make([]float64, 1000)
	for b := range means {
		var s float64
		for range diff {
			s += diff[r.IntN(len(diff))]
		}
		means[b] = s / float64(len(diff))
	}
	sort.Float64s(means)
	return means[25], means[974]
}

func readJSONL(t *testing.T, path string, f func([]byte)) {
	t.Helper()
	file, err := os.Open(path)
	must(t, err)
	defer file.Close()
	sc := bufio.NewScanner(file)
	sc.Buffer(make([]byte, 1<<20), 64<<20)
	for sc.Scan() {
		f(append([]byte(nil), sc.Bytes()...))
	}
	must(t, sc.Err())
}

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}
