// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package index

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/notes"
)

type rig struct {
	t     *testing.T
	dir   string
	notes *notes.Store
	chats *chats.Store
	ix    *Index
	sync  *Syncer
}

func newRig(t *testing.T) *rig {
	t.Helper()
	r := &rig{t: t, dir: t.TempDir()}
	r.open()
	t.Cleanup(r.close)
	return r
}

func (r *rig) open() {
	r.t.Helper()
	var err error
	if r.notes, err = notes.Open(filepath.Join(r.dir, "notes")); err != nil {
		r.t.Fatal(err)
	}
	if r.chats, err = chats.Open(filepath.Join(r.dir, "chats")); err != nil {
		r.t.Fatal(err)
	}
	if r.ix, err = Open(filepath.Join(r.dir, "index.db")); err != nil {
		r.t.Fatal(err)
	}
	r.sync = NewSyncer(r.ix, r.notes, r.chats)
	if err := r.sync.Sync(); err != nil {
		r.t.Fatal(err)
	}
}

func (r *rig) close() {
	if r.ix != nil {
		_ = r.ix.Close()
		r.ix = nil
	}
	if r.notes != nil {
		_ = r.notes.Close()
		r.notes = nil
	}
}

func (r *rig) note(name, text string) {
	r.t.Helper()
	if _, err := r.notes.Create("", name, text); err != nil {
		r.t.Fatal(err)
	}
}

func (r *rig) search(q string, kinds ...string) []Hit {
	r.t.Helper()
	hits, err := r.sync.Search(q, Options{Kinds: kinds, Limit: 10})
	if err != nil {
		r.t.Fatalf("search %q: %v", q, err)
	}
	return hits
}

func srcs(hits []Hit) []string {
	var out []string
	for _, h := range hits {
		out = append(out, h.Src)
	}
	return out
}

// leftovers names the index files that still hold any of the needles.
func (r *rig) leftovers(needles ...string) []string {
	var out []string
	for _, suffix := range []string{"", "-wal", "-shm"} {
		data, err := os.ReadFile(filepath.Join(r.dir, "index.db"+suffix))
		if err != nil {
			continue
		}
		for _, n := range needles {
			if strings.Contains(string(data), n) {
				out = append(out, "index.db"+suffix+" holds "+n)
			}
		}
	}
	return out
}
