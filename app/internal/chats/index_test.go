// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package chats

import (
	"os"
	"path/filepath"
	"testing"
)

func TestMetasIndexCacheReusedOnReopenAndInvalidatedOnChange(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "chats")
	st, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	c, err := st.Create("Alpha Chat")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, metasIndexFile)); err != nil {
		t.Fatalf("expected %s to be persisted: %v", metasIndexFile, err)
	}

	// Reopen must load metadata from metas.json without re-parsing unchanged chat files.
	reopened, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	list := reopened.List()
	if len(list) != 1 || list[0].ID != c.ID || list[0].Title != "Alpha Chat" {
		t.Fatalf("reopened List = %+v; want Alpha Chat", list)
	}

	// Rename updates metas.json; Delete removes from metas.json.
	if _, err := reopened.Rename(c.ID, "Renamed Chat"); err != nil {
		t.Fatal(err)
	}
	reopened2, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	if list2 := reopened2.List(); len(list2) != 1 || list2[0].Title != "Renamed Chat" {
		t.Fatalf("reopened2 List = %+v; want Renamed Chat", list2)
	}
	if err := reopened2.Delete(c.ID); err != nil {
		t.Fatal(err)
	}
	reopened3, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	if list3 := reopened3.List(); len(list3) != 0 {
		t.Fatalf("reopened3 List = %+v; want empty", list3)
	}
}
