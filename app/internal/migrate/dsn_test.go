// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package migrate

import (
	"database/sql"
	"strings"
	"testing"

	_ "modernc.org/sqlite"
)

func TestSQLiteDSNMemoryUsesOpaqueForm(t *testing.T) {
	got := SQLiteDSN(":memory:", "_pragma=busy_timeout(5000)")
	want := "file::memory:?_pragma=busy_timeout(5000)"
	if got != want {
		t.Fatalf("SQLiteDSN(:memory:) = %q; want %q", got, want)
	}
	if strings.Contains(got, "file://") {
		t.Fatalf("SQLiteDSN(:memory:) emitted invalid authority form: %q", got)
	}
	db, err := sql.Open("sqlite", got)
	if err != nil {
		t.Fatalf("sql.Open(%q): %v", got, err)
	}
	defer db.Close()
	var n int
	if err := db.QueryRow(`SELECT 1`).Scan(&n); err != nil || n != 1 {
		t.Fatalf("in-memory query = (%d, %v); want (1, nil)", n, err)
	}

	plainMem := SQLiteDSN(":memory:", "")
	if plainMem != "file::memory:" {
		t.Fatalf("SQLiteDSN(:memory:, empty) = %q; want file::memory:", plainMem)
	}
}
