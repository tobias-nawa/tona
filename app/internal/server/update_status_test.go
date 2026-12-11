// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"os"
	"path/filepath"
	"testing"
)

func TestCompareSemverPrerelease(t *testing.T) {
	cases := []struct {
		a, b string
		want int
	}{
		{"1.0.0", "1.0.0-rc.2", 1},
		{"1.0.0-rc.2", "1.0.0", -1},
		{"1.0.0-rc.2", "1.0.0-rc.1", 1},
		{"1.0.0-rc.1", "1.0.0-rc.2", -1},
		{"1.0.0-rc.10", "1.0.0-rc.2", 1},
		{"1.0.0-rc.1", "0.9.9", 1},
		{"0.9.9", "1.0.0-rc.1", -1},
		{"1.0.0-rc.1", "1.0.0-rc.1", 0},
		{"1.0.0", "1.0.0", 0},
		{"1.0.0-alpha.1", "1.0.0-alpha", 1},
		{"1.0.0-1", "1.0.0-alpha", -1},
		{"1.0.0-beta.1", "1.0.0-alpha.9", 1},
	}
	for _, tc := range cases {
		if got := compareSemver(tc.a, tc.b); got != tc.want {
			t.Errorf("compareSemver(%q, %q) = %d, want %d", tc.a, tc.b, got, tc.want)
		}
	}
}

func TestReadUpdateStatusPrerelease(t *testing.T) {
	cases := []struct {
		name      string
		current   string
		available string
		wantAvail bool
		wantVer   string
	}{
		{"rc1 to stable", "1.0.0-rc.1", "1.0.0", true, "1.0.0"},
		{"rc1 to rc2", "1.0.0-rc.1", "1.0.0-rc.2", true, "1.0.0-rc.2"},
		{"stable to rc1 downgrade ignored", "1.0.0", "1.0.0-rc.1", false, ""},
		{"0.9.9 to rc1", "0.9.9", "1.0.0-rc.1", true, "1.0.0-rc.1"},
		{"same rc1", "1.0.0-rc.1", "1.0.0-rc.1", false, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			statePath := filepath.Join(t.TempDir(), "state.json")
			raw := `{"checks":true,"available_version":"` + tc.available + `"}`
			if err := os.WriteFile(statePath, []byte(raw), 0o600); err != nil {
				t.Fatal(err)
			}
			got := readUpdateStatus(statePath, tc.current)
			if got.Available != tc.wantAvail || got.Version != tc.wantVer {
				t.Fatalf("readUpdateStatus(%s -> %s) = %+v, want avail=%v ver=%q",
					tc.current, tc.available, got, tc.wantAvail, tc.wantVer)
			}
		})
	}
}
