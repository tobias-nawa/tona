// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package apptoken

import (
	"path/filepath"
	"testing"
)

func TestLoadTokenCreatesReusesAndRenews(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sub", "app-token")
	tok1, err := LoadToken(path, false)
	if err != nil {
		t.Fatalf("LoadToken create: %v", err)
	}
	if !Pattern.MatchString(tok1) {
		t.Fatalf("generated token does not match Pattern: %q", tok1)
	}
	tok2, err := LoadToken(path, false)
	if err != nil || tok2 != tok1 {
		t.Fatalf("LoadToken reuse = %q (%v), want %q", tok2, err, tok1)
	}
	tok3, err := LoadToken(path, true)
	if err != nil || tok3 == tok1 || !Pattern.MatchString(tok3) {
		t.Fatalf("LoadToken renew = %q (%v), want distinct valid token", tok3, err)
	}
}
