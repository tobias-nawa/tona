// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package canvas

import (
	"errors"
	"testing"
)

func TestStoreGetAny(t *testing.T) {
	const chatA = "0123456789abcdef0123456789abcdef"
	s, err := Open(t.TempDir(), nil)
	if err != nil {
		t.Fatal(err)
	}
	w, err := s.Add(chatA, You, Text, "Draft", Content{Text: "v1"}, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Delete(chatA, w.ID, You); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Get(chatA, w.ID); !errors.Is(err, ErrNotFound) {
		t.Fatalf("Get(deleted) = %v; want ErrNotFound", err)
	}
	got, err := s.GetAny(chatA, w.ID)
	if err != nil || !got.Deleted || got.Content.Text != "v1" || got.Versions != nil {
		t.Fatalf("GetAny(deleted) = %+v, err=%v", got, err)
	}
	if _, err := s.GetAny(chatA, "0000000000000000"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("GetAny(missing) = %v; want ErrNotFound", err)
	}
}

func TestStoreGetVersion(t *testing.T) {
	const chatA = "0123456789abcdef0123456789abcdef"
	s, err := Open(t.TempDir(), nil)
	if err != nil {
		t.Fatal(err)
	}
	w, err := s.Add(chatA, You, Text, "Draft", Content{Text: "v1"}, "")
	if err != nil {
		t.Fatal(err)
	}
	v2Text := Content{Text: "v2"}
	if _, err := s.Edit(chatA, w.ID, You, nil, &v2Text, w.Rev); err != nil {
		t.Fatal(err)
	}
	vs, err := s.Versions(chatA, w.ID)
	if err != nil || len(vs) != 2 {
		t.Fatalf("Versions = %d, err=%v; want 2", len(vs), err)
	}
	v1, err := s.GetVersion(chatA, w.ID, vs[1].ID)
	if err != nil || v1.Content.Text != "v1" {
		t.Fatalf("GetVersion(v1) = %+v, err=%v", v1, err)
	}
	if _, err := s.GetVersion(chatA, w.ID, "0000000000000000"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("GetVersion(missing) = %v; want ErrNotFound", err)
	}
	if err := s.Delete(chatA, w.ID, You); err != nil {
		t.Fatal(err)
	}
	if _, err := s.GetVersion(chatA, w.ID, vs[1].ID); !errors.Is(err, ErrNotFound) {
		t.Fatalf("GetVersion(deleted) = %v; want ErrNotFound", err)
	}
}
