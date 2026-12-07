// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestSymlinksAreRefused(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("symlinks")
	}
	s, dir := open(t)
	outside := t.TempDir()
	secret := filepath.Join(outside, "secret.md")
	os.WriteFile(secret, []byte("SECRET"), 0o600)
	must(s.Create("", "Real", "real"))
	for name, target := range map[string]string{"Leak.md": secret, "Dir": outside, "Rel.md": "../../../etc/passwd", "Inside.md": "Real.md"} {
		if err := os.Symlink(target, filepath.Join(dir, name)); err != nil {
			t.Fatal(err)
		}
	}
	for _, p := range []string{"Leak", "Dir", "Rel", "Inside", "Dir/secret"} {
		if pg, err := s.Page(p); err == nil {
			t.Errorf("Page(%q) read through a link: %+v", p, pg)
		}
	}
	if got := treeOf(t, s); got != "Real" {
		t.Errorf("links in the tree: %s", got)
	}
	if len(s.Skipped) == 0 {
		t.Error("skipped links not reported")
	}
	if _, err := s.Save("Leak", "x", rev("")); err == nil || read(t, outside, "secret.md") != "SECRET" {
		t.Errorf("write through a link: %v", err)
	}
	if _, err := s.Create("Dir", "x", ""); err == nil {
		t.Error("create below a linked folder")
	}
	if _, err := s.Delete("Leak", true); err == nil {
		t.Error("delete of a link")
	}
	// A folder that becomes a link after Open is refused as well.
	must(s.Create("", "Sub", ""))
	must(s.Create("Sub", "Kid", ""))
	os.RemoveAll(filepath.Join(dir, "Sub"))
	os.Symlink(outside, filepath.Join(dir, "Sub"))
	if _, err := s.Create("Sub", "Kid2", ""); err == nil {
		t.Error("create below a swapped link")
	}
	if _, err := os.Stat(filepath.Join(outside, "Kid2.md")); err == nil {
		t.Error("file written outside")
	}
}

func TestOpenRefusesLinkedFolder(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("symlinks")
	}
	base := t.TempDir()
	os.Mkdir(filepath.Join(base, "real"), 0o700)
	os.Symlink(filepath.Join(base, "real"), filepath.Join(base, "notes"))
	if _, err := Open(filepath.Join(base, "notes")); err == nil {
		t.Error("opened a linked notes folder")
	}
}

func TestOtherFilesAndOddNamesAreIgnored(t *testing.T) {
	s, dir := open(t)
	os.WriteFile(filepath.Join(dir, "image.png"), []byte("x"), 0o600)
	os.WriteFile(filepath.Join(dir, "bad:name.md"), []byte("x"), 0o600)
	os.WriteFile(filepath.Join(dir, "Big.md"), []byte(strings.Repeat("x", MaxNoteBytes+1)), 0o600)
	os.WriteFile(filepath.Join(dir, "Bin.md"), []byte("a\x00b"), 0o600)
	os.Mkdir(filepath.Join(dir, "Folder only"), 0o700)
	os.WriteFile(filepath.Join(dir, "Folder only", "Kid.md"), []byte("kid"), 0o600)
	got := treeOf(t, s)
	if got != "Big,Bin,Folder only,Folder only/Kid" {
		t.Errorf("tree: %s", got)
	}
	for _, p := range []string{"Big", "Bin"} {
		if _, err := s.Page(p); err == nil {
			t.Errorf("Page(%s) opened", p)
		}
	}
	pg := must(s.Page("Folder only"))
	if !pg.Virtual || pg.Text != "" {
		t.Errorf("virtual page: %+v", pg)
	}
	pg = must(s.Save("Folder only", "now a page", pg.Rev))
	if pg.Virtual || read(t, dir, "Folder only.md") != "now a page" {
		t.Errorf("save of a virtual page: %+v", pg)
	}
}
