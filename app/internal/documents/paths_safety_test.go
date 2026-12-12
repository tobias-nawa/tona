// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package documents

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/backup"
)

func TestReservedWindowsNamesAndUTF8Truncation(t *testing.T) {
	reservedInputs := []struct {
		in   string
		want string
	}{
		{"CON.pdf", "doc-con.pdf"},
		{"NUL", "doc-nul"},
		{"COM1.txt", "doc-com1.txt"},
		{"lpt9.PDF", "doc-lpt9.pdf"},
		{"prn.md", "doc-prn.md"},
		{"AUX.txt", "doc-aux.txt"},
	}
	for _, tc := range reservedInputs {
		got := safeBaseName(tc.in)
		if got != tc.want {
			t.Errorf("safeBaseName(%q) = %q, want %q", tc.in, got, tc.want)
		}
		filed := filedFileName(Document{OrigName: tc.in}, strings.ToLower(filepath.Ext(tc.in)))
		if !strings.HasPrefix(filed, "doc-") {
			t.Errorf("filedFileName(%q) = %q, want doc- prefix", tc.in, filed)
		}
	}

	for _, rawType := range []string{"CON", "nul", "COM1", "LPT4"} {
		got := slugFolder(rawType)
		if !strings.HasPrefix(got, "doc-") {
			t.Errorf("slugFolder(%q) = %q, want doc- prefix", rawType, got)
		}
	}

	utf8Cases := []struct {
		name  string
		title string
	}{
		{"umlauts_at_72", "a" + strings.Repeat("\u00e4\u00f6\u00fc", 15)},
		{"umlauts_exact_72", strings.Repeat("\u00e4", 37)},
		{"cjk_boundary", "a" + strings.Repeat("\u8acb\u6c42\u66f8", 10)},
		{"cjk_exact_72", strings.Repeat("\u8a9e", 25)},
	}
	for _, tc := range utf8Cases {
		t.Run(tc.name, func(t *testing.T) {
			got := filedFileName(Document{Title: tc.title, OrigName: "doc.pdf"}, ".pdf")
			if !utf8.ValidString(got) {
				t.Fatalf("filedFileName produced invalid UTF-8: %x", []byte(got))
			}
			if len(got) > 72 {
				t.Fatalf("filedFileName byte length = %d, want <= 72 (%q)", len(got), got)
			}
			if got == "" {
				t.Fatal("filedFileName produced empty name")
			}
		})
	}
}

func TestReservedAndUTF8DocumentsPassBackupCreateAndVerify(t *testing.T) {
	dataDir := t.TempDir()
	st, err := Open(filepath.Join(dataDir, "documents"))
	if err != nil {
		t.Fatalf("documents.Open: %v", err)
	}
	t.Cleanup(func() { _ = st.Close() })

	ctx := context.Background()
	docs := []struct {
		origName string
		title    string
		docType  string
	}{
		{"CON.txt", "CON", "CON"},
		{"NUL.txt", "NUL", "NUL"},
		{"COM1.txt", "COM1", "COM1"},
		{"umlaut.txt", "a" + strings.Repeat("\u00e4\u00f6\u00fc", 15), "Invoice"},
		{"cjk.txt", "a" + strings.Repeat("\u8acb\u6c42\u66f8", 10), "Receipt"},
	}
	for _, tc := range docs {
		d, err := st.Ingest(ctx, tc.origName, []byte("Body for "+tc.origName+"\n"), nil)
		if err != nil {
			t.Fatalf("Ingest(%s): %v", tc.origName, err)
		}
		title := tc.title
		docType := tc.docType
		if _, err := st.UpdateFields(d.ID, FieldPatch{Title: &title, DocType: &docType}, "user"); err != nil {
			t.Fatalf("UpdateFields(%s): %v", tc.origName, err)
		}
		filed, err := st.File(d.ID, "user")
		if err != nil {
			t.Fatalf("File(%s): %v", tc.origName, err)
		}
		if !utf8.ValidString(filed.RelPath) {
			t.Fatalf("filed RelPath for %s is invalid UTF-8: %x", tc.origName, []byte(filed.RelPath))
		}
	}

	outDir := t.TempDir()
	res, err := backup.Create(backup.CreateOptions{
		DataDir:    dataDir,
		OutPath:    outDir,
		AppVersion: "1.0.0",
	})
	if err != nil {
		t.Fatalf("backup.Create failed for reserved/UTF-8 documents: %v", err)
	}
	if _, err := backup.Verify(res.Path, ""); err != nil {
		t.Fatalf("backup.Verify failed for reserved/UTF-8 documents: %v", err)
	}
}
