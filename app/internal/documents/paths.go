// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unicode"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

func (s *Store) filedRelPath(d Document) string {
	dirType := slugFolder(d.DocType)
	if dirType == "" {
		dirType = "Other"
	}
	year := "Undated"
	if len(d.DocDate) >= 4 && isDigits(d.DocDate[:4]) {
		year = d.DocDate[:4]
	}
	ext := strings.ToLower(filepath.Ext(d.OrigName))
	parts := []string{}
	if d.DocDate != "" {
		parts = append(parts, slugPart(d.DocDate))
	}
	if d.Sender != "" {
		parts = append(parts, slugPart(d.Sender))
	}
	if d.Title != "" {
		parts = append(parts, slugPart(d.Title))
	}
	name := strings.Join(parts, "-")
	if name == "" {
		name = slugPart(strings.TrimSuffix(d.OrigName, ext))
	}
	if len(name) > 72 {
		name = strings.TrimRight(name[:72], "-")
	}
	return filepath.ToSlash(filepath.Join(dirType, year, name+ext))
}

func (s *Store) writeUnique(dir, base string, data []byte) (string, error) {
	rel := filepath.ToSlash(filepath.Join(dir, base))
	ext := filepath.Ext(base)
	stem := strings.TrimSuffix(base, ext)
	for i := 1; i < 1000; i++ {
		if i > 1 {
			rel = filepath.ToSlash(filepath.Join(dir, fmt.Sprintf("%s-%d%s", stem, i, ext)))
		}
		full, err := s.safeJoin(rel)
		if err != nil {
			return "", err
		}
		if err := os.MkdirAll(filepath.Dir(full), 0o700); err != nil {
			return "", err
		}
		f, err := os.OpenFile(full, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
		if errors.Is(err, os.ErrExist) {
			continue
		}
		if err != nil {
			return "", err
		}
		_, werr := f.Write(data)
		cerr := f.Close()
		if werr != nil {
			return "", werr
		}
		return rel, cerr
	}
	return "", errors.New("could not allocate unique filename")
}

func (s *Store) moveFile(fromRel, toRel string) (string, error) {
	src, err := s.safeJoin(fromRel)
	if err != nil {
		return "", err
	}
	ext := filepath.Ext(toRel)
	stem := strings.TrimSuffix(toRel, ext)
	for i := 1; i < 1000; i++ {
		cand := toRel
		if i > 1 {
			cand = fmt.Sprintf("%s-%d%s", stem, i, ext)
		}
		dst, err := s.safeJoin(cand)
		if err != nil {
			return "", err
		}
		if _, err := os.Stat(dst); err == nil {
			continue
		}
		if err := os.MkdirAll(filepath.Dir(dst), 0o700); err != nil {
			return "", err
		}
		if err := os.Rename(src, dst); err != nil {
			return "", err
		}
		return filepath.ToSlash(cand), nil
	}
	return "", errors.New("could not allocate destination filename")
}

func (s *Store) safeJoin(rel string) (string, error) {
	clean := filepath.Clean(filepath.FromSlash(rel))
	if filepath.IsAbs(clean) || strings.HasPrefix(clean, "..") {
		return "", errors.New("invalid document path")
	}
	full := filepath.Join(s.root, clean)
	if !strings.HasPrefix(full, s.root+string(filepath.Separator)) {
		return "", errors.New("path escapes documents folder")
	}
	return full, nil
}

func marshalMeta(d Document) (string, string, string) {
	tags, _ := json.Marshal(nonNil(d.Tags))
	uncert, _ := json.Marshal(nonNil(d.Uncertain))
	pages, _ := json.Marshal(stripPageImages(d.Pages))
	return string(tags), string(uncert), string(pages)
}

func nonNil(v []string) []string {
	if v == nil {
		return []string{}
	}
	return v
}

func cleanList(in []string) []string {
	out := make([]string, 0, len(in))
	seen := map[string]bool{}
	for _, s := range in {
		s = strings.TrimSpace(s)
		if s != "" && !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	return out
}

func newID() string {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return "doc_" + hex.EncodeToString(b[:])
}

func safeBaseName(name string) string {
	ext := strings.ToLower(filepath.Ext(name))
	stem := slugPart(strings.TrimSuffix(name, filepath.Ext(name)))
	if stem == "" {
		stem = "document"
	}
	return stem + ext
}

func slugFolder(s string) string {
	var b strings.Builder
	for _, r := range strings.TrimSpace(s) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '-' || r == '_' {
			b.WriteRune(r)
		}
	}
	return b.String()
}

func slugPart(s string) string {
	var b strings.Builder
	dash := false
	for _, r := range strings.ToLower(strings.TrimSpace(s)) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			b.WriteRune(r)
			dash = false
		} else if !dash && b.Len() > 0 {
			b.WriteByte('-')
			dash = true
		}
	}
	return strings.Trim(b.String(), "-")
}

func isDigits(s string) bool {
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return len(s) == 4
}

func mimeOf(name string) string {
	switch strings.ToLower(filepath.Ext(name)) {
	case ".pdf":
		return "application/pdf"
	case ".txt":
		return "text/plain"
	case ".md":
		return "text/markdown"
	case ".csv", ".tsv":
		return "text/csv"
	case ".xlsx":
		return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
	case ".png":
		return "image/png"
	case ".jpg", ".jpeg":
		return "image/jpeg"
	case ".webp":
		return "image/webp"
	default:
		return "application/octet-stream"
	}
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func extractPages(ctx context.Context, origName string, data []byte, parser Parser) ([]parseclient.Page, error) {
	ext := strings.ToLower(filepath.Ext(origName))
	switch ext {
	case ".txt", ".md":
		return parseclient.PagesFromPlainText(string(data)), nil
	case ".png", ".jpg", ".jpeg", ".webp":
		// Scanned images run through Granite Docling V2 OCR when available, or degrade cleanly to needs_you.
		return []parseclient.Page{{N: 1, Width: 595, Height: 842, NeedsOCR: true}}, nil
	}
	kind, ok := parseclient.KindOf(origName)
	if !ok {
		return nil, fmt.Errorf("unsupported file type %q", ext)
	}
	if parser == nil {
		if ext == ".csv" || ext == ".tsv" {
			return parseclient.PagesFromPlainText(string(data)), nil
		}
		return nil, errors.New("document reader (tona-parse) is not available")
	}
	res, err := parser.Parse(ctx, kind, data)
	if err != nil {
		return nil, err
	}
	if len(res.Pages) > 0 {
		return res.Pages, nil
	}
	return parseclient.PagesFromPlainText(res.Markdown()), nil
}
