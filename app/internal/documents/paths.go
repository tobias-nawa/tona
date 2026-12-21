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
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/extract"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

func (s *Store) filedRelPath(d Document) string {
	ext := strings.ToLower(filepath.Ext(d.OrigName))
	name := filedFileName(d, ext)
	if folder, err := SanitizeFolderPath(d.Folder); err == nil && folder != "" {
		return filepath.ToSlash(filepath.Join(filepath.FromSlash(folder), name+ext))
	}
	dirType := slugFolder(d.DocType)
	if dirType == "" {
		dirType = "Other"
	}
	year := "Undated"
	if len(d.DocDate) >= 4 && isDigits(d.DocDate[:4]) {
		year = d.DocDate[:4]
	}
	return filepath.ToSlash(filepath.Join(dirType, year, name+ext))
}

func filedFileName(d Document, ext string) string {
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
		name = slugPart(strings.TrimSuffix(d.OrigName, filepath.Ext(d.OrigName)))
	}
	if name == "" {
		name = "document"
	}
	name = strings.TrimRight(truncateUTF8Bytes(name, 72), "-")
	if name == "" {
		name = "document"
	}
	return avoidReservedWindowsName(name)
}

func truncateUTF8Bytes(s string, maxBytes int) string {
	if len(s) <= maxBytes {
		return s
	}
	cut := 0
	for i, r := range s {
		end := i + utf8.RuneLen(r)
		if end > maxBytes {
			break
		}
		cut = end
	}
	return s[:cut]
}

func avoidReservedWindowsName(s string) string {
	stem := strings.TrimRight(strings.SplitN(strings.ToLower(s), ".", 2)[0], " ")
	if reservedWindowsNames[stem] {
		return "doc-" + s
	}
	return s
}

func (s *Store) writeUnique(dir, base string, data []byte) (string, error) {
	rel := filepath.ToSlash(filepath.Join(dir, base))
	ext := filepath.Ext(base)
	stem := strings.TrimSuffix(base, ext)
	for i := 1; i < 1000; i++ {
		if i > 1 {
			rel = filepath.ToSlash(filepath.Join(dir, fmt.Sprintf("%s-%d%s", stem, i, ext)))
		}
		err := s.writeFileExclRel(rel, data)
		if errors.Is(err, os.ErrExist) {
			continue
		}
		if err != nil {
			return "", err
		}
		return rel, nil
	}
	return "", errors.New("could not allocate unique filename")
}

func (s *Store) moveFile(fromRel, toRel string) (string, error) {
	ext := filepath.Ext(toRel)
	stem := strings.TrimSuffix(toRel, ext)
	for i := 1; i < 1000; i++ {
		cand := toRel
		if i > 1 {
			cand = fmt.Sprintf("%s-%d%s", stem, i, ext)
		}
		err := s.renameRel(fromRel, cand)
		if errors.Is(err, os.ErrExist) {
			continue
		}
		if err != nil {
			return "", err
		}
		return filepath.ToSlash(cand), nil
	}
	return "", errors.New("could not allocate destination filename")
}

func (s *Store) safeJoin(rel string) (string, error) {
	clean, err := cleanRel(rel)
	if err != nil {
		return "", errors.New("invalid document path")
	}
	if s.rootFS != nil {
		parts := strings.Split(clean, "/")
		for i := range parts {
			info, lerr := s.rootFS.Lstat(strings.Join(parts[:i+1], "/"))
			if errors.Is(lerr, os.ErrNotExist) {
				break
			}
			if lerr != nil || info.Mode()&os.ModeSymlink != 0 {
				return "", ErrUnsafePath
			}
		}
	}
	full := filepath.Join(s.root, filepath.FromSlash(clean))
	relCheck, err := filepath.Rel(s.root, full)
	if err != nil || relCheck == "." || strings.HasPrefix(relCheck, "..") || filepath.IsAbs(relCheck) {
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
	stem = avoidReservedWindowsName(stem)
	return stem + ext
}

func slugFolder(s string) string {
	var b strings.Builder
	for _, r := range strings.TrimSpace(s) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '-' || r == '_' {
			b.WriteRune(r)
		}
	}
	out := b.String()
	if out == "" {
		return ""
	}
	return avoidReservedWindowsName(out)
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
	return extract.MimeOf(name)
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// plainTextExts and scanImageExts are the types extractPages reads without tona-parse; IndexableExtensions adds them
// to the types parseclient reads, so the upload check and the Documents picker follow the extractor.
var (
	plainTextExts = map[string]bool{".txt": true, ".md": true}
	scanImageExts = map[string]bool{".png": true, ".jpg": true, ".jpeg": true, ".webp": true}
)

// IndexableExtensions lists the lowercase extensions (with the dot) that Ingest can index, sorted.
func IndexableExtensions() []string {
	set := map[string]bool{}
	for _, ext := range parseclient.Extensions() {
		set[ext] = true
	}
	for ext := range plainTextExts {
		set[ext] = true
	}
	for ext := range scanImageExts {
		set[ext] = true
	}
	out := make([]string, 0, len(set))
	for ext := range set {
		out = append(out, ext)
	}
	sort.Strings(out)
	return out
}

// ReaderNotRunning is the stored reason of a document that could not be read because tona-parse is missing. The web
// UI matches this text to show a localized sentence, so change both together.
const ReaderNotRunning = "the document reader is not running"

// ErrUnsupportedType means the file type cannot be indexed.
var ErrUnsupportedType = errors.New("unsupported file type")

// CheckIndexable returns ErrUnsupportedType when the file type of name cannot be indexed.
func CheckIndexable(name string) error {
	ext := strings.ToLower(filepath.Ext(strings.TrimSpace(name)))
	if plainTextExts[ext] || scanImageExts[ext] {
		return nil
	}
	if _, ok := parseclient.KindOf(name); ok {
		return nil
	}
	return ErrUnsupportedType
}

func extractPages(ctx context.Context, origName string, data []byte, parser Parser) ([]parseclient.Page, error) {
	ext := strings.ToLower(filepath.Ext(origName))
	switch {
	case plainTextExts[ext]:
		return parseclient.PagesFromPlainText(extract.DecodeTextBytes(data)), nil
	case scanImageExts[ext]:
		// Scanned images run through the document reader when it is installed, or degrade cleanly to needs_you.
		return []parseclient.Page{{N: 1, Width: 595, Height: 842, NeedsOCR: true}}, nil
	}
	kind, ok := parseclient.KindOf(origName)
	if !ok {
		return nil, fmt.Errorf("unsupported file type %q", ext)
	}
	if parser == nil {
		if ext == ".csv" || ext == ".tsv" {
			return parseclient.PagesFromPlainText(extract.DecodeTextBytes(data)), nil
		}
		return nil, errors.New(ReaderNotRunning)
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
