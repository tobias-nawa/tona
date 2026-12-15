// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"errors"
	"fmt"
	"path"
	"sort"
	"strings"
	"time"
	"unicode"
)

const (
	maxFolderDepth       = 4
	maxFolderSegmentSize = 48
)

var reservedWindowsNames = map[string]bool{
	"con": true, "prn": true, "aux": true, "nul": true,
	"com1": true, "com2": true, "com3": true, "com4": true, "com5": true,
	"com6": true, "com7": true, "com8": true, "com9": true,
	"lpt1": true, "lpt2": true, "lpt3": true, "lpt4": true, "lpt5": true,
	"lpt6": true, "lpt7": true, "lpt8": true, "lpt9": true,
}

// SanitizeFolderPath validates and normalizes a hierarchical document folder path (up to 4 segments).
// It rejects traversal segments, absolute paths, control characters, ".tona", and Windows device names,
// and collapses consecutive identical segments case-insensitively.
func SanitizeFolderPath(raw string) (string, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return "", nil
	}
	if strings.HasPrefix(s, "/") || strings.HasPrefix(s, "\\") || strings.Contains(s, ":") {
		return "", errors.New("folder path must be relative")
	}
	for _, r := range s {
		if r < 0x20 || r == 0x7f || r == '~' {
			return "", errors.New("folder path contains invalid characters")
		}
	}
	norm := strings.ReplaceAll(s, "\\", "/")
	norm = strings.Trim(norm, "/")
	if norm == "" {
		return "", nil
	}
	return sanitizeFolderSegments(strings.Split(norm, "/"))
}

func sanitizeFolderSegments(parts []string) (string, error) {
	if len(parts) > maxFolderDepth*4 {
		return "", fmt.Errorf("folder depth cannot exceed %d levels", maxFolderDepth)
	}
	out := make([]string, 0, min(len(parts), maxFolderDepth))
	for i, seg := range parts {
		clean, err := sanitizeFolderSegment(seg, i == 0)
		if err != nil {
			return "", err
		}
		if len(out) > 0 && strings.EqualFold(out[len(out)-1], clean) {
			continue
		}
		if len(out) >= maxFolderDepth {
			return "", fmt.Errorf("folder depth cannot exceed %d levels", maxFolderDepth)
		}
		out = append(out, clean)
	}
	return strings.Join(out, "/"), nil
}

func sanitizeFolderSegment(raw string, isRoot bool) (string, error) {
	seg := strings.TrimSpace(raw)
	if isInvalidSegmentEdges(seg) {
		return "", fmt.Errorf("invalid folder segment %q", raw)
	}
	if isReservedSegmentName(seg, isRoot) {
		return "", fmt.Errorf("reserved folder name %q", raw)
	}
	cleaned, err := cleanSegmentChars(seg)
	if err != nil {
		return "", err
	}
	if len([]rune(cleaned)) > maxFolderSegmentSize {
		cleaned = string([]rune(cleaned)[:maxFolderSegmentSize])
	}
	cleaned = strings.TrimRight(cleaned, ". ")
	if isInvalidSegmentEdges(cleaned) {
		return "", fmt.Errorf("invalid folder segment %q", raw)
	}
	if isReservedSegmentName(cleaned, isRoot) {
		return "", fmt.Errorf("reserved folder name %q", raw)
	}
	return cleaned, nil
}

func isInvalidSegmentEdges(seg string) bool {
	return seg == "" || seg == "." || seg == ".." || strings.HasPrefix(seg, ".") || strings.HasSuffix(seg, ".")
}

func isReservedSegmentName(seg string, isRoot bool) bool {
	low := strings.ToLower(seg)
	stem := strings.TrimRight(strings.SplitN(low, ".", 2)[0], " ")
	return low == ".tona" || reservedWindowsNames[stem] || (isRoot && low == "inbox")
}

func cleanSegmentChars(seg string) (string, error) {
	var b strings.Builder
	prevSpace := false
	for _, r := range seg {
		if isAllowedFolderRune(r) {
			b.WriteRune(r)
			prevSpace = false
		} else if unicode.IsSpace(r) {
			if !prevSpace && b.Len() > 0 {
				b.WriteByte(' ')
				prevSpace = true
			}
		} else {
			return "", fmt.Errorf("invalid character %q in folder segment", r)
		}
	}
	return strings.TrimSpace(b.String()), nil
}

func isAllowedFolderRune(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsDigit(r) || r == '-' || r == '_' || r == '&' || r == '.'
}

// cleanFolderSegment derives a safe single folder segment from untrusted text such as a sender name.
func cleanFolderSegment(raw string) string {
	var b strings.Builder
	prevSpace := false
	for _, r := range strings.TrimSpace(raw) {
		switch {
		case unicode.IsLetter(r) || unicode.IsDigit(r) || r == '-' || r == '_' || r == '&':
			b.WriteRune(r)
			prevSpace = false
		case unicode.IsSpace(r):
			if !prevSpace && b.Len() > 0 {
				b.WriteByte(' ')
				prevSpace = true
			}
		}
	}
	out := strings.TrimSpace(b.String())
	if len([]rune(out)) > 36 {
		out = strings.TrimSpace(string([]rune(out)[:36]))
	}
	if _, err := sanitizeFolderSegment(out, false); err != nil {
		return ""
	}
	return out
}

func folderAncestors(folder string) []string {
	if folder == "" {
		return nil
	}
	parts := strings.Split(folder, "/")
	out := make([]string, 0, len(parts))
	for i := range parts {
		if parts[i] == "" {
			continue
		}
		out = append(out, strings.Join(parts[:i+1], "/"))
	}
	return out
}

func folderMatches(docFolder, filterFolder string) bool {
	if docFolder == "" || filterFolder == "" {
		return false
	}
	df := strings.ToLower(docFolder)
	ff := strings.ToLower(filterFolder)
	return df == ff || strings.HasPrefix(df, ff+"/")
}

// DocNeedsAttention reports whether a document has a real exception that requires user review.
func DocNeedsAttention(d Document) bool {
	if d.State == StateFailed || d.DuplicateOf != "" || d.VersionOf != "" || d.LineSumError != "" {
		return true
	}
	if hasItem(d.Uncertain, "ocr") {
		return true
	}
	if d.OCRStatus != "" && !strings.Contains(strings.ToLower(d.OCRStatus), "completed") {
		return true
	}
	return false
}

func hasItem(list []string, target string) bool {
	for _, s := range list {
		if strings.EqualFold(s, target) {
			return true
		}
	}
	return false
}

// Folders returns the sorted union of explicit folders and folders inferred from stored documents.
func (s *Store) Folders() ([]string, error) {
	return s.FoldersFiltered(false)
}

// SharedFolders returns the sorted union of explicit folders and folders inferred from shared (non-local) documents.
func (s *Store) SharedFolders() ([]string, error) {
	return s.FoldersFiltered(true)
}

// FoldersFiltered returns the sorted union of explicit folders and folders inferred from documents.
// When sharedOnly is true, local-scoped documents are excluded.
func (s *Store) FoldersFiltered(sharedOnly bool) ([]string, error) {
	seen := map[string]string{}
	add := func(raw string) {
		clean, err := SanitizeFolderPath(raw)
		if err != nil || clean == "" {
			return
		}
		for _, anc := range folderAncestors(clean) {
			key := strings.ToLower(anc)
			if _, ok := seen[key]; !ok {
				seen[key] = anc
			}
		}
	}
	if explicit, err := s.explicitFolders(); err == nil {
		for _, p := range explicit {
			add(p)
		}
	}
	query := `SELECT DISTINCT folder FROM documents WHERE folder != ''`
	if sharedOnly {
		query += ` AND scope != 'local'`
	}
	rows, err := s.db.Query(query)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	for rows.Next() {
		var f string
		if rows.Scan(&f) == nil {
			add(f)
		}
	}
	out := make([]string, 0, len(seen))
	for _, v := range seen {
		out = append(out, v)
	}
	sort.Slice(out, func(i, j int) bool {
		return strings.ToLower(out[i]) < strings.ToLower(out[j])
	})
	return out, rows.Err()
}

// KnownFolders returns existing folder paths visible to shared AI classification (excluding local-only documents).
func (s *Store) KnownFolders(limit int) []string {
	if limit <= 0 {
		limit = 40
	}
	seen := map[string]string{}
	add := func(raw string) {
		clean, err := SanitizeFolderPath(raw)
		if err != nil || clean == "" {
			return
		}
		key := strings.ToLower(clean)
		if _, ok := seen[key]; !ok {
			seen[key] = clean
		}
	}
	if explicit, err := s.explicitFolders(); err == nil {
		for _, p := range explicit {
			add(p)
		}
	}
	rows, err := s.db.Query(`SELECT folder FROM documents WHERE folder != '' AND scope != 'local'
		GROUP BY folder ORDER BY COUNT(*) DESC, MAX(updated_at) DESC LIMIT ?`, limit)
	if err == nil {
		defer rows.Close()
		for rows.Next() {
			var f string
			if rows.Scan(&f) == nil {
				add(f)
			}
		}
	}
	out := make([]string, 0, len(seen))
	for _, v := range seen {
		out = append(out, v)
	}
	sort.Slice(out, func(i, j int) bool {
		return strings.ToLower(out[i]) < strings.ToLower(out[j])
	})
	if len(out) > limit {
		out = out[:limit]
	}
	return out
}

func (s *Store) explicitFolders() ([]string, error) {
	rows, err := s.db.Query(`SELECT path FROM document_folders ORDER BY LOWER(path) ASC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []string{}
	for rows.Next() {
		var p string
		if rows.Scan(&p) == nil && p != "" {
			out = append(out, p)
		}
	}
	return out, rows.Err()
}

// CreateFolder registers an explicit folder path and creates its directory on disk inside the documents root.
func (s *Store) CreateFolder(rawPath string) (string, error) {
	clean, err := SanitizeFolderPath(rawPath)
	if err != nil {
		return "", err
	}
	if clean == "" {
		return "", errors.New("folder path is required")
	}
	if err := s.mkdirAllRel(clean); err != nil {
		return "", err
	}
	now := time.Now().UTC().Format(time.RFC3339)
	if _, err := s.db.Exec(
		`INSERT INTO document_folders(path, created_at) VALUES(?, ?) ON CONFLICT(path) DO NOTHING`,
		clean, now,
	); err != nil {
		return "", err
	}
	s.gen.Add(1)
	return clean, nil
}

func escapeLike(s string) string {
	return strings.NewReplacer(`\`, `\\`, `%`, `\%`, `_`, `\_`).Replace(s)
}

// DeleteFolder removes an empty folder entry and its empty directory on disk.
func (s *Store) DeleteFolder(rawPath string) error {
	clean, err := SanitizeFolderPath(rawPath)
	if err != nil {
		return err
	}
	if clean == "" {
		return errors.New("folder path is required")
	}
	prefix := escapeLike(clean) + "/%"
	var count int
	if err := s.db.QueryRow(
		`SELECT COUNT(*) FROM documents WHERE LOWER(folder) = LOWER(?) OR LOWER(folder) LIKE LOWER(?) ESCAPE '\'`,
		clean, prefix,
	).Scan(&count); err != nil {
		return err
	}
	if count > 0 {
		return errors.New("folder is not empty")
	}
	if _, err := s.db.Exec(
		`DELETE FROM document_folders WHERE LOWER(path) = LOWER(?) OR LOWER(path) LIKE LOWER(?) ESCAPE '\'`,
		clean, prefix,
	); err != nil {
		return err
	}
	_ = s.removeRel(clean)
	s.removeEmptyParentsRel(path.Dir(clean))
	s.gen.Add(1)
	return nil
}

// MoveDocument moves one document into targetFolder on disk, records an undo snapshot, and learns sender -> folder.
func (s *Store) MoveDocument(id, targetFolder, actor string) (Document, error) {
	clean, err := SanitizeFolderPath(targetFolder)
	if err != nil {
		return Document{}, err
	}
	if clean == "" {
		return Document{}, errors.New("target folder is required")
	}
	return s.UpdateFields(id, FieldPatch{Folder: &clean}, actor)
}

func (s *Store) relocateToFolder(d *Document) error {
	targetRel := s.filedRelPath(*d)
	if targetRel != d.RelPath {
		oldDir := path.Dir(strings.ReplaceAll(d.RelPath, "\\", "/"))
		movedRel, err := s.moveFile(d.RelPath, targetRel)
		if err != nil {
			return err
		}
		d.RelPath = movedRel
		s.removeEmptyParentsRel(oldDir)
	}
	if d.State == StateNeedsYou && !DocNeedsAttention(*d) {
		d.State = StateFiled
		d.ErrorReason = ""
	}
	return nil
}

func computeCounts(all []Document) Counts {
	c := Counts{All: len(all), ByType: map[string]int{}, Folders: map[string]int{}}
	for _, d := range all {
		if d.State != StateFiled {
			c.Inbox++
		}
		if d.Deadline != "" {
			c.Deadlines++
		}
		if DocNeedsAttention(d) {
			c.Attention++
		}
		if d.PastRetention {
			c.PastRetention++
		}
		if d.DuplicateOf != "" {
			c.Duplicates++
		}
		t := d.DocType
		if t == "" {
			t = "Other"
		}
		c.ByType[t]++
		if d.Folder != "" && d.DuplicateOf == "" && d.VersionOf == "" && d.State != StateFailed {
			for _, anc := range folderAncestors(d.Folder) {
				c.Folders[anc]++
			}
		}
	}
	return c
}

func matchesFilter(d Document, f Filter, now time.Time) bool {
	if f.DocType != "" && !strings.EqualFold(d.DocType, f.DocType) {
		return false
	}
	if f.Folder != "" {
		return matchesFolderFilter(d, f, now)
	}
	return matchesViewFilter(d, f.View, now)
}

func matchesFolderFilter(d Document, f Filter, now time.Time) bool {
	if !folderMatches(d.Folder, f.Folder) {
		return false
	}
	if f.View == "" || f.View == "folder" || f.View == "all" {
		return d.DuplicateOf == "" && d.VersionOf == "" && d.State != StateFailed
	}
	return matchesViewFilter(d, f.View, now)
}

func matchesViewFilter(d Document, view string, now time.Time) bool {
	switch view {
	case "", "all":
		return true
	case "inbox":
		return d.State != StateFiled
	case "attention":
		return DocNeedsAttention(d)
	case "deadlines":
		return d.Deadline != ""
	case "folder":
		return false
	case "past_retention":
		return d.PastRetention
	case "duplicates":
		return d.DuplicateOf != ""
	case "unpaid_month":
		return isUnpaidThisMonth(d, now)
	case "tax_2025":
		return strings.EqualFold(d.DocType, "Tax") && strings.HasPrefix(d.DocDate, "2025")
	default:
		return true
	}
}

func isUnpaidThisMonth(d Document, now time.Time) bool {
	ym := now.Format("2006-01")
	return d.State != StateFiled && d.Amount != "" && (strings.HasPrefix(d.Deadline, ym) || strings.HasPrefix(d.DocDate, ym))
}
