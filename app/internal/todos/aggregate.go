// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package todos

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
)

var reCheckboxLine = regexp.MustCompile(`^(\s*[-*+]\s+\[)([ xX])(\]\s+)(.+?)\s*$`)

func noteTodoID(pagePath string, lineNo int) string {
	sum := sha256.Sum256([]byte(pagePath + "#" + strconv.Itoa(lineNo)))
	return "note:" + hex.EncodeToString(sum[:8])
}

func docTodoID(docID string) string {
	return "doc:" + docID
}

func parseNoteRef(ref string) (string, int, bool) {
	idx := strings.LastIndex(ref, "#")
	if idx <= 0 || idx >= len(ref)-1 {
		return "", 0, false
	}
	lineNo, err := strconv.Atoi(ref[idx+1:])
	if err != nil || lineNo < 1 {
		return "", 0, false
	}
	return ref[:idx], lineNo, true
}

// scanNoteTodos scans all non-local Markdown notes for "- [ ]" and "- [x]" checkbox items.
func scanNoteTodos(ns *notes.Store, now time.Time) []Todo {
	if ns == nil {
		return nil
	}
	stamps, err := ns.Stamps()
	if err != nil {
		return nil
	}
	var out []Todo
	for _, st := range stamps {
		pg, err := ns.Page(st.Path)
		if err != nil || pg.Virtual || pg.Scope == notes.ScopeLocal {
			continue
		}
		out = append(out, extractNoteCheckboxes(pg, now)...)
	}
	return out
}

func extractNoteCheckboxes(pg notes.Page, now time.Time) []Todo {
	lines := strings.Split(strings.ReplaceAll(pg.Text, "\r\n", "\n"), "\n")
	inFence := false
	start := skipFrontmatter(lines)
	defaultList := topFolderOf(pg.Path)
	var out []Todo
	for i := start; i < len(lines); i++ {
		trimmed := strings.TrimSpace(lines[i])
		if strings.HasPrefix(trimmed, "```") || strings.HasPrefix(trimmed, "~~~") {
			inFence = !inFence
			continue
		}
		if inFence {
			continue
		}
		m := reCheckboxLine.FindStringSubmatch(lines[i])
		if len(m) != 5 {
			continue
		}
		title := cleanSpaces(m[4])
		if title == "" {
			continue
		}
		lineNo := i + 1
		dueDate := inlineISODate(title)
		bucket, label := BucketForDate(dueDate, now)
		out = append(out, Todo{
			ID:          noteTodoID(pg.Path, lineNo),
			Title:       truncateRunes(title, MaxTitle),
			DueDate:     dueDate,
			DueBucket:   bucket,
			DueLabel:    label,
			ListName:    defaultList,
			Done:        m[2] == "x" || m[2] == "X",
			Subtasks:    []Subtask{},
			SourceKind:  SourceNote,
			SourceRef:   fmt.Sprintf("%s#%d", pg.Path, lineNo),
			SourceLabel: "Note · " + pg.Name,
			Excerpt:     noteExcerpt(lines, i, pg.Path),
			Scope:       ScopeShared,
			CreatedAt:   now,
			UpdatedAt:   now,
		})
	}
	return out
}

func skipFrontmatter(lines []string) int {
	if len(lines) == 0 || strings.TrimSpace(lines[0]) != "---" {
		return 0
	}
	for i := 1; i < len(lines) && i < 40; i++ {
		t := strings.TrimSpace(lines[i])
		if t == "---" || t == "..." {
			return i + 1
		}
	}
	return 0
}

func topFolderOf(pagePath string) string {
	seg, _, ok := strings.Cut(pagePath, "/")
	if !ok {
		return ""
	}
	return seg
}

func inlineISODate(s string) string {
	m := reISODate.FindStringSubmatch(s)
	if len(m) < 2 {
		return ""
	}
	if _, err := time.Parse("2006-01-02", m[1]); err != nil {
		return ""
	}
	return m[1]
}

func noteExcerpt(lines []string, idx int, pagePath string) string {
	var heading, prose string
	for j := idx - 1; j >= 0 && j >= idx-8; j-- {
		t := strings.TrimSpace(lines[j])
		if t == "" {
			continue
		}
		if strings.HasPrefix(t, "#") {
			if heading == "" {
				heading = strings.TrimSpace(strings.TrimLeft(t, "#"))
			}
			break
		}
		if prose == "" && !reCheckboxLine.MatchString(lines[j]) {
			prose = t
		}
	}
	var parts []string
	if heading != "" {
		parts = append(parts, heading)
	}
	if prose != "" {
		parts = append(parts, prose)
	}
	if len(parts) == 0 {
		return "From " + pagePath
	}
	return truncateRunes(strings.Join(parts, " · "), MaxExcerpt)
}

// syncNoteCheckbox writes a checkbox toggle or title edit back to the originating Markdown page.
func syncNoteCheckbox(ns *notes.Store, sourceRef, prevTitle string, done bool, newTitle *string) error {
	if ns == nil {
		return ErrNotFound
	}
	pagePath, lineNo, ok := parseNoteRef(sourceRef)
	if !ok {
		return ErrInvalid
	}
	pg, err := ns.Page(pagePath)
	if err != nil {
		return err
	}
	if pg.Scope == notes.ScopeLocal {
		return ErrLocalHidden
	}
	hasCRLF := strings.Contains(pg.Text, "\r\n")
	norm := strings.ReplaceAll(pg.Text, "\r\n", "\n")
	lines := strings.Split(norm, "\n")
	target := findCheckboxLineIndex(lines, lineNo-1, prevTitle)
	if target < 0 {
		return ErrNotFound
	}
	m := reCheckboxLine.FindStringSubmatch(lines[target])
	mark := " "
	if done {
		mark = "x"
	}
	text := m[4]
	if newTitle != nil {
		text = *newTitle
	}
	lines[target] = m[1] + mark + m[3] + text
	out := strings.Join(lines, "\n")
	if hasCRLF {
		out = strings.ReplaceAll(out, "\n", "\r\n")
	}
	_, err = ns.SaveAs(notes.Actor{By: "user", Label: "Todo sync"}, pagePath, out, pg.Rev)
	return err
}

func findCheckboxLineIndex(lines []string, hintIdx int, prevTitle string) int {
	want := cleanSpaces(prevTitle)
	if want == "" {
		return -1
	}
	start := skipFrontmatter(lines)
	inFence := false
	matchedIdx := -1
	matches := 0
	for i := start; i < len(lines); i++ {
		trimmed := strings.TrimSpace(lines[i])
		if strings.HasPrefix(trimmed, "```") || strings.HasPrefix(trimmed, "~~~") {
			inFence = !inFence
			continue
		}
		if inFence {
			continue
		}
		m := reCheckboxLine.FindStringSubmatch(lines[i])
		if len(m) != 5 || !strings.EqualFold(cleanSpaces(m[4]), want) {
			continue
		}
		if i == hintIdx {
			return i
		}
		matchedIdx = i
		matches++
	}
	if matches == 1 {
		return matchedIdx
	}
	return -1
}

// scanDocumentTodos aggregates deadlines from all non-local documents without N+1 per-document reads.
func scanDocumentTodos(ds *documents.Store, now time.Time) []Todo {
	if ds == nil {
		return nil
	}
	items, err := ds.Deadlines(now)
	if err != nil {
		return nil
	}
	out := make([]Todo, 0, len(items))
	for _, it := range items {
		out = append(out, documentTodoFromItem(it, now))
	}
	return out
}

func documentTodoFromItem(it documents.DeadlineItem, now time.Time) Todo {
	bucket, label := BucketForDate(it.Date, now)
	return Todo{
		ID:          docTodoID(it.DocID),
		Title:       docTodoTitle(it),
		DueDate:     it.Date,
		DueBucket:   bucket,
		DueLabel:    label,
		ListName:    docTodoList(it.RelPath, it.DocType),
		Done:        false,
		Subtasks:    []Subtask{},
		SourceKind:  SourceDoc,
		SourceRef:   it.DocID,
		SourceLabel: docTodoSourceLabel(it.RelPath, it.DocType),
		Excerpt:     docTodoExcerpt(it),
		Scope:       ScopeShared,
		CreatedAt:   parseDocTime(it.CreatedAt, now),
		UpdatedAt:   parseDocTime(it.UpdatedAt, now),
	}
}

func findDocumentTodoByID(ds *documents.Store, docID string, now time.Time) (Todo, bool) {
	if ds == nil || strings.TrimSpace(docID) == "" {
		return Todo{}, false
	}
	d, err := ds.Get(docID)
	if err != nil || d.IsLocal() || strings.TrimSpace(d.Deadline) == "" {
		return Todo{}, false
	}
	if _, err := time.Parse("2006-01-02", d.Deadline); err != nil {
		return Todo{}, false
	}
	return documentTodoFromItem(documents.DeadlineItem{
		DocID:       d.ID,
		Title:       d.Title,
		Sender:      d.Sender,
		DocType:     d.DocType,
		RelPath:     d.RelPath,
		Date:        d.Deadline,
		Calculation: d.DeadlineCalc,
		Amount:      d.Amount,
		Currency:    d.Currency,
		State:       d.State,
		CreatedAt:   d.CreatedAt,
		UpdatedAt:   d.UpdatedAt,
	}, now), true
}

func findNoteTodoByID(ns *notes.Store, id, sourceRefHint string, now time.Time) (Todo, bool) {
	if ns == nil {
		return Todo{}, false
	}
	if pagePath, _, ok := parseNoteRef(sourceRefHint); ok {
		if pg, err := ns.Page(pagePath); err == nil && !pg.Virtual && pg.Scope != notes.ScopeLocal {
			for _, nt := range extractNoteCheckboxes(pg, now) {
				if nt.ID == id {
					return nt, true
				}
			}
		}
	}
	for _, nt := range scanNoteTodos(ns, now) {
		if nt.ID == id {
			return nt, true
		}
	}
	return Todo{}, false
}

func parseDocTime(raw string, fallback time.Time) time.Time {
	for _, layout := range []string{time.RFC3339Nano, time.RFC3339} {
		if t, err := time.Parse(layout, strings.TrimSpace(raw)); err == nil {
			return t
		}
	}
	return fallback
}

func docFolderOf(relPath string) string {
	norm := strings.ReplaceAll(strings.TrimSpace(relPath), "\\", "/")
	idx := strings.LastIndex(norm, "/")
	if idx <= 0 {
		return ""
	}
	folder := strings.TrimPrefix(norm[:idx], "./")
	if folder == "" || folder == "." || strings.EqualFold(folder, "inbox") {
		return ""
	}
	return folder
}

func docTodoTitle(it documents.DeadlineItem) string {
	title := cleanSpaces(it.Title)
	if title == "" {
		title = cleanSpaces(it.DocType + " deadline")
	}
	if it.Amount != "" && !strings.Contains(title, it.Amount) {
		amt := strings.TrimSpace(it.Amount + " " + it.Currency)
		title = fmt.Sprintf("%s (%s)", title, amt)
	}
	return truncateRunes(title, MaxTitle)
}

func docTodoList(relPath, docType string) string {
	folder := docFolderOf(relPath)
	if seg := topFolderOf(folder); seg != "" {
		return seg
	}
	if folder != "" {
		return folder
	}
	return strings.TrimSpace(docType)
}

func docTodoSourceLabel(relPath, docType string) string {
	if folder := docFolderOf(relPath); folder != "" {
		return strings.ReplaceAll(folder, "/", " / ")
	}
	if strings.TrimSpace(docType) != "" {
		return "Document · " + strings.TrimSpace(docType)
	}
	return "Document"
}

func docTodoExcerpt(it documents.DeadlineItem) string {
	var parts []string
	if strings.TrimSpace(it.Sender) != "" {
		parts = append(parts, strings.TrimSpace(it.Sender))
	}
	if strings.TrimSpace(it.Amount) != "" {
		parts = append(parts, strings.TrimSpace(it.Amount+" "+it.Currency))
	}
	if strings.TrimSpace(it.Date) != "" {
		parts = append(parts, "Due "+strings.TrimSpace(it.Date))
	}
	if strings.TrimSpace(it.Calculation) != "" {
		parts = append(parts, strings.TrimSpace(it.Calculation))
	}
	return truncateRunes(strings.Join(parts, " · "), MaxExcerpt)
}

func isRowHidden(ov storedRow) bool {
	return ov.dismissed || ov.todo.DeletedAt != "" || ov.todo.Scope == ScopeLocal
}

func (s *Store) getByID(id string) (Todo, error) {
	s.mu.Lock()
	ns, ds, now := s.notes, s.docs, s.now()
	ov, hasOv, err := s.loadStoredByIDLocked(id, now)
	s.mu.Unlock()
	if err != nil {
		return Todo{}, err
	}
	if hasOv && isRowHidden(ov) {
		return Todo{}, ErrNotFound
	}
	if strings.HasPrefix(id, "doc:") {
		return getDocTodoByID(ds, strings.TrimPrefix(id, "doc:"), ov, now)
	}
	if strings.HasPrefix(id, "note:") {
		return getNoteTodoByID(ns, id, ov, now)
	}
	if !hasOv || ov.todo.SourceKind == SourceNote || ov.todo.SourceKind == SourceDoc {
		return Todo{}, ErrNotFound
	}
	return ov.todo, nil
}

func getDocTodoByID(ds *documents.Store, docID string, ov storedRow, now time.Time) (Todo, error) {
	dt, ok := findDocumentTodoByID(ds, docID, now)
	if !ok {
		return Todo{}, ErrNotFound
	}
	if merged, visible := mergeVirtual(dt, ov, false, now); visible {
		return merged, nil
	}
	return Todo{}, ErrNotFound
}

func getNoteTodoByID(ns *notes.Store, id string, ov storedRow, now time.Time) (Todo, error) {
	nt, ok := findNoteTodoByID(ns, id, ov.todo.SourceRef, now)
	if !ok {
		return Todo{}, ErrNotFound
	}
	if merged, visible := mergeVirtual(nt, ov, true, now); visible {
		return merged, nil
	}
	return Todo{}, ErrNotFound
}

func truncateRunes(s string, limit int) string {
	if utf8.RuneCountInString(s) <= limit {
		return s
	}
	r := []rune(s)
	return string(r[:limit-1]) + "…"
}
