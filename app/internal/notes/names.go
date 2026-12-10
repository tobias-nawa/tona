// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package notes keeps the notes of tona-app as plain Markdown files: Page.md plus a folder Page/ for its child pages.
// Every path that reaches the disk goes through ParsePath and an os.Root, so nothing outside the notes folder is ever
// opened.
package notes

import (
	"errors"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Limits that keep a page readable in one go and stop a runaway request from filling the disk.
const (
	MaxNameRunes = 80
	MaxDepth     = 8
	MaxNoteBytes = 256 << 10 // bytes of text per page
	MaxPages     = 5000
	MaxVersions  = 200 // per page; the oldest go first
	MaxJournal   = 200 // operations the undo journal keeps
	maxPathBytes = 1024
)

var (
	// ErrInvalid is returned for a name, path or text the rules refuse.
	ErrInvalid = errors.New("invalid name, path or text")
	// ErrNotFound is returned for a page, version or journal entry that does not exist.
	ErrNotFound = errors.New("not found")
	// ErrExists is returned when the name is taken in that folder (names compare without case).
	ErrExists = errors.New("name already taken")
	// ErrTooLarge is returned when a page exceeds MaxNoteBytes or the notes exceed MaxPages.
	ErrTooLarge = errors.New("too large")
	// ErrChanged is returned when the page changed since the caller read it.
	ErrChanged = errors.New("page changed since it was read")
	// ErrConflict is returned when an undo or restore no longer fits the current tree.
	ErrConflict = errors.New("no longer possible")
	// ErrUnsafe is returned for a symbolic link or other file the store refuses to follow.
	ErrUnsafe = errors.New("unsafe file")
)

// HasChildrenError is returned by Delete when child pages would go too and the caller did not say so.
type HasChildrenError struct{ Count int }

func (e *HasChildrenError) Error() string { return "the page has child pages" }

// reserved are the device names Windows refuses as file names, with or without an extension.
var reserved = map[string]bool{"CON": true, "PRN": true, "AUX": true, "NUL": true, "CONIN$": true, "CONOUT$": true}

// CleanName checks one page name and normalizes it to Unicode NFC so macOS NFD and Linux/Windows NFC names agree.
func CleanName(s string) (string, error) {
	if !utf8.ValidString(s) {
		return "", ErrInvalid
	}
	s = NormalizeNFC(s)
	n := utf8.RuneCountInString(s)
	if n == 0 || n > MaxNameRunes {
		return "", ErrInvalid
	}
	prev := ' '
	for _, r := range s {
		if !nameRune(r) || (r == ' ' && prev == ' ') {
			return "", ErrInvalid
		}
		prev = r
	}
	if s[0] == ' ' || s[0] == '.' || s[len(s)-1] == ' ' || s[len(s)-1] == '.' {
		return "", ErrInvalid
	}
	if strings.HasSuffix(strings.ToLower(s), ".md") || reservedName(s) {
		return "", ErrInvalid
	}
	return s, nil
}

// nameRune: letters, digits, marks and a few plain signs. No separators, no characters a file system treats
// specially, nothing invisible. "~" is left out on purpose: the version store uses it for its own folders.
func nameRune(r rune) bool {
	switch r {
	case ' ', '-', '_', '.', ',', '(', ')', '\'':
		return true
	}
	return unicode.IsLetter(r) || unicode.IsDigit(r) || unicode.IsMark(r)
}

func reservedName(s string) bool {
	base := strings.ToUpper(strings.TrimRight(strings.SplitN(s, ".", 2)[0], " "))
	if reserved[base] {
		return true
	}
	if len(base) == 4 && (strings.HasPrefix(base, "COM") || strings.HasPrefix(base, "LPT")) {
		return base[3] >= '0' && base[3] <= '9'
	}
	return false
}

// ParsePath splits a page path such as "Projects/Plan" into checked names. The empty path is the top level and
// returns no names.
func ParsePath(p string) ([]string, error) {
	if p == "" {
		return nil, nil
	}
	if len(p) > maxPathBytes {
		return nil, ErrInvalid
	}
	segs := strings.Split(p, "/")
	if len(segs) > MaxDepth {
		return nil, ErrInvalid
	}
	for i, s := range segs {
		clean, err := CleanName(s)
		if err != nil {
			return nil, err
		}
		segs[i] = clean
	}
	return segs, nil
}

// ParsePage is ParsePath for a path that must name a page: the top level is refused.
func ParsePage(p string) ([]string, error) {
	segs, err := ParsePath(p)
	if err == nil && len(segs) == 0 {
		return nil, ErrInvalid
	}
	return segs, err
}

// CleanText checks the text of a page: valid UTF-8, no NUL, within MaxNoteBytes.
func CleanText(t string) error {
	if len(t) > MaxNoteBytes {
		return ErrTooLarge
	}
	if !utf8.ValidString(t) || strings.ContainsRune(t, 0) {
		return ErrInvalid
	}
	return nil
}

func isPrefix(path, dir string) bool {
	return path == dir || strings.HasPrefix(path, dir+"/")
}
