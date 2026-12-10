// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"slices"
)

// Delete moves a page and the pages below it into the hidden trash folder; the journal can bring them back. When
// child pages would go too, the caller must say so with withChildren.
func (s *Store) Delete(p string, withChildren bool) (Entry, error) {
	return s.DeleteAs(Actor{}, p, withChildren)
}

// DeleteAs is Delete made by an actor.
func (s *Store) DeleteAs(a Actor, p string, withChildren bool) (Entry, error) {
	segs, err := ParsePage(p)
	if err != nil {
		return Entry{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	id, n, err := s.trash(segs, withChildren)
	if err != nil {
		return Entry{}, err
	}
	return s.record(a, Entry{ID: id, Op: "delete", Path: dirOf(segs), Pages: n, Trash: id})
}

// trash moves the page into trash/<id>/ and returns that id and the number of pages.
func (s *Store) trash(segs []string, withChildren bool) (string, int, error) {
	if _, err := s.must(segs); err != nil {
		return "", 0, err
	}
	all, err := s.pages(true)
	if err != nil {
		return "", 0, err
	}
	n := 0
	for _, a := range all {
		if isPrefix(dirOf(a), dirOf(segs)) {
			n++
		}
	}
	if n > 1 && !withChildren {
		return "", 0, &HasChildrenError{Count: n - 1}
	}
	id, err := newID()
	if err != nil {
		return "", 0, err
	}
	base := histTrash + "/" + id
	if err := s.mkdirAll(base); err != nil {
		return "", 0, err
	}
	for _, m := range trashMoves(segs, base) {
		if err := s.renameIf(m[0], m[1]); err != nil {
			return "", 0, err
		}
	}
	return id, n, nil
}

// trashMoves pairs the places of a page with their places in a trash folder.
func trashMoves(segs []string, base string) [][2]string {
	return [][2]string{
		{fileOf(segs), base + "/page.md"}, {dirOf(segs), base + "/pages"},
		{vpage(segs), base + "/vpage"}, {vkids(segs), base + "/vkids"},
	}
}

// RestoreDeleted brings back the pages of a delete entry, if the place is free and the parent page exists.
func (s *Store) RestoreDeleted(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.reloadJournalIfChangedLocked(); err != nil {
		return err
	}
	i := slices.IndexFunc(s.journal, func(e Entry) bool { return e.ID == id })
	if i < 0 {
		return ErrNotFound
	}
	return s.restore(i)
}

func (s *Store) restore(i int) error {
	e := s.journal[i]
	if e.Op != "delete" || e.Undone || !isValidTrashID(e.Trash) {
		return ErrConflict
	}
	segs, err := ParsePage(e.Path)
	if err != nil {
		return err
	}
	if len(segs) > 1 {
		if _, err := s.must(segs[:len(segs)-1]); err != nil {
			return ErrConflict
		}
	}
	if err := s.freeName(segs[:len(segs)-1], segs[len(segs)-1], ""); err != nil {
		return ErrConflict
	}
	base := histTrash + "/" + e.Trash
	for _, m := range trashMoves(segs, base) {
		if err := s.renameIf(m[1], m[0]); err != nil {
			return err
		}
	}
	_ = s.root.RemoveAll(base)
	s.journal[i].Undone = true
	if err := s.saveJournal(); err != nil {
		s.journal[i].Undone = false
		return err
	}
	return nil
}

// Undo takes back the newest operation that is not undone yet. It goes back one operation at a time, so that the
// paths in the journal still match the tree.
func (s *Store) Undo() (Entry, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.undoLocked()
}

func (s *Store) undoLocked() (Entry, error) {
	if err := s.reloadJournalIfChangedLocked(); err != nil {
		return Entry{}, err
	}
	i := len(s.journal) - 1
	for i >= 0 && s.journal[i].Undone {
		i--
	}
	if i < 0 {
		return Entry{}, ErrNotFound
	}
	e := s.journal[i]
	var err error
	switch e.Op {
	case "save":
		err = s.undoSave(e)
	case "create":
		err = s.undoCreate(i)
	case "delete":
		err = s.restore(i)
		return e, err
	default:
		err = s.undoMove(e)
	}
	if err != nil {
		return Entry{}, err
	}
	s.journal[i].Undone = true
	if err := s.saveJournal(); err != nil {
		s.journal[i].Undone = false
		return Entry{}, err
	}
	return e, nil
}

func (s *Store) undoSave(e Entry) error {
	segs, err := ParsePage(e.Path)
	if err != nil {
		return err
	}
	cur, err := s.page(segs)
	if err != nil {
		return ErrConflict
	}
	after, err := s.readVersion(segs, e.After)
	if err != nil || cur.Text != after {
		return ErrConflict // edited since: nothing to take back safely
	}
	text := ""
	if e.Before != "" {
		if text, err = s.readVersion(segs, e.Before); err != nil {
			return ErrConflict
		}
	}
	return s.saveLocked(Actor{}, segs, cur, text, false)
}

// undoCreate moves the new page to the trash; the entry keeps the trash folder, so a created page is not lost.
func (s *Store) undoCreate(i int) error {
	segs, err := ParsePage(s.journal[i].Path)
	if err != nil {
		return err
	}
	id, _, err := s.trash(segs, true)
	if err != nil {
		return ErrConflict
	}
	s.journal[i].Trash = id
	return nil
}

func (s *Store) undoMove(e Entry) error {
	from, err := ParsePage(e.To)
	if err != nil {
		return err
	}
	to, err := ParsePage(e.Path)
	if err != nil {
		return err
	}
	if _, err := s.check(from, to); err != nil {
		return ErrConflict
	}
	return s.relocate(from, to)
}
