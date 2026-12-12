// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"time"
)

// Entry is one operation in the journal that undo walks back through, across all pages.
type Entry struct {
	ID     string    `json:"id"`
	Time   time.Time `json:"time"`
	Op     string    `json:"op"` // create, save, rename, move, delete
	Path   string    `json:"path"`
	To     string    `json:"to,omitempty"` // rename and move: the new path
	Pages  int       `json:"pages,omitempty"`
	Trash  string    `json:"trash,omitempty"` // delete: the folder under trash/ that holds the pages
	Before string    `json:"before,omitempty"`
	After  string    `json:"after,omitempty"` // save: version ids
	Undone bool      `json:"undone,omitempty"`
	By     string    `json:"by,omitempty"`    // "model" for a change made by the chat; empty for the user
	Task   string    `json:"task,omitempty"`  // the chat task the change belongs to; one undo takes the whole task back
	Label  string    `json:"label,omitempty"` // what the task was, for the page to say
}

// Actor says who makes a change. The zero value is the user.
type Actor struct {
	By, Task, Label string
}

func (a Actor) stamp(e *Entry) { e.By, e.Task, e.Label = a.By, a.Task, a.Label }

func newID() (string, error) {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	return hex.EncodeToString(b[:]), nil
}

func isValidTrashID(id string) bool {
	if len(id) != 16 {
		return false
	}
	for i := 0; i < len(id); i++ {
		c := id[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

func (s *Store) loadJournal() error {
	st, err := s.statStamp(journalFile)
	if err != nil {
		return err
	}
	if !st.exists {
		s.journal = nil
		s.journalStat = st
		return nil
	}
	data, err := s.readFileMax(journalFile, 8<<20)
	if errors.Is(err, os.ErrNotExist) {
		s.journal = nil
		s.journalStat = fileStamp{}
		return nil
	}
	if err != nil {
		return err
	}
	var entries []Entry
	if err := json.Unmarshal(data, &entries); err != nil {
		return err
	}
	for _, e := range entries {
		if e.Trash != "" && !isValidTrashID(e.Trash) {
			return fmt.Errorf("journal entry %q has invalid trash id", e.ID)
		}
	}
	s.journal = entries
	s.journalStat = st
	return nil
}

func (s *Store) reloadJournalIfChangedLocked() error {
	st, err := s.statStamp(journalFile)
	if err != nil {
		return err
	}
	if st == s.journalStat {
		return nil
	}
	if err := s.loadJournal(); err != nil {
		return err
	}
	s.gen.Add(1)
	return nil
}

// record appends an entry, saves the journal and drops what fell out of its size limit.
func (s *Store) record(a Actor, e Entry) (Entry, error) {
	a.stamp(&e)
	if e.ID == "" {
		id, err := newID()
		if err != nil {
			return e, err
		}
		e.ID = id
	}
	e.Time = s.now()
	return e, s.add(e)
}

func (s *Store) add(e Entry) error {
	if e.Trash != "" && !isValidTrashID(e.Trash) {
		return ErrInvalid
	}
	if err := s.reloadJournalIfChangedLocked(); err != nil {
		return err
	}
	next := make([]Entry, len(s.journal)+1)
	copy(next, s.journal)
	next[len(s.journal)] = e
	var dropTrash []string
	for len(next) > MaxJournal {
		if old := next[0]; old.Trash != "" && isValidTrashID(old.Trash) {
			dropTrash = append(dropTrash, old.Trash)
		}
		next = next[1:]
	}
	if err := s.writeJournal(next); err != nil {
		return err
	}
	s.journal = next
	s.gen.Add(1)
	for _, id := range dropTrash {
		_ = s.root.RemoveAll(histTrash + "/" + id)
	}
	return nil
}

func (s *Store) writeJournal(entries []Entry) error {
	data, err := json.Marshal(entries)
	if err != nil {
		return err
	}
	if err := s.writeFile(journalFile, data); err != nil {
		return err
	}
	if st, err := s.statStamp(journalFile); err == nil {
		s.journalStat = st
	}
	return nil
}

func (s *Store) saveJournal() error {
	if err := s.writeJournal(s.journal); err != nil {
		return err
	}
	s.gen.Add(1)
	return nil
}

// Journal returns the operations, newest first.
func (s *Store) Journal() []Entry {
	s.mu.Lock()
	defer s.mu.Unlock()
	_ = s.reloadJournalIfChangedLocked()
	out := make([]Entry, len(s.journal))
	for i, e := range s.journal {
		out[len(out)-1-i] = e
	}
	return out
}
