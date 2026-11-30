package notes

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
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

func (s *Store) loadJournal() error {
	data, err := s.readFileMax(journalFile, 8<<20)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	return json.Unmarshal(data, &s.journal)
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
	s.journal = append(s.journal, e)
	for len(s.journal) > MaxJournal {
		if old := s.journal[0]; old.Trash != "" {
			_ = s.root.RemoveAll(histTrash + "/" + old.Trash)
		}
		s.journal = s.journal[1:]
	}
	return s.saveJournal()
}

func (s *Store) saveJournal() error {
	s.gen.Add(1)
	data, err := json.Marshal(s.journal)
	if err != nil {
		return err
	}
	return s.writeFile(journalFile, data)
}

// Journal returns the operations, newest first.
func (s *Store) Journal() []Entry {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]Entry, len(s.journal))
	for i, e := range s.journal {
		out[len(out)-1-i] = e
	}
	return out
}
