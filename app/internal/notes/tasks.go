// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

// A task is what one chat request did: every change it made carries the same task id, and one undo takes them all
// back, also across pages.

// editOf returns the model's task when the newest change that touched the page was made by the chat.
func (s *Store) editOf(path string) *Edit {
	_ = s.reloadJournalIfChangedLocked()
	for i := len(s.journal) - 1; i >= 0; i-- {
		e := s.journal[i]
		if e.Undone || (e.Path != path && e.To != path) {
			continue
		}
		if e.By != "model" || e.Task == "" {
			return nil
		}
		return &Edit{Task: e.Task, Label: e.Label, Time: e.Time}
	}
	return nil
}

// UndoTask takes back every change of a task. The task must be the newest work in the journal: when something else
// was done after it, nothing is changed and ErrConflict is returned.
func (s *Store) UndoTask(task string) (int, error) {
	if task == "" {
		return 0, ErrInvalid
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.reloadJournalIfChangedLocked(); err != nil {
		return 0, err
	}
	n, total := 0, 0
	for _, e := range s.journal {
		if e.Task == task && !e.Undone {
			total++
		}
	}
	if total == 0 {
		return 0, ErrNotFound
	}
	for i := len(s.journal) - 1; i >= 0 && n < total; i-- {
		switch {
		case s.journal[i].Undone:
		case s.journal[i].Task == task:
			n++
		default:
			return 0, ErrConflict
		}
	}
	for k := 0; k < n; k++ {
		if _, err := s.undoLocked(); err != nil {
			return k, err
		}
	}
	return n, nil
}

// TaskEntries counts the changes of a task that are not undone.
func (s *Store) TaskEntries(task string) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	_ = s.reloadJournalIfChangedLocked()
	n := 0
	for _, e := range s.journal {
		if e.Task == task && !e.Undone {
			n++
		}
	}
	return n
}
