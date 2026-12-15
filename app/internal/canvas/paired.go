// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package canvas

import (
	"slices"
	"time"
)

// PairedStore is the view of a Store for a paired device. Every read and write treats local-scope widgets
// (Content.Local) as absent, and the check runs under the store lock, so a paired caller can neither read nor
// change local data through any canvas tool, whatever kind the widget is.
type PairedStore struct{ s *Store }

// Paired returns the paired-device view of the store.
func (s *Store) Paired() PairedStore { return PairedStore{s: s} }

// List returns the live widgets without local-scope ones.
func (p PairedStore) List(chat string) ([]Widget, error) {
	all, err := p.s.List(chat)
	if err != nil {
		return nil, err
	}
	return slices.DeleteFunc(all, func(w Widget) bool { return w.Content.Local }), nil
}

// Get returns a live non-local widget; a local one is reported as not found.
func (p PairedStore) Get(chat, id string) (Widget, error) {
	w, err := p.s.Get(chat, id)
	if err != nil {
		return Widget{}, err
	}
	if w.Content.Local {
		return Widget{}, ErrNotFound
	}
	return w, nil
}

// Add appends a widget; the new widget never replaces or reads an existing local one.
func (p PairedStore) Add(chat, by, typ, title string, c Content, after string) (Widget, error) {
	return p.s.Add(chat, by, typ, title, c, after)
}

// Edit changes a non-local widget only.
func (p PairedStore) Edit(chat, id, by string, title *string, c *Content, rev int) (Widget, error) {
	return p.s.edit(chat, id, by, title, c, changeOpts{rev: rev, denyLocal: true})
}

// Delete hides a non-local widget only.
func (p PairedStore) Delete(chat, id, by string) error {
	_, err := p.s.changeGuarded(chat, id, by, "deleted", changeOpts{denyLocal: true}, func(w *Widget) error { w.Deleted = true; return nil })
	return err
}

// LastCalcAnswer returns the previous answer of a non-local calculator; a local calculator is not found.
func (p PairedStore) LastCalcAnswer(chat string) (*float64, error) {
	return p.s.lastCalcAnswer(chat, true)
}

// RecordCalcScoped records into a non-local calculator; a local one is reported as not found.
func (p PairedStore) RecordCalcScoped(chat, by, expr, note string, local bool) (Widget, CalcEntry, error) {
	return p.s.recordCalc(chat, by, expr, note, local, true)
}

// FireClock fires a non-local clock only.
func (p PairedStore) FireClock(chat, id string, now time.Time) (Widget, bool, error) {
	return p.s.fireClock(chat, id, now, true)
}
