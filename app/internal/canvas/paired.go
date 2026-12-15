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
type PairedStore struct {
	s *Store
	// allow is the caller's extra visibility rule (source and document scope). It runs under the store lock on the
	// stored content, so a scope change between a handler's check and the write cannot slip through. nil allows all.
	allow func(Content) bool
}

// Paired returns the paired-device view of the store.
func (s *Store) Paired() PairedStore { return PairedStore{s: s} }

// PairedAllowing is Paired with an extra visibility rule that runs under the store lock for every write.
func (s *Store) PairedAllowing(allow func(Content) bool) PairedStore {
	return PairedStore{s: s, allow: allow}
}

func (p PairedStore) opts(rev int) changeOpts {
	return changeOpts{rev: rev, denyLocal: true, allow: p.allow}
}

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
	return p.s.edit(chat, id, by, title, c, p.opts(rev))
}

// Delete hides a non-local widget only.
func (p PairedStore) Delete(chat, id, by string) error {
	_, err := p.s.changeGuarded(chat, id, by, "deleted", p.opts(0), func(w *Widget) error { w.Deleted = true; return nil })
	return err
}

// Undelete brings back a deleted non-local widget only.
func (p PairedStore) Undelete(chat, id, by string) (Widget, error) {
	return p.s.changeGuarded(chat, id, by, "brought back", p.opts(0), func(w *Widget) error { w.Deleted = false; return nil })
}

// Restore makes an earlier version current when the widget and that version are both visible.
func (p PairedStore) Restore(chat, id, by, version string) (Widget, error) {
	return p.s.changeGuarded(chat, id, by, "restored", p.opts(0), func(w *Widget) error { return restoreVersion(w, version, p.allow) })
}

// MoveAmong moves a visible widget; to counts only the widgets the paired device can see.
func (p PairedStore) MoveAmong(chat, id string, to int) error {
	visible := func(w Widget) bool { return !w.Content.Local && (p.allow == nil || p.allow(w.Content)) }
	return p.s.moveAmong(chat, id, to, visible, func(w Widget) bool { return !visible(w) })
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
