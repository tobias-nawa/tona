// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package canvas

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"unicode/utf8"
)

// LastCalcAnswer returns the latest numeric result from the chat's live calculator widget, if any.
func (s *Store) LastCalcAnswer(chat string) (*float64, error) {
	return s.lastCalcAnswer(chat, false)
}

func (s *Store) lastCalcAnswer(chat string, denyLocal bool) (*float64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return nil, err
	}
	for i := range f.Widgets {
		if !f.Widgets[i].Deleted && f.Widgets[i].Type == Calculator {
			if denyLocal && f.Widgets[i].Content.Local {
				return nil, ErrNotFound
			}
			return widgetLastAnswer(f.Widgets[i].Content), nil
		}
	}
	return nil, nil
}

// RecordCalc maintains one persistent calculator widget per chat.
// When expr is empty, it opens (or returns) the existing calculator widget without creating duplicates.
// When expr is non-empty, it evaluates expr against the chat's previous answer and appends the result to History.
func (s *Store) RecordCalc(chat, by, expr, note string) (Widget, CalcEntry, error) {
	return s.RecordCalcScoped(chat, by, expr, note, false)
}

// RecordCalcScoped behaves like RecordCalc while preserving or upgrading Content.Local when local is true.
func (s *Store) RecordCalcScoped(chat, by, expr, note string, local bool) (Widget, CalcEntry, error) {
	return s.recordCalc(chat, by, expr, note, local, false)
}

func (s *Store) recordCalc(chat, by, expr, note string, local, denyLocal bool) (Widget, CalcEntry, error) {
	if !checkBy(by) {
		return Widget{}, CalcEntry{}, ErrInvalid
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return Widget{}, CalcEntry{}, err
	}
	idx := findLiveCalculator(f.Widgets)
	if denyLocal && idx >= 0 && f.Widgets[idx].Content.Local {
		return Widget{}, CalcEntry{}, ErrNotFound
	}
	rawTrim := strings.TrimSpace(expr)
	if utf8.RuneCountInString(rawTrim) > MaxCalcExpression {
		return Widget{}, CalcEntry{}, fmt.Errorf("expression exceeds %d characters", MaxCalcExpression)
	}
	trimmed := cleanLine(rawTrim, MaxCalcExpression)
	if trimmed == "" {
		return s.ensureEmptyCalculator(chat, by, &f, idx, local)
	}
	var prev *float64
	if idx >= 0 {
		prev = widgetLastAnswer(f.Widgets[idx].Content)
	}
	_, formatted, err := EvalCalc(trimmed, prev)
	if err != nil {
		return Widget{}, CalcEntry{}, err
	}
	entry := CalcEntry{
		Expression: trimmed,
		Result:     formatted,
		Note:       cleanLine(note, MaxCalcNote),
	}
	at := s.now()
	if idx >= 0 {
		w := &f.Widgets[idx]
		hist := append(w.Content.History, entry)
		if len(hist) > MaxCalcHistory {
			hist = hist[len(hist)-MaxCalcHistory:]
		}
		w.Content = Content{Expression: entry.Expression, Result: entry.Result, History: hist, Local: w.Content.Local || local}
		addVersion(w, by, "edited", at)
		return w.View(), entry, s.save(chat, f)
	}
	if live(f) >= MaxWidgets {
		return Widget{}, CalcEntry{}, ErrFull
	}
	w := Widget{
		ID:      newID(),
		Type:    Calculator,
		Title:   "Calculator",
		By:      by,
		Content: Content{Expression: entry.Expression, Result: entry.Result, History: []CalcEntry{entry}, Local: local},
		Created: at,
	}
	addVersion(&w, by, "created", at)
	f.Widgets = append(f.Widgets, w)
	return w.View(), entry, s.save(chat, f)
}

func (s *Store) ensureEmptyCalculator(chat, by string, f *file, idx int, local bool) (Widget, CalcEntry, error) {
	if idx >= 0 {
		w := &f.Widgets[idx]
		if local && !w.Content.Local {
			w.Content.Local = true
			addVersion(w, by, "edited", s.now())
			return w.View(), CalcEntry{}, s.save(chat, *f)
		}
		return w.View(), CalcEntry{}, nil
	}
	if live(*f) >= MaxWidgets {
		return Widget{}, CalcEntry{}, ErrFull
	}
	at := s.now()
	w := Widget{
		ID:      newID(),
		Type:    Calculator,
		Title:   "Calculator",
		By:      by,
		Content: Content{Local: local},
		Created: at,
	}
	addVersion(&w, by, "created", at)
	f.Widgets = append(f.Widgets, w)
	return w.View(), CalcEntry{}, s.save(chat, *f)
}

func findLiveCalculator(widgets []Widget) int {
	for i := range widgets {
		if !widgets[i].Deleted && widgets[i].Type == Calculator {
			return i
		}
	}
	return -1
}

func widgetLastAnswer(c Content) *float64 {
	raw := strings.TrimSpace(c.Result)
	if raw == "" && len(c.History) > 0 {
		raw = strings.TrimSpace(c.History[len(c.History)-1].Result)
	}
	if raw == "" {
		return nil
	}
	v, err := strconv.ParseFloat(raw, 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return nil
	}
	return &v
}
