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

// LastCalcAnswer returns the latest numeric result from the chat's live calculator block, if any.
func (s *Store) LastCalcAnswer(chat string) (*float64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return nil, err
	}
	for i := range f.Blocks {
		if !f.Blocks[i].Deleted && f.Blocks[i].Type == Calculator {
			return blockLastAnswer(f.Blocks[i].Content), nil
		}
	}
	return nil, nil
}

// RecordCalc maintains one persistent calculator block per chat.
// When expr is empty, it opens (or returns) the existing calculator block without creating duplicates.
// When expr is non-empty, it evaluates expr against the chat's previous answer and appends the result to History.
func (s *Store) RecordCalc(chat, by, expr, note string) (Block, CalcEntry, error) {
	if !checkBy(by) {
		return Block{}, CalcEntry{}, ErrInvalid
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := s.load(chat)
	if err != nil {
		return Block{}, CalcEntry{}, err
	}
	idx := findLiveCalculator(f.Blocks)
	rawTrim := strings.TrimSpace(expr)
	if utf8.RuneCountInString(rawTrim) > MaxCalcExpression {
		return Block{}, CalcEntry{}, fmt.Errorf("expression exceeds %d characters", MaxCalcExpression)
	}
	trimmed := cleanLine(rawTrim, MaxCalcExpression)
	if trimmed == "" {
		return s.ensureEmptyCalculator(chat, by, &f, idx)
	}
	var prev *float64
	if idx >= 0 {
		prev = blockLastAnswer(f.Blocks[idx].Content)
	}
	_, formatted, err := EvalCalc(trimmed, prev)
	if err != nil {
		return Block{}, CalcEntry{}, err
	}
	entry := CalcEntry{
		Expression: trimmed,
		Result:     formatted,
		Note:       cleanLine(note, MaxCalcNote),
	}
	at := s.now()
	if idx >= 0 {
		b := &f.Blocks[idx]
		hist := append(b.Content.History, entry)
		if len(hist) > MaxCalcHistory {
			hist = hist[len(hist)-MaxCalcHistory:]
		}
		b.Content = Content{Expression: entry.Expression, Result: entry.Result, History: hist}
		addVersion(b, by, "edited", at)
		return b.View(), entry, s.save(chat, f)
	}
	if live(f) >= MaxBlocks {
		return Block{}, CalcEntry{}, ErrFull
	}
	b := Block{
		ID:      newID(),
		Type:    Calculator,
		Title:   "Calculator",
		By:      by,
		Content: Content{Expression: entry.Expression, Result: entry.Result, History: []CalcEntry{entry}},
		Created: at,
	}
	addVersion(&b, by, "created", at)
	f.Blocks = append(f.Blocks, b)
	return b.View(), entry, s.save(chat, f)
}

func (s *Store) ensureEmptyCalculator(chat, by string, f *file, idx int) (Block, CalcEntry, error) {
	if idx >= 0 {
		return f.Blocks[idx].View(), CalcEntry{}, nil
	}
	if live(*f) >= MaxBlocks {
		return Block{}, CalcEntry{}, ErrFull
	}
	at := s.now()
	b := Block{
		ID:      newID(),
		Type:    Calculator,
		Title:   "Calculator",
		By:      by,
		Content: Content{},
		Created: at,
	}
	addVersion(&b, by, "created", at)
	f.Blocks = append(f.Blocks, b)
	return b.View(), CalcEntry{}, s.save(chat, *f)
}

func findLiveCalculator(blocks []Block) int {
	for i := range blocks {
		if !blocks[i].Deleted && blocks[i].Type == Calculator {
			return i
		}
	}
	return -1
}

func blockLastAnswer(c Content) *float64 {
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
