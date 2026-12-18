// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"path/filepath"
	"time"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

// fixtureNow is the clock of the Todos store. The seeded documents carry fixed due dates (2025-03-31, 2026-04-14);
// with the wall clock each one that passes turns into an overdue todo and raises the rail badge. On this date only the
// 2025 invoice is overdue, so the badge stays at 3 (2 due today + 1 overdue) whenever the suite runs.
var fixtureNow = time.Date(2026, 4, 1, 12, 0, 0, 0, time.UTC)

func seedTodos(dir string, pages *notes.Store, docs *documents.Store) (*todos.Store, error) {
	st, err := todos.Open(filepath.Join(dir, "todos.db"))
	if err != nil {
		return nil, err
	}
	st.SetNow(func() time.Time { return fixtureNow })
	st.SetSources(pages, docs)
	for _, listName := range []string{"Work", "Finance", "Personal"} {
		if _, err := st.CreateList(listName); err != nil {
			_ = st.Close()
			return nil, err
		}
	}
	samples := []todos.CreateInput{
		{
			Title:     "Confirm Q2 handover slot with client",
			DueBucket: todos.BucketToday,
			ListName:  "Work",
			Subtasks: []todos.Subtask{
				{Text: "Check calendar slots", Done: true},
				{Text: "Send confirmation email", Done: false},
			},
		},
		{
			Title:     "Review quarterly cloud invoice",
			DueBucket: todos.BucketToday,
			ListName:  "Finance",
		},
		{
			Title:     "Send updated maintenance quote",
			DueBucket: todos.BucketTomorrow,
			ListName:  "Work",
		},
		{
			Title:     "Order replacement air filter",
			DueBucket: todos.BucketNone,
			ListName:  "Personal",
		},
	}
	for _, in := range samples {
		if _, err := st.Create(in); err != nil {
			_ = st.Close()
			return nil, err
		}
	}
	return st, nil
}
