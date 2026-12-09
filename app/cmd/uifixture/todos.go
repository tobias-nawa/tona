// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"path/filepath"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

func seedTodos(dir string, pages *notes.Store, docs *documents.Store) (*todos.Store, error) {
	st, err := todos.Open(filepath.Join(dir, "todos.db"))
	if err != nil {
		return nil, err
	}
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
