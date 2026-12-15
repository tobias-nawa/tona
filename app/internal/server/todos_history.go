// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import "github.com/tobias-nawa/tona/app/internal/todos"

const (
	// maxTodoBody is a sane read cap; the history is trimmed after decoding so a long chat never fails the request.
	maxTodoBody = 256 << 10
	// maxTodoHistoryBytes is the budget for history turns kept for the model; the WebUI sends the same bound.
	maxTodoHistoryBytes = 24 << 10
)

// trimTodoHistory keeps the most recent turns whose content fits maxTodoHistoryBytes.
func trimTodoHistory(h []todos.PlanTurn) []todos.PlanTurn {
	used := 0
	start := len(h)
	for start > 0 {
		n := len(h[start-1].Content)
		if used+n > maxTodoHistoryBytes {
			break
		}
		used += n
		start--
	}
	return h[start:]
}
