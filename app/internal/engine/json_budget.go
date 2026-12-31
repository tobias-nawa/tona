// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import "errors"

// ErrAnswerCut means a structured answer ended at its token budget before the JSON closed.
var ErrAnswerCut = errors.New("the model's answer was cut at its token budget; the text is too long or too repetitive to read")

// jsonAnswerBudget is the most tokens a faithful structured answer can need: its keys come from the schema, its values
// from the text it reads, and a token is at least one byte, so the bytes of both bound the tokens. No constant; a text
// the model cannot condense into that is looping, and ErrAnswerCut says so instead of a half JSON.
func jsonAnswerBudget(msgs []Message, schema []byte) int {
	n := len(schema)
	for _, m := range msgs {
		n += len(m.Content)
	}
	return n
}
