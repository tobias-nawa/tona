// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"strings"
	"testing"
)

// The explanation is written before the assignments it leads to; the engine writes the keys in declared order.
func TestReorgSchemaDeclaresExplanationFirst(t *testing.T) {
	s := string(buildReorgJSONSchema())
	e, p, a := strings.Index(s, `"explanation": {`), strings.Index(s, `"preferences": {`), strings.Index(s, `"assignments": {`)
	if e < 0 || !(e < p && p < a) {
		t.Fatalf("order explanation %d, preferences %d, assignments %d", e, p, a)
	}
}
