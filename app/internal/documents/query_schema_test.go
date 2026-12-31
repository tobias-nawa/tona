// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"encoding/json"
	"reflect"
	"testing"
)

func requiredOf(t *testing.T, raw json.RawMessage) []string {
	t.Helper()
	var s struct {
		Required []string `json:"required"`
	}
	if err := json.Unmarshal(raw, &s); err != nil {
		t.Fatal(err)
	}
	return s.Required
}

// The strict schema of the query plan (constrained answer) keeps every key required; the tool a model calls on its own
// asks for the mode and the table only, because a list or a search has no field and the handler has the defaults.
func TestQuerySchemasRequireWhatTheirUserNeeds(t *testing.T) {
	if got := requiredOf(t, BuildQueryPlanJSONSchema()); len(got) != 6 {
		t.Fatalf("plan schema requires %v", got)
	}
	if got := requiredOf(t, BuildQueryToolSchema()); !reflect.DeepEqual(got, []string{"mode", "table"}) {
		t.Fatalf("tool schema requires %v", got)
	}
	// What a model sends without the rest is a valid plan with the defaults
	plan, err := ValidateQueryPlan(QueryPlan{Mode: "search", Table: "documents", Filters: QueryFilter{Text: "notice"}})
	if err != nil || plan.GroupBy != "none" || plan.Metric != "list" && plan.Metric != "sum" {
		t.Fatalf("plan %+v err %v", plan, err)
	}
}
