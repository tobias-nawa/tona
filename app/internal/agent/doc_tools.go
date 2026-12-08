// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
)

func queryDocumentsTool() engine.Tool {
	return engine.Tool{
		Type: "function",
		Function: engine.ToolDef{
			Name: "query_documents",
			Description: "Run an exact SQL query over the user's Documents (fields, invoices, contracts, line items) " +
				"or search document page text. Always use this for document totals, sums, counts, and page citations; " +
				"never compute sums yourself.",
			Parameters: documents.BuildQueryPlanJSONSchema(),
		},
	}
}

func (c *Canvas) queryDocuments(raw string) Result {
	if c.Documents == nil {
		return fail("Querying documents failed", "Error: documents store is not available.")
	}
	var plan documents.QueryPlan
	if err := json.Unmarshal([]byte(raw), &plan); err != nil {
		return fail("Unreadable arguments for query_documents", "Error: send a valid JSON QueryPlan object.")
	}
	res, err := c.Documents.ExecuteQueryPlan(plan, c.DocSearch)
	if err != nil {
		return fail("Querying documents failed", "Error: "+err.Error())
	}
	var sb strings.Builder
	sb.WriteString(res.Summary)
	sb.WriteByte('\n')
	if len(res.Groups) > 0 {
		sb.WriteString("\nExact totals (per currency):\n")
		for _, g := range res.Groups {
			fmt.Fprintf(&sb, "- %s: count=%d sum=%.2f avg=%.2f min=%.2f max=%.2f %s\n",
				g.Group, g.Count, g.Sum, g.Avg, g.Min, g.Max, g.Currency)
		}
	}
	if len(res.Rows) > 0 {
		sb.WriteString("\nRows with citations:\n")
		limit := min(len(res.Rows), 40)
		for _, r := range res.Rows[:limit] {
			page := max(1, r.Page)
			if r.Snippet != "" {
				fmt.Fprintf(&sb, "- [%s (%s, page %d)]: %s\n", r.Title, r.DocID, page, r.Snippet)
			} else {
				fmt.Fprintf(&sb, "- %s | %s | %s %s | [%s (%s, page %d)]\n",
					r.DocDate, r.Sender, r.Value, r.Currency, r.Title, r.DocID, page)
			}
			if sj := documents.CompactStructuredPreview(r.StructuredJSON, 1024); sj != "" {
				fmt.Fprintf(&sb, "  structured: %s\n", sj)
			}
		}
		if len(res.Rows) > limit {
			fmt.Fprintf(&sb, "... (%d more rows; refine filters or use group_by)\n", len(res.Rows)-limit)
		}
	}
	return Result{
		Text:    sb.String(),
		Summary: fmt.Sprintf("Queried documents (%d rows)", len(res.Rows)),
	}
}
