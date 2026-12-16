// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
)

func (c *Canvas) registerDocTools(reg *ToolRegistry) {
	if c.Documents == nil {
		return
	}
	reg.MustRegisterFunc(queryDocumentsTool(), func(ctx context.Context, raw json.RawMessage, _ EmitFunc) Result {
		if errRes := canceledResult(ctx); errRes != nil {
			return *errRes
		}
		return c.queryDocuments(string(raw))
	})
}

const maxDocCitations = 12

var (
	validDocID       = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)
	docLabelReplacer = strings.NewReplacer("[", "(", "]", ")", "\r", " ", "\n", " ")
)

func queryDocumentsTool() engine.Tool {
	return engine.Tool{
		Type: "function",
		Function: engine.ToolDef{
			Name:        "query_documents",
			Description: "Search and filter uploaded documents (PDFs, manuals, invoices, contracts, scans) by text, type, sender, or date.",
			Parameters:  documents.BuildQueryPlanJSONSchema(),
		},
	}
}

func cleanDocTitle(title, fallback string) string {
	clean := strings.TrimSpace(docLabelReplacer.Replace(title))
	if clean == "" {
		return fallback
	}
	return clean
}

func docCitationLink(title, docID string, page int) string {
	label := cleanDocTitle(title, docID)
	if validDocID.MatchString(docID) {
		return fmt.Sprintf("[%s, p. %d](/api/documents/%s#page=%d)", label, page, docID, page)
	}
	return fmt.Sprintf("%s (p. %d)", label, page)
}

func extractDocCitations(rows []documents.QueryResultRow, limit int) []chats.Citation {
	if len(rows) == 0 || limit <= 0 {
		return nil
	}
	seen := make(map[string]bool, min(len(rows), limit))
	out := make([]chats.Citation, 0, min(len(rows), limit))
	for _, r := range rows {
		if !validDocID.MatchString(r.DocID) {
			continue
		}
		page := max(1, r.Page)
		key := r.DocID + "#" + strconv.Itoa(page)
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, chats.Citation{
			Kind:  "document",
			ID:    r.DocID,
			Title: cleanDocTitle(r.Title, r.DocID),
			Page:  page,
		})
		if len(out) >= limit {
			break
		}
	}
	return out
}

func (c *Canvas) queryDocuments(raw string) Result {
	if c.Documents == nil {
		return fail("Querying documents failed", "Error: documents store is not available.")
	}
	var plan documents.QueryPlan
	if err := json.Unmarshal([]byte(raw), &plan); err != nil {
		return fail("Unreadable arguments for query_documents", "Error: send a valid JSON QueryPlan object.")
	}
	plan.Filters.ScopeOwner = c.scopeOwner()
	plan.Filters.IncludeLocal = false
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
			link := docCitationLink(r.Title, r.DocID, page)
			folderTag := ""
			if r.Folder != "" {
				folderTag = "[" + r.Folder + "] "
			}
			if r.Snippet != "" {
				fmt.Fprintf(&sb, "- %s%s: %s\n", folderTag, link, r.Snippet)
			} else {
				fmt.Fprintf(&sb, "- %s%s | %s | %s %s | %s\n",
					folderTag, r.DocDate, r.Sender, r.Value, r.Currency, link)
			}
			if r.Summary != "" {
				fmt.Fprintf(&sb, "  summary: %s\n", r.Summary)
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
		Text:      sb.String(),
		Summary:   fmt.Sprintf("Queried documents (%d rows)", len(res.Rows)),
		Citations: extractDocCitations(res.Rows, maxDocCitations),
		Local:     res.HasLocal || anyRowLocal(c.Documents, res.Rows),
	}
}

func anyRowLocal(store *documents.Store, rows []documents.QueryResultRow) bool {
	if store == nil || len(rows) == 0 {
		return false
	}
	seen := make(map[string]bool, len(rows))
	for _, r := range rows {
		if r.DocID == "" || seen[r.DocID] {
			continue
		}
		seen[r.DocID] = true
		if doc, err := store.Get(r.DocID); err == nil && doc.IsLocal() {
			return true
		}
	}
	return false
}
