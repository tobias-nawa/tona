// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"math"
	"strings"
)

// AskQuestion translates a natural-language question via QueryPlanner (or deterministic fallback) and executes it
// deterministically in SQLite (or FTS5 for text citations) with zero model arithmetic (#281).
func (s *Store) AskQuestion(ctx context.Context, question string, search TextSearcher) (QueryResult, error) {
	var plan QueryPlan
	if s.QueryPlanner != nil {
		if planned, err := s.QueryPlanner.Plan(ctx, question); err == nil {
			plan = planned
		}
	}
	if plan.Mode == "" {
		plan = InferQueryPlan(question)
	}
	return s.ExecuteQueryPlan(plan, search)
}

// ExecuteQueryPlan runs a validated QueryPlan deterministically in SQLite with per-currency grouping (#281).
func (s *Store) ExecuteQueryPlan(raw QueryPlan, search TextSearcher) (QueryResult, error) {
	plan, err := ValidateQueryPlan(raw)
	if err != nil {
		return QueryResult{}, err
	}
	if plan.Mode == "search" {
		return s.execTextSearch(plan, search)
	}
	switch plan.Table {
	case "line_items":
		return s.execLineItemsQuery(plan)
	case "documents":
		return s.execDocumentsQuery(plan)
	default:
		return s.execFieldsQuery(plan)
	}
}

func (s *Store) execTextSearch(plan QueryPlan, search TextSearcher) (QueryResult, error) {
	res := QueryResult{Plan: plan, Rows: []QueryResultRow{}, Citations: []QueryCitation{}}
	q := strings.TrimSpace(plan.Filters.Text)
	if q == "" {
		res.Summary = "No matching document text found."
		return res, nil
	}
	var hits []TextHit
	if search != nil {
		found, err := search.SearchDocuments(q, plan.Limit)
		if err != nil {
			return res, err
		}
		hits = s.filterVisibleHits(found, plan.Filters.ScopeOwner, plan.Filters.IncludeLocal)
	}
	if owner := strings.TrimSpace(plan.Filters.ScopeOwner); owner != "" {
		hits = appendOwnedHits(hits, s.searchOwnedLocalPages(owner, q, plan.Limit), plan.Limit)
	}
	if len(hits) == 0 && search == nil {
		res.Summary = "No matching document text found."
		return res, nil
	}
	for _, h := range hits {
		folder, summary, sj := s.lookupDocQueryMeta(h.DocID)
		res.Rows = append(res.Rows, QueryResultRow{
			DocID:          h.DocID,
			Title:          h.Title,
			Folder:         folder,
			Summary:        summary,
			Page:           h.Page,
			Snippet:        h.Snippet,
			StructuredJSON: sj,
		})
		res.Citations = append(res.Citations, QueryCitation{
			DocID:   h.DocID,
			Title:   h.Title,
			Page:    h.Page,
			Snippet: h.Snippet,
		})
	}
	res.Summary = fmt.Sprintf("Found %d matching document passage(s).", len(res.Rows))
	return res, nil
}

func (s *Store) execLineItemsQuery(plan QueryPlan) (QueryResult, error) {
	where, args := buildLineItemWhere(plan.Filters)
	groupExpr := lineItemGroupExpr(plan.GroupBy)
	valExpr := "li.amount"
	if plan.Field == "quantity" {
		valExpr = "COALESCE(li.quantity, 0)"
	}

	groups, hasLocal, err := s.runGroupSQL(
		fmt.Sprintf(`SELECT %s, COALESCE(NULLIF(li.currency, ''), d.currency, ''), COUNT(*),
			COALESCE(SUM(%s), 0), COALESCE(AVG(%s), 0), COALESCE(MIN(%s), 0), COALESCE(MAX(%s), 0),
			MAX(CASE WHEN d.scope = 'local' THEN 1 ELSE 0 END)
			FROM document_line_items li JOIN documents d ON d.id = li.doc_id %s
			GROUP BY 1, 2 ORDER BY 1 ASC, 2 ASC`, groupExpr, valExpr, valExpr, valExpr, valExpr, where),
		args,
	)
	if err != nil {
		return QueryResult{}, err
	}
	rows, err := s.fetchLineItemRows(where, args, plan.Limit)
	if err != nil {
		return QueryResult{}, err
	}
	return buildQueryResult(plan, groups, rows, hasLocal), nil
}

func (s *Store) execFieldsQuery(plan QueryPlan) (QueryResult, error) {
	f := plan.Filters
	if f.FieldKey == "" {
		f.FieldKey = plan.Field
	}
	where, args := buildQueryFieldWhere(f)
	groupExpr := fieldGroupExpr(plan.GroupBy)

	groups, hasLocal, err := s.runGroupSQL(
		fmt.Sprintf(`SELECT %s, COALESCE(NULLIF(f.currency, ''), d.currency, ''), COUNT(*),
			COALESCE(SUM(f.value_num), 0), COALESCE(AVG(f.value_num), 0),
			COALESCE(MIN(f.value_num), 0), COALESCE(MAX(f.value_num), 0),
			MAX(CASE WHEN d.scope = 'local' THEN 1 ELSE 0 END)
			FROM document_fields f JOIN documents d ON d.id = f.doc_id %s
			GROUP BY 1, 2 ORDER BY 1 ASC, 2 ASC`, groupExpr, where),
		args,
	)
	if err != nil {
		return QueryResult{}, err
	}
	rows, err := s.fetchFieldRows(where, args, plan.Limit)
	if err != nil {
		return QueryResult{}, err
	}
	return buildQueryResult(plan, groups, rows, hasLocal), nil
}

func (s *Store) execDocumentsQuery(plan QueryPlan) (QueryResult, error) {
	where, args := buildDocumentWhere(plan.Filters)
	groupExpr := docGroupExpr(plan.GroupBy)

	groups, hasLocal, err := s.runGroupSQL(
		fmt.Sprintf(`SELECT %s, d.currency, COUNT(*),
			COALESCE(SUM(CAST(NULLIF(d.amount, '') AS REAL)), 0),
			COALESCE(AVG(CAST(NULLIF(d.amount, '') AS REAL)), 0),
			COALESCE(MIN(CAST(NULLIF(d.amount, '') AS REAL)), 0),
			COALESCE(MAX(CAST(NULLIF(d.amount, '') AS REAL)), 0),
			MAX(CASE WHEN d.scope = 'local' THEN 1 ELSE 0 END)
			FROM documents d %s
			GROUP BY 1, 2 ORDER BY 1 ASC, 2 ASC`, groupExpr, where),
		args,
	)
	if err != nil {
		return QueryResult{}, err
	}
	rows, err := s.fetchDocRows(where, args, plan.Limit)
	if err != nil {
		return QueryResult{}, err
	}
	return buildQueryResult(plan, groups, rows, hasLocal), nil
}

func (s *Store) runGroupSQL(q string, args []any) ([]QueryGroup, bool, error) {
	rows, err := s.db.Query(q, args...)
	if err != nil {
		return nil, false, err
	}
	defer rows.Close()
	out := []QueryGroup{}
	hasLocal := false
	for rows.Next() {
		var g QueryGroup
		var localFlag int
		if err := rows.Scan(&g.Group, &g.Currency, &g.Count, &g.Sum, &g.Avg, &g.Min, &g.Max, &localFlag); err != nil {
			return nil, false, err
		}
		if localFlag != 0 {
			hasLocal = true
		}
		g.Sum = round2(g.Sum)
		g.Avg = round2(g.Avg)
		g.Min = round2(g.Min)
		g.Max = round2(g.Max)
		out = append(out, g)
	}
	return out, hasLocal, rows.Err()
}

func (s *Store) fetchLineItemRows(where string, args []any, limit int) ([]QueryResultRow, error) {
	qArgs := append(append([]any{}, args...), limit)
	rows, err := s.db.Query(`SELECT li.doc_id, d.title, d.doc_type, d.sender, d.doc_date, li.page,
		li.service, li.region, li.cost_type, li.amount, COALESCE(NULLIF(li.currency, ''), d.currency, '')
		FROM document_line_items li JOIN documents d ON d.id = li.doc_id `+where+
		` ORDER BY d.doc_date ASC, li.doc_id ASC, li.line_no ASC LIMIT ?`, qArgs...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []QueryResultRow{}
	for rows.Next() {
		var r QueryResultRow
		var svc, reg, ct string
		var amt float64
		if err := rows.Scan(&r.DocID, &r.Title, &r.DocType, &r.Sender, &r.DocDate, &r.Page,
			&svc, &reg, &ct, &amt, &r.Currency); err != nil {
			return nil, err
		}
		a := round2(amt)
		r.Amount = &a
		r.Value = fmt.Sprintf("%.2f", a)
		r.Label = strings.Trim(strings.Join([]string{svc, reg, ct}, " · "), " ·")
		out = append(out, r)
	}
	return out, rows.Err()
}

func (s *Store) fetchFieldRows(where string, args []any, limit int) ([]QueryResultRow, error) {
	qArgs := append(append([]any{}, args...), limit)
	rows, err := s.db.Query(`SELECT f.doc_id, d.title, f.doc_type, f.sender, d.doc_date, f.page,
		f.field_key, f.value_text, f.value_num, COALESCE(NULLIF(f.currency, ''), d.currency, '')
		FROM document_fields f JOIN documents d ON d.id = f.doc_id `+where+
		` ORDER BY d.doc_date ASC, f.doc_id ASC LIMIT ?`, qArgs...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []QueryResultRow{}
	for rows.Next() {
		var r QueryResultRow
		var num sql.NullFloat64
		if err := rows.Scan(&r.DocID, &r.Title, &r.DocType, &r.Sender, &r.DocDate, &r.Page,
			&r.Label, &r.Value, &num, &r.Currency); err != nil {
			return nil, err
		}
		if num.Valid {
			v := round2(num.Float64)
			r.Amount = &v
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

func (s *Store) fetchDocRows(where string, args []any, limit int) ([]QueryResultRow, error) {
	qArgs := append(append([]any{}, args...), limit)
	rows, err := s.db.Query(`SELECT d.id, d.title, d.doc_type, d.folder, d.summary, d.sender, d.doc_date, d.amount, d.currency,
		COALESCE(NULLIF(dp.structured_json, ''), d.structured_json, '{}')
		FROM documents d LEFT JOIN document_pages dp ON dp.doc_id = d.id `+where+` ORDER BY d.doc_date ASC, d.id ASC LIMIT ?`, qArgs...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []QueryResultRow{}
	for rows.Next() {
		var r QueryResultRow
		var sj string
		if err := rows.Scan(&r.DocID, &r.Title, &r.DocType, &r.Folder, &r.Summary, &r.Sender, &r.DocDate, &r.Value, &r.Currency, &sj); err != nil {
			return nil, err
		}
		r.Page = 1
		r.StructuredJSON = NormalizeStructuredJSON([]byte(sj))
		if _, v, ok := ParseAmount(r.Value); ok {
			rv := round2(v)
			r.Amount = &rv
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

func (s *Store) lookupDocQueryMeta(docID string) (string, string, json.RawMessage) {
	var folder, summary, sj string
	if err := s.db.QueryRow(
		`SELECT d.folder, d.summary, COALESCE(NULLIF(dp.structured_json, ''), d.structured_json, '{}')
		 FROM documents d LEFT JOIN document_pages dp ON dp.doc_id = d.id WHERE d.id = ?`, docID,
	).Scan(&folder, &summary, &sj); err != nil {
		return "", "", nil
	}
	return folder, summary, NormalizeStructuredJSON([]byte(sj))
}

func buildLineItemWhere(f QueryFilter) (string, []any) {
	var conds []string
	var args []any
	addCommonDocConds(&conds, &args, f)
	if v := strings.TrimSpace(f.Service); v != "" {
		conds = append(conds, `LOWER(li.service) LIKE LOWER(?) ESCAPE '\'`)
		args = append(args, "%"+escapeLike(v)+"%")
	}
	if v := strings.TrimSpace(f.Region); v != "" {
		conds = append(conds, `LOWER(li.region) LIKE LOWER(?) ESCAPE '\'`)
		args = append(args, "%"+escapeLike(v)+"%")
	}
	if v := strings.TrimSpace(f.CostType); v != "" {
		conds = append(conds, `LOWER(li.cost_type) LIKE LOWER(?) ESCAPE '\'`)
		args = append(args, "%"+escapeLike(v)+"%")
	}
	return joinWhere(conds), args
}

func buildQueryFieldWhere(f QueryFilter) (string, []any) {
	var conds []string
	var args []any
	addCommonDocConds(&conds, &args, f)
	if v := strings.TrimSpace(f.FieldKey); v != "" {
		conds = append(conds, "f.field_key = ?")
		args = append(args, v)
	}
	return joinWhere(conds), args
}

func buildDocumentWhere(f QueryFilter) (string, []any) {
	var conds []string
	var args []any
	addCommonDocConds(&conds, &args, f)
	return joinWhere(conds), args
}

func addCommonDocConds(conds *[]string, args *[]any, f QueryFilter) {
	if v := strings.TrimSpace(f.DocType); v != "" {
		*conds = append(*conds, "LOWER(d.doc_type) = LOWER(?)")
		*args = append(*args, v)
	}
	if v := strings.TrimSpace(f.Sender); v != "" {
		*conds = append(*conds, `LOWER(d.sender) LIKE LOWER(?) ESCAPE '\'`)
		*args = append(*args, "%"+escapeLike(v)+"%")
	}
	if v := strings.TrimSpace(f.DateFrom); v != "" {
		*conds = append(*conds, "d.doc_date >= ?")
		*args = append(*args, v)
	}
	if v := strings.TrimSpace(f.DateTo); v != "" {
		*conds = append(*conds, "d.doc_date <= ?")
		*args = append(*args, v)
	}
	if v := strings.TrimSpace(f.Tag); v != "" {
		*conds = append(*conds, `LOWER(d.tags_json) LIKE LOWER(?) ESCAPE '\'`)
		*args = append(*args, "%"+escapeLike(v)+"%")
	}
	if v := strings.TrimSpace(f.State); v != "" {
		*conds = append(*conds, "d.state = ?")
		*args = append(*args, v)
	}
	addScopeCond(conds, args, f.ScopeOwner, f.IncludeLocal)
}

func joinWhere(conds []string) string {
	if len(conds) == 0 {
		return ""
	}
	return "WHERE " + strings.Join(conds, " AND ")
}

func lineItemGroupExpr(g string) string {
	switch g {
	case "month":
		return "COALESCE(NULLIF(substr(d.doc_date, 1, 7), ''), 'Undated')"
	case "year":
		return "COALESCE(NULLIF(substr(d.doc_date, 1, 4), ''), 'Undated')"
	case "sender":
		return "COALESCE(NULLIF(d.sender, ''), 'Unknown')"
	case "doc_type":
		return "d.doc_type"
	case "service":
		return "COALESCE(NULLIF(li.service, ''), 'Unknown')"
	case "region":
		return "COALESCE(NULLIF(li.region, ''), 'Unknown')"
	case "cost_type":
		return "COALESCE(NULLIF(li.cost_type, ''), 'Unknown')"
	default:
		return "'All'"
	}
}

func fieldGroupExpr(g string) string {
	switch g {
	case "month":
		return "COALESCE(NULLIF(substr(d.doc_date, 1, 7), ''), 'Undated')"
	case "year":
		return "COALESCE(NULLIF(substr(d.doc_date, 1, 4), ''), 'Undated')"
	case "sender":
		return "COALESCE(NULLIF(f.sender, ''), 'Unknown')"
	case "doc_type":
		return "f.doc_type"
	default:
		return "'All'"
	}
}

func docGroupExpr(g string) string {
	switch g {
	case "month":
		return "COALESCE(NULLIF(substr(d.doc_date, 1, 7), ''), 'Undated')"
	case "year":
		return "COALESCE(NULLIF(substr(d.doc_date, 1, 4), ''), 'Undated')"
	case "sender":
		return "COALESCE(NULLIF(d.sender, ''), 'Unknown')"
	case "doc_type":
		return "d.doc_type"
	default:
		return "'All'"
	}
}

func buildQueryResult(plan QueryPlan, groups []QueryGroup, rows []QueryResultRow, hasLocal bool) QueryResult {
	cits := collectCitations(rows)
	table := buildCanvasTable(plan, groups, rows)
	return QueryResult{
		Plan:      plan,
		Groups:    groups,
		Rows:      rows,
		Citations: cits,
		Table:     table,
		Summary:   formatQuerySummary(plan, groups, len(rows)),
		HasLocal:  hasLocal,
	}
}

func collectCitations(rows []QueryResultRow) []QueryCitation {
	seen := map[string]bool{}
	out := make([]QueryCitation, 0, len(rows))
	for _, r := range rows {
		page := r.Page
		if page <= 0 {
			page = 1
		}
		key := fmt.Sprintf("%s:%d", r.DocID, page)
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, QueryCitation{DocID: r.DocID, Title: r.Title, Sender: r.Sender, DocDate: r.DocDate, Page: page})
	}
	return out
}

func buildCanvasTable(plan QueryPlan, groups []QueryGroup, rows []QueryResultRow) *CanvasTable {
	if len(groups) > 0 && plan.Mode == "aggregate" {
		t := &CanvasTable{Title: "Document query (" + plan.Metric + ")", Columns: []string{"Group", "Count", "Sum", "Currency"}}
		for _, g := range groups {
			t.Rows = append(t.Rows, []string{g.Group, fmt.Sprint(g.Count), fmt.Sprintf("%.2f", g.Sum), g.Currency})
		}
		return t
	}
	if len(rows) > 0 {
		t := &CanvasTable{Title: "Matching documents", Columns: []string{"Date", "Sender", "Title", "Amount", "Page"}}
		for _, r := range rows {
			amt := strings.TrimSpace(r.Value + " " + r.Currency)
			t.Rows = append(t.Rows, []string{r.DocDate, r.Sender, r.Title, amt, fmt.Sprintf("p.%d", max(1, r.Page))})
		}
		return t
	}
	return nil
}

func formatQuerySummary(plan QueryPlan, groups []QueryGroup, rowCount int) string {
	if len(groups) == 0 {
		return "No matching records found."
	}
	if plan.GroupBy == "none" {
		parts := make([]string, 0, len(groups))
		for _, g := range groups {
			parts = append(parts, formatMetricBucket(plan.Metric, g))
		}
		return fmt.Sprintf("%s (%d matching rows).", strings.Join(parts, "; "), rowCount)
	}
	return fmt.Sprintf("Computed %d group(s) across %d matching rows.", len(groups), rowCount)
}

func formatMetricBucket(metric string, g QueryGroup) string {
	cur := strings.TrimSpace(" " + g.Currency)
	switch metric {
	case "count":
		return fmt.Sprintf("%d items", g.Count)
	case "avg":
		return fmt.Sprintf("avg %.2f%s", g.Avg, cur)
	case "min":
		return fmt.Sprintf("min %.2f%s", g.Min, cur)
	case "max":
		return fmt.Sprintf("max %.2f%s", g.Max, cur)
	default:
		return fmt.Sprintf("%.2f%s", g.Sum, cur)
	}
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}
