// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

// QueryFilter narrows documents, fields, or line items before deterministic SQL aggregation (#281).
type QueryFilter struct {
	DocType      string `json:"doc_type,omitempty"`
	Sender       string `json:"sender,omitempty"`
	DateFrom     string `json:"date_from,omitempty"`
	DateTo       string `json:"date_to,omitempty"`
	FieldKey     string `json:"field_key,omitempty"`
	Service      string `json:"service,omitempty"`
	Region       string `json:"region,omitempty"`
	CostType     string `json:"cost_type,omitempty"`
	Tag          string `json:"tag,omitempty"`
	State        string `json:"state,omitempty"`
	Text         string `json:"text,omitempty"`
	ScopeOwner   string `json:"-"` // set by tona-app from active chat/note; never model-controlled (#606)
	IncludeLocal bool   `json:"-"` // internal opt-in for admin/owner views
}

// QueryPlan is the small, auditable JSON query plan the model produces; tona-app executes every sum in SQLite (#281).
type QueryPlan struct {
	Mode    string      `json:"mode"`  // "aggregate" | "list" | "search"
	Table   string      `json:"table"` // "documents" | "fields" | "line_items"
	Filters QueryFilter `json:"filters"`
	GroupBy string      `json:"group_by"` // "none" | "month" | "year" | "sender" | "doc_type" | "service" | "region" | "cost_type"
	Metric  string      `json:"metric"`   // "sum" | "count" | "avg" | "min" | "max" | "list"
	Field   string      `json:"field"`    // "amount" | "monthly_amount" | "quantity" | ...
	Limit   int         `json:"limit,omitempty"`
}

// QueryCitation links every answer row back to its exact document and page (#281).
type QueryCitation struct {
	DocID   string `json:"doc_id"`
	Title   string `json:"title"`
	Sender  string `json:"sender,omitempty"`
	DocDate string `json:"doc_date,omitempty"`
	Page    int    `json:"page,omitempty"`
	Snippet string `json:"snippet,omitempty"`
}

// QueryGroup holds one currency-separated exact SQL aggregate bucket (never adds EUR + USD).
type QueryGroup struct {
	Group    string  `json:"group"`
	Currency string  `json:"currency,omitempty"`
	Count    int     `json:"count"`
	Sum      float64 `json:"sum,omitempty"`
	Avg      float64 `json:"avg,omitempty"`
	Min      float64 `json:"min,omitempty"`
	Max      float64 `json:"max,omitempty"`
}

// QueryResultRow is one underlying document, field, or line-item row backing an exact answer.
type QueryResultRow struct {
	DocID          string          `json:"doc_id"`
	Title          string          `json:"title"`
	DocType        string          `json:"doc_type"`
	Folder         string          `json:"folder,omitempty"`
	Summary        string          `json:"summary,omitempty"`
	Sender         string          `json:"sender"`
	DocDate        string          `json:"doc_date"`
	Page           int             `json:"page"`
	Label          string          `json:"label,omitempty"`
	Value          string          `json:"value,omitempty"`
	Amount         *float64        `json:"amount,omitempty"`
	Currency       string          `json:"currency,omitempty"`
	Snippet        string          `json:"snippet,omitempty"`
	StructuredJSON json.RawMessage `json:"structured_json,omitempty"`
}

// CanvasTable is chart/table-ready data that can be posted directly to the chat Canvas (#104, #281).
type CanvasTable struct {
	Title   string     `json:"title"`
	Columns []string   `json:"columns"`
	Rows    [][]string `json:"rows"`
}

// QueryResult is the complete deterministic output returned to the UI, API, and chat model.
type QueryResult struct {
	Plan      QueryPlan        `json:"plan"`
	Groups    []QueryGroup     `json:"groups,omitempty"`
	Rows      []QueryResultRow `json:"rows"`
	Citations []QueryCitation  `json:"citations"`
	Table     *CanvasTable     `json:"table,omitempty"`
	Summary   string           `json:"summary"`
	HasLocal  bool             `json:"-"`
}

// TextHit is one full-text search hit over indexed document pages (#281).
type TextHit struct {
	DocID   string
	Title   string
	Page    int
	Snippet string
}

// TextSearcher abstracts the unified FTS5 search index for "where does it say ..." document questions (#281).
type TextSearcher interface {
	SearchDocuments(query string, limit int) ([]TextHit, error)
}

// QueryPlanner optionally uses the local LLM (CompleteJSON) to translate a natural-language question into a QueryPlan.
type QueryPlanner interface {
	Plan(ctx context.Context, question string) (QueryPlan, error)
}

// ModelQueryPlanner asks the chat model via CompleteJSON for a strict QueryPlan (never for arithmetic).
type ModelQueryPlanner struct {
	Client *engine.Client
}

// Plan prompts the model with a strict JSON Schema and returns a validated QueryPlan.
func (p *ModelQueryPlanner) Plan(ctx context.Context, question string) (QueryPlan, error) {
	if p == nil || p.Client == nil {
		return QueryPlan{}, errors.New("query planner is not configured")
	}
	msgs := []engine.Message{
		{
			Role: "system",
			Content: "Translate the user's document question into a JSON QueryPlan. " +
				"Use mode='search' for page text lookups, " +
				"table='line_items' for itemized or cloud bills, " +
				"table='fields' for invoice/tax/contract amounts, and table='documents' for listing documents.",
		},
		{Role: "user", Content: question},
	}
	raw, err := p.Client.CompleteJSON(ctx, msgs, "document_query_plan", BuildQueryPlanJSONSchema())
	if err != nil {
		return QueryPlan{}, err
	}
	var plan QueryPlan
	if err := json.Unmarshal([]byte(stripCodeFence(strings.TrimSpace(raw))), &plan); err != nil {
		return QueryPlan{}, fmt.Errorf("parse query plan: %w", err)
	}
	return ValidateQueryPlan(plan)
}

// BuildQueryPlanJSONSchema returns the strict JSON Schema for QueryPlan generation (#281): every key is required, so
// a constrained answer always carries all of them.
func BuildQueryPlanJSONSchema() json.RawMessage {
	return queryPlanSchema([]string{"mode", "table", "filters", "group_by", "metric", "field"})
}

// BuildQueryToolSchema is the same schema for the tool a model calls on its own: only the mode and the table are
// required, the rest takes the defaults of ValidateQueryPlan (a list or a search has no field to add up). A model that
// leaves them out is right; a schema that requires them would call its answer invalid.
func BuildQueryToolSchema() json.RawMessage {
	return queryPlanSchema([]string{"mode", "table"})
}

func queryPlanSchema(required []string) json.RawMessage {
	schema := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required":             required,
		"properties": map[string]any{
			"mode":     map[string]any{"type": "string", "enum": []string{"aggregate", "list", "search"}, "description": "aggregate for totals, list for rows, search for page text."},
			"table":    map[string]any{"type": "string", "enum": []string{"documents", "fields", "line_items"}, "description": "documents, fields (amounts), or line_items."},
			"group_by": map[string]any{"type": "string", "enum": []string{"none", "month", "year", "sender", "doc_type", "service", "region", "cost_type"}, "description": "Grouping (none for total)."},
			"metric":   map[string]any{"type": "string", "enum": []string{"sum", "count", "avg", "min", "max", "list"}, "description": "Metric (list for list/search)."},
			"field":    map[string]any{"type": "string", "description": `Field to aggregate (e.g. amount, monthly_amount; "" for search).`},
			"filters": map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"description":          "Filters ({} for none; use text for search).",
				"properties": map[string]any{
					"doc_type":  map[string]any{"type": "string", "description": "e.g. Invoice, Contract, Tax"},
					"sender":    map[string]any{"type": "string"},
					"date_from": map[string]any{"type": "string", "description": "YYYY-MM-DD"},
					"date_to":   map[string]any{"type": "string", "description": "YYYY-MM-DD"},
					"field_key": map[string]any{"type": "string"},
					"service":   map[string]any{"type": "string"},
					"region":    map[string]any{"type": "string"},
					"cost_type": map[string]any{"type": "string"},
					"tag":       map[string]any{"type": "string"},
					"state":     map[string]any{"type": "string", "description": "needs_you or filed"},
					"text":      map[string]any{"type": "string", "description": "Full-text query for mode=search"},
				},
			},
		},
	}
	raw, _ := json.Marshal(schema)
	return raw
}

// ValidateQueryPlan normalizes defaults and enforces strict allowlists so no arbitrary SQL can be formed.
func ValidateQueryPlan(p QueryPlan) (QueryPlan, error) {
	p.Mode = normOrDefault(p.Mode, "aggregate")
	p.Table = normOrDefault(p.Table, "fields")
	p.GroupBy = normOrDefault(p.GroupBy, "none")
	p.Field = normOrDefault(p.Field, "amount")
	defMetric := "sum"
	if p.Mode == "list" {
		defMetric = "list"
	}
	p.Metric = normOrDefault(p.Metric, defMetric)
	if p.Limit <= 0 || p.Limit > 500 {
		p.Limit = 200
	}
	if err := checkPlanAllowlist(p); err != nil {
		return QueryPlan{}, err
	}
	return p, nil
}

func normOrDefault(s, def string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	if s == "" {
		return def
	}
	return s
}

func checkPlanAllowlist(p QueryPlan) error {
	if p.Mode != "aggregate" && p.Mode != "list" && p.Mode != "search" {
		return fmt.Errorf("invalid query mode %q", p.Mode)
	}
	if p.Table != "documents" && p.Table != "fields" && p.Table != "line_items" {
		return fmt.Errorf("invalid query table %q", p.Table)
	}
	if !validGroupBy(p.GroupBy) {
		return fmt.Errorf("invalid group_by %q", p.GroupBy)
	}
	if !validMetric(p.Metric) {
		return fmt.Errorf("invalid metric %q", p.Metric)
	}
	return nil
}

func validGroupBy(g string) bool {
	switch g {
	case "none", "month", "year", "sender", "doc_type", "service", "region", "cost_type":
		return true
	default:
		return false
	}
}

func validMetric(m string) bool {
	switch m {
	case "sum", "count", "avg", "min", "max", "list":
		return true
	default:
		return false
	}
}

var reYear = regexp.MustCompile(`\b(20[0-9]{2})\b`)

// InferQueryPlan deterministically translates common natural-language document questions into a QueryPlan
// when no model planner is configured (e.g. offline mode or deterministic unit tests).
func InferQueryPlan(question string) QueryPlan {
	low := strings.ToLower(strings.TrimSpace(question))
	if hasAny(low, "where does it say", "where is ", "mention", "clause", "wo steht", "wo deckt") {
		return QueryPlan{Mode: "search", Table: "documents", Metric: "list", GroupBy: "none", Filters: QueryFilter{Text: question}, Limit: 10}
	}
	plan := QueryPlan{Mode: "aggregate", Table: "fields", Metric: "sum", GroupBy: "none", Field: "amount", Limit: 200}
	if m := reYear.FindStringSubmatch(low); len(m) > 1 {
		plan.Filters.DateFrom = m[1] + "-01-01"
		plan.Filters.DateTo = m[1] + "-12-31"
	}
	applyQuestionHints(&plan, low)
	return plan
}

func applyQuestionHints(plan *QueryPlan, low string) {
	switch {
	case hasAny(low, "per month", "by month", "monthly"):
		plan.GroupBy = "month"
	case hasAny(low, "per year", "by year", "yearly"):
		plan.GroupBy = "year"
	case hasAny(low, "per service", "by service"):
		plan.GroupBy = "service"
	case hasAny(low, "per region", "by region"):
		plan.GroupBy = "region"
	case hasAny(low, "per sender", "by sender", "by vendor"):
		plan.GroupBy = "sender"
	}
	switch {
	case hasAny(low, "how many", "count"):
		plan.Metric = "count"
	case hasAny(low, "average", "avg"):
		plan.Metric = "avg"
	case hasAny(low, "highest", "largest", "max"):
		plan.Metric = "max"
	case hasAny(low, "lowest", "smallest", "min"):
		plan.Metric = "min"
	}
	applyTopicHints(plan, low)
}

func applyTopicHints(plan *QueryPlan, low string) {
	if hasAny(low, "ec2", "s3", "rds", "cloud", "line item", "service", "region") {
		plan.Table = "line_items"
		for _, svc := range []string{"EC2", "S3", "RDS", "Lambda", "CloudFront", "Compute", "Storage"} {
			if strings.Contains(low, strings.ToLower(svc)) {
				plan.Filters.Service = svc
				return
			}
		}
		return
	}
	switch {
	case hasAny(low, "subscription", "contract", "vertrag"):
		plan.Filters.DocType = "Contract"
		plan.Field, plan.Filters.FieldKey = "monthly_amount", "monthly_amount"
	case hasAny(low, "electricity", "strom", "power"):
		plan.Filters.Tag = "electricity"
	case hasAny(low, "tax", "finanzamt", "steuer"):
		plan.Filters.DocType = "Tax"
	}
}
