// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

// FieldQuery filters normalized document_fields rows for exact SQL lookups and aggregations (#279, #280, #281).
type FieldQuery struct {
	DocType      string
	Sender       string
	FieldKey     string
	DateFrom     string
	DateTo       string
	GroundedOnly bool
	Limit        int
	ScopeOwner   string
	IncludeLocal bool
}

// FieldRow pairs one normalized document field with its parent document metadata.
type FieldRow struct {
	DocID   string     `json:"doc_id"`
	DocType string     `json:"doc_type"`
	Sender  string     `json:"sender"`
	Title   string     `json:"title"`
	Field   FieldValue `json:"field"`
}

// FieldAggregate holds exact SQL aggregates computed over document_fields with zero model arithmetic (#279, #281).
type FieldAggregate struct {
	Count    int     `json:"count"`
	Sum      float64 `json:"sum"`
	Min      float64 `json:"min"`
	Max      float64 `json:"max"`
	Currency string  `json:"currency,omitempty"`
}

// LineItem is one itemized row of an invoice (ready for #282 without schema migrations).
type LineItem struct {
	ID       int64    `json:"id,omitempty"`
	DocID    string   `json:"doc_id"`
	LineNo   int      `json:"line_no"`
	Service  string   `json:"service"`
	Region   string   `json:"region,omitempty"`
	CostType string   `json:"cost_type,omitempty"`
	Quantity *float64 `json:"quantity,omitempty"`
	Unit     string   `json:"unit,omitempty"`
	Amount   float64  `json:"amount"`
	Currency string   `json:"currency"`
	Page     int      `json:"page"`
}

// Stamp identifies one stored document and its current revision for search index sync.
type Stamp struct {
	ID    string
	Rev   string
	Title string
}

// Schemas returns the user-configured schemas per document type, or DefaultSchemas if none were saved.
func (s *Store) Schemas() ([]TypeSchema, error) {
	var raw string
	err := s.db.QueryRow(`SELECT v FROM document_settings WHERE k = 'type_schemas'`).Scan(&raw)
	if err == sql.ErrNoRows {
		return DefaultSchemas(), nil
	}
	if err != nil {
		return nil, err
	}
	var out []TypeSchema
	if err := json.Unmarshal([]byte(raw), &out); err != nil || len(out) == 0 {
		return DefaultSchemas(), nil
	}
	return out, nil
}

// UpdateSchemas validates and persists user-edited per-document-type field schemas (#278).
func (s *Store) UpdateSchemas(in []TypeSchema) ([]TypeSchema, error) {
	clean, err := ValidateSchemas(in)
	if err != nil {
		return nil, err
	}
	raw, err := json.Marshal(clean)
	if err != nil {
		return nil, err
	}
	_, err = s.db.Exec(
		`INSERT INTO document_settings(k, v) VALUES('type_schemas', ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v`,
		string(raw),
	)
	return clean, err
}

// Fields returns all normalized field rows for one document.
func (s *Store) Fields(docID string) ([]FieldValue, error) {
	rows, err := s.db.Query(`SELECT field_key, field_kind, value_text, raw_value, value_num, currency, date_iso,
		grounded, needs_review, page, span_start, span_end, box_x, box_y, box_w, box_h, source
		FROM document_fields WHERE doc_id = ? ORDER BY rowid ASC`, docID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []FieldValue{}
	for rows.Next() {
		fv, err := scanFieldValue(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, fv)
	}
	return out, rows.Err()
}

func (s *Store) saveFields(docID, docType, sender string, fields []FieldValue) error {
	tx, err := s.db.BeginTx(context.Background(), nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	if err := saveFieldsTx(tx, docID, docType, sender, fields); err != nil {
		return err
	}
	return tx.Commit()
}

func saveFieldsTx(tx *sql.Tx, docID, docType, sender string, fields []FieldValue) error {
	if _, err := tx.Exec(`DELETE FROM document_fields WHERE doc_id = ?`, docID); err != nil {
		return err
	}
	for _, f := range fields {
		if err := insertFieldTx(tx, docID, docType, sender, f); err != nil {
			return err
		}
	}
	return nil
}

func insertFieldTx(tx *sql.Tx, docID, docType, sender string, f FieldValue) error {
	var num any
	if f.ValueNum != nil {
		num = *f.ValueNum
	}
	spanStart, spanEnd := -1, -1
	var bx, by, bw, bh float64
	if f.WordSpan != nil {
		spanStart, spanEnd = f.WordSpan.Start, f.WordSpan.End
		bx, by, bw, bh = f.WordSpan.X, f.WordSpan.Y, f.WordSpan.W, f.WordSpan.H
	}
	_, err := tx.Exec(`INSERT INTO document_fields(
		doc_id, doc_type, sender, field_key, field_kind, value_text, raw_value, value_num, currency, date_iso,
		grounded, needs_review, page, span_start, span_end, box_x, box_y, box_w, box_h, source
	) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)`,
		docID, docType, sender, f.Key, f.Kind, f.Value, f.RawValue, num, f.Currency, f.DateISO,
		boolInt(f.Grounded), boolInt(f.NeedsReview), f.Page, spanStart, spanEnd, bx, by, bw, bh, f.Source)
	return err
}

// QueryFields runs indexed SQL queries over normalized document_fields (#279, #280, #281).
func (s *Store) QueryFields(q FieldQuery) ([]FieldRow, error) {
	where, args := buildFieldWhere(q)
	limit := q.Limit
	if limit <= 0 || limit > 500 {
		limit = 200
	}
	args = append(args, limit)
	rows, err := s.db.Query(`SELECT f.doc_id, f.doc_type, f.sender, d.title,
		f.field_key, f.field_kind, f.value_text, f.raw_value, f.value_num, f.currency, f.date_iso,
		f.grounded, f.needs_review, f.page, f.span_start, f.span_end, f.box_x, f.box_y, f.box_w, f.box_h, f.source
		FROM document_fields f JOIN documents d ON d.id = f.doc_id`+where+
		` ORDER BY CASE WHEN f.date_iso != '' THEN f.date_iso ELSE d.doc_date END DESC, f.doc_id ASC LIMIT ?`, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []FieldRow{}
	for rows.Next() {
		r, err := scanFieldRow(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

// AggregateField computes exact COUNT, SUM, MIN, and MAX over numeric document_fields rows in SQLite (#279, #281).
func (s *Store) AggregateField(q FieldQuery) (FieldAggregate, error) {
	where, args := buildFieldWhere(q)
	if where == "" {
		where = " WHERE f.value_num IS NOT NULL"
	} else {
		where += " AND f.value_num IS NOT NULL"
	}
	var agg FieldAggregate
	var sumV, minV, maxV sql.NullFloat64
	var cur sql.NullString
	err := s.db.QueryRow(`SELECT COUNT(*), COALESCE(SUM(f.value_num), 0), MIN(f.value_num), MAX(f.value_num),
		CASE WHEN COUNT(DISTINCT NULLIF(f.currency, '')) = 1 THEN MAX(NULLIF(f.currency, '')) ELSE '' END
		FROM document_fields f JOIN documents d ON d.id = f.doc_id`+where, args...).
		Scan(&agg.Count, &sumV, &minV, &maxV, &cur)
	if err != nil {
		return agg, err
	}
	agg.Sum = sumV.Float64
	agg.Min = minV.Float64
	agg.Max = maxV.Float64
	agg.Currency = cur.String
	return agg, nil
}

func buildFieldWhere(q FieldQuery) (string, []any) {
	var conds []string
	var args []any
	if v := strings.TrimSpace(q.DocType); v != "" {
		conds = append(conds, "LOWER(f.doc_type) = LOWER(?)")
		args = append(args, v)
	}
	if v := strings.TrimSpace(q.Sender); v != "" {
		conds = append(conds, `LOWER(f.sender) LIKE LOWER(?) ESCAPE '\'`)
		args = append(args, "%"+escapeLike(v)+"%")
	}
	if v := strings.TrimSpace(q.FieldKey); v != "" {
		conds = append(conds, "f.field_key = ?")
		args = append(args, v)
	}
	if v := strings.TrimSpace(q.DateFrom); v != "" {
		conds = append(conds, "(CASE WHEN f.date_iso != '' THEN f.date_iso ELSE d.doc_date END) >= ?")
		args = append(args, v)
	}
	if v := strings.TrimSpace(q.DateTo); v != "" {
		conds = append(conds, "(CASE WHEN f.date_iso != '' THEN f.date_iso ELSE d.doc_date END) <= ?")
		args = append(args, v)
	}
	if q.GroundedOnly {
		conds = append(conds, "f.grounded = 1")
	}
	addScopeCond(&conds, &args, q.ScopeOwner, q.IncludeLocal)
	if len(conds) == 0 {
		return "", nil
	}
	return " WHERE " + strings.Join(conds, " AND "), args
}

// SaveLineItems replaces all line items for one document inside a single transaction (#279, #282).
func (s *Store) SaveLineItems(docID string, items []LineItem) error {
	tx, err := s.db.BeginTx(context.Background(), nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	if err := saveLineItemsTx(tx, docID, items); err != nil {
		return err
	}
	return tx.Commit()
}

func saveLineItemsTx(tx *sql.Tx, docID string, items []LineItem) error {
	if _, err := tx.Exec(`DELETE FROM document_line_items WHERE doc_id = ?`, docID); err != nil {
		return err
	}
	for i, it := range items {
		lineNo := it.LineNo
		if lineNo == 0 {
			lineNo = i + 1
		}
		var qty any
		if it.Quantity != nil {
			qty = *it.Quantity
		}
		if _, err := tx.Exec(`INSERT INTO document_line_items(
			doc_id, line_no, service, region, cost_type, quantity, unit, amount, currency, page
		) VALUES(?,?,?,?,?,?,?,?,?,?)`,
			docID, lineNo, it.Service, it.Region, it.CostType, qty, it.Unit, it.Amount, it.Currency, it.Page); err != nil {
			return err
		}
	}
	return nil
}

// LineItems returns all stored line items for one document in line order.
func (s *Store) LineItems(docID string) ([]LineItem, error) {
	rows, err := s.db.Query(`SELECT id, doc_id, line_no, service, region, cost_type, quantity, unit, amount, currency, page
		FROM document_line_items WHERE doc_id = ? ORDER BY line_no ASC, id ASC`, docID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []LineItem{}
	for rows.Next() {
		var it LineItem
		var qty sql.NullFloat64
		if err := rows.Scan(&it.ID, &it.DocID, &it.LineNo, &it.Service, &it.Region, &it.CostType,
			&qty, &it.Unit, &it.Amount, &it.Currency, &it.Page); err != nil {
			return nil, err
		}
		if qty.Valid {
			v := qty.Float64
			it.Quantity = &v
		}
		out = append(out, it)
	}
	return out, rows.Err()
}

// KnownSenders returns distinct senders from previously filed documents to guide type and sender suggestions (#278).
func (s *Store) KnownSenders(limit int) []string {
	if limit <= 0 {
		limit = 20
	}
	rows, err := s.db.Query(`SELECT sender FROM documents WHERE state = ? AND sender != '' AND scope != 'local'
		GROUP BY sender ORDER BY COUNT(*) DESC, MAX(updated_at) DESC LIMIT ?`, StateFiled, limit)
	if err != nil {
		return nil
	}
	defer rows.Close()
	var out []string
	for rows.Next() {
		var sender string
		if rows.Scan(&sender) == nil && sender != "" {
			out = append(out, sender)
		}
	}
	return out
}

// SuggestDocTypeForSender returns the most common filed document type for sender, or "" if none exists (#278).
func (s *Store) SuggestDocTypeForSender(sender string) string {
	sender = strings.TrimSpace(sender)
	if sender == "" {
		return ""
	}
	var docType string
	err := s.db.QueryRow(`SELECT doc_type FROM documents WHERE state = ? AND LOWER(sender) = LOWER(?) AND doc_type != 'Other' AND scope != 'local'
		GROUP BY doc_type ORDER BY COUNT(*) DESC, MAX(updated_at) DESC LIMIT 1`, StateFiled, sender).Scan(&docType)
	if err != nil {
		return ""
	}
	return docType
}

// Stamps lists every shared document's id, revision token, and display title for unified search index sync (#279, #606).
func (s *Store) Stamps() ([]Stamp, error) {
	rows, err := s.db.Query(`SELECT id, orig_name, title, version, updated_at FROM documents WHERE scope != 'local' ORDER BY id ASC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Stamp
	for rows.Next() {
		var id, origName, title, updated string
		var ver int
		if err := rows.Scan(&id, &origName, &title, &ver, &updated); err != nil {
			return nil, err
		}
		if title == "" {
			title = origName
		}
		out = append(out, Stamp{ID: id, Rev: fmt.Sprintf("%d:%s", ver, updated), Title: title})
	}
	return out, rows.Err()
}

// PageTexts returns the ordered page texts of one document (plus filename and flattened structured_json tokens) for unified search indexing (#279).
func (s *Store) PageTexts(id string) ([]string, error) {
	var origName, raw, structJSON string
	err := s.db.QueryRow(
		`SELECT d.orig_name, COALESCE(NULLIF(dp.pages_json, ''), d.pages_json, '[]'), COALESCE(NULLIF(dp.structured_json, ''), d.structured_json, '{}')
		 FROM documents d LEFT JOIN document_pages dp ON dp.doc_id = d.id WHERE d.id = ?`, id,
	).Scan(&origName, &raw, &structJSON)
	if err != nil {
		return nil, err
	}
	var pages []parseclient.Page
	_ = json.Unmarshal([]byte(raw), &pages)
	return pageStringsWithMeta(origName, pages, json.RawMessage(structJSON)), nil
}

func pageStringsWithMeta(origName string, pages []parseclient.Page, structJSON json.RawMessage) []string {
	out := pageStrings(pages)
	var extras []string
	if fn := filenameSearchText(origName); fn != "" {
		extras = append(extras, fn)
	}
	if flat := FlattenStructuredJSON(structJSON); flat != "" {
		extras = append(extras, flat)
	}
	if len(extras) == 0 {
		return out
	}
	meta := strings.Join(extras, "\n")
	if len(out) == 0 {
		return []string{meta}
	}
	out[0] = strings.TrimSpace(out[0] + "\n\n" + meta)
	return out
}

func filenameSearchText(origName string) string {
	base := strings.TrimSpace(filepath.Base(origName))
	if base == "" || base == "." || base == string(filepath.Separator) {
		return ""
	}
	stem := strings.TrimSuffix(base, filepath.Ext(base))
	clean := cleanOrigNameTitle(base)
	parts := []string{base}
	if stem != "" && stem != base {
		parts = append(parts, stem)
	}
	if clean != "" && clean != stem && clean != base {
		parts = append(parts, clean)
	}
	return "Filename: " + strings.Join(parts, " ")
}

func pageStrings(pages []parseclient.Page) []string {
	out := make([]string, len(pages))
	for i, p := range pages {
		out[i] = p.Text
	}
	return out
}

func scanFieldValue(sc scanner) (FieldValue, error) {
	var fv FieldValue
	var num sql.NullFloat64
	var grounded, review, spanStart, spanEnd int
	var bx, by, bw, bh float64
	err := sc.Scan(&fv.Key, &fv.Kind, &fv.Value, &fv.RawValue, &num, &fv.Currency, &fv.DateISO,
		&grounded, &review, &fv.Page, &spanStart, &spanEnd, &bx, &by, &bw, &bh, &fv.Source)
	if err != nil {
		return FieldValue{}, err
	}
	if num.Valid {
		v := num.Float64
		fv.ValueNum = &v
	}
	fv.Grounded = grounded != 0
	fv.NeedsReview = review != 0
	if spanStart >= 0 && spanEnd > spanStart {
		fv.WordSpan = &WordSpan{Start: spanStart, End: spanEnd, X: bx, Y: by, W: bw, H: bh}
	}
	return fv, nil
}

func scanFieldRow(sc scanner) (FieldRow, error) {
	var r FieldRow
	var num sql.NullFloat64
	var grounded, review, spanStart, spanEnd int
	var bx, by, bw, bh float64
	err := sc.Scan(&r.DocID, &r.DocType, &r.Sender, &r.Title,
		&r.Field.Key, &r.Field.Kind, &r.Field.Value, &r.Field.RawValue, &num, &r.Field.Currency, &r.Field.DateISO,
		&grounded, &review, &r.Field.Page, &spanStart, &spanEnd, &bx, &by, &bw, &bh, &r.Field.Source)
	if err != nil {
		return FieldRow{}, err
	}
	if num.Valid {
		v := num.Float64
		r.Field.ValueNum = &v
	}
	r.Field.Grounded = grounded != 0
	r.Field.NeedsReview = review != 0
	if spanStart >= 0 && spanEnd > spanStart {
		r.Field.WordSpan = &WordSpan{Start: spanStart, End: spanEnd, X: bx, Y: by, W: bw, H: bh}
	}
	return r, nil
}

func boolInt(b bool) int {
	if b {
		return 1
	}
	return 0
}
