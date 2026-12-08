// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"bytes"
	"encoding/json"
	"fmt"
	"path/filepath"
	"sort"
	"strings"
)

// MaxStructuredJSONBytes caps flexible per-document structured_json at 64 KiB.
const MaxStructuredJSONBytes = 64 << 10

// NormalizeStructuredJSON validates that raw is a JSON object, compacts it, and bounds it to MaxStructuredJSONBytes.
// Empty objects ({}) or invalid inputs return nil so omitempty stays clean on JSON responses.
func NormalizeStructuredJSON(raw json.RawMessage) json.RawMessage {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) || bytes.Equal(trimmed, []byte("{}")) {
		return nil
	}
	var obj map[string]any
	if err := json.Unmarshal(trimmed, &obj); err != nil || len(obj) == 0 {
		return nil
	}
	compact, err := json.Marshal(obj)
	if err != nil || len(compact) == 0 || bytes.Equal(compact, []byte("{}")) {
		return nil
	}
	if len(compact) <= MaxStructuredJSONBytes {
		return json.RawMessage(compact)
	}
	return trimStructuredObject(obj, MaxStructuredJSONBytes)
}

func trimStructuredObject(obj map[string]any, limit int) json.RawMessage {
	keys := make([]string, 0, len(obj))
	for k := range obj {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	kept := make(map[string]any, len(keys))
	for _, k := range keys {
		kept[k] = obj[k]
		b, err := json.Marshal(kept)
		if err != nil || len(b) > limit {
			delete(kept, k)
		}
	}
	if len(kept) == 0 {
		return nil
	}
	b, err := json.Marshal(kept)
	if err != nil || len(b) > limit {
		return nil
	}
	return json.RawMessage(b)
}

func structuredJSONForDB(raw json.RawMessage) string {
	norm := NormalizeStructuredJSON(raw)
	if len(norm) == 0 {
		return "{}"
	}
	return string(norm)
}

// MergeStructuredJSON merges top-level fields from overlay onto base, preserving base keys not overridden.
func MergeStructuredJSON(base, overlay json.RawMessage) json.RawMessage {
	bNorm := NormalizeStructuredJSON(base)
	oNorm := NormalizeStructuredJSON(overlay)
	if len(bNorm) == 0 {
		return oNorm
	}
	if len(oNorm) == 0 {
		return bNorm
	}
	var bm, om map[string]any
	if json.Unmarshal(bNorm, &bm) != nil {
		return oNorm
	}
	if json.Unmarshal(oNorm, &om) != nil {
		return bNorm
	}
	for k, v := range om {
		if v != nil {
			bm[k] = v
		}
	}
	merged, err := json.Marshal(bm)
	if err != nil {
		return bNorm
	}
	return NormalizeStructuredJSON(merged)
}

// FlattenStructuredJSON extracts key/value tokens from structured_json into plain text for SQLite FTS5 indexing.
func FlattenStructuredJSON(raw json.RawMessage) string {
	norm := NormalizeStructuredJSON(raw)
	if len(norm) == 0 {
		return ""
	}
	var obj map[string]any
	if err := json.Unmarshal(norm, &obj); err != nil {
		return ""
	}
	var parts []string
	flattenValue("", obj, 0, &parts)
	return strings.TrimSpace(strings.Join(parts, "\n"))
}

func flattenValue(prefix string, val any, depth int, out *[]string) {
	if depth > 8 || len(*out) >= 512 || val == nil {
		return
	}
	switch v := val.(type) {
	case map[string]any:
		keys := make([]string, 0, len(v))
		for k := range v {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			next := k
			if prefix != "" {
				next = prefix + "." + k
			}
			flattenValue(next, v[k], depth+1, out)
		}
	case []any:
		for _, item := range v {
			flattenValue(prefix, item, depth+1, out)
		}
	default:
		s := strings.TrimSpace(fmt.Sprint(v))
		if s != "" && prefix != "" {
			*out = append(*out, prefix+": "+s)
		}
	}
}

// BuildTabularStructuredJSON creates deterministic structured_json metadata for imported CSV/TSV/XLSX/ODS bills.
func BuildTabularStructuredJSON(filename string, bill TabularBill, sc SumCheckResult) json.RawMessage {
	ext := strings.TrimPrefix(strings.ToLower(filepath.Ext(filename)), ".")
	m := map[string]any{
		"format":          ext,
		"line_item_count": len(bill.Items),
		"items_sum":       fmt.Sprintf("%.2f", sc.ItemsSum),
	}
	if bill.Sender != "" {
		m["sender"] = bill.Sender
	}
	if bill.DocDate != "" {
		m["doc_date"] = bill.DocDate
	}
	if bill.Currency != "" {
		m["currency"] = bill.Currency
	}
	if bill.ReportedTotal != "" {
		m["reported_total"] = bill.ReportedTotal
	}
	if svcs := distinctItemValues(bill.Items, func(it LineItem) string { return it.Service }, 20); len(svcs) > 0 {
		m["services"] = svcs
	}
	if regs := distinctItemValues(bill.Items, func(it LineItem) string { return it.Region }, 20); len(regs) > 0 {
		m["regions"] = regs
	}
	raw, err := json.Marshal(m)
	if err != nil {
		return nil
	}
	return NormalizeStructuredJSON(raw)
}

func distinctItemValues(items []LineItem, pick func(LineItem) string, limit int) []string {
	seen := map[string]bool{}
	var out []string
	for _, it := range items {
		v := strings.TrimSpace(pick(it))
		if v == "" || seen[v] {
			continue
		}
		seen[v] = true
		out = append(out, v)
		if len(out) >= limit {
			break
		}
	}
	return out
}

// FormatDocumentContext builds compact AI context for one document, including structured_json when present
// so chat/query answering reads nested details directly without re-parsing raw pages.
func FormatDocumentContext(d Document) string {
	var sb strings.Builder
	title := d.Title
	if title == "" {
		title = d.OrigName
	}
	fmt.Fprintf(&sb, "Document %s (%s): %s\n", d.ID, d.DocType, title)
	if d.Sender != "" {
		fmt.Fprintf(&sb, "Sender: %s\n", d.Sender)
	}
	if d.DocDate != "" {
		fmt.Fprintf(&sb, "Date: %s\n", d.DocDate)
	}
	if d.Amount != "" {
		fmt.Fprintf(&sb, "Amount: %s %s\n", d.Amount, strings.TrimSpace(d.Currency))
	}
	if d.Deadline != "" {
		fmt.Fprintf(&sb, "Deadline: %s\n", d.Deadline)
	}
	if sj := CompactStructuredPreview(d.StructuredJSON, 4096); sj != "" {
		fmt.Fprintf(&sb, "Structured details: %s\n", sj)
	}
	return strings.TrimSpace(sb.String())
}

// CompactStructuredPreview returns a compact single-line JSON string up to limit bytes, or "" when empty.
func CompactStructuredPreview(raw json.RawMessage, limit int) string {
	norm := NormalizeStructuredJSON(raw)
	if len(norm) == 0 {
		return ""
	}
	if limit > 0 && len(norm) > limit {
		cut := limit
		for cut > 0 && norm[cut]&0xC0 == 0x80 {
			cut--
		}
		return string(norm[:cut]) + "..."
	}
	return string(norm)
}
