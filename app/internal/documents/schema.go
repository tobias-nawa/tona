// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strings"
)

// Supported field kinds for per-document-type schemas (#278).
const (
	KindText     = "text"
	KindDate     = "date"
	KindAmount   = "amount"
	KindCurrency = "currency"
	KindEnum     = "enum"
)

// FieldSpec describes one structured field of a document type.
type FieldSpec struct {
	Key      string   `json:"key"`
	Label    string   `json:"label"`
	Kind     string   `json:"kind"`
	Required bool     `json:"required,omitempty"`
	Enum     []string `json:"enum,omitempty"`
}

// TypeSchema defines the user-editable structured fields for one document type.
type TypeSchema struct {
	DocType string      `json:"doc_type"`
	Fields  []FieldSpec `json:"fields"`
}

var fieldKeyRe = regexp.MustCompile(`^[a-z][a-z0-9_]{0,47}$`)

// DefaultSchemas returns the built-in field schemas per document type (#278).
func DefaultSchemas() []TypeSchema {
	return []TypeSchema{
		{
			DocType: "Invoice",
			Fields: []FieldSpec{
				{Key: "sender", Label: "Sender", Kind: KindText, Required: true},
				{Key: "date", Label: "Date", Kind: KindDate, Required: true},
				{Key: "amount", Label: "Amount", Kind: KindAmount, Required: true},
				{Key: "currency", Label: "Currency", Kind: KindCurrency},
				{Key: "invoice_number", Label: "Invoice number", Kind: KindText},
				{Key: "due_date", Label: "Due date", Kind: KindDate},
				{Key: "customer_number", Label: "Customer number", Kind: KindText},
				{Key: "iban", Label: "IBAN", Kind: KindText},
			},
		},
		{
			DocType: "Tax",
			Fields: []FieldSpec{
				{Key: "office", Label: "Tax office", Kind: KindText, Required: true},
				{Key: "tax_year", Label: "Tax year", Kind: KindText, Required: true},
				{Key: "refund_or_payment", Label: "Refund or payment", Kind: KindEnum, Enum: []string{"refund", "payment"}},
				{Key: "amount", Label: "Amount", Kind: KindAmount},
				{Key: "currency", Label: "Currency", Kind: KindCurrency},
				{Key: "objection_deadline", Label: "Objection deadline", Kind: KindDate},
			},
		},
		{
			DocType: "Contract",
			Fields: []FieldSpec{
				{Key: "party", Label: "Party", Kind: KindText, Required: true},
				{Key: "start_date", Label: "Start date", Kind: KindDate, Required: true},
				{Key: "term", Label: "Term", Kind: KindText},
				{Key: "notice_period", Label: "Notice period", Kind: KindText},
				{Key: "monthly_amount", Label: "Monthly amount", Kind: KindAmount},
				{Key: "currency", Label: "Currency", Kind: KindCurrency},
			},
		},
		{
			DocType: "Letter",
			Fields: []FieldSpec{
				{Key: "sender", Label: "Sender", Kind: KindText, Required: true},
				{Key: "date", Label: "Date", Kind: KindDate, Required: true},
				{Key: "subject", Label: "Subject", Kind: KindText},
				{Key: "deadline", Label: "Deadline", Kind: KindDate},
			},
		},
		{
			DocType: "Other",
			Fields: []FieldSpec{
				{Key: "sender", Label: "Sender", Kind: KindText},
				{Key: "date", Label: "Date", Kind: KindDate},
				{Key: "subject", Label: "Subject", Kind: KindText},
				{Key: "deadline", Label: "Deadline", Kind: KindDate},
			},
		},
	}
}

// SchemaFor returns the matching TypeSchema for docType (case-insensitive), falling back to Other.
func SchemaFor(schemas []TypeSchema, docType string) TypeSchema {
	if len(schemas) == 0 {
		schemas = DefaultSchemas()
	}
	for _, ts := range schemas {
		if strings.EqualFold(ts.DocType, docType) {
			return ts
		}
	}
	for _, ts := range schemas {
		if strings.EqualFold(ts.DocType, "Other") {
			return ts
		}
	}
	return DefaultSchemas()[len(DefaultSchemas())-1]
}

// ValidateSchemas checks user-edited schemas before persisting them.
func ValidateSchemas(in []TypeSchema) ([]TypeSchema, error) {
	if len(in) == 0 {
		return nil, errors.New("at least one document type schema is required")
	}
	if len(in) > 32 {
		return nil, errors.New("at most 32 document type schemas are allowed")
	}
	out := make([]TypeSchema, 0, len(in))
	seenType := map[string]bool{}
	for _, ts := range in {
		clean, err := validateTypeSchema(ts, seenType)
		if err != nil {
			return nil, err
		}
		out = append(out, clean)
	}
	return out, nil
}

func validateTypeSchema(ts TypeSchema, seenType map[string]bool) (TypeSchema, error) {
	name := strings.TrimSpace(ts.DocType)
	if name == "" || len(name) > 48 {
		return TypeSchema{}, errors.New("document type name must be 1 to 48 characters")
	}
	low := strings.ToLower(name)
	if seenType[low] {
		return TypeSchema{}, fmt.Errorf("duplicate document type %q", name)
	}
	seenType[low] = true
	if len(ts.Fields) == 0 || len(ts.Fields) > 32 {
		return TypeSchema{}, fmt.Errorf("document type %q must define 1 to 32 fields", name)
	}
	fields, err := validateFieldSpecs(name, ts.Fields)
	if err != nil {
		return TypeSchema{}, err
	}
	return TypeSchema{DocType: name, Fields: fields}, nil
}

func validateFieldSpecs(docType string, in []FieldSpec) ([]FieldSpec, error) {
	out := make([]FieldSpec, 0, len(in))
	seenKey := map[string]bool{}
	for _, f := range in {
		key := strings.TrimSpace(f.Key)
		if !fieldKeyRe.MatchString(key) {
			return nil, fmt.Errorf("%s: invalid field key %q", docType, f.Key)
		}
		if seenKey[key] {
			return nil, fmt.Errorf("%s: duplicate field key %q", docType, key)
		}
		seenKey[key] = true
		kind := strings.TrimSpace(f.Kind)
		if kind == "" {
			kind = KindText
		}
		if !validKind(kind) {
			return nil, fmt.Errorf("%s.%s: unknown field kind %q", docType, key, kind)
		}
		label := strings.TrimSpace(f.Label)
		if label == "" {
			label = key
		}
		out = append(out, FieldSpec{
			Key:      key,
			Label:    label,
			Kind:     kind,
			Required: f.Required,
			Enum:     cleanList(f.Enum),
		})
	}
	return out, nil
}

func validKind(k string) bool {
	switch k {
	case KindText, KindDate, KindAmount, KindCurrency, KindEnum:
		return true
	default:
		return false
	}
}

// BuildExtractionJSONSchema produces an OpenAI-compatible strict JSON Schema for structured field extraction (#278).
// When docType is empty, the union of all schema field keys is allowed alongside doc_type selection.
func BuildExtractionJSONSchema(schemas []TypeSchema, docType string) json.RawMessage {
	if len(schemas) == 0 {
		schemas = DefaultSchemas()
	}
	fieldProps := map[string]any{}
	reqFields := []string{}
	types := make([]string, 0, len(schemas))
	var selected []TypeSchema
	if docType != "" {
		ts := SchemaFor(schemas, docType)
		selected = []TypeSchema{ts}
		types = []string{ts.DocType}
	} else {
		selected = schemas
		for _, ts := range schemas {
			types = append(types, ts.DocType)
		}
	}
	for _, ts := range selected {
		for _, f := range ts.Fields {
			if _, exists := fieldProps[f.Key]; exists {
				continue
			}
			prop := map[string]any{"type": []string{"string", "null"}}
			if len(f.Enum) > 0 {
				vals := make([]any, 0, len(f.Enum)+1)
				for _, e := range f.Enum {
					vals = append(vals, e)
				}
				vals = append(vals, nil)
				prop["enum"] = vals
			}
			fieldProps[f.Key] = prop
			reqFields = append(reqFields, f.Key)
		}
	}
	root := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required":             []string{"doc_type", "title", "fields", "tags"},
		"properties": map[string]any{
			"doc_type": map[string]any{"type": "string", "enum": types},
			"title":    map[string]any{"type": "string"},
			"folder":   map[string]any{"type": []string{"string", "null"}},
			"summary":  map[string]any{"type": []string{"string", "null"}},
			"tags":     map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
			"fields": map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             reqFields,
				"properties":           fieldProps,
			},
			"structured": map[string]any{
				"type":                 []string{"object", "null"},
				"additionalProperties": true,
			},
		},
	}
	raw, _ := json.Marshal(root)
	return raw
}
