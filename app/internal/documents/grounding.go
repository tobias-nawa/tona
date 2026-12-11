// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"math"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

// WordSpan records the exact word indices and merged bounding box on a page where a field value was grounded.
type WordSpan struct {
	Start int     `json:"start"`
	End   int     `json:"end"`
	X     float64 `json:"x"`
	Y     float64 `json:"y"`
	W     float64 `json:"w"`
	H     float64 `json:"h"`
}

// FieldValue is one extracted schema field together with its normalized forms and deterministic grounding provenance.
type FieldValue struct {
	Key         string    `json:"key"`
	Kind        string    `json:"kind"`
	Value       string    `json:"value"`
	RawValue    string    `json:"raw_value,omitempty"`
	ValueNum    *float64  `json:"value_num,omitempty"`
	Currency    string    `json:"currency,omitempty"`
	DateISO     string    `json:"date_iso,omitempty"`
	Grounded    bool      `json:"grounded"`
	NeedsReview bool      `json:"needs_review"`
	Page        int       `json:"page,omitempty"`
	WordSpan    *WordSpan `json:"word_span,omitempty"`
	Source      string    `json:"source,omitempty"`
}

var enumSynonyms = map[string][]string{
	"refund":  {"refund", "credit", "erstattung", "guthaben", "r\u00fcckzahlung", "rueckzahlung", "zu erstatten"},
	"payment": {"payment", "balance due", "amount due", "nachzahlung", "zahlung", "zu zahlen", "f\u00e4llig", "faellig"},
}

// GroundFields deterministically verifies every extracted field against the parsed page text and word boxes (#278).
// Any field value not grounded in the page text is flagged Grounded=false, NeedsReview=true, and added to uncertain.
func GroundFields(docType string, schemas []TypeSchema, raw map[string]string, pages []parseclient.Page, source string) ([]FieldValue, []string) {
	ts := SchemaFor(schemas, docType)
	workPages := ensureWords(pages)
	out := make([]FieldValue, 0, len(ts.Fields))
	uncert := []string{}
	curVal := NormalizeCurrency(cleanExtractedValue(raw["currency"]))

	for _, spec := range ts.Fields {
		val := cleanExtractedValue(raw[spec.Key])
		if val == "" {
			if spec.Required {
				uncert = append(uncert, spec.Key)
				if top := topLevelUncertainKey(spec.Key); top != "" && top != spec.Key {
					uncert = append(uncert, top)
				}
			}
			continue
		}
		if spec.Kind == KindAmount && !isValidAmount(val) {
			uncert = append(uncert, spec.Key)
			if top := topLevelUncertainKey(spec.Key); top != "" && top != spec.Key {
				uncert = append(uncert, top)
			}
			continue
		}
		fv := groundOne(spec, val, curVal, workPages, source)
		out = append(out, fv)
		if !fv.Grounded {
			uncert = append(uncert, spec.Key)
			if top := topLevelUncertainKey(spec.Key); top != "" && top != spec.Key {
				uncert = append(uncert, top)
			}
		}
	}
	return out, cleanList(uncert)
}

func groundOne(spec FieldSpec, rawVal, curVal string, pages []parseclient.Page, source string) FieldValue {
	fv := FieldValue{
		Key:      spec.Key,
		Kind:     spec.Kind,
		Value:    rawVal,
		Source:   source,
		Grounded: false,
	}
	var pageN int
	var span *WordSpan
	switch spec.Kind {
	case KindDate:
		if iso, ok := ParseDate(rawVal); ok {
			if iso != rawVal {
				fv.RawValue = rawVal
			}
			fv.Value = iso
			fv.DateISO = iso
			pageN, span = findDateOnPages(iso, pages)
		}
	case KindAmount:
		if canon, num, ok := ParseAmount(rawVal); ok {
			if canon != rawVal {
				fv.RawValue = rawVal
			}
			fv.Value = canon
			fv.ValueNum = &num
			fv.Currency = curVal
			pageN, span = findAmountOnPages(num, pages)
		}
	case KindCurrency:
		if iso := NormalizeCurrency(rawVal); iso != "" {
			if iso != rawVal {
				fv.RawValue = rawVal
			}
			fv.Value = iso
			fv.Currency = iso
			pageN, span = findCurrencyOnPages(iso, pages)
		}
	case KindEnum:
		norm := strings.ToLower(strings.TrimSpace(rawVal))
		fv.Value = norm
		pageN, span = findEnumOnPages(norm, pages)
	default:
		pageN, span = findTextOnPages(rawVal, pages)
	}
	if pageN > 0 && span != nil {
		fv.Grounded = true
		fv.NeedsReview = false
		fv.Page = pageN
		fv.WordSpan = span
	} else {
		fv.Grounded = false
		fv.NeedsReview = true
	}
	return fv
}

func ensureWords(pages []parseclient.Page) []parseclient.Page {
	out := make([]parseclient.Page, len(pages))
	for i, p := range pages {
		if len(p.Words) == 0 && strings.TrimSpace(p.Text) != "" {
			gen := parseclient.PagesFromPlainText(p.Text)
			if len(gen) > 0 {
				p.Words = gen[0].Words
			}
		}
		out[i] = p
	}
	return out
}

func findDateOnPages(targetISO string, pages []parseclient.Page) (int, *WordSpan) {
	for _, p := range pages {
		for i := 0; i < len(p.Words); i++ {
			for win := 1; win <= 4 && i+win <= len(p.Words); win++ {
				cand := trimMarkdownEdge(joinWords(p.Words[i : i+win]))
				if iso, ok := ParseDate(cand); ok && iso == targetISO {
					return p.N, spanBox(p.Words, i, i+win)
				}
			}
		}
	}
	return 0, nil
}

func findAmountOnPages(target float64, pages []parseclient.Page) (int, *WordSpan) {
	for _, p := range pages {
		for i := 0; i < len(p.Words); i++ {
			for win := 1; win <= 2 && i+win <= len(p.Words); win++ {
				cand := trimMarkdownEdge(joinWords(p.Words[i : i+win]))
				if _, num, ok := ParseAmount(cand); ok && math.Abs(num-target) < 1e-6 {
					return p.N, spanBox(p.Words, i, i+win)
				}
			}
		}
	}
	return 0, nil
}

func findCurrencyOnPages(targetISO string, pages []parseclient.Page) (int, *WordSpan) {
	sym := currencySymbol(targetISO)
	for _, p := range pages {
		for i, w := range p.Words {
			if NormalizeCurrency(trimMarkdownEdge(w.Text)) == targetISO {
				return p.N, spanBox(p.Words, i, i+1)
			}
			if sym != "" && strings.Contains(w.Text, sym) {
				return p.N, spanBox(p.Words, i, i+1)
			}
		}
	}
	return 0, nil
}

func currencySymbol(iso string) string {
	switch iso {
	case "EUR":
		return "€"
	case "USD":
		return "$"
	case "GBP":
		return "£"
	default:
		return ""
	}
}

func findEnumOnPages(val string, pages []parseclient.Page) (int, *WordSpan) {
	cands := enumSynonyms[val]
	if len(cands) == 0 {
		cands = []string{val}
	}
	for _, c := range cands {
		if pageN, span := findTextOnPages(c, pages); pageN > 0 {
			return pageN, span
		}
	}
	return 0, nil
}

func findTextOnPages(needle string, pages []parseclient.Page) (int, *WordSpan) {
	want := tokenizeForMatch(needle)
	if len(want) == 0 {
		return 0, nil
	}
	for _, p := range pages {
		if span := matchWordTokens(want, p.Words); span != nil {
			return p.N, span
		}
	}
	// Substring fallback handles attached labels like "Rechnungsnr.:RE-2025-01" or compound identifiers.
	lowNeedle := NormalizeText(needle)
	for _, p := range pages {
		for i, w := range p.Words {
			if strings.Contains(strings.ToLower(w.Text), lowNeedle) {
				return p.N, spanBox(p.Words, i, i+1)
			}
		}
	}
	return 0, nil
}

func tokenizeForMatch(s string) []string {
	parts := strings.Fields(NormalizeText(s))
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		clean := stripOuterPunct(p)
		if clean != "" {
			out = append(out, clean)
		}
	}
	return out
}

func matchWordTokens(want []string, words []parseclient.Word) *WordSpan {
	if len(want) == 0 || len(words) < len(want) {
		return nil
	}
	for i := 0; i <= len(words)-len(want); i++ {
		ok := true
		for j, wt := range want {
			if stripOuterPunct(words[i+j].Text) != wt {
				ok = false
				break
			}
		}
		if ok {
			return spanBox(words, i, i+len(want))
		}
	}
	return nil
}

func joinWords(ws []parseclient.Word) string {
	parts := make([]string, len(ws))
	for i, w := range ws {
		parts[i] = w.Text
	}
	return strings.Join(parts, " ")
}

func spanBox(words []parseclient.Word, start, end int) *WordSpan {
	minX, minY := words[start].X, words[start].Y
	maxX, maxY := words[start].X+words[start].W, words[start].Y+words[start].H
	for i := start + 1; i < end; i++ {
		w := words[i]
		minX = min(minX, w.X)
		minY = min(minY, w.Y)
		maxX = max(maxX, w.X+w.W)
		maxY = max(maxY, w.Y+w.H)
	}
	return &WordSpan{
		Start: start,
		End:   end,
		X:     minX,
		Y:     minY,
		W:     max(0, maxX-minX),
		H:     max(0, maxY-minY),
	}
}

func topLevelUncertainKey(fieldKey string) string {
	switch fieldKey {
	case "sender", "office", "party":
		return "sender"
	case "date", "start_date":
		return "doc_date"
	case "amount", "monthly_amount":
		return "amount"
	case "due_date", "objection_deadline", "deadline":
		return "deadline"
	default:
		return fieldKey
	}
}
