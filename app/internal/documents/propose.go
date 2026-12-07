// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"path/filepath"
	"regexp"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

type proposal struct {
	title, sender, docType, docDate, amount, currency, deadline string
	tags, uncertain                                             []string
}

var (
	reISODate  = regexp.MustCompile(`\b(20[0-9]{2}-[01][0-9]-[0-3][0-9])\b`)
	reDMYDate  = regexp.MustCompile(`\b([0-3][0-9])\.([01][0-9])\.(20[0-9]{2})\b`)
	reAmount   = regexp.MustCompile(`(?i)(?:total|amount|sum|betrag|summe|due|balance|gesamt)[^\n0-9]{0,20}([0-9]{1,6}[.,][0-9]{2})\s*(EUR|USD|CHF|GBP|€|\$)?`)
	reDeadline = regexp.MustCompile(`(?i)(?:due(?:\s+by|\s+date)?|deadline|pay(?:\s+by)?|frist|zahlbar\s+bis)[^\n0-9]{0,20}(20[0-9]{2}-[01][0-9]-[0-3][0-9]|[0-3][0-9]\.[01][0-9]\.20[0-9]{2})`)
	reFrom     = regexp.MustCompile(`(?im)^(?:from|sender|absender|issuer|company|firma):\s*(.+)$`)
)

// proposeFields derives initial field suggestions from extracted page text and filename, marking any missing or
// heuristic field as uncertain so the UI flags it with "?".
func proposeFields(origName string, pages []parseclient.Page) proposal {
	var sb strings.Builder
	for _, p := range pages {
		sb.WriteString(p.Text)
		sb.WriteByte('\n')
	}
	text := strings.TrimSpace(sb.String())
	p := proposal{
		docType:   classifyType(origName, text),
		docDate:   firstDate(text),
		deadline:  firstDeadline(text),
		tags:      []string{},
		uncertain: []string{},
	}
	p.amount, p.currency = firstAmount(text)
	p.sender = firstSender(text)
	p.title = firstTitle(origName, text)
	if p.docType == "Other" {
		p.uncertain = append(p.uncertain, "doc_type")
	}
	if p.sender == "" {
		p.uncertain = append(p.uncertain, "sender")
	}
	if p.docDate == "" {
		p.uncertain = append(p.uncertain, "doc_date")
	}
	if p.docType == "Invoice" && p.amount == "" {
		p.uncertain = append(p.uncertain, "amount")
	}
	if text == "" {
		p.uncertain = append(p.uncertain, "title")
	}
	if p.docType != "Other" {
		p.tags = append(p.tags, strings.ToLower(p.docType))
	}
	return p
}

func classifyType(origName, text string) string {
	low := strings.ToLower(origName + " " + text)
	switch {
	case hasAny(low, "tax", "finanzamt", "steuer", "einkommensteuer", "irs", "w-2"):
		return "Tax"
	case hasAny(low, "invoice", "rechnung", "amount due", "zahlbar", "iban"):
		return "Invoice"
	case hasAny(low, "insurance", "versicherung", "policy"):
		return "Insurance"
	case hasAny(low, "contract", "vertrag", "agreement", "lease", "mietvertrag"):
		return "Contract"
	case hasAny(low, "doctor", "arzt", "clinic", "hospital", "prescription", "befund", "health"):
		return "Health"
	case hasAny(low, "receipt", "quittung", "beleg"):
		return "Receipt"
	case hasAny(low, "dear ", "sehr geehrte", "letter", "brief"):
		return "Letter"
	default:
		return "Other"
	}
}

func hasAny(s string, words ...string) bool {
	for _, w := range words {
		if strings.Contains(s, w) {
			return true
		}
	}
	return false
}

func firstTitle(origName, text string) string {
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if len(line) >= 4 && len(line) <= 90 {
			return line
		}
	}
	base := strings.TrimSuffix(filepath.Base(origName), filepath.Ext(origName))
	return strings.TrimSpace(strings.NewReplacer("-", " ", "_", " ").Replace(base))
}

func firstSender(text string) string {
	if m := reFrom.FindStringSubmatch(text); len(m) > 1 {
		return strings.TrimSpace(m[1])
	}
	return ""
}

func firstDate(text string) string {
	if m := reISODate.FindStringSubmatch(text); len(m) > 1 {
		return m[1]
	}
	if m := reDMYDate.FindStringSubmatch(text); len(m) > 3 {
		return m[3] + "-" + m[2] + "-" + m[1]
	}
	return ""
}

func firstDeadline(text string) string {
	m := reDeadline.FindStringSubmatch(text)
	if len(m) < 2 {
		return ""
	}
	return firstDate(m[1])
}

func firstAmount(text string) (string, string) {
	m := reAmount.FindStringSubmatch(text)
	if len(m) < 2 {
		return "", ""
	}
	amt := strings.ReplaceAll(m[1], ",", ".")
	cur := strings.ToUpper(strings.TrimSpace(m[2]))
	if cur == "€" || cur == "" {
		cur = "EUR"
	} else if cur == "$" {
		cur = "USD"
	}
	return amt, cur
}
