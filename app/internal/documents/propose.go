// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"regexp"
	"strings"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

type proposal struct {
	title, sender, docType, docDate, amount, currency, deadline string
	tags, uncertain                                             []string
}

const amountNumPattern = `(?:[0-9]{1,3}(?:\.[0-9]{3})+,[0-9]{2}|[0-9]{1,3}(?:,[0-9]{3})+\.[0-9]{2}|[0-9]{1,3}(?:[ \x{00a0}\x{202f}][0-9]{3})+[.,][0-9]{2}|[0-9]{1,3}(?:\.[0-9]{3})+,--?|[0-9]{1,3}(?:[.,][0-9]{3})+|[0-9]{1,9}[.,][0-9]{2}|[0-9]{1,9},--?|[0-9]{1,9})`

var (
	reISODate     = regexp.MustCompile(`\b(20[0-9]{2}-[01][0-9]-[0-3][0-9])\b`)
	reDMYDate     = regexp.MustCompile(`\b([0-3][0-9])\.([01][0-9])\.(20[0-9]{2})\b`)
	reTotalAmount = regexp.MustCompile(`(?i)(?:gesamtbetrag|endbetrag|rechnungsbetrag|grand\s+total|amount\s+due|balance\s+due|total\s+due|total|gesamt)[^\n0-9€$£]{0,20}(EUR|USD|CHF|GBP|Euro|€|\$|£)?\s*(` + amountNumPattern + `)(?:\s*(EUR|USD|CHF|GBP|Euro|€|\$|£))?`)
	reAmount      = regexp.MustCompile(`(?i)(?:total|amount|sum|betrag|summe|due|balance|gesamt)[^\n0-9€$£]{0,20}(EUR|USD|CHF|GBP|Euro|€|\$|£)?\s*(` + amountNumPattern + `)(?:\s*(EUR|USD|CHF|GBP|Euro|€|\$|£))?`)
	reDeadline    = regexp.MustCompile(`(?i)(?:due(?:\s+by|\s+date)?|deadline|pay(?:\s+by)?|frist|zahlbar\s+bis)[^\n0-9]{0,20}(20[0-9]{2}-[01][0-9]-[0-3][0-9]|[0-3][0-9]\.[01][0-9]\.20[0-9]{2})`)
	reFrom        = regexp.MustCompile(`(?im)^(?:from|sender|absender|issuer|company|firma):\s*(.+)$`)
)

// heuristicWindowBytes is the most text the field heuristics read from each end of a document. They run a dozen
// regular expressions over the text; on a 28 MB single-line file that took 9.8 s of one core (profile of Ingest, 2026-12),
// while the fields they find (type, date, sender, title at the head; totals and deadlines at the end) sit near the
// ends. The full text is still stored, indexed, and searchable.
const heuristicWindowBytes = 64 << 10

// heuristicWindow returns text unchanged when it is small, else its head and its tail cut at rune boundaries.
func heuristicWindow(text string) string {
	if len(text) <= 2*heuristicWindowBytes {
		return text
	}
	head, tail := text[:heuristicWindowBytes], text[len(text)-heuristicWindowBytes:]
	for i := 0; i < utf8.UTFMax && !utf8.ValidString(head); i++ {
		head = head[:len(head)-1]
	}
	for len(tail) > 0 && !utf8.RuneStart(tail[0]) {
		tail = tail[1:]
	}
	return head + "\n" + tail
}

// proposeFields derives initial field suggestions from extracted page text and filename, marking any missing or
// heuristic field as uncertain so the UI flags it with "?".
func proposeFields(origName string, pages []parseclient.Page) proposal {
	var sb strings.Builder
	for _, p := range pages {
		sb.WriteString(p.Text)
		sb.WriteByte('\n')
	}
	text := heuristicWindow(strings.TrimSpace(sb.String()))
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
	case hasAny(low, "manual", "handbuch", "anleitung", "betriebshandbuch", "kurzanleitung", "user guide", "quickstart"):
		return "Manual"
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

// proposeFolder derives a sensible hierarchical folder path when the LLM is unavailable or omits folder.
func proposeFolder(origName, docType, sender, text string, knownFolders []string) string {
	low := strings.ToLower(origName + " " + sender + " " + text)
	if matched := matchKnownFolder(low, sender, knownFolders); matched != "" {
		return matched
	}
	senderSeg := cleanFolderSegment(sender)
	switch docType {
	case "Manual":
		return "Manuals"
	case "Invoice":
		if senderSeg != "" {
			return "Invoices/" + senderSeg
		}
		return "Invoices"
	case "Tax":
		return "Finance/Tax"
	case "Insurance":
		return "Finance/Insurance"
	case "Contract":
		return "Contracts"
	case "Health":
		return "Health"
	case "Receipt":
		return "Receipts"
	case "Letter":
		return "Letters"
	default:
		if strings.TrimSpace(text) != "" {
			return "Documents"
		}
		return ""
	}
}

func matchKnownFolder(lowText, sender string, knownFolders []string) string {
	if len(knownFolders) == 0 {
		return ""
	}
	senderLow := strings.ToLower(strings.TrimSpace(sender))
	for _, f := range knownFolders {
		parts := strings.Split(f, "/")
		leaf := strings.ToLower(parts[len(parts)-1])
		if len(leaf) >= 3 && (strings.Contains(senderLow, leaf) || strings.Contains(lowText, leaf)) {
			return f
		}
	}
	// Follow existing Cloud/<Provider> sibling pattern for known cloud providers.
	for _, f := range knownFolders {
		if strings.HasPrefix(strings.ToLower(f), "cloud/") {
			for _, prov := range []string{"AWS", "Azure", "IONOS", "Hetzner", "GCP", "Cloudflare", "DigitalOcean"} {
				if strings.Contains(lowText, strings.ToLower(prov)) {
					return "Cloud/" + prov
				}
			}
			break
		}
	}
	return ""
}

// proposeSummary builds a concise 1-2 sentence fallback summary for non-invoice documents when the LLM is offline.
func proposeSummary(docType, title, text string) string {
	if docType == "Invoice" || docType == "Receipt" {
		return ""
	}
	var kept []string
	titleLow := strings.ToLower(strings.TrimSpace(title))
	for _, line := range strings.Split(text, "\n") {
		clean := strings.TrimSpace(strings.TrimLeft(line, "#*-• "))
		if len(clean) < 12 {
			continue
		}
		if strings.ToLower(clean) == titleLow {
			continue
		}
		kept = append(kept, clean)
		if len(strings.Join(kept, " ")) >= 220 || len(kept) >= 3 {
			break
		}
	}
	return trimSummary(strings.Join(kept, " "))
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
	if h1 := firstMarkdownH1(text); h1 != "" {
		return h1
	}
	for _, line := range strings.Split(text, "\n") {
		line = cleanExtractedValue(line)
		if len(line) >= 4 && len(line) <= 90 && !isGenericDocTitle(line) {
			return line
		}
	}
	return cleanOrigNameTitle(origName)
}

func firstSender(text string) string {
	if m := reFrom.FindStringSubmatch(text); len(m) > 1 {
		return cleanExtractedValue(m[1])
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
	cleaned := cleanExtractedValue(text)
	if amt, cur := findAmountMatch(reTotalAmount, cleaned); amt != "" {
		return amt, cur
	}
	return findAmountMatch(reAmount, cleaned)
}

func findAmountMatch(re *regexp.Regexp, text string) (string, string) {
	for _, idx := range re.FindAllStringSubmatchIndex(text, -1) {
		if len(idx) < 8 || idx[4] < 0 || idx[5] < 0 {
			continue
		}
		if hasNumberContinuation(text, idx[5]) {
			continue
		}
		rawNum := text[idx[4]:idx[5]]
		rawCur := submatchText(text, idx[2], idx[3])
		if rawCur == "" {
			rawCur = submatchText(text, idx[6], idx[7])
		}
		if !strings.ContainsAny(rawNum, "., \u00a0\u202f") && rawCur == "" {
			continue
		}
		canon, _, ok := ParseAmount(rawNum)
		if !ok {
			continue
		}
		cur := NormalizeCurrency(rawCur)
		if cur == "" {
			cur = "EUR"
		}
		return canon, cur
	}
	return "", ""
}

func hasNumberContinuation(text string, end int) bool {
	if end >= len(text) {
		return false
	}
	b := text[end]
	return (b >= '0' && b <= '9') || b == '.' || b == ',' || b == '-'
}

func submatchText(text string, start, end int) string {
	if start < 0 || end < 0 {
		return ""
	}
	return strings.TrimSpace(text[start:end])
}
