// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/extract"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

const lineSumTolerance = 0.01

var errSkipTabularPair = errors.New("skip tabular pairing")

// SumCheckResult reports whether line items add up to the invoice total within 1 cent (#282).
type SumCheckResult struct {
	Checked      bool    `json:"checked"`
	OK           bool    `json:"ok"`
	ItemsSum     float64 `json:"items_sum"`
	InvoiceTotal float64 `json:"invoice_total"`
	Diff         float64 `json:"diff"`
	Currency     string  `json:"currency,omitempty"`
	FailPage     int     `json:"fail_page,omitempty"`
	Message      string  `json:"message,omitempty"`
}

// CheckLineItemsSum deterministically verifies SUM(items.amount) == invoiceTotal within 0.01 (#282).
func CheckLineItemsSum(items []LineItem, invoiceTotal, invoiceCurrency string) SumCheckResult {
	if len(items) == 0 {
		return SumCheckResult{Checked: false, OK: true}
	}
	var sum float64
	lastPage := 1
	cur := NormalizeCurrency(invoiceCurrency)
	for _, it := range items {
		sum += it.Amount
		if it.Page > lastPage {
			lastPage = it.Page
		}
		if cur == "" && it.Currency != "" {
			cur = NormalizeCurrency(it.Currency)
		}
	}
	sum = math.Round(sum*100) / 100
	_, total, ok := ParseAmount(invoiceTotal)
	if !ok {
		return SumCheckResult{Checked: false, OK: true, ItemsSum: sum, Currency: cur}
	}
	diff := math.Round((total-sum)*100) / 100
	if math.Abs(diff) <= lineSumTolerance {
		return SumCheckResult{Checked: true, OK: true, ItemsSum: sum, InvoiceTotal: total, Diff: 0, Currency: cur}
	}
	dir := "missing"
	absDiff := diff
	if diff < 0 {
		dir = "over"
		absDiff = -diff
	}
	msg := fmt.Sprintf("Lines do not add up: %.2f %s %s (page %d)", absDiff, cur, dir, lastPage)
	if cur == "" {
		msg = fmt.Sprintf("Lines do not add up: %.2f %s (page %d)", absDiff, dir, lastPage)
	}
	return SumCheckResult{
		Checked:      true,
		OK:           false,
		ItemsSum:     sum,
		InvoiceTotal: total,
		Diff:         diff,
		Currency:     cur,
		FailPage:     lastPage,
		Message:      msg,
	}
}

var (
	rePipeRow  = regexp.MustCompile(`^\s*\|?.+\|.+\|?\s*$`)
	reMultiSp  = regexp.MustCompile(`\s{2,}|\t+`)
	reTrailing = regexp.MustCompile(`([+-]?\d{1,3}(?:[.,]\d{3})*[.,]\d{2})\s*(EUR|USD|CHF|GBP|€|\$|£)?\s*$`)
)

// ExtractLineItemsFromPages parses tabular line items from digital PDF page text layers (#282).
// Handles pipe-delimited tables, tab-separated tables, and multi-space aligned invoice tables across multi-page PDFs.
func ExtractLineItemsFromPages(pages []parseclient.Page, defaultCurrency string) []LineItem {
	var out []LineItem
	cur := NormalizeCurrency(defaultCurrency)
	for _, p := range pages {
		pageN := p.N
		if pageN <= 0 {
			pageN = 1
		}
		for _, line := range strings.Split(p.Text, "\n") {
			if it, ok := parsePageLineItem(line, pageN, cur, len(out)+1); ok {
				if it.Currency == "" {
					it.Currency = cur
				}
				out = append(out, it)
			}
		}
	}
	return out
}

func parsePageLineItem(line string, pageN int, defaultCur string, lineNo int) (LineItem, bool) {
	trimmed := strings.TrimSpace(line)
	if len(trimmed) < 6 || strings.HasPrefix(trimmed, "---") || strings.HasPrefix(trimmed, "| ---") {
		return LineItem{}, false
	}
	low := strings.ToLower(trimmed)
	if isSummaryOrHeaderLine(low) {
		return LineItem{}, false
	}
	var cols []string
	if strings.Contains(trimmed, "|") && rePipeRow.MatchString(trimmed) {
		for _, c := range strings.Split(strings.Trim(trimmed, "|"), "|") {
			cols = append(cols, strings.TrimSpace(c))
		}
	} else {
		cols = reMultiSp.Split(trimmed, -1)
	}
	if len(cols) < 2 {
		return LineItem{}, false
	}
	last := cols[len(cols)-1]
	m := reTrailing.FindStringSubmatch(last)
	if m == nil {
		return LineItem{}, false
	}
	_, amt, ok := ParseAmount(m[1])
	if !ok {
		return LineItem{}, false
	}
	cur := NormalizeCurrency(m[2])
	if cur == "" {
		cur = defaultCur
	}
	svc := strings.TrimSpace(cols[0])
	if svc == "" || isTotalRowLabel(svc) {
		return LineItem{}, false
	}
	it := LineItem{
		LineNo:   lineNo,
		Service:  svc,
		Amount:   amt,
		Currency: cur,
		Page:     pageN,
	}
	populateMiddleCols(&it, cols[1:len(cols)-1])
	return it, true
}

func populateMiddleCols(it *LineItem, mid []string) {
	if len(mid) == 0 {
		return
	}
	if len(mid) >= 1 && !looksNumeric(mid[0]) {
		it.Region = mid[0]
	}
	if len(mid) >= 2 && !looksNumeric(mid[1]) {
		it.CostType = mid[1]
	}
	for _, c := range mid {
		fields := strings.Fields(c)
		if len(fields) >= 1 && looksNumeric(fields[0]) && it.Quantity == nil {
			if _, q, ok := ParseAmount(fields[0]); ok {
				it.Quantity = &q
				if len(fields) >= 2 {
					it.Unit = fields[1]
				}
			}
		}
	}
}

func looksNumeric(s string) bool {
	s = strings.TrimSpace(s)
	if s == "" {
		return false
	}
	_, _, ok := ParseAmount(s)
	return ok
}

func isSummaryOrHeaderLine(low string) bool {
	for _, pref := range []string{
		"total", "subtotal", "grand total", "amount due", "balance due", "gesamt", "summe",
		"service ", "product ", "description ", "from:", "date:", "due by:", "invoice ", "rechnung ", "page ",
	} {
		if strings.HasPrefix(low, pref) {
			return true
		}
	}
	return false
}

// UpdateLineItems replaces a document's line items, re-runs the deterministic sum check, and updates review flags.
func (s *Store) UpdateLineItems(docID string, items []LineItem) (Document, SumCheckResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	d, err := s.Get(docID)
	if err != nil {
		return Document{}, SumCheckResult{}, err
	}
	if err := s.SaveLineItems(docID, items); err != nil {
		return Document{}, SumCheckResult{}, err
	}
	sc := CheckLineItemsSum(items, d.Amount, d.Currency)
	applySumCheck(&d, sc)
	d.Version++
	d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if err := s.saveDoc(d); err != nil {
		return Document{}, SumCheckResult{}, err
	}
	_ = s.recordVersion(d, "user", fmt.Sprintf("Updated %d line items", len(items)))
	s.gen.Add(1)
	return d, sc, nil
}

func applySumCheck(d *Document, sc SumCheckResult) {
	if sc.Checked && !sc.OK {
		d.LineSumError = sc.Message
		d.Uncertain = cleanList(append(d.Uncertain, "line_items_sum"))
		if d.State == StateFiled {
			d.State = StateNeedsYou
		}
		return
	}
	d.LineSumError = ""
	d.Uncertain = removeItem(d.Uncertain, "line_items_sum")
}

// findMatchingPDFForTabular finds an existing PDF invoice of the same month and sender (or matching total)
// so PDF + CSV/XLSX bills of the same month become one unified document (#282).
func (s *Store) findMatchingPDFForTabular(bill TabularBill) (Document, bool) {
	if len(bill.Items) == 0 {
		return Document{}, false
	}
	billYM := ""
	if len(bill.DocDate) >= 7 {
		billYM = bill.DocDate[:7]
	}
	sc := CheckLineItemsSum(bill.Items, "", bill.Currency)
	docs, _, err := s.List(Filter{View: "all"})
	if err != nil {
		return Document{}, false
	}
	for _, cand := range docs {
		if pdfMatchesTabular(cand, bill, billYM, sc.ItemsSum) {
			if full, err := s.Get(cand.ID); err == nil {
				return full, true
			}
		}
	}
	return Document{}, false
}

func pdfMatchesTabular(cand Document, bill TabularBill, billYM string, itemsSum float64) bool {
	if cand.IsLocal() || cand.Mime != "application/pdf" {
		return false
	}
	if billYM != "" && len(cand.DocDate) >= 7 && cand.DocDate[:7] != billYM {
		return false
	}
	if sendersOverlap(bill.Sender, cand.Sender) {
		return true
	}
	if billYM == "" {
		return false
	}
	_, candAmt, ok := ParseAmount(cand.Amount)
	return ok && math.Abs(candAmt-itemsSum) <= lineSumTolerance
}

func sendersOverlap(a, b string) bool {
	la, lb := strings.ToLower(strings.TrimSpace(a)), strings.ToLower(strings.TrimSpace(b))
	if la == "" || lb == "" {
		return false
	}
	return la == lb || strings.Contains(la, lb) || strings.Contains(lb, la)
}

// attachTabularToPDF pairs a CSV/XLSX bill with an existing same-month PDF invoice as one unified document (#282).
func (s *Store) attachTabularToPDF(pdfDoc Document, origName string, data []byte, bill TabularBill) (Document, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.attachTabularToPDFLocked(pdfDoc.ID, origName, data, bill)
}

func (s *Store) attachTabularToPDFLocked(docID, origName string, data []byte, bill TabularBill) (Document, error) {
	pdfDoc, err := s.Get(docID)
	if err != nil {
		return Document{}, err
	}
	if pdfDoc.IsLocal() {
		return Document{}, errSkipTabularPair
	}
	oldPaired := pdfDoc.PairedFile
	pairRel := filepath.ToSlash(filepath.Join(".tona", "paired", pdfDoc.ID+"-"+safeBaseName(origName)))
	if err := s.writeFileAtomicRel(pairRel, data); err != nil {
		return Document{}, err
	}
	if err := s.SaveLineItems(pdfDoc.ID, bill.Items); err != nil {
		if pairRel != oldPaired {
			_ = s.removeRel(pairRel)
		}
		return Document{}, err
	}
	pdfDoc.PairedFile = pairRel
	if pdfDoc.Currency == "" && bill.Currency != "" {
		pdfDoc.Currency = bill.Currency
	}
	sc := CheckLineItemsSum(bill.Items, pdfDoc.Amount, pdfDoc.Currency)
	applySumCheck(&pdfDoc, sc)
	pdfDoc.StructuredJSON = MergeStructuredJSON(pdfDoc.StructuredJSON, BuildTabularStructuredJSON(origName, bill, sc))
	pdfDoc.Version++
	pdfDoc.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if err := s.saveDoc(pdfDoc); err != nil {
		if pairRel != oldPaired {
			_ = s.removeRel(pairRel)
		}
		return Document{}, err
	}
	if oldPaired != "" && oldPaired != pairRel {
		_ = s.removeRel(oldPaired)
	}
	if err := s.recordVersion(pdfDoc, "model", fmt.Sprintf("Paired %s (%d line items)", origName, len(bill.Items))); err != nil {
		return Document{}, err
	}
	s.gen.Add(1)
	pdfDoc.LineItems = bill.Items
	return pdfDoc, nil
}

func isTabularExt(name string) bool {
	switch strings.ToLower(filepath.Ext(name)) {
	case ".csv", ".tsv", ".xlsx", ".xlsm", ".ods":
		return true
	default:
		return false
	}
}

func (s *Store) ingestTabular(ctx context.Context, cleanName string, data []byte, parser Parser, opts ingestOpts) (Document, bool, *parseclient.Result, error) {
	if extract.IsEncryptedOffice(data) {
		return Document{}, false, nil, nil
	}
	bill, preParsed, parseErr := parseTabularWithSandbox(ctx, cleanName, data, parser)
	if parseErr != nil {
		return Document{}, false, nil, parseErr
	}
	if len(bill.Items) == 0 {
		return Document{}, false, preParsed, nil
	}
	if opts.checkVersion && opts.scope != ScopeLocal {
		if existing, ok := s.findMatchingPDFForTabular(bill); ok {
			var (
				paired Document
				err    error
			)
			if opts.locked {
				paired, err = s.attachTabularToPDFLocked(existing.ID, cleanName, data, bill)
			} else {
				paired, err = s.attachTabularToPDF(existing, cleanName, data, bill)
			}
			if !errors.Is(err, errSkipTabularPair) {
				return paired, true, nil, err
			}
		}
	}
	doc, err := s.createStandaloneTabularDoc(cleanName, data, bill, opts)
	return doc, true, nil, err
}

func parseTabularWithSandbox(ctx context.Context, cleanName string, data []byte, parser Parser) (TabularBill, *parseclient.Result, error) {
	if parser != nil {
		if kind, ok := parseclient.KindOf(cleanName); ok {
			res, err := parser.Parse(ctx, kind, data)
			if err == nil {
				bill, _ := tabularBillFromParseResult(cleanName, res)
				return bill, res, nil
			}
			if !errors.Is(err, parseclient.ErrNoSandbox) {
				return TabularBill{}, nil, err
			}
		}
	}
	bill, err := ParseTabularBill(cleanName, data)
	if err != nil {
		return TabularBill{}, nil, nil
	}
	return bill, nil, nil
}

func tabularBillFromParseResult(filename string, res *parseclient.Result) (TabularBill, error) {
	if res == nil {
		return TabularBill{}, errors.New("empty parse result")
	}
	for _, sh := range res.Sheets {
		if len(sh.Rows) > 0 {
			return MapRowsToLineItems(sh.Rows, filename)
		}
	}
	return TabularBill{}, errors.New("parse result contains no sheet rows")
}

func (s *Store) createStandaloneTabularDoc(cleanName string, data []byte, bill TabularBill, opts ingestOpts) (Document, error) {
	relPath, err := s.writeUnique("Inbox", safeBaseName(cleanName), data)
	if err != nil {
		return Document{}, err
	}
	sc := CheckLineItemsSum(bill.Items, bill.ReportedTotal, bill.Currency)
	totalStr := bill.ReportedTotal
	if totalStr == "" {
		totalStr = fmt.Sprintf("%.2f", sc.ItemsSum)
	}
	now := time.Now().UTC().Format(time.RFC3339)
	d := Document{
		ID:             newID(),
		State:          StateNeedsYou,
		OrigName:       cleanName,
		RelPath:        relPath,
		SHA256:         sha256Hex(data),
		SizeBytes:      int64(len(data)),
		Mime:           mimeOf(cleanName),
		Title:          firstTitle(cleanName, ""),
		Sender:         bill.Sender,
		DocType:        "Invoice",
		DocDate:        bill.DocDate,
		Amount:         totalStr,
		Currency:       bill.Currency,
		Tags:           []string{"invoice"},
		Uncertain:      []string{},
		Pages:          []parseclient.Page{{N: 1, Text: formatTabularSummaryText(bill)}},
		StructuredJSON: BuildTabularStructuredJSON(cleanName, bill, sc),
		Scope:          opts.scope,
		ScopeOwner:     opts.scopeOwner,
		Version:        1,
		CreatedAt:      now,
		UpdatedAt:      now,
	}
	d.textSimHash, _ = TextSimHash(d.Pages[0].Text)
	applySumCheck(&d, sc)
	if err := s.insertDoc(d); err != nil {
		return Document{}, err
	}
	if err := s.SaveLineItems(d.ID, bill.Items); err != nil {
		return Document{}, err
	}
	s.saveTabularFields(&d)
	_ = s.recordVersion(d, "model", fmt.Sprintf("Imported %d line items", len(bill.Items)))
	s.gen.Add(1)
	if !d.IsLocal() {
		s.indexDoc(d)
	}
	d.LineItems = bill.Items
	return d, nil
}

func (s *Store) saveTabularFields(d *Document) {
	schemas, _ := s.Schemas()
	raw := map[string]string{"sender": d.Sender, "date": d.DocDate, "amount": d.Amount, "currency": d.Currency}
	fields, _ := GroundFields("Invoice", schemas, raw, d.Pages, "tabular")
	for i := range fields {
		fields[i].Grounded = true
		fields[i].NeedsReview = false
		fields[i].Page = 1
	}
	d.Fields = fields
	_ = s.saveFields(d.ID, d.DocType, d.Sender, fields)
}

func formatTabularSummaryText(bill TabularBill) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "Sender: %s\nDate: %s\nCurrency: %s\n", bill.Sender, bill.DocDate, bill.Currency)
	limit := min(len(bill.Items), 200)
	for _, it := range bill.Items[:limit] {
		fmt.Fprintf(&sb, "%s | %s | %s | %.2f %s\n", it.Service, it.Region, it.CostType, it.Amount, it.Currency)
	}
	return sb.String()
}
