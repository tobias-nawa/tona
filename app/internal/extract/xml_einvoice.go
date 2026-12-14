// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"context"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"strings"
)

const (
	// Real UBL/CII e-invoice element paths stay well under 300 bytes; capping at 2 KiB prevents
	// quadratic path allocations on deeply nested tags with long local names.
	maxXMLPathBytes     = 2048
	maxXMLVATEntries    = 64
	xmlCtxCheckInterval = 256
)

// extractXML reads any XML file safely and extracts deterministic fields for XRechnung / ZUGFeRD (CII) and UBL e-invoices.
func extractXML(ctx context.Context, data []byte) (*Result, error) {
	x := newSafeXML([]byte(DecodeTextBytes(data)))
	st := &xmlExtractor{}
	for tokens := 0; ; tokens++ {
		if ctx != nil && tokens%xmlCtxCheckInterval == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		tok, err := x.next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("parse xml: %w", err)
		}
		st.step(tok)
		if st.body.Len() > maxExtractedText {
			break
		}
	}
	meta := st.buildMeta()
	var sb strings.Builder
	if meta != nil {
		writeEInvoiceSummary(&sb, st.format, meta)
		sb.WriteByte('\n')
	}
	sb.WriteString(strings.TrimSpace(st.body.String()))
	return &Result{
		Category: CategoryStructured,
		Mime:     MimeOf(".xml"),
		Pages:    []Page{{N: 1, Text: clipText(strings.TrimSpace(sb.String()), maxExtractedText)}},
		Meta:     meta,
	}, nil
}

type xmlExtractor struct {
	rootLocal  string
	rootSpace  string
	format     string
	path       []string
	pathBytes  int
	lowerPath  []byte
	lowerMarks []int
	curAttr    map[string]string
	curText    strings.Builder
	body       strings.Builder

	vendor       string
	buyer        string
	invoiceID    string
	issueDate    string
	dueDate      string
	netTotal     string
	taxTotal     string
	total        string
	currency     string
	curTax       map[string]string
	vatBreakdown []map[string]string
}

func (e *xmlExtractor) step(tok xml.Token) {
	switch v := tok.(type) {
	case xml.StartElement:
		e.onStart(v)
	case xml.CharData:
		if rem := maxExtractedText - e.curText.Len(); rem > 0 {
			e.curText.Write(v[:min(len(v), rem)])
		}
	case xml.EndElement:
		e.onEnd()
	}
}

func (e *xmlExtractor) onStart(se xml.StartElement) {
	if e.rootLocal == "" {
		e.rootLocal = se.Name.Local
		e.rootSpace = strings.ToLower(se.Name.Space)
		e.detectFormat()
	}
	e.pushPath(se.Name.Local)
	if (se.Name.Local == "ApplicableTradeTax" || se.Name.Local == "TaxSubtotal") && len(e.vatBreakdown) < maxXMLVATEntries {
		e.curTax = map[string]string{}
	}
	e.curText.Reset()
	if len(se.Attr) == 0 {
		e.curAttr = nil
		return
	}
	e.curAttr = make(map[string]string, len(se.Attr))
	for _, a := range se.Attr {
		e.curAttr[a.Name.Local] = strings.TrimSpace(a.Value)
	}
}

func (e *xmlExtractor) pushPath(local string) {
	e.lowerMarks = append(e.lowerMarks, len(e.lowerPath))
	add := len(local)
	if len(e.path) > 0 {
		add++
	}
	e.pathBytes += add
	if e.pathBytes <= maxXMLPathBytes {
		if len(e.lowerPath) > 0 {
			e.lowerPath = append(e.lowerPath, '/')
		}
		e.lowerPath = appendLower(e.lowerPath, local)
	}
	e.path = append(e.path, local)
}

func (e *xmlExtractor) popPath() string {
	n := len(e.path) - 1
	leaf := e.path[n]
	e.path = e.path[:n]
	sub := len(leaf)
	if n > 0 {
		sub++
	}
	e.pathBytes -= sub
	e.lowerPath = e.lowerPath[:e.lowerMarks[n]]
	e.lowerMarks = e.lowerMarks[:n]
	return leaf
}

func appendLower(dst []byte, s string) []byte {
	for i := 0; i < len(s); i++ {
		if s[i] >= 0x80 {
			return append(dst, strings.ToLower(s)...)
		}
	}
	for i := 0; i < len(s); i++ {
		b := s[i]
		if b >= 'A' && b <= 'Z' {
			b += 'a' - 'A'
		}
		dst = append(dst, b)
	}
	return dst
}

func (e *xmlExtractor) detectFormat() {
	switch {
	case e.rootLocal == "CrossIndustryInvoice" || strings.Contains(e.rootSpace, "crossindustryinvoice"):
		e.format = "XRechnung / ZUGFeRD (CII)"
	case (e.rootLocal == "Invoice" || e.rootLocal == "CreditNote") && strings.Contains(e.rootSpace, "ubl"):
		e.format = "XRechnung / UBL"
	case e.rootLocal == "Invoice" || e.rootLocal == "CreditNote":
		e.format = "UBL Invoice"
	}
}

func (e *xmlExtractor) onEnd() {
	val := strings.TrimSpace(e.curText.String())
	if val != "" && len(e.path) > 0 {
		e.captureEInvoiceField(val)
		leaf := e.path[len(e.path)-1]
		if e.body.Len() < maxExtractedText {
			e.body.WriteString(leaf)
			e.body.WriteString(": ")
			e.body.WriteString(val)
			e.body.WriteByte('\n')
		}
	}
	e.curText.Reset()
	if len(e.path) > 0 {
		leaf := e.popPath()
		if leaf == "ApplicableTradeTax" || leaf == "TaxSubtotal" {
			if len(e.curTax) > 0 && len(e.vatBreakdown) < maxXMLVATEntries {
				e.vatBreakdown = append(e.vatBreakdown, e.curTax)
			}
			e.curTax = nil
		}
	}
}

func (e *xmlExtractor) captureEInvoiceField(val string) {
	if e.format == "" || e.pathBytes > maxXMLPathBytes {
		return
	}
	p := string(e.lowerPath)
	if strings.Contains(e.format, "CII") {
		e.captureCII(p, val)
		return
	}
	e.captureUBL(p, val)
}

func (e *xmlExtractor) captureCII(p, val string) {
	switch {
	case strings.HasSuffix(p, "/exchangeddocument/id"):
		setIfEmpty(&e.invoiceID, val)
	case strings.HasSuffix(p, "/exchangeddocument/issuedatetime/datetimestring"):
		setIfEmpty(&e.issueDate, normalizeEInvoiceDate(val))
	case strings.Contains(p, "/sellertradeparty/") && strings.HasSuffix(p, "/name"):
		setIfEmpty(&e.vendor, val)
	case strings.Contains(p, "/specifiedtradepaymentterms/") && strings.HasSuffix(p, "/duedatedatetime/datetimestring"):
		setIfEmpty(&e.dueDate, normalizeEInvoiceDate(val))
	case strings.HasSuffix(p, "/invoicecurrencycode"):
		setIfEmpty(&e.currency, strings.ToUpper(val))
	default:
		e.captureCIIAmount(p, val)
	}
}

func (e *xmlExtractor) captureCIIAmount(p, val string) {
	switch {
	case strings.Contains(p, "/buyertradeparty/") && strings.HasSuffix(p, "/name"):
		setIfEmpty(&e.buyer, val)
	case strings.HasSuffix(p, "/taxbasistotalamount"):
		setIfEmpty(&e.netTotal, val)
	case strings.HasSuffix(p, "/taxtotalamount"):
		setIfEmpty(&e.taxTotal, val)
	case strings.HasSuffix(p, "/duepayableamount") || (strings.HasSuffix(p, "/grandtotalamount") && e.total == ""):
		e.total = val
		setIfEmpty(&e.currency, strings.ToUpper(e.curAttr["currencyID"]))
	default:
		e.captureTaxField(p, val)
	}
}

func (e *xmlExtractor) captureUBL(p, val string) {
	switch p {
	case "invoice/id", "creditnote/id":
		setIfEmpty(&e.invoiceID, val)
	case "invoice/issuedate", "creditnote/issuedate":
		setIfEmpty(&e.issueDate, normalizeEInvoiceDate(val))
	case "invoice/duedate", "creditnote/duedate":
		setIfEmpty(&e.dueDate, normalizeEInvoiceDate(val))
	case "invoice/documentcurrencycode", "creditnote/documentcurrencycode":
		setIfEmpty(&e.currency, strings.ToUpper(val))
	default:
		e.captureUBLNested(p, val)
	}
}

func (e *xmlExtractor) captureUBLNested(p, val string) {
	switch {
	case strings.Contains(p, "/accountingsupplierparty/") &&
		(strings.HasSuffix(p, "/registrationname") || strings.HasSuffix(p, "/partyname/name")):
		setIfEmpty(&e.vendor, val)
	case strings.Contains(p, "/accountingcustomerparty/") &&
		(strings.HasSuffix(p, "/registrationname") || strings.HasSuffix(p, "/partyname/name")):
		setIfEmpty(&e.buyer, val)
	case strings.Contains(p, "/legalmonetarytotal/") && strings.HasSuffix(p, "/taxexclusiveamount"):
		setIfEmpty(&e.netTotal, val)
	case strings.HasSuffix(p, "/taxtotal/taxamount"):
		setIfEmpty(&e.taxTotal, val)
	case strings.Contains(p, "/legalmonetarytotal/") &&
		(strings.HasSuffix(p, "/payableamount") || (strings.HasSuffix(p, "/taxinclusiveamount") && e.total == "")):
		e.total = val
		setIfEmpty(&e.currency, strings.ToUpper(e.curAttr["currencyID"]))
	default:
		e.captureTaxField(p, val)
	}
}

func (e *xmlExtractor) captureTaxField(p, val string) {
	if e.curTax == nil {
		return
	}
	switch {
	case strings.HasSuffix(p, "/rateapplicablepercent") || strings.HasSuffix(p, "/percent"):
		e.curTax["rate"] = val
	case strings.HasSuffix(p, "/basisamount") || strings.HasSuffix(p, "/taxableamount"):
		e.curTax["basis"] = val
	case strings.HasSuffix(p, "/calculatedamount") || strings.HasSuffix(p, "/taxamount"):
		e.curTax["tax_amount"] = val
	}
}

func setIfEmpty(dst *string, val string) {
	if *dst == "" && val != "" {
		*dst = val
	}
}

func (e *xmlExtractor) buildMeta() *StructuredMeta {
	if e.format == "" {
		return nil
	}
	if e.vendor == "" && e.invoiceID == "" && e.total == "" {
		return nil
	}
	title := "Invoice"
	if e.invoiceID != "" {
		title = "Invoice " + e.invoiceID
	}
	if e.vendor != "" {
		title = e.vendor + " - " + title
	}
	return &StructuredMeta{
		DocType:    "Invoice",
		Title:      title,
		Sender:     e.vendor,
		InvoiceID:  e.invoiceID,
		DocDate:    e.issueDate,
		DueDate:    e.dueDate,
		Amount:     e.total,
		Currency:   e.currency,
		Tags:       []string{"invoice", "einvoice"},
		Structured: e.buildStructured(),
	}
}

func (e *xmlExtractor) buildStructured() map[string]any {
	s := map[string]any{"format": e.format}
	putNonEmpty(s, "invoice_id", e.invoiceID)
	putNonEmpty(s, "issue_date", e.issueDate)
	putNonEmpty(s, "due_date", e.dueDate)
	putNonEmpty(s, "currency", e.currency)
	putNonEmpty(s, "seller", e.vendor)
	putNonEmpty(s, "buyer", e.buyer)
	totals := map[string]any{}
	putNonEmpty(totals, "net_total", e.netTotal)
	putNonEmpty(totals, "tax_total", e.taxTotal)
	putNonEmpty(totals, "due_payable", e.total)
	if len(totals) > 0 {
		s["totals"] = totals
	}
	if len(e.vatBreakdown) > 0 {
		s["vat_breakdown"] = e.vatBreakdown
	}
	return s
}

func putNonEmpty(m map[string]any, k, v string) {
	if strings.TrimSpace(v) != "" {
		m[k] = strings.TrimSpace(v)
	}
}

func writeEInvoiceSummary(sb *strings.Builder, format string, m *StructuredMeta) {
	fmt.Fprintf(sb, "Format: %s\n", format)
	if m.Sender != "" {
		fmt.Fprintf(sb, "From: %s\n", m.Sender)
	}
	if m.InvoiceID != "" {
		fmt.Fprintf(sb, "Invoice Number: %s\n", m.InvoiceID)
	}
	if m.DocDate != "" {
		fmt.Fprintf(sb, "Date: %s\n", m.DocDate)
	}
	if m.DueDate != "" {
		fmt.Fprintf(sb, "Due Date: %s\n", m.DueDate)
	}
	if m.Amount != "" {
		if m.Currency != "" {
			fmt.Fprintf(sb, "Total: %s %s\n", m.Amount, m.Currency)
		} else {
			fmt.Fprintf(sb, "Total: %s\n", m.Amount)
		}
	}
}

func normalizeEInvoiceDate(raw string) string {
	s := strings.TrimSpace(raw)
	if len(s) == 8 && allDigits(s) {
		return s[0:4] + "-" + s[4:6] + "-" + s[6:8]
	}
	if len(s) >= 10 && s[4] == '-' && s[7] == '-' {
		return s[:10]
	}
	return s
}

func allDigits(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return len(s) > 0
}
