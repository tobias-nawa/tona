// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"strings"
)

// extractXML reads any XML file safely and extracts deterministic fields for XRechnung / ZUGFeRD (CII) and UBL e-invoices.
func extractXML(data []byte) (*Result, error) {
	x := newSafeXML(data)
	st := &xmlExtractor{}
	for {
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
	rootLocal string
	rootSpace string
	format    string
	path      []string
	curAttr   map[string]string
	curText   strings.Builder
	body      strings.Builder

	vendor    string
	invoiceID string
	issueDate string
	dueDate   string
	total     string
	currency  string
}

func (e *xmlExtractor) step(tok xml.Token) {
	switch v := tok.(type) {
	case xml.StartElement:
		e.onStart(v)
	case xml.CharData:
		e.curText.Write(v)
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
	e.path = append(e.path, se.Name.Local)
	e.curText.Reset()
	e.curAttr = map[string]string{}
	for _, a := range se.Attr {
		e.curAttr[a.Name.Local] = strings.TrimSpace(a.Value)
	}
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
			fmt.Fprintf(&e.body, "%s: %s\n", leaf, val)
		}
	}
	e.curText.Reset()
	if len(e.path) > 0 {
		e.path = e.path[:len(e.path)-1]
	}
}

func (e *xmlExtractor) captureEInvoiceField(val string) {
	if e.format == "" {
		return
	}
	p := strings.ToLower(strings.Join(e.path, "/"))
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
	if strings.HasSuffix(p, "/duepayableamount") || (strings.HasSuffix(p, "/grandtotalamount") && e.total == "") {
		e.total = val
		setIfEmpty(&e.currency, strings.ToUpper(e.curAttr["currencyID"]))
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
	if strings.Contains(p, "/accountingsupplierparty/") &&
		(strings.HasSuffix(p, "/registrationname") || strings.HasSuffix(p, "/partyname/name")) {
		setIfEmpty(&e.vendor, val)
		return
	}
	if strings.Contains(p, "/legalmonetarytotal/") &&
		(strings.HasSuffix(p, "/payableamount") || (strings.HasSuffix(p, "/taxinclusiveamount") && e.total == "")) {
		e.total = val
		setIfEmpty(&e.currency, strings.ToUpper(e.curAttr["currencyID"]))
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
		DocType:   "Invoice",
		Title:     title,
		Sender:    e.vendor,
		InvoiceID: e.invoiceID,
		DocDate:   e.issueDate,
		DueDate:   e.dueDate,
		Amount:    e.total,
		Currency:  e.currency,
		Tags:      []string{"invoice", "einvoice"},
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
