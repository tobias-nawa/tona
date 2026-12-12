// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"bytes"
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"strings"
	"unicode/utf8"
)

const (
	maxTabularRows         = 50000
	maxTabularCols         = 128
	maxSharedStringCnt     = 200000
	maxTabularTextBytes    = 8 << 20
	maxTabularServiceBytes = 512
	maxTabularFieldBytes   = 128
)

// TabularBill holds line items and invoice-level metadata parsed directly from a CSV, TSV, or XLSX bill (#282).
type TabularBill struct {
	Sender        string
	DocDate       string
	Currency      string
	ReportedTotal string
	Items         []LineItem
}

// ParseTabularBill parses a CSV, TSV, XLSX, or ODS bill directly without calling a PDF parser (#282).
func ParseTabularBill(filename string, data []byte) (TabularBill, error) {
	ext := strings.ToLower(filepath.Ext(filename))
	var rows [][]string
	var err error
	switch ext {
	case ".csv", ".tsv":
		rows, err = ParseTabularCSV(data, ext == ".tsv")
	case ".xlsx", ".xlsm":
		rows, err = ParseTabularXLSX(data)
	case ".ods":
		rows, err = parseTabularODS(data)
	default:
		return TabularBill{}, fmt.Errorf("unsupported tabular format %q", ext)
	}
	if err != nil {
		return TabularBill{}, err
	}
	return MapRowsToLineItems(rows, filename)
}

// ParseTabularCSV reads CSV/TSV bytes, handling UTF-8 BOM and comma, semicolon (German Excel), or tab delimiters.
func ParseTabularCSV(data []byte, forceTab bool) ([][]string, error) {
	clean := bytes.TrimPrefix(data, []byte{0xef, 0xbb, 0xbf})
	sep := ','
	if forceTab {
		sep = '\t'
	} else {
		sep = detectCSVDelimiter(clean)
	}
	r := csv.NewReader(bytes.NewReader(clean))
	r.Comma = sep
	r.FieldsPerRecord = -1
	r.LazyQuotes = true
	var out [][]string
	totalBytes := 0
	for {
		rec, err := r.Read()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("read csv: %w", err)
		}
		if rowIsEmpty(rec) {
			continue
		}
		rec, rowBytes := capTabularRow(rec)
		if totalBytes+rowBytes > maxTabularTextBytes {
			break
		}
		out = append(out, rec)
		totalBytes += rowBytes
		if len(out) >= maxTabularRows {
			break
		}
	}
	return out, nil
}

func capTabularRow(rec []string) ([]string, int) {
	if len(rec) > maxTabularCols {
		rec = rec[:maxTabularCols]
	}
	rowBytes := 0
	for i, c := range rec {
		if len(c) > maxXLSXCellBytes {
			rec[i] = clipUTF8(c, maxXLSXCellBytes)
		}
		rowBytes += len(rec[i])
	}
	return rec, rowBytes
}

func boundTabularRows(rows [][]string) [][]string {
	out := make([][]string, 0, min(len(rows), maxTabularRows))
	totalBytes := 0
	for _, rec := range rows {
		if len(out) >= maxTabularRows {
			break
		}
		if rowIsEmpty(rec) {
			continue
		}
		cp := make([]string, min(len(rec), maxTabularCols))
		copy(cp, rec)
		cp, rowBytes := capTabularRow(cp)
		if totalBytes+rowBytes > maxTabularTextBytes {
			break
		}
		out = append(out, cp)
		totalBytes += rowBytes
	}
	return out
}

func detectCSVDelimiter(data []byte) rune {
	firstLine := string(data)
	if idx := strings.IndexAny(firstLine, "\r\n"); idx >= 0 {
		firstLine = firstLine[:idx]
	}
	var commas, semis, tabs int
	inQuote := false
	for _, r := range firstLine {
		switch {
		case r == '"':
			inQuote = !inQuote
		case !inQuote && r == ',':
			commas++
		case !inQuote && r == ';':
			semis++
		case !inQuote && r == '\t':
			tabs++
		}
	}
	if tabs > commas && tabs > semis {
		return '\t'
	}
	if semis > commas {
		return ';'
	}
	return ','
}

type colMap struct {
	service, region, costType, quantity, unit, amount, currency, sender, date int
}

// MapRowsToLineItems maps AWS CUR, GCP Billing, Azure Cost Management, FOCUS, and German/English invoice tables.
func MapRowsToLineItems(rows [][]string, filename string) (TabularBill, error) {
	if len(rows) < 2 {
		return TabularBill{}, errors.New("tabular bill has no data rows")
	}
	cm, provider := detectColumns(rows[0])
	if cm.amount < 0 {
		return TabularBill{}, errors.New("could not find an amount/cost column in tabular bill")
	}
	bill := TabularBill{
		Sender: clipUTF8(provider, maxTabularFieldBytes),
		Items:  make([]LineItem, 0, min(len(rows)-1, maxTabularRows)),
	}
	textBytes := len(bill.Sender)
	for i, rec := range rows[1:] {
		if len(bill.Items) >= maxTabularRows || textBytes >= maxTabularTextBytes {
			break
		}
		consumeTabularRow(&bill, rec, cm, i+1, &textBytes)
	}
	fillDefaultCurrency(&bill)
	if bill.Sender == "" {
		if inferred := clipUTF8(inferProviderFromName(filename), maxTabularFieldBytes); textBytes+len(inferred) <= maxTabularTextBytes {
			bill.Sender = inferred
		}
	}
	return bill, nil
}

func consumeTabularRow(bill *TabularBill, rec []string, cm colMap, rowNum int, textBytes *int) {
	amtRaw := cellAt(rec, cm.amount)
	_, amt, ok := ParseAmount(amtRaw)
	if !ok {
		return
	}
	svc := cellAt(rec, cm.service)
	if isTotalRowLabel(svc) || isTotalRowLabel(cellAt(rec, 0)) {
		bill.ReportedTotal = fmt.Sprintf("%.2f", amt)
		return
	}
	if svc == "" {
		svc = fmt.Sprintf("Line %d", rowNum)
	}
	cur := NormalizeCurrency(cellAt(rec, cm.currency))
	if cur == "" {
		cur = inferCurrencyFromText(amtRaw)
	}
	beforeSender := len(bill.Sender)
	captureBillHeader(bill, rec, cm, cur)
	*textBytes += len(bill.Sender) - beforeSender
	item := LineItem{
		LineNo:   len(bill.Items) + 1,
		Service:  clipUTF8(svc, maxTabularServiceBytes),
		Region:   clipUTF8(cellAt(rec, cm.region), maxTabularFieldBytes),
		CostType: clipUTF8(cellAt(rec, cm.costType), maxTabularFieldBytes),
		Unit:     clipUTF8(cellAt(rec, cm.unit), maxTabularFieldBytes),
		Amount:   amt,
		Currency: cur,
		Page:     1,
	}
	curBytes := len(item.Currency)
	if curBytes == 0 {
		// fillDefaultCurrency populates empty item currencies with bill.Currency (default "EUR").
		curBytes = max(len(bill.Currency), 3)
	}
	itemBytes := len(item.Service) + len(item.Region) + len(item.CostType) + len(item.Unit) + curBytes
	if *textBytes+itemBytes > maxTabularTextBytes {
		*textBytes = maxTabularTextBytes
		return
	}
	if _, q, ok := ParseAmount(cellAt(rec, cm.quantity)); ok {
		item.Quantity = &q
	}
	*textBytes += itemBytes
	bill.Items = append(bill.Items, item)
}

func captureBillHeader(bill *TabularBill, rec []string, cm colMap, cur string) {
	if cur != "" && bill.Currency == "" {
		bill.Currency = cur
	}
	if s := clipUTF8(cellAt(rec, cm.sender), maxTabularFieldBytes); s != "" && bill.Sender == "" {
		bill.Sender = s
	}
	if bill.DocDate == "" {
		if iso, ok := parseTabularDate(cellAt(rec, cm.date)); ok {
			bill.DocDate = iso
		}
	}
}

func clipUTF8(s string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(s) > maxBytes {
		cut := maxBytes
		for cut > 0 && !utf8.RuneStart(s[cut]) {
			cut--
		}
		s = s[:cut]
	}
	if utf8.ValidString(s) {
		return s
	}
	return strings.ToValidUTF8(s, "")
}

func detectColumns(header []string) (colMap, string) {
	cm := colMap{-1, -1, -1, -1, -1, -1, -1, -1, -1}
	provider := ""
	for i, h := range header {
		k := strings.ToLower(strings.TrimSpace(h))
		if provider == "" {
			provider = detectCloudProviderHeader(k)
		}
		assignColumn(&cm, i, k)
	}
	return cm, provider
}

func detectCloudProviderHeader(k string) string {
	switch {
	case strings.HasPrefix(k, "lineitem/"), strings.HasPrefix(k, "product/"), strings.HasPrefix(k, "bill/"):
		return "AWS"
	case strings.HasPrefix(k, "service.description"), strings.HasPrefix(k, "sku.description"), strings.HasPrefix(k, "usage.amount"):
		return "Google Cloud"
	case k == "metercategory" || k == "pretaxcost" || k == "unitofmeasure":
		return "Microsoft Azure"
	default:
		return ""
	}
}

var colRoleMap = map[string]string{
	"lineitem/productcode": "service", "product/servicecode": "service", "service.description": "service",
	"servicename": "service", "metercategory": "service", "service": "service", "product": "service",
	"item": "service", "description": "service", "leistung": "service", "beschreibung": "service",
	"artikel": "service", "position": "service", "sku.description": "service",
	"product/region": "region", "location.region": "region", "location.location": "region",
	"resourcelocation": "region", "meterregion": "region", "regionname": "region", "regionid": "region",
	"region": "region", "location": "region", "zone": "region", "standort": "region",
	"lineitem/lineitemtype": "cost_type", "lineitem/usagetype": "cost_type", "cost_type": "cost_type",
	"cost type": "cost_type", "chargetype": "cost_type", "chargecategory": "cost_type",
	"servicecategory": "cost_type", "metersubcategory": "cost_type", "kostenart": "cost_type",
	"category": "cost_type", "kategorie": "cost_type", "type": "cost_type",
	"lineitem/usageamount": "quantity", "usage.amount": "quantity", "usagequantity": "quantity",
	"quantity": "quantity", "qty": "quantity", "menge": "quantity", "anzahl": "quantity",
	"pricing/unit": "unit", "usage.unit": "unit", "unitofmeasure": "unit", "usageunit": "unit", "unit": "unit", "einheit": "unit",
	"lineitem/unblendedcost": "amount", "lineitem/blendedcost": "amount", "billedcost": "amount",
	"effectivecost": "amount", "cost": "amount", "pretaxcost": "amount", "amount": "amount",
	"total": "amount", "price": "amount", "betrag": "amount", "summe": "amount", "netto": "amount", "gesamt": "amount", "kosten": "amount",
	"lineitem/currencycode": "currency", "billingcurrency": "currency", "currency": "currency",
	"w\u00e4hrung": "currency", "waehrung": "currency",
	"bill/billingentity": "sender", "providername": "sender", "publisher": "sender",
	"sender": "sender", "vendor": "sender", "provider": "sender", "anbieter": "sender", "absender": "sender",
	"bill/billingperiodstartdate": "date", "usage_start_time": "date", "chargeperiodstart": "date",
	"usagedate": "date", "date": "date", "datum": "date", "invoice_date": "date",
}

func assignColumn(cm *colMap, i int, k string) {
	ptrs := map[string]*int{
		"service": &cm.service, "region": &cm.region, "cost_type": &cm.costType,
		"quantity": &cm.quantity, "unit": &cm.unit, "amount": &cm.amount,
		"currency": &cm.currency, "sender": &cm.sender, "date": &cm.date,
	}
	if p := ptrs[colRoleMap[k]]; p != nil && *p < 0 {
		*p = i
	}
}

func fillDefaultCurrency(bill *TabularBill) {
	if bill.Currency == "" {
		bill.Currency = "EUR"
	}
	for i := range bill.Items {
		if bill.Items[i].Currency == "" {
			bill.Items[i].Currency = bill.Currency
		}
	}
}

func parseTabularDate(s string) (string, bool) {
	s = strings.TrimSpace(s)
	if len(s) >= 10 {
		if iso, ok := ParseDate(s[:10]); ok {
			return iso, true
		}
	}
	return ParseDate(s)
}

func inferCurrencyFromText(s string) string {
	switch {
	case strings.Contains(s, "$") || strings.Contains(strings.ToUpper(s), "USD"):
		return "USD"
	case strings.Contains(s, "€") || strings.Contains(strings.ToUpper(s), "EUR"):
		return "EUR"
	case strings.Contains(s, "£") || strings.Contains(strings.ToUpper(s), "GBP"):
		return "GBP"
	case strings.Contains(strings.ToUpper(s), "CHF"):
		return "CHF"
	default:
		return ""
	}
}

func inferProviderFromName(filename string) string {
	low := strings.ToLower(filename)
	switch {
	case strings.Contains(low, "aws") || strings.Contains(low, "amazon"):
		return "AWS"
	case strings.Contains(low, "gcp") || strings.Contains(low, "google"):
		return "Google Cloud"
	case strings.Contains(low, "azure"):
		return "Microsoft Azure"
	case strings.Contains(low, "hetzner"):
		return "Hetzner"
	default:
		return ""
	}
}

func isTotalRowLabel(s string) bool {
	s = strings.TrimSpace(s)
	if len(s) > 32 {
		return false
	}
	low := strings.ToLower(s)
	return low == "total" || low == "gesamt" || low == "summe" || low == "subtotal" || low == "grand total" || low == "gesamtbetrag"
}

func cellAt(rec []string, idx int) string {
	if idx < 0 || idx >= len(rec) {
		return ""
	}
	return strings.TrimSpace(rec[idx])
}

func rowIsEmpty(rec []string) bool {
	for _, c := range rec {
		if strings.TrimSpace(c) != "" {
			return false
		}
	}
	return true
}
