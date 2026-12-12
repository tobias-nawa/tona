// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"archive/zip"
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

func TestCSVCloudProvidersAndGermanFormat(t *testing.T) {
	awsCSV := "bill/BillingPeriodStartDate,lineItem/ProductCode,product/region,lineItem/LineItemType,lineItem/UsageAmount,pricing/unit,lineItem/UnblendedCost,lineItem/CurrencyCode\n" +
		"2025-03-01T00:00:00Z,AmazonEC2,eu-central-1,Usage,720,Hrs,142.50,USD\n" +
		"2025-03-01T00:00:00Z,AmazonS3,eu-central-1,Usage,500,GB-Mo,11.50,USD\n"
	bill, err := ParseTabularBill("aws-march.csv", []byte(awsCSV))
	if err != nil || bill.Sender != "AWS" || bill.DocDate != "2025-03-01" || len(bill.Items) != 2 || bill.Currency != "USD" {
		t.Fatalf("AWS CUR parse failed: %+v err=%v", bill, err)
	}

	// German semicolon CSV with UTF-8 BOM and 1.234,56 European decimals.
	deCSV := "\xef\xbb\xbfLeistung;Standort;Kostenart;Menge;Einheit;Betrag;W\u00e4hrung\n" +
		"Server CX42;fsn1;Compute;1;Monat;1.234,56;EUR\n" +
		"Backup Storage;fsn1;Storage;200;GB;15,44;EUR\n" +
		"Gesamt;;;;;1.250,00;EUR\n"
	deBill, err := ParseTabularBill("hetzner-2025-03.csv", []byte(deCSV))
	if err != nil || len(deBill.Items) != 2 || deBill.ReportedTotal != "1250.00" || deBill.Sender != "Hetzner" {
		t.Fatalf("German semicolon CSV parse failed: %+v err=%v", deBill, err)
	}
	sc := CheckLineItemsSum(deBill.Items, deBill.ReportedTotal, deBill.Currency)
	if !sc.Checked || !sc.OK || math.Abs(sc.ItemsSum-1250.00) > 1e-6 {
		t.Fatalf("German CSV sum check failed: %+v", sc)
	}
}

func TestPureGoXLSXBillImport(t *testing.T) {
	xlsxData := buildTestXLSX(t, [][]string{
		{"ServiceName", "RegionName", "ChargeCategory", "UsageQuantity", "UsageUnit", "BilledCost", "BillingCurrency", "ChargePeriodStart"},
		{"EC2", "eu-central-1", "Usage", "744", "Hrs", "120.40", "USD", "2025-04-01"},
		{"S3", "eu-central-1", "Storage", "1000", "GB", "23.10", "USD", "2025-04-01"},
		{"Total", "", "", "", "", "143.50", "USD", ""},
	})
	st := mustOpen(t)
	doc, err := st.Ingest(context.Background(), "aws-2025-04.xlsx", xlsxData, nil)
	if err != nil {
		t.Fatal(err)
	}
	if doc.DocType != "Invoice" || doc.Amount != "143.50" || doc.Currency != "USD" || len(doc.LineItems) != 2 || doc.LineSumError != "" {
		t.Fatalf("unexpected XLSX ingested doc: %+v", doc)
	}
}

func TestLineItemsSumCheckMismatchBlocksAutoFile(t *testing.T) {
	st := mustOpen(t)
	if _, err := st.UpdateSettings(Settings{AutoFileWhenSure: true}); err != nil {
		t.Fatal(err)
	}
	// Invoice total is 100.00 USD, lines sum to 96.80 USD -> 3.20 USD missing!
	csvData := "Service,Region,CostType,Amount,Currency,Date\n" +
		"EC2,us-east-1,Compute,60.00,USD,2025-03-01\n" +
		"S3,us-east-1,Storage,36.80,USD,2025-03-01\n" +
		"Total,,,100.00,USD,\n"
	doc, err := st.Ingest(context.Background(), "aws-bad-sum.csv", []byte(csvData), nil)
	if err != nil {
		t.Fatal(err)
	}
	if doc.State != StateNeedsYou || !strings.Contains(doc.LineSumError, "3.20 USD missing") {
		t.Fatalf("expected sum mismatch to hold doc in inbox: state=%q err=%q", doc.State, doc.LineSumError)
	}
	// Fix line items so they add up to 100.00 USD.
	fixed, sc, err := st.UpdateLineItems(doc.ID, []LineItem{
		{Service: "EC2", Region: "us-east-1", CostType: "Compute", Amount: 60.00, Currency: "USD", Page: 1},
		{Service: "S3", Region: "us-east-1", CostType: "Storage", Amount: 40.00, Currency: "USD", Page: 2},
	})
	if err != nil || !sc.OK || fixed.LineSumError != "" {
		t.Fatalf("expected sum check to pass after fix: sc=%+v doc=%+v err=%v", sc, fixed, err)
	}
}

func TestPDFAndCSVSameMonthPairing(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	pdfDoc, err := st.Ingest(ctx, "aws-2025-03.pdf", []byte("%PDF-1.4\n"), &fakeParser{
		res: &parseclient.Result{
			Kind:  "pdf",
			Pages: []parseclient.Page{{N: 1, Text: "AWS Invoice March 2025\nFrom: AWS\nDate: 2025-03-31\nTotal: 250.00 USD\n"}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	csvBill := "bill/BillingPeriodStartDate,lineItem/ProductCode,product/region,lineItem/LineItemType,lineItem/UnblendedCost,lineItem/CurrencyCode\n" +
		"2025-03-01,EC2,eu-central-1,Compute,180.00,USD\n" +
		"2025-03-01,S3,eu-central-1,Storage,45.00,USD\n" +
		"2025-03-01,RDS,eu-central-1,Database,25.00,USD\n"
	paired, err := st.Ingest(ctx, "aws-2025-03.csv", []byte(csvBill), nil)
	if err != nil {
		t.Fatal(err)
	}
	if paired.ID != pdfDoc.ID || paired.PairedFile == "" || len(paired.LineItems) != 3 || paired.LineSumError != "" {
		t.Fatalf("expected CSV to pair with existing PDF doc %s: got %+v", pdfDoc.ID, paired)
	}
	all, _, _ := st.List(Filter{View: "all"})
	if len(all) != 1 {
		t.Fatalf("expected PDF + CSV to remain 1 unified document, got %d", len(all))
	}
}

func TestTwelveMonthlyCloudBills2000LinesAnd30PagePDF(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	expectedEC2 := 0.0
	totalLines := 0

	for month := 1; month <= 12; month++ {
		var sb strings.Builder
		sb.WriteString("bill/BillingPeriodStartDate,lineItem/ProductCode,product/region,lineItem/LineItemType,lineItem/UnblendedCost,lineItem/CurrencyCode\n")
		monthSum := 0.0
		for i := 0; i < 180; i++ {
			svc := []string{"EC2", "S3", "RDS", "Lambda"}[i%4]
			reg := []string{"eu-central-1", "us-east-1"}[i%2]
			amt := float64(100+((month*17+i*13)%900)) / 100.0
			monthSum += amt
			if svc == "EC2" {
				expectedEC2 += amt
			}
			fmt.Fprintf(&sb, "2025-%02d-01,%s,%s,Usage,%.2f,USD\n", month, svc, reg, amt)
			totalLines++
		}
		fmt.Fprintf(&sb, ",Total,,,%.2f,USD\n", monthSum)
		doc, err := st.Ingest(ctx, fmt.Sprintf("aws-2025-%02d.csv", month), []byte(sb.String()), nil)
		if err != nil || doc.LineSumError != "" || len(doc.LineItems) != 180 {
			t.Fatalf("month %02d ingest failed: err=%v sumErr=%q lines=%d", month, err, doc.LineSumError, len(doc.LineItems))
		}
	}
	if totalLines < 2000 {
		t.Fatalf("expected 2000+ lines, got %d", totalLines)
	}
	res, err := st.ExecuteQueryPlan(QueryPlan{
		Mode: "aggregate", Table: "line_items", GroupBy: "month", Metric: "sum",
		Filters: QueryFilter{Service: "EC2", DateFrom: "2025-01-01", DateTo: "2025-12-31"},
	}, nil)
	if err != nil || len(res.Groups) != 12 {
		t.Fatalf("monthly EC2 query failed: groups=%d err=%v", len(res.Groups), err)
	}
	gotEC2 := 0.0
	for _, g := range res.Groups {
		gotEC2 += g.Sum
	}
	if math.Abs(gotEC2-math.Round(expectedEC2*100)/100) > 0.01 {
		t.Fatalf("EC2 annual sum mismatch: got %.2f, want %.2f", gotEC2, expectedEC2)
	}
}

func TestThirtyPagePDFLineItemsTiming(t *testing.T) {
	pages := make([]parseclient.Page, 30)
	pdfSum := 0.0
	for p := 0; p < 30; p++ {
		var sb strings.Builder
		if p == 0 {
			sb.WriteString("AWS Enterprise Cloud Invoice\nFrom: AWS\nDate: 2025-12-31\n")
		}
		for r := 0; r < 70; r++ {
			amt := float64(100+((p*31+r*7)%500)) / 100.0
			pdfSum += amt
			fmt.Fprintf(&sb, "EC2-Instance-%02d-%02d | eu-central-1 | Compute | 1 Hrs | %.2f USD\n", p+1, r+1, amt)
		}
		pages[p] = parseclient.Page{N: p + 1, Text: sb.String()}
	}
	pages[29].Text += fmt.Sprintf("Total: %.2f USD\n", pdfSum)

	start := time.Now()
	items := ExtractLineItemsFromPages(pages, "USD")
	sc := CheckLineItemsSum(items, fmt.Sprintf("%.2f", pdfSum), "USD")
	elapsed := time.Since(start)
	t.Logf("30-page PDF (%d lines): extracted + sum-checked in %v", len(items), elapsed)
	if len(items) != 2100 || !sc.OK {
		t.Fatalf("30-page PDF check failed: lines=%d sc=%+v", len(items), sc)
	}
}

func buildTestXLSX(t *testing.T, rows [][]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	shared := []string{}
	idxOf := map[string]int{}
	addShared := func(s string) int {
		if idx, ok := idxOf[s]; ok {
			return idx
		}
		idx := len(shared)
		shared = append(shared, s)
		idxOf[s] = idx
		return idx
	}
	var sheet strings.Builder
	sheet.WriteString(`<?xml version="1.0" encoding="UTF-8"?><worksheet><sheetData>`)
	for rIdx, row := range rows {
		fmt.Fprintf(&sheet, `<row r="%d">`, rIdx+1)
		for cIdx, val := range row {
			ref := fmt.Sprintf("%c%d", 'A'+cIdx, rIdx+1)
			if rIdx > 0 && (cIdx == 3 || cIdx == 5) && val != "" {
				fmt.Fprintf(&sheet, `<c r="%s"><v>%s</v></c>`, ref, val)
			} else {
				fmt.Fprintf(&sheet, `<c r="%s" t="s"><v>%d</v></c>`, ref, addShared(val))
			}
		}
		sheet.WriteString(`</row>`)
	}
	sheet.WriteString(`</sheetData></worksheet>`)

	var ss strings.Builder
	ss.WriteString(`<?xml version="1.0" encoding="UTF-8"?><sst>`)
	for _, s := range shared {
		fmt.Fprintf(&ss, `<si><t>%s</t></si>`, s)
	}
	ss.WriteString(`</sst>`)

	for name, body := range map[string]string{
		"xl/sharedStrings.xml":     ss.String(),
		"xl/worksheets/sheet1.xml": sheet.String(),
	} {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(body)); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func assertStandaloneSharedTabular(t *testing.T, label string, doc Document, localPDFID string, wantLines int) {
	t.Helper()
	if doc.ID == localPDFID || doc.IsLocal() || len(doc.LineItems) != wantLines {
		t.Fatalf("%s: expected standalone shared doc with %d lines, got id=%s scope=%q lines=%d", label, wantLines, doc.ID, doc.Scope, len(doc.LineItems))
	}
}

func TestTabularIngestDoesNotPairWithLocalPDF(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	pdfDoc, err := st.Ingest(ctx, "aws-2025-03.pdf", []byte("%PDF-1.4\n"), &fakeParser{
		res: &parseclient.Result{
			Kind:  "pdf",
			Pages: []parseclient.Page{{N: 1, Text: "AWS Invoice March 2025\nFrom: AWS\nDate: 2025-03-31\nTotal: 250.00 USD\n"}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	localPDF, err := st.SetScope(pdfDoc.ID, ScopeLocal, "chat-private")
	if err != nil {
		t.Fatal(err)
	}
	csvBill := "bill/BillingPeriodStartDate,lineItem/ProductCode,product/region,lineItem/LineItemType,lineItem/UnblendedCost,lineItem/CurrencyCode\n" +
		"2025-03-01,EC2,eu-central-1,Compute,180.00,USD\n" +
		"2025-03-01,S3,eu-central-1,Storage,70.00,USD\n"
	csvDoc, err := st.Ingest(ctx, "aws-2025-03.csv", []byte(csvBill), nil)
	if err != nil {
		t.Fatal(err)
	}
	assertStandaloneSharedTabular(t, "CSV", csvDoc, localPDF.ID, 2)

	xlsxData := buildTestXLSX(t, [][]string{
		{"ServiceName", "RegionName", "ChargeCategory", "UsageQuantity", "UsageUnit", "BilledCost", "BillingCurrency", "ChargePeriodStart"},
		{"EC2", "eu-central-1", "Usage", "744", "Hrs", "200.00", "USD", "2025-03-01"},
		{"S3", "eu-central-1", "Storage", "500", "GB", "50.00", "USD", "2025-03-01"},
	})
	xlsxDoc, err := st.Ingest(ctx, "aws-2025-03.xlsx", xlsxData, nil)
	if err != nil {
		t.Fatal(err)
	}
	assertStandaloneSharedTabular(t, "XLSX", xlsxDoc, localPDF.ID, 2)

	gotPDF, err := st.Get(localPDF.ID)
	if err != nil {
		t.Fatal(err)
	}
	if !gotPDF.IsLocal() || gotPDF.ScopeOwner != "chat-private" {
		t.Fatalf("local PDF scope changed: scope=%q owner=%q", gotPDF.Scope, gotPDF.ScopeOwner)
	}
	if gotPDF.PairedFile != "" || gotPDF.Version != localPDF.Version || len(gotPDF.LineItems) != 0 {
		t.Fatalf("local PDF was mutated by shared tabular ingest: %+v", gotPDF)
	}
}

func TestAttachTabularToPDFSkipsLocalAfterRace(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	pdfDoc, err := st.Ingest(ctx, "aws-2025-03.pdf", []byte("%PDF-1.4\n"), &fakeParser{
		res: &parseclient.Result{
			Kind:  "pdf",
			Pages: []parseclient.Page{{N: 1, Text: "AWS Invoice March 2025\nFrom: AWS\nDate: 2025-03-31\nTotal: 250.00 USD\n"}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	csvBill := "bill/BillingPeriodStartDate,lineItem/ProductCode,product/region,lineItem/LineItemType,lineItem/UnblendedCost,lineItem/CurrencyCode\n" +
		"2025-03-01,EC2,eu-central-1,Compute,250.00,USD\n"
	bill, err := ParseTabularBill("aws-2025-03.csv", []byte(csvBill))
	if err != nil {
		t.Fatal(err)
	}
	matched, ok := st.findMatchingPDFForTabular(bill)
	if !ok || matched.ID != pdfDoc.ID {
		t.Fatalf("expected shared PDF to match before SetScope, got ok=%v id=%s", ok, matched.ID)
	}
	localPDF, err := st.SetScope(pdfDoc.ID, ScopeLocal, "chat-race")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.attachTabularToPDF(matched, "aws-2025-03.csv", []byte(csvBill), bill); !errors.Is(err, errSkipTabularPair) {
		t.Fatalf("attachTabularToPDF err = %v, want errSkipTabularPair", err)
	}
	gotPDF, err := st.Get(localPDF.ID)
	if err != nil {
		t.Fatal(err)
	}
	if !gotPDF.IsLocal() || gotPDF.PairedFile != "" || gotPDF.Version != localPDF.Version {
		t.Fatalf("local PDF mutated during attachTabularToPDF: %+v", gotPDF)
	}

	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 6; i++ {
			_, _ = st.SetScope(pdfDoc.ID, ScopeLocal, "chat-race")
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 6; i++ {
			_, _ = st.Ingest(ctx, fmt.Sprintf("aws-2025-03-%d.csv", i), []byte(csvBill), nil)
		}
	}()
	wg.Wait()
	finalPDF, err := st.Get(pdfDoc.ID)
	if err != nil {
		t.Fatal(err)
	}
	if !finalPDF.IsLocal() || finalPDF.PairedFile != "" {
		t.Fatalf("concurrent ingest mutated local PDF: scope=%q paired=%q", finalPDF.Scope, finalPDF.PairedFile)
	}
}

func TestSplitFileVersionTabularDoesNotAutoPair(t *testing.T) {
	csvBill := "bill/BillingPeriodStartDate,lineItem/ProductCode,product/region,lineItem/LineItemType,lineItem/UnblendedCost,lineItem/CurrencyCode\n" +
		"2025-03-01,EC2,eu-central-1,Compute,180.00,USD\n" +
		"2025-03-01,S3,eu-central-1,Storage,45.00,USD\n" +
		"2025-03-01,RDS,eu-central-1,Database,25.00,USD\n"
	pdfParser := &fakeParser{
		res: &parseclient.Result{
			Kind:  "pdf",
			Pages: []parseclient.Page{{N: 1, Text: "AWS Invoice March 2025\nFrom: AWS\nDate: 2025-03-31\nTotal: 250.00 USD\n"}},
		},
	}

	t.Run("archived_csv_on_matching_pdf_parent", func(t *testing.T) {
		st := mustOpen(t)
		ctx := context.Background()
		doc, err := st.Ingest(ctx, "aws-2025-03.csv", []byte(csvBill), nil)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := st.AddFileVersion(ctx, doc.ID, "aws-2025-03.pdf", []byte("%PDF-1.4\n%parent\n"), "pdf copy", pdfParser); err != nil {
			t.Fatal(err)
		}
		res, err := st.SplitFileVersion(ctx, doc.ID, 1, nil)
		if err != nil {
			t.Fatalf("SplitFileVersion: %v", err)
		}
		if res.Document.ID == res.Parent.ID || res.Parent.ID != doc.ID {
			t.Fatalf("split re-attached to parent: doc=%s parent=%s orig=%s", res.Document.ID, res.Parent.ID, doc.ID)
		}
		if res.Document.OrigName != "aws-2025-03.csv" || len(res.Document.LineItems) != 3 {
			t.Fatalf("unexpected split standalone CSV: %+v", res.Document)
		}
		if res.Parent.OrigName != "aws-2025-03.pdf" || res.Parent.PairedFile != "" || res.Parent.VersionCount != 1 {
			t.Fatalf("parent PDF damaged by split: %+v", res.Parent)
		}
		vers, err := st.ListFileVersions(doc.ID)
		if err != nil || len(vers) != 1 || vers[0].OrigName != "aws-2025-03.pdf" {
			t.Fatalf("expected only PDF version left on parent, got vers=%+v err=%v", vers, err)
		}
	})

	t.Run("active_csv_with_other_matching_pdf", func(t *testing.T) {
		st := mustOpen(t)
		ctx := context.Background()
		otherPDF, err := st.Ingest(ctx, "aws-2025-03-other.pdf", []byte("%PDF-1.4\n%other\n"), pdfParser)
		if err != nil {
			t.Fatal(err)
		}
		parent, err := st.Ingest(ctx, "aws-2025-03-parent.pdf", []byte("%PDF-1.4\n%parent\n"), pdfParser)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := st.AddFileVersion(ctx, parent.ID, "aws-2025-03.csv", []byte(csvBill), "csv breakdown", nil); err != nil {
			t.Fatal(err)
		}
		res, err := st.SplitFileVersion(ctx, parent.ID, 2, pdfParser)
		if err != nil {
			t.Fatalf("SplitFileVersion: %v", err)
		}
		if res.Document.ID == res.Parent.ID || res.Document.ID == otherPDF.ID {
			t.Fatalf("split paired with existing PDF instead of standalone: doc=%s parent=%s other=%s", res.Document.ID, res.Parent.ID, otherPDF.ID)
		}
		gotOther, err := st.Get(otherPDF.ID)
		if err != nil || gotOther.PairedFile != "" {
			t.Fatalf("unrelated PDF was mutated by split: paired=%q err=%v", gotOther.PairedFile, err)
		}
		if res.Parent.VersionCount != 1 || res.Parent.OrigName != "aws-2025-03-parent.pdf" {
			t.Fatalf("parent did not revert cleanly to v1 PDF: %+v", res.Parent)
		}
	})
}

func TestPairedFileCleanupOnDeleteAndRePair(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	pdfDoc, err := st.Ingest(ctx, "aws-2025-03.pdf", []byte("%PDF-1.4\n"), &fakeParser{
		res: &parseclient.Result{
			Kind:  "pdf",
			Pages: []parseclient.Page{{N: 1, Text: "AWS Invoice March 2025\nFrom: AWS\nDate: 2025-03-31\nTotal: 250.00 USD\n"}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	csvV1 := "bill/BillingPeriodStartDate,lineItem/ProductCode,product/region,lineItem/LineItemType,lineItem/UnblendedCost,lineItem/CurrencyCode\n" +
		"2025-03-01,EC2,eu-central-1,Compute,250.00,USD\n"
	p1, err := st.Ingest(ctx, "aws-2025-03-v1.csv", []byte(csvV1), nil)
	if err != nil || p1.ID != pdfDoc.ID || p1.PairedFile == "" {
		t.Fatalf("first pair failed: doc=%+v err=%v", p1, err)
	}
	absV1 := filepath.Join(st.Root(), filepath.FromSlash(p1.PairedFile))
	if _, err := os.Stat(absV1); err != nil {
		t.Fatalf("first paired file missing on disk: %v", err)
	}
	csvV2 := "bill/BillingPeriodStartDate,lineItem/ProductCode,product/region,lineItem/LineItemType,lineItem/UnblendedCost,lineItem/CurrencyCode\n" +
		"2025-03-01,EC2,eu-central-1,Compute,200.00,USD\n2025-03-01,S3,eu-central-1,Storage,50.00,USD\n"
	p2, err := st.Ingest(ctx, "aws-2025-03-v2.csv", []byte(csvV2), nil)
	if err != nil || p2.ID != pdfDoc.ID || p2.PairedFile == "" || p2.PairedFile == p1.PairedFile {
		t.Fatalf("re-pair failed: doc=%+v err=%v", p2, err)
	}
	absV2 := filepath.Join(st.Root(), filepath.FromSlash(p2.PairedFile))
	if _, err := os.Stat(absV2); err != nil {
		t.Fatalf("replacement paired file missing on disk: %v", err)
	}
	if _, err := os.Stat(absV1); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("replaced paired file orphaned on disk: %v", err)
	}
	if err := st.Delete(pdfDoc.ID); err != nil {
		t.Fatalf("Delete: %v", err)
	}
	if _, err := os.Stat(absV2); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("deleted doc paired file orphaned on disk: %v", err)
	}
}
