// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"math"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

type recordedDeadline struct {
	docID   string
	title   string
	dueDate time.Time
}

type ocrDeadlineSink struct {
	items []recordedDeadline
}

func (f *ocrDeadlineSink) SyncDocumentDeadline(docID, title, _ string, dueDate time.Time) error {
	f.items = append(f.items, recordedDeadline{docID: docID, title: title, dueDate: dueDate})
	return nil
}

func testPNGBytes(t *testing.T) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 32, 32))
	for y := 0; y < 32; y++ {
		for x := 0; x < 32; x++ {
			img.SetRGBA(x, y, color.RGBA{R: 245, G: 245, B: 245, A: 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// realisticGermanInvoiceReply models the answer of POST /v1/ocr for a scanned German invoice: bounding boxes, a table
// as HTML whose rows sum to 148,50 EUR, and a printed page number.
const realisticGermanInvoiceReply = `{"model":"mineru-2.5-pro","page":1,"width":1191,"height":1685,"markdown":"unused","blocks":[
{"type":"doc_title","bbox":[0.09,0.06,0.82,0.12],"angle":0,"content":"Rechnung Nr. RE-2026-4412","merge_prev":false},
{"type":"text","bbox":[0.09,0.16,0.70,0.29],"angle":0,"content":"From: Stadtwerke Berlin GmbH\nDatum: 15.03.2026\nZahlbar bis: 15.04.2026\nKundennummer: KD-99821","merge_prev":false},
{"type":"image","bbox":[0.70,0.04,0.95,0.12],"angle":0,"content":"","merge_prev":false},
{"type":"table","bbox":[0.09,0.35,0.91,0.61],"angle":0,"content":"<table><tr><th>Leistung</th><th>Tarif</th><th>Menge</th><th>Betrag</th></tr><tr><td>Stromverbrauch</td><td>Berlin</td><td>300 kWh</td><td>120,00 EUR</td></tr><tr><td>Grundpreis</td><td>Berlin</td><td>1 Monat</td><td>28,50 EUR</td></tr></table>","merge_prev":false},
{"type":"text","bbox":[0.09,0.66,0.90,0.78],"angle":0,"content":"Gesamtbetrag: 148,50 EUR\nIBAN: DE89 3704 0044 0532 0130 00","merge_prev":false},
{"type":"page_number","bbox":[0.48,0.95,0.52,0.97],"angle":0,"content":"1","merge_prev":false}]}`

// fakeOCRServer answers POST /v1/ocr like tona-server: it checks the request shape and replies with reply and status
// (an error body with reply as the message when status is not 200).
func fakeOCRServer(t *testing.T, wantMime, reply string, status int) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/ocr" || r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		if status != http.StatusOK {
			w.WriteHeader(status)
			_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]string{"message": reply, "type": "server_error"}})
			return
		}
		var req struct {
			Image string `json:"image"`
			Page  int    `json:"page"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if !strings.HasPrefix(req.Image, "data:"+wantMime+";base64,") || req.Page < 1 {
			http.Error(w, "unexpected request: need a data URI of the right type and page >= 1", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(reply))
	}))
}

func TestScannedInvoiceEndToEndOCRAndSQLQA(t *testing.T) {
	srv := fakeOCRServer(t, "image/png", realisticGermanInvoiceReply, http.StatusOK)
	defer srv.Close()

	eng, err := engine.New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	st, err := Open(filepath.Join(dir, "docs"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	ix, err := index.Open(filepath.Join(dir, "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer ix.Close()

	sink := &ocrDeadlineSink{}
	st.Index = ix
	st.DeadlinesSink = sink
	st.OCR = &ModelOCR{Client: eng}

	pngBytes := testPNGBytes(t)
	scannedParser := &fakeParser{
		res: &parseclient.Result{
			Kind: "pdf",
			Pages: []parseclient.Page{{
				N:           1,
				Text:        "",
				Width:       595,
				Height:      842,
				NeedsOCR:    true,
				ImageMime:   "image/png",
				ImageBase64: base64.StdEncoding.EncodeToString(pngBytes),
			}},
		},
	}

	doc, err := st.Ingest(context.Background(), "scanned-stadtwerke-2026-03.pdf", []byte("%PDF-1.4\n"), scannedParser)
	if err != nil {
		t.Fatalf("Ingest failed: %v", err)
	}
	assertScannedInvoiceExtracted(t, st, ix, sink, doc)
}

func assertScannedInvoiceExtracted(t *testing.T, st *Store, ix *index.Index, sink *ocrDeadlineSink, doc Document) {
	t.Helper()
	assertScannedInvoiceHeader(t, sink, doc)
	assertScannedInvoiceGrounded(t, st, doc.ID)
	assertScannedInvoiceSQLQA(t, st, ix)
}

func assertScannedInvoiceHeader(t *testing.T, sink *ocrDeadlineSink, doc Document) {
	t.Helper()
	if doc.State != StateFiled || doc.OCRStatus != OCRStatusCompleted {
		t.Fatalf("unexpected state/ocr_status: state=%q ocr=%q", doc.State, doc.OCRStatus)
	}
	if doc.DocType != "Invoice" || doc.Sender != "Stadtwerke Berlin GmbH" || doc.DocDate != "2026-03-15" {
		t.Fatalf("unexpected header fields: type=%q sender=%q date=%q", doc.DocType, doc.Sender, doc.DocDate)
	}
	if doc.Amount != "148.50" || doc.Currency != "EUR" || doc.Deadline != "2026-04-15" {
		t.Fatalf("unexpected money/deadline: amount=%q cur=%q deadline=%q", doc.Amount, doc.Currency, doc.Deadline)
	}
	if len(doc.LineItems) != 2 || doc.LineSumError != "" {
		t.Fatalf("expected 2 reconciled line items, got %d err=%q (%+v)", len(doc.LineItems), doc.LineSumError, doc.LineItems)
	}
	if len(sink.items) != 1 || sink.items[0].dueDate.Format("2006-01-02") != "2026-04-15" {
		t.Fatalf("expected deadline synced to schedule sink, got %+v", sink.items)
	}
	if len(doc.Pages) != 1 || doc.Pages[0].ImageBase64 != "" {
		t.Fatalf("page image base64 must be stripped before persistence")
	}
}

func assertScannedInvoiceGrounded(t *testing.T, st *Store, docID string) {
	t.Helper()
	reloaded, err := st.Get(docID)
	if err != nil {
		t.Fatal(err)
	}
	if reloaded.OCRStatus != OCRStatusCompleted {
		t.Fatalf("OCRStatus not persisted: %q", reloaded.OCRStatus)
	}
	for _, f := range reloaded.Fields {
		if f.Key == "iban" && f.Value == "DE89 3704 0044 0532 0130 00" && f.Grounded && f.WordSpan != nil && f.WordSpan.W > 0 {
			return
		}
	}
	t.Fatalf("expected grounded IBAN with bounding box, got fields=%+v", reloaded.Fields)
}

func assertScannedInvoiceSQLQA(t *testing.T, st *Store, ix *index.Index) {
	t.Helper()
	searcher := testIdxSearch{ix}
	searchRes, err := st.ExecuteQueryPlan(QueryPlan{
		Mode:    "search",
		Table:   "documents",
		Filters: QueryFilter{Text: "Grundpreis"},
	}, searcher)
	if err != nil || len(searchRes.Citations) != 1 {
		t.Fatalf("expected FTS5 search hit for Grundpreis, err=%v res=%+v", err, searchRes)
	}
	sqlSum, err := st.ExecuteQueryPlan(QueryPlan{
		Table:   "fields",
		Metric:  "sum",
		Filters: QueryFilter{Sender: "Stadtwerke Berlin"},
	}, searcher)
	if err != nil || len(sqlSum.Groups) != 1 || math.Abs(sqlSum.Groups[0].Sum-148.50) > 1e-6 {
		t.Fatalf("expected SQL invoice sum 148.50 EUR, err=%v res=%+v", err, sqlSum)
	}
	lineSum, err := st.ExecuteQueryPlan(QueryPlan{
		Table:   "line_items",
		Metric:  "sum",
		Filters: QueryFilter{Service: "Stromverbrauch"},
	}, searcher)
	if err != nil || len(lineSum.Groups) != 1 || math.Abs(lineSum.Groups[0].Sum-120.00) > 1e-6 {
		t.Fatalf("expected SQL line_item sum 120.00 EUR, err=%v res=%+v", err, lineSum)
	}
}

func TestScannedImageUploadOCR(t *testing.T) {
	srv := fakeOCRServer(t, "image/png", realisticGermanInvoiceReply, http.StatusOK)
	defer srv.Close()

	eng, err := engine.New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	st, err := Open(filepath.Join(t.TempDir(), "docs"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	st.OCR = &ModelOCR{Client: eng}

	doc, err := st.Ingest(context.Background(), "invoice-photo.png", testPNGBytes(t), nil)
	if err != nil {
		t.Fatalf("Ingest image failed: %v", err)
	}
	if doc.OCRStatus != OCRStatusCompleted || doc.Amount != "148.50" || doc.DocType != "Invoice" {
		t.Fatalf("image OCR did not extract invoice: %+v", doc)
	}
}

func TestScannedPDFDegradesGracefullyWithoutOCRModel(t *testing.T) {
	pngB64 := base64.StdEncoding.EncodeToString(testPNGBytes(t))
	makeParser := func() Parser {
		return &fakeParser{
			res: &parseclient.Result{
				Kind: "pdf",
				Pages: []parseclient.Page{{
					N: 1, Width: 595, Height: 842, NeedsOCR: true, ImageMime: "image/png", ImageBase64: pngB64,
				}},
			},
		}
	}

	t.Run("nil_ocr_client", func(t *testing.T) {
		st, err := Open(filepath.Join(t.TempDir(), "docs"))
		if err != nil {
			t.Fatal(err)
		}
		defer st.Close()
		_, _ = st.UpdateSettings(Settings{AutoFileWhenSure: true})

		doc, err := st.Ingest(context.Background(), "scan.pdf", []byte("%PDF-1.4\n"), makeParser())
		if err != nil {
			t.Fatalf("expected graceful degradation, got error: %v", err)
		}
		if doc.State != StateNeedsYou || doc.OCRStatus != OCRStatusModelNotLoaded {
			t.Fatalf("expected needs_you + %q, got state=%q ocr=%q", OCRStatusModelNotLoaded, doc.State, doc.OCRStatus)
		}
		if !containsString(doc.Uncertain, "ocr") {
			t.Fatalf("expected uncertain to include ocr, got %v", doc.Uncertain)
		}
	})

	t.Run("engine_has_no_document_reader", func(t *testing.T) {
		srv := fakeOCRServer(t, "image/png", "No model for reading documents is installed. Run tona setup and tick Read scanned documents.", http.StatusServiceUnavailable)
		defer srv.Close()
		eng, err := engine.New(srv.URL, "")
		if err != nil {
			t.Fatal(err)
		}
		st, err := Open(filepath.Join(t.TempDir(), "docs"))
		if err != nil {
			t.Fatal(err)
		}
		defer st.Close()
		st.OCR = &ModelOCR{Client: eng}

		doc, err := st.Ingest(context.Background(), "scan-unavailable.pdf", []byte("%PDF-1.4\n"), makeParser())
		if err != nil {
			t.Fatalf("expected graceful degradation on 503, got: %v", err)
		}
		if doc.State != StateNeedsYou || doc.OCRStatus != OCRStatusModelNotLoaded {
			t.Fatalf("expected needs_you + %q, got state=%q ocr=%q", OCRStatusModelNotLoaded, doc.State, doc.OCRStatus)
		}
	})
}

func containsString(list []string, target string) bool {
	for _, s := range list {
		if s == target {
			return true
		}
	}
	return false
}

func TestOCRPageSendsImageAndPageAndMapsErrors(t *testing.T) {
	pngBytes := testPNGBytes(t)
	var got struct {
		Image    string `json:"image"`
		Page     int    `json:"page"`
		Language string `json:"language"`
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/ocr" {
			http.NotFound(w, r)
			return
		}
		got.Language = ""
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		_, _ = w.Write([]byte(`{"model":"mineru-2.5-pro","page":3,"width":10,"height":20,"markdown":"x","blocks":[{"type":"text","bbox":[0,0,1,1],"angle":0,"content":"x","merge_prev":false}]}`))
	}))
	defer srv.Close()
	eng, err := engine.New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	res, err := (&ModelOCR{Client: eng, Language: "de"}).OCRPage(context.Background(), "image/jpeg", pngBytes, 3)
	if err != nil || res.Model != "mineru-2.5-pro" || res.Width != 10 || len(res.Blocks) != 1 {
		t.Fatalf("OCRPage = %+v, %v", res, err)
	}
	if got.Page != 3 || got.Language != "de" || got.Image != "data:image/jpeg;base64,"+base64.StdEncoding.EncodeToString(pngBytes) {
		t.Fatalf("request = page %d language %q image %.40q", got.Page, got.Language, got.Image)
	}
	if _, err := (&ModelOCR{Client: eng}).OCRPage(context.Background(), "", nil, 1); err == nil {
		t.Fatal("an empty image must be refused before any request")
	}
}

func TestOCRErrorsSayWhetherTheReaderIsMissing(t *testing.T) {
	pngBytes := testPNGBytes(t)

	for _, tc := range []struct {
		status      int
		unavailable bool
	}{{http.StatusServiceUnavailable, true}, {http.StatusNotImplemented, true}, {http.StatusNotFound, true},
		{http.StatusRequestEntityTooLarge, false}, {http.StatusBadRequest, false}, {http.StatusInternalServerError, false}} {
		bad := fakeOCRServer(t, "image/png", "reason", tc.status)
		eng, err := engine.New(bad.URL, "")
		if err != nil {
			t.Fatal(err)
		}
		_, err = (&ModelOCR{Client: eng}).OCRPage(context.Background(), "image/png", pngBytes, 1)
		bad.Close()
		if err == nil || isOCRUnavailable(err) != tc.unavailable {
			t.Errorf("status %d: err=%v unavailable=%v, want %v", tc.status, err, isOCRUnavailable(err), tc.unavailable)
		}
	}
	if !isOCRUnavailable(engine.ErrNotRunning) || isOCRUnavailable(nil) {
		t.Error("a stopped engine means no reader; no error means nothing is missing")
	}
}

func TestRejectNonNumericAmountAndPreventGarbageDeadline(t *testing.T) {
	st, err := Open(filepath.Join(t.TempDir(), "docs"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	sink := &ocrDeadlineSink{}
	st.DeadlinesSink = sink
	st.Extractor = &fakeExtractor{resp: ExtractResponse{
		DocType: "Invoice",
		Title:   "RECHNGUNG",
		Fields: map[string]string{
			"sender":   "Stadtwerke",
			"date":     "2026-03-15",
			"amount":   "structured",
			"currency": "EUR",
			"due_date": "2026-04-15",
		},
	}}

	doc, err := st.Ingest(context.Background(), "rechnung-scan.txt", []byte("RECHNGUNG\nStadtwerke\nDatum: 15.03.2026\nZahlbar bis: 15.04.2026\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if doc.Amount != "" {
		t.Fatalf("expected non-numeric amount rejected, got %q", doc.Amount)
	}
	if !containsString(doc.Uncertain, "amount") {
		t.Fatalf("expected amount flagged uncertain, got %v", doc.Uncertain)
	}
	if len(sink.items) != 1 {
		t.Fatalf("expected 1 deadline reminder, got %+v", sink.items)
	}
	if strings.Contains(sink.items[0].title, "structured") {
		t.Fatalf("garbage amount leaked into scheduled deadline title: %q", sink.items[0].title)
	}
}
