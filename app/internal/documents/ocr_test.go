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

// realisticGermanInvoiceDocLang models a Granite Docling V2 page output for a scanned German invoice
// with bounding boxes and an OTSL line-item table whose rows sum to 148,50 EUR.
const realisticGermanInvoiceDocLang = `<doclang>
<heading level="1"><location value="48"/><location value="32"/><location value="420"/><location value="64"/>Rechnung Nr. RE-2026-4412</heading>
<text><location value="48"/><location value="80"/><location value="360"/><location value="150"/>From: Stadtwerke Berlin GmbH<br/>Datum: 15.03.2026<br/>Zahlbar bis: 15.04.2026<br/>Kundennummer: KD-99821</text>
<table><location value="48"/><location value="180"/><location value="468"/><location value="310"/>
<ched>Leistung<ched>Tarif<ched>Menge<ched>Betrag<nl>
<fcel>Stromverbrauch<fcel>Berlin<fcel>300 kWh<fcel>120,00 EUR<nl>
<fcel>Grundpreis<fcel>Berlin<fcel>1 Monat<fcel>28,50 EUR<nl>
</table>
<text><location value="48"/><location value="340"/><location value="460"/><location value="400"/>Gesamtbetrag: 148,50 EUR<br/>IBAN: DE89 3704 0044 0532 0130 00</text>
</doclang>`

func fakeOCRServer(t *testing.T, wantMime, reply string, status int) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			http.NotFound(w, r)
			return
		}
		if status != http.StatusOK {
			w.WriteHeader(status)
			_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]string{"message": reply}})
			return
		}
		var req struct {
			Stream   bool `json:"stream"`
			Messages []struct {
				Role    string `json:"role"`
				Content []struct {
					Type     string `json:"type"`
					Text     string `json:"text"`
					ImageURL *struct {
						URL string `json:"url"`
					} `json:"image_url"`
				} `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if req.Stream || len(req.Messages) != 1 || len(req.Messages[0].Content) != 2 {
			http.Error(w, "unexpected multimodal request shape", http.StatusBadRequest)
			return
		}
		imgPart := req.Messages[0].Content[0]
		txtPart := req.Messages[0].Content[1]
		wantPrefix := "data:" + wantMime + ";base64,"
		if imgPart.Type != "image_url" || imgPart.ImageURL == nil || !strings.HasPrefix(imgPart.ImageURL.URL, wantPrefix) {
			http.Error(w, "missing image_url data URI", http.StatusBadRequest)
			return
		}
		if txtPart.Type != "text" || txtPart.Text != GraniteDoclingPrompt {
			http.Error(w, "unexpected docling prompt", http.StatusBadRequest)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{"message": map[string]string{"content": reply}},
			},
		})
	}))
}

func TestScannedInvoiceEndToEndOCRAndSQLQA(t *testing.T) {
	srv := fakeOCRServer(t, "image/png", realisticGermanInvoiceDocLang, http.StatusOK)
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
	st.OCR = &ModelOCR{Client: eng, Model: "granite-docling-258m"}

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
	if doc.State != StateNeedsYou || doc.OCRStatus != OCRStatusCompleted {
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
	srv := fakeOCRServer(t, "image/png", realisticGermanInvoiceDocLang, http.StatusOK)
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
	st.OCR = &ModelOCR{Client: eng, Model: "granite-docling-258m"}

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

	t.Run("engine_returns_no_vision_model", func(t *testing.T) {
		srv := fakeOCRServer(t, "image/png", "vision not supported by active model", http.StatusBadRequest)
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
			t.Fatalf("expected graceful degradation on 400 vision error, got: %v", err)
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

func TestOCRPromptSelectsByModel(t *testing.T) {
	cases := []struct {
		name        string
		modelField  string
		statusModel string
		wantPrompt  string
	}{
		{"explicit_docling", "granite-docling-258m", "", GraniteDoclingPrompt},
		{"status_docling", "", "granite-docling-v2", GraniteDoclingPrompt},
		{"explicit_ornith", "ornith-1.5-35b", "", GeneralVLMOCRPrompt},
		{"status_ornith", "", "Ornith-1.5-35B", GeneralVLMOCRPrompt},
		{"unknown_model_defaults_verbatim", "", "", GeneralVLMOCRPrompt},
	}
	pngBytes := testPNGBytes(t)
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var gotPrompt string
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/status" {
					_ = json.NewEncoder(w).Encode(map[string]any{"model": tc.statusModel})
					return
				}
				var req struct {
					Messages []struct {
						Content []struct {
							Type string `json:"type"`
							Text string `json:"text"`
						} `json:"content"`
					} `json:"messages"`
				}
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
					http.Error(w, err.Error(), http.StatusBadRequest)
					return
				}
				if len(req.Messages) == 1 && len(req.Messages[0].Content) == 2 {
					gotPrompt = req.Messages[0].Content[1].Text
				}
				_ = json.NewEncoder(w).Encode(map[string]any{
					"choices": []map[string]any{{"message": map[string]string{"content": "# Rechnung\nBetrag: 42,00 EUR"}}},
				})
			}))
			defer srv.Close()

			eng, err := engine.New(srv.URL, "")
			if err != nil {
				t.Fatal(err)
			}
			ocr := &ModelOCR{Client: eng, Model: tc.modelField}
			if _, err := ocr.OCRPage(context.Background(), "image/png", pngBytes); err != nil {
				t.Fatalf("OCRPage failed: %v", err)
			}
			if gotPrompt != tc.wantPrompt {
				t.Errorf("prompt = %q, want %q", gotPrompt, tc.wantPrompt)
			}
		})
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
