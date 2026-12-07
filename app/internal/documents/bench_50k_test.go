// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"database/sql"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"sort"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/index"
)

// TestSearch50kChunks benchmarks 50,000 chunks of synthetic German letters, invoices, tax notices, and contracts
// (~10 years of household paper) on the unified SQLite search index and document_fields table (#279).
// Run with: TONA_DOCS_BENCH=1 scripts/go.sh -C app test -count=1 -run TestSearch50kChunks -v ./internal/documents
func TestSearch50kChunks(t *testing.T) {
	if os.Getenv("TONA_DOCS_BENCH") == "" {
		t.Skip("set TONA_DOCS_BENCH=1 to run the 50,000-chunk German document benchmark")
	}
	const (
		numDocs      = 12500
		pagesPerDoc  = 4
		totalChunks  = numDocs * pagesPerDoc
		queryPerCls  = 200
		timingRounds = 3
	)
	dir := t.TempDir()
	ixPath := filepath.Join(dir, "index.db")
	ix, err := index.Open(ixPath)
	if err != nil {
		t.Fatal(err)
	}
	defer ix.Close()

	st, err := Open(filepath.Join(dir, "docs"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	rng := rand.New(rand.NewPCG(279, 2026))
	buildStart := time.Now()
	sampleIDs, samplePages := seedBenchCorpus(t, ix, st, rng, numDocs, pagesPerDoc)
	if err := ix.Purge(); err != nil {
		t.Fatal(err)
	}
	buildDur := time.Since(buildStart)

	chunks, err := ix.Count()
	if err != nil || chunks < totalChunks {
		t.Fatalf("chunk count = %d (want >= %d), err=%v", chunks, totalChunks, err)
	}
	ixMB := fileSizeMB(ixPath)
	dbMB := fileSizeMB(filepath.Join(st.Root(), ".tona", "documents.db"))
	t.Logf("corpus: docs=%d chunks=%d build=%v index_db=%.1f MiB docs_db=%.1f MiB",
		numDocs, chunks, buildDur.Round(time.Millisecond), ixMB, dbMB)

	queries := buildBenchQueries(rng, sampleIDs, queryPerCls)
	for round := 1; round <= timingRounds; round++ {
		for _, cls := range []string{"words", "invoice_id", "typed", "short", "question"} {
			lat := runSearchClass(t, ix, queries[cls])
			t.Logf("round %d %-10s n=%d p50=%6.2f ms p95=%6.2f ms max=%6.2f ms",
				round, cls, len(lat), pctFloat(lat, 50), pctFloat(lat, 95), pctFloat(lat, 100))
		}
		sqlLat := runSQLFieldQueries(t, st, queryPerCls)
		t.Logf("round %d %-10s n=%d p50=%6.2f ms p95=%6.2f ms max=%6.2f ms",
			round, "sql_agg", len(sqlLat), pctFloat(sqlLat, 50), pctFloat(sqlLat, 95), pctFloat(sqlLat, 100))
	}

	benchMaintenance(t, ix, sampleIDs[len(sampleIDs)/2], samplePages)
}

var (
	benchSenders = []string{
		"Stadtwerke M\u00fcnchen", "Telekom Deutschland", "Allianz Versicherung",
		"Finanzamt Berlin", "AOK Bayern", "Hausverwaltung Weber",
		"Vodafone Kabel", "HUK Coburg", "DB Fernverkehr", "Hetzner Online",
	}
	benchTypes  = []string{"Invoice", "Letter", "Tax", "Contract"}
	benchTopics = []string{
		"Stromabrechnung Grundpreis Verbrauch Arbeitspreis Z\u00e4hlerstand Abschlagszahlung",
		"Hausratversicherung Glasbruch Leitungswasser Sturm Hagel Selbstbeteiligung Police",
		"Einkommensteuerbescheid Erstattung Nachzahlung Einspruchsfrist Veranlagungszeitraum",
		"Mietvertrag Nebenkostenabrechnung Heizkosten K\u00fcndigungsfrist Kaltmiete Kaution",
		"Mobilfunkrechnung Datenvolumen Grundgeb\u00fchr Roaming Kundennummer Rechnungsbetrag",
		"Krankenkasse Beitragsbescheid Vorsorgeuntersuchung Kostenerstattung Zusatzbeitrag",
	}
)

type benchDocData struct {
	id, sender, dtype, dateISO, amtStr, title string
	amt                                       float64
	pages                                     []string
}

func makeBenchDoc(rng *rand.Rand, i, pagesPerDoc int) benchDocData {
	sender := benchSenders[i%len(benchSenders)]
	dtype := benchTypes[i%len(benchTypes)]
	year := 2016 + (i % 10)
	month := 1 + (i % 12)
	day := 1 + (i % 28)
	amt := float64(2500+rng.IntN(48000)) / 100.0
	amtStr := fmt.Sprintf("%.2f", amt)
	invNo := fmt.Sprintf("RE-%04d-%05d", year, i)
	pages := make([]string, pagesPerDoc)
	for p := 0; p < pagesPerDoc; p++ {
		topic := benchTopics[(i+p)%len(benchTopics)]
		pages[p] = fmt.Sprintf(
			"Seite %d von %d. Absender: %s. Dokumenttyp: %s. Rechnungsnummer: %s. Datum: %02d.%02d.%04d. "+
				"Gesamtbetrag: %s EUR. Kundennummer KD-%05d. %s. "+
				"Bitte bewahren Sie dieses Schreiben sorgf\u00e4ltig auf. Steuererkl\u00e4rung Beleg.",
			p+1, pagesPerDoc, sender, dtype, invNo, day, month, year, amtStr, 10000+i%9000, topic,
		)
	}
	return benchDocData{
		id:      fmt.Sprintf("doc_%05d", i),
		sender:  sender,
		dtype:   dtype,
		dateISO: fmt.Sprintf("%04d-%02d-%02d", year, month, day),
		amtStr:  amtStr,
		amt:     amt,
		title:   fmt.Sprintf("%s %s %04d-%02d", dtype, sender, year, month),
		pages:   pages,
	}
}

func seedBenchCorpus(t *testing.T, ix *index.Index, st *Store, rng *rand.Rand, numDocs, pagesPerDoc int) ([]string, []string) {
	t.Helper()
	tx, err := st.db.Begin()
	if err != nil {
		t.Fatal(err)
	}
	stmtDoc, stmtFld := prepareBenchStmts(t, tx)
	defer stmtDoc.Close()
	defer stmtFld.Close()

	ids := make([]string, 0, numDocs)
	batch := make([]index.Doc, 0, 500)
	var samplePages []string
	for i := 0; i < numDocs; i++ {
		d := makeBenchDoc(rng, i, pagesPerDoc)
		batch = append(batch, index.Doc{Kind: index.KindDocument, Src: d.id, Ver: "1", Title: d.title, Chunks: index.PageChunks(d.pages)})
		if len(batch) >= 500 {
			if err := ix.ReplaceBatch(batch); err != nil {
				t.Fatal(err)
			}
			batch = batch[:0]
		}
		insertBenchSQL(t, stmtDoc, stmtFld, d)
		ids = append(ids, d.id)
		if i == numDocs/2 {
			samplePages = d.pages
		}
	}
	if len(batch) > 0 {
		if err := ix.ReplaceBatch(batch); err != nil {
			t.Fatal(err)
		}
	}
	if err := tx.Commit(); err != nil {
		t.Fatal(err)
	}
	return ids, samplePages
}

func prepareBenchStmts(t *testing.T, tx *sql.Tx) (*sql.Stmt, *sql.Stmt) {
	t.Helper()
	stmtDoc, err := tx.Prepare(`INSERT INTO documents(
		id, state, error_reason, orig_name, rel_path, sha256, size_bytes, mime,
		title, sender, doc_type, doc_date, amount, currency, deadline,
		tags_json, uncertain_json, pages_json, version, created_at, updated_at
	) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)`)
	if err != nil {
		t.Fatal(err)
	}
	stmtFld, err := tx.Prepare(`INSERT INTO document_fields(
		doc_id, doc_type, sender, field_key, field_kind, value_text, raw_value, value_num, currency, date_iso,
		grounded, needs_review, page, span_start, span_end, box_x, box_y, box_w, box_h, source
	) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)`)
	if err != nil {
		t.Fatal(err)
	}
	return stmtDoc, stmtFld
}

func insertBenchSQL(t *testing.T, stmtDoc, stmtFld *sql.Stmt, d benchDocData) {
	t.Helper()
	if _, err := stmtDoc.Exec(d.id, StateFiled, "", d.id+".pdf", "Invoice/"+d.id+".pdf", "00", 1024, "application/pdf",
		d.title, d.sender, d.dtype, d.dateISO, d.amtStr, "EUR", "", "[]", "[]", "[]", 1, "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"); err != nil {
		t.Fatal(err)
	}
	if _, err := stmtFld.Exec(d.id, d.dtype, d.sender, "amount", KindAmount, d.amtStr, d.amtStr, d.amt, "EUR", "", 1, 0, 1, 0, 1, 0, 0, 0, 0, "model"); err != nil {
		t.Fatal(err)
	}
	if _, err := stmtFld.Exec(d.id, d.dtype, d.sender, "date", KindDate, d.dateISO, d.dateISO, nil, "", d.dateISO, 1, 0, 1, 0, 1, 0, 0, 0, 0, "model"); err != nil {
		t.Fatal(err)
	}
}

func buildBenchQueries(rng *rand.Rand, ids []string, n int) map[string][]string {
	wordPools := []string{
		"Stadtwerke Stromabrechnung Z\u00e4hlerstand",
		"Allianz Hausratversicherung Glasbruch",
		"Finanzamt Einkommensteuerbescheid Erstattung",
		"Mietvertrag Nebenkostenabrechnung Heizkosten",
		"Telekom Mobilfunkrechnung Datenvolumen",
		"AOK Beitragsbescheid Kostenerstattung",
		"K\u00fcndigungsfrist Kaltmiete Kaution",
		"Einspruchsfrist Veranlagungszeitraum Nachzahlung",
	}
	typedPools := []string{"Glasbr", "Stromab", "Einspruch", "Nebenkost", "K\u00fcndig", "Beitrags", "Stadtwer", "Hausrat"}
	shortPools := []string{"zu Glasbruch", "in Stadtwerke", "am Finanzamt", "ab Kaution"}
	questionPools := []string{
		"wo deckt die hausratversicherung glasbruch sturm sch\u00e4den police selbstbeteiligung ab",
		"wie hoch stromabrechnung stadtwerke z\u00e4hlerstand grundpreis verbrauch arbeitspreis",
		"bis wann gilt die einspruchsfrist beim finanzamt einkommensteuerbescheid erstattung",
		"welche k\u00fcndigungsfrist steht im mietvertrag nebenkostenabrechnung heizkosten kaution",
	}
	qs := map[string][]string{}
	for i := 0; i < n; i++ {
		qs["words"] = append(qs["words"], wordPools[rng.IntN(len(wordPools))])
		idx := rng.IntN(len(ids))
		qs["invoice_id"] = append(qs["invoice_id"], fmt.Sprintf("RE-%04d-%05d", 2016+(idx%10), idx))
		qs["typed"] = append(qs["typed"], typedPools[rng.IntN(len(typedPools))])
		qs["short"] = append(qs["short"], shortPools[rng.IntN(len(shortPools))])
		qs["question"] = append(qs["question"], questionPools[rng.IntN(len(questionPools))])
	}
	return qs
}

func runSearchClass(t *testing.T, ix *index.Index, qs []string) []float64 {
	t.Helper()
	lat := make([]float64, 0, len(qs))
	for _, q := range qs {
		s := time.Now()
		if _, err := ix.Search(q, index.Options{Kinds: []string{index.KindDocument}, Limit: 5}); err != nil {
			t.Fatalf("search %q: %v", q, err)
		}
		lat = append(lat, float64(time.Since(s).Microseconds())/1000.0)
	}
	return lat
}

func runSQLFieldQueries(t *testing.T, st *Store, n int) []float64 {
	t.Helper()
	lat := make([]float64, 0, n)
	for i := 0; i < n; i++ {
		sender := benchSenders[i%len(benchSenders)]
		year := 2016 + (i % 10)
		s := time.Now()
		if _, err := st.AggregateField(FieldQuery{
			DocType:      "Invoice",
			Sender:       sender,
			FieldKey:     "amount",
			DateFrom:     fmt.Sprintf("%04d-01-01", year),
			DateTo:       fmt.Sprintf("%04d-12-31", year),
			GroundedOnly: true,
		}); err != nil {
			t.Fatalf("AggregateField: %v", err)
		}
		lat = append(lat, float64(time.Since(s).Microseconds())/1000.0)
	}
	return lat
}

func benchMaintenance(t *testing.T, ix *index.Index, docID string, pages []string) {
	t.Helper()
	for r := 1; r <= 3; r++ {
		s := time.Now()
		if err := ix.IndexDocument(docID, fmt.Sprintf("v%d", r+1), "Updated Invoice", pages); err != nil {
			t.Fatal(err)
		}
		rep := time.Since(s)
		s = time.Now()
		if err := ix.Purge(); err != nil {
			t.Fatal(err)
		}
		t.Logf("save round %d (4 chunks): replace=%v purge=%v", r, rep.Round(time.Millisecond), time.Since(s).Round(time.Millisecond))
	}
	s := time.Now()
	if err := ix.RemoveDocument(docID); err != nil {
		t.Fatal(err)
	}
	t.Logf("delete with immediate purge: %v", time.Since(s).Round(time.Millisecond))
}

func fileSizeMB(path string) float64 {
	info, err := os.Stat(path)
	if err != nil {
		return 0
	}
	return float64(info.Size()) / (1024 * 1024)
}

func pctFloat(v []float64, p int) float64 {
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	i := min(len(s)-1, (len(s)*p+99)/100-1)
	return s[max(i, 0)]
}
