// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

func TestUsableFilingText(t *testing.T) {
	for _, bad := range []string{"", "  ", "0", "42", "0:00", "-", "...", "--- 12 ---", "null", "None", "N/A"} {
		if usableFilingText(bad) {
			t.Errorf("%q must not be usable", bad)
		}
	}
	for _, good := range []string{"Power Bill", "Invoice 2024", "City Utilities", "Q4 plan", "2024/Invoices"} {
		if !usableFilingText(good) {
			t.Errorf("%q must be usable", good)
		}
	}
}

func TestBadModelFilingAnswersFallBackToTheFileName(t *testing.T) {
	for _, bad := range []string{"0", "", "...", "null"} {
		st := mustOpen(t)
		st.Extractor = &fakeExtractor{resp: ExtractResponse{DocType: "Other", Title: bad, Folder: bad, Summary: bad}}
		doc, err := st.Ingest(context.Background(), "board-notes.txt", []byte("Quarterly board notes for the garden project.\n"), nil)
		if err != nil {
			t.Fatal(err)
		}
		if doc.Title != "board notes" {
			t.Errorf("bad %q: title %q, want file name", bad, doc.Title)
		}
		if doc.Folder != "" && !usableFilingText(doc.Folder) {
			t.Errorf("bad %q: folder %q must not be stored", bad, doc.Folder)
		}
		if doc.Summary != "" && !usableFilingText(doc.Summary) {
			t.Errorf("bad %q: summary %q must not be stored", bad, doc.Summary)
		}
	}
}

func TestGoodModelFilingAnswersAreKept(t *testing.T) {
	st := mustOpen(t)
	st.Extractor = &fakeExtractor{resp: ExtractResponse{DocType: "Other", Title: "Board notes Q4", Folder: "Projects/Garden", Summary: "Notes of the board."}}
	doc, err := st.Ingest(context.Background(), "x.txt", []byte("Quarterly board notes.\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if doc.Title != "Board notes Q4" || doc.Folder != "Projects/Garden" || doc.Summary != "Notes of the board." {
		t.Fatalf("good values changed: %+v", doc)
	}
}

type langTranscriber struct {
	text, lang string
}

func (f *langTranscriber) TranscribeAudio(_ context.Context, _, _ string, _ []byte) (string, error) {
	return f.text, nil
}

func (f *langTranscriber) TranscribeAudioLanguage(_ context.Context, _, _ string, _ []byte) (string, string, error) {
	return f.text, f.lang, nil
}

// An audio document reaches the filing model with its transcript, and a number-only model answer is not stored.
func TestAudioDocumentFilingGetsTranscriptAndLanguage(t *testing.T) {
	var sent string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		sent = string(b)
		reply := `{"doc_type":"Other","title":"0","folder":"0","summary":"0","tags":[],"fields":{}}`
		resp, _ := json.Marshal(map[string]any{"choices": []map[string]any{{"message": map[string]any{"content": reply}}}})
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(resp)
	}))
	defer srv.Close()
	cli, err := engine.New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	st := mustOpen(t)
	st.Extractor = &ModelExtractor{Client: cli}
	st.Transcriber = &langTranscriber{text: "# Transcript: meeting\nLanguage: en | Duration: 24.1s\n\n- (0:00) Good morning, the meeting starts at ten.", lang: "en"}

	doc, err := st.Ingest(context.Background(), "meeting.wav", []byte("RIFF-fake"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(sent, "Good morning, the meeting starts at ten.") {
		t.Fatalf("filing request lacks the transcript: %s", sent)
	}
	if doc.Title == "0" || doc.Folder == "0" || doc.Summary == "0" {
		t.Fatalf("number-only answer stored: title=%q folder=%q summary=%q", doc.Title, doc.Folder, doc.Summary)
	}
	if !strings.Contains(string(doc.StructuredJSON), `"language":"en"`) {
		t.Fatalf("language of the transcript missing from structured data: %s", doc.StructuredJSON)
	}
}

func TestNumericJSONTitleFallsBackToHeuristics(t *testing.T) {
	if _, err := parseExtractJSON(`{"doc_type":"Other","title":0,"tags":[],"fields":{}}`); err == nil {
		t.Fatal("a JSON number for title must be a parse error, never the string 0")
	}
}

func TestAudioTranscriptHeaderOmitsEmptyLanguage(t *testing.T) {
	got := formatAudioTranscript("meeting.wav", &engine.Transcript{Text: "hi", Duration: 24.1})
	if strings.Contains(got, "Language") || !strings.Contains(got, "Duration: 24.1s") {
		t.Fatalf("unexpected header: %q", got)
	}
	got = formatAudioTranscript("meeting.wav", &engine.Transcript{Text: "hi", Language: "en", Duration: 2})
	if !strings.Contains(got, "Language: en | Duration: 2.0s") {
		t.Fatalf("unexpected header: %q", got)
	}
}
