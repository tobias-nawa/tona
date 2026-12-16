// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

type stubPDFParser string

func (s stubPDFParser) Parse(_ context.Context, kind parseclient.Kind, _ []byte) (*parseclient.Result, error) {
	if kind != parseclient.PDF {
		return nil, parseclient.ErrNoSandbox
	}
	return &parseclient.Result{Kind: string(kind), Pages: []parseclient.Page{{N: 1, Text: string(s)}}}, nil
}

// Minimal valid 1x1 PNG bytes (header + IHDR + IDAT + IEND).
var tinyPNG = []byte{
	0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n',
	0x00, 0x00, 0x00, 0x0d, 'I', 'H', 'D', 'R',
	0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
	0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53, 0xde,
}

func TestSendMessageWithImageAndTextAttachments(t *testing.T) {
	var seen map[string]any
	eng := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&seen); err != nil {
			t.Errorf("decode engine body: %v", err)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Looks good.\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	defer eng.Close()

	f := newFixture(t, eng.URL, "")
	chat, err := f.store.Create("Attachments")
	if err != nil {
		t.Fatal(err)
	}
	dataURL := "data:image/png;base64," + base64.StdEncoding.EncodeToString(tinyPNG)
	payload, _ := json.Marshal(map[string]any{
		"content": "Review these",
		"attachments": []map[string]any{
			{"name": "../shot.png", "kind": "image", "mime": "image/png", "data_url": dataURL},
			{"name": "notes.md", "kind": "text", "mime": "text/markdown", "text": "# Plan\nShip v1.0"},
		},
	})
	res := f.do(t, f.api("POST", "/api/chats/"+chat.ID+"/messages", string(payload)))
	if res.Code != http.StatusOK {
		t.Fatalf("status %d: %s", res.Code, res.Body.String())
	}

	msgs, _ := seen["messages"].([]any)
	if len(msgs) != 2 {
		t.Fatalf("expected 2 engine messages (system + user), got %d", len(msgs))
	}
	turn, _ := msgs[1].(map[string]any)
	parts, ok := turn["content"].([]any)
	if !ok || len(parts) != 2 {
		t.Fatalf("expected multimodal content parts array of length 2, got %#v", turn["content"])
	}
	p0, _ := parts[0].(map[string]any)
	p1, _ := parts[1].(map[string]any)
	if p0["type"] != "text" || !strings.Contains(p0["text"].(string), "Attached file `notes.md`") {
		t.Errorf("text part: %#v", p0)
	}
	img, _ := p1["image_url"].(map[string]any)
	if p1["type"] != "image_url" || img == nil || img["url"] != dataURL {
		t.Errorf("image part: %#v", p1)
	}

	saved, err := f.store.Get(chat.ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(saved.Messages) != 2 || len(saved.Messages[0].Attachments) != 2 {
		t.Fatalf("expected 2 stored attachment metadata entries, got %+v", saved.Messages)
	}
	if saved.Messages[0].Attachments[0].Name != "shot.png" {
		t.Errorf("path traversal not cleaned: %q", saved.Messages[0].Attachments[0].Name)
	}
}

func TestAttachmentValidationRejectsBadInputs(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	chat, err := f.store.Create("Bad")
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name string
		body string
	}{
		{"svg rejected", `{"content":"hi","attachments":[{"name":"x.svg","kind":"image","mime":"image/svg+xml","data_url":"data:image/svg+xml;base64,PHN2Zz48L3N2Zz4="}]}`},
		{"spoofed png magic", `{"content":"hi","attachments":[{"name":"x.png","kind":"image","mime":"image/png","data_url":"data:image/png;base64,aGVsbG8="}]}`},
		{"spoofed webp magic", `{"content":"hi","attachments":[{"name":"x.webp","kind":"image","mime":"image/webp","data_url":"data:image/webp;base64,aGVsbG8="}]}`},
		{"nul byte in text", `{"content":"hi","attachments":[{"name":"a.txt","kind":"text","mime":"text/plain","text":"abc\u0000def"}]}`},
		{"too many attachments", `{"content":"hi","attachments":[{"name":"1.txt","kind":"text","mime":"text/plain","text":"a"},{"name":"2.txt","kind":"text","mime":"text/plain","text":"a"},{"name":"3.txt","kind":"text","mime":"text/plain","text":"a"},{"name":"4.txt","kind":"text","mime":"text/plain","text":"a"},{"name":"5.txt","kind":"text","mime":"text/plain","text":"a"}]}`},
		{"unknown kind", `{"content":"hi","attachments":[{"name":"a.bin","kind":"binary","mime":"application/octet-stream","text":"a"}]}`},
	}
	for _, tc := range cases {
		res := noteCall(t, f, "POST", "/api/chats/"+chat.ID+"/messages", tc.body, http.StatusBadRequest)
		if res["error"] != "bad_attachment" {
			t.Errorf("%s: expected bad_attachment, got %v", tc.name, res)
		}
	}
}

func TestWebPImageAttachmentAccepted(t *testing.T) {
	tinyWebP := []byte{'R', 'I', 'F', 'F', 0x04, 0, 0, 0, 'W', 'E', 'B', 'P'}
	dataURL := "data:image/webp;base64," + base64.StdEncoding.EncodeToString(tinyWebP)
	val, err := validateAttachments([]rawAttachment{{
		Name: "photo.webp", Kind: "image", Mime: "image/webp", DataURL: dataURL,
	}}, nil, "", "")
	if err != nil || len(val.meta) != 1 || val.meta[0].Mime != "image/webp" {
		t.Fatalf("valid WebP rejected: val=%+v err=%v", val, err)
	}
}

func TestSendMessageWithDocumentPDFAndArchiveAttachments(t *testing.T) {
	var lastSeen map[string]any
	eng := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&lastSeen)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Summarized.\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	defer eng.Close()

	f := newFixture(t, eng.URL, "")
	f.files.Parser = stubPDFParser("Invoice #42 total 350.00 EUR")
	pdfSrc, err := f.files.Add("invoice-42.pdf", sources.Uploaded, "Uploaded from this PC", strings.NewReader("%PDF-1.4\n"))
	if err != nil {
		t.Fatal(err)
	}
	zipSrc, err := f.files.Add("backup.zip", sources.Uploaded, "Uploaded from this PC", strings.NewReader("PK\x03\x04raw"))
	if err != nil {
		t.Fatal(err)
	}
	longSrc, err := f.files.Add("manual.txt", sources.Uploaded, "Uploaded from this PC", strings.NewReader(strings.Repeat("word ", 4000)))
	if err != nil {
		t.Fatal(err)
	}

	chat, err := f.store.Create("PDF Chat")
	if err != nil {
		t.Fatal(err)
	}
	payload, _ := json.Marshal(map[string]any{
		"content": "Summarize this PDF",
		"attachments": []map[string]any{
			{"name": "invoice-42.pdf", "kind": "document", "mime": "application/pdf", "source_id": pdfSrc.ID},
			{"name": "backup.zip", "kind": "document", "mime": "application/zip", "source_id": zipSrc.ID},
			{"name": "manual.txt", "kind": "document", "mime": "text/plain", "source_id": longSrc.ID},
		},
	})
	res := f.do(t, f.api("POST", "/api/chats/"+chat.ID+"/messages", string(payload)))
	if res.Code != http.StatusOK {
		t.Fatalf("chat send with pdf status %d: %s", res.Code, res.Body.String())
	}
	msgs, _ := lastSeen["messages"].([]any)
	turn, _ := msgs[len(msgs)-1].(map[string]any)
	content, _ := turn["content"].(string)
	for _, want := range []string{
		"Attached document `invoice-42.pdf`", pdfSrc.ID, "Invoice #42 total 350.00 EUR",
		"Attached archive `backup.zip`", "Do not extract it",
		"call read_source with id=", longSrc.ID,
	} {
		if !strings.Contains(content, want) {
			t.Errorf("engine user message missing %q:\n%s", want, content)
		}
	}
	if srcAfter, err := f.files.Get(pdfSrc.ID); err != nil || len(srcAfter.UsedIn) != 1 || srcAfter.UsedIn[0].Kind != "chat" {
		t.Errorf("expected chat use recorded on pdf source, got %+v (%v)", srcAfter, err)
	}
	noteCall(t, f, "POST", "/api/chats/"+chat.ID+"/messages",
		`{"content":"hi","attachments":[{"name":"x.pdf","kind":"document","source_id":"00000000000000000000000000000000"}]}`,
		http.StatusBadRequest)
}

func TestNoteAttachSourceEndpoint(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	pdfSrc, err := f.files.Add("invoice-42.pdf", sources.Uploaded, "Uploaded from this PC", strings.NewReader("%PDF-1.4\n"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("", "Q1 Budget", "# Q1 Budget\n\nSummary text."); err != nil {
		t.Fatal(err)
	}
	attachBody, _ := json.Marshal(map[string]string{"path": "Q1 Budget", "source_id": pdfSrc.ID})
	attRes := f.do(t, f.api("POST", "/api/notes/attach-source", string(attachBody)))
	if attRes.Code != http.StatusOK {
		t.Fatalf("attach-source status %d: %s", attRes.Code, attRes.Body.String())
	}
	pg, err := f.notes.Page("Q1 Budget")
	if err != nil || !strings.Contains(pg.Text, "- [invoice-42.pdf](/api/sources/"+pdfSrc.ID+"/original)") {
		t.Fatalf("note missing attached source link: err=%v text=%q", err, pg.Text)
	}
	if r2 := f.do(t, f.api("POST", "/api/notes/attach-source", string(attachBody))); r2.Code != http.StatusOK {
		t.Fatalf("idempotent attach status %d", r2.Code)
	}
	if pg2, _ := f.notes.Page("Q1 Budget"); strings.Count(pg2.Text, pdfSrc.ID) != 1 {
		t.Errorf("expected single link after duplicate attach, got %q", pg2.Text)
	}
	if srcAfter, err := f.files.Get(pdfSrc.ID); err != nil || len(srcAfter.UsedIn) != 1 || srcAfter.UsedIn[0].Kind != "note" {
		t.Errorf("expected note use recorded on pdf source, got %+v (%v)", srcAfter, err)
	}
	noteCall(t, f, "POST", "/api/notes/attach-source",
		`{"path":"Q1 Budget","source_id":"00000000000000000000000000000000"}`, http.StatusNotFound)
}

func TestLockedPDFScopeAndMultiTurnHistory(t *testing.T) {
	var seenBodies []map[string]any
	eng := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		seenBodies = append(seenBodies, body)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Helios-9 launch is 2027.\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	defer eng.Close()

	f := newFixture(t, eng.URL, "")
	f.files.Parser = stubPDFParser("Helios-9 launch year: 2027")
	pdfSrc, err := f.files.Add("helios-9.pdf", sources.Uploaded, "Uploaded from this PC", strings.NewReader("%PDF-1.4\n"))
	if err != nil {
		t.Fatal(err)
	}
	chatA, err := f.store.Create("Chat A")
	if err != nil {
		t.Fatal(err)
	}
	chatB, err := f.store.Create("Chat B")
	if err != nil {
		t.Fatal(err)
	}

	// Turn 1 in Chat A with scope="local" locks the uploaded PDF source to Chat A.
	t1, _ := json.Marshal(map[string]any{
		"content": "What year does Helios-9 launch?",
		"attachments": []map[string]any{
			{"name": "helios-9.pdf", "kind": "document", "mime": "application/pdf", "source_id": pdfSrc.ID, "scope": "local"},
		},
	})
	if res := f.do(t, f.api("POST", "/api/chats/"+chatA.ID+"/messages", string(t1))); res.Code != http.StatusOK {
		t.Fatalf("turn 1 status %d: %s", res.Code, res.Body.String())
	}
	gotSrc, err := f.files.Get(pdfSrc.ID)
	if err != nil || gotSrc.Scope != sources.ScopeLocal || gotSrc.ScopeOwner != chatA.ID {
		t.Fatalf("expected PDF locked to chatA: src=%+v err=%v", gotSrc, err)
	}

	// Turn 2 in Chat A (no new attachments) still carries Turn 1's source_id reference in history.
	if res := f.do(t, f.api("POST", "/api/chats/"+chatA.ID+"/messages", `{"content":"Double check the PDF."}`)); res.Code != http.StatusOK {
		t.Fatalf("turn 2 status %d: %s", res.Code, res.Body.String())
	}
	if len(seenBodies) < 2 {
		t.Fatalf("expected 2 engine requests, got %d", len(seenBodies))
	}
	msgs2, _ := seenBodies[1]["messages"].([]any)
	turn1InHistory, _ := msgs2[1].(map[string]any)
	turn1Text, _ := turn1InHistory["content"].(string)
	if !strings.Contains(turn1Text, pdfSrc.ID) || !strings.Contains(turn1Text, "read_source") {
		t.Fatalf("turn 2 history dropped turn 1 source_id reference: %q", turn1Text)
	}

	// Chat B cannot attach Chat A's private locked PDF.
	tB, _ := json.Marshal(map[string]any{
		"content": "Read Chat A PDF",
		"attachments": []map[string]any{
			{"name": "helios-9.pdf", "kind": "document", "mime": "application/pdf", "source_id": pdfSrc.ID},
		},
	})
	noteCall(t, f, "POST", "/api/chats/"+chatB.ID+"/messages", string(tB), http.StatusBadRequest)
}

func assertTurn2RetainedImage(t *testing.T, seenBodies []map[string]any, dataURL string) {
	t.Helper()
	if len(seenBodies) < 2 {
		t.Fatalf("expected 2 engine requests, got %d", len(seenBodies))
	}
	msgs2, _ := seenBodies[1]["messages"].([]any)
	if len(msgs2) != 4 {
		t.Fatalf("expected 4 messages (system + u1 + a1 + u2), got %d", len(msgs2))
	}
	u1, _ := msgs2[1].(map[string]any)
	parts, ok := u1["content"].([]any)
	if !ok || len(parts) != 2 {
		t.Fatalf("turn 2 dropped turn 1 multimodal image parts: %#v", u1["content"])
	}
	p0, _ := parts[0].(map[string]any)
	p1, _ := parts[1].(map[string]any)
	if txt, _ := p0["text"].(string); strings.Contains(txt, "read_source") {
		t.Errorf("image attachment should not emit read_source hint: %q", txt)
	}
	img, _ := p1["image_url"].(map[string]any)
	if p1["type"] != "image_url" || img == nil || img["url"] != dataURL {
		t.Fatalf("turn 2 re-attached wrong image part: %#v", p1)
	}
}

func TestMultiTurnVisionImageRetentionAndScopeIsolation(t *testing.T) {
	var seenBodies []map[string]any
	eng := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		seenBodies = append(seenBodies, body)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"I see the sidebar menu.\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	defer eng.Close()

	f := newFixture(t, eng.URL, "")
	chatA, err := f.store.Create("Vision Chat A")
	if err != nil {
		t.Fatal(err)
	}
	chatB, err := f.store.Create("Vision Chat B")
	if err != nil {
		t.Fatal(err)
	}

	dataURL := "data:image/png;base64," + base64.StdEncoding.EncodeToString(tinyPNG)
	t1, _ := json.Marshal(map[string]any{
		"content": "Was siehst du hier?",
		"attachments": []map[string]any{
			{"name": "tona-ui-screenshot.png", "kind": "image", "mime": "image/png", "data_url": dataURL, "scope": "local"},
		},
	})
	if res := f.do(t, f.api("POST", "/api/chats/"+chatA.ID+"/messages", string(t1))); res.Code != http.StatusOK {
		t.Fatalf("turn 1 status %d: %s", res.Code, res.Body.String())
	}

	savedA, err := f.store.Get(chatA.ID)
	if err != nil || len(savedA.Messages) < 2 || len(savedA.Messages[0].Attachments) != 1 {
		t.Fatalf("expected stored image attachment on turn 1: %+v err=%v", savedA.Messages, err)
	}
	imgSrcID := savedA.Messages[0].Attachments[0].SourceID
	if imgSrcID == "" {
		t.Fatal("expected persisted source_id on turn 1 image attachment")
	}
	if src, err := f.files.Get(imgSrcID); err != nil || src.Scope != sources.ScopeLocal || src.ScopeOwner != chatA.ID {
		t.Fatalf("expected local image source owned by chatA: src=%+v err=%v", src, err)
	}

	// Turn 2 with no new attachments still re-attaches Turn 1's image for vision follow-up Q&A.
	if res := f.do(t, f.api("POST", "/api/chats/"+chatA.ID+"/messages", `{"content":"Welche Menuepunkte siehst du links?"}`)); res.Code != http.StatusOK {
		t.Fatalf("turn 2 status %d: %s", res.Code, res.Body.String())
	}
	assertTurn2RetainedImage(t, seenBodies, dataURL)

	// Chat B cannot attach Chat A's local image by source_id or compose it in history.
	tB, _ := json.Marshal(map[string]any{
		"content": "Leak Chat A screenshot",
		"attachments": []map[string]any{
			{"name": "tona-ui-screenshot.png", "kind": "image", "mime": "image/png", "source_id": imgSrcID},
		},
	})
	noteCall(t, f, "POST", "/api/chats/"+chatB.ID+"/messages", string(tB), http.StatusBadRequest)
	chatBWithRef := savedA
	chatBWithRef.ID = chatB.ID
	for _, m := range composeEngineHistory(chatBWithRef, validatedAttachments{}, f.files) {
		if len(m.Parts) > 0 {
			t.Fatalf("chat B history leaked chat A local image: %+v", m.Parts)
		}
	}
}

func TestMultiTurnVisionImageHistoryCappedAtTwo(t *testing.T) {
	var lastSeen map[string]any
	eng := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&lastSeen)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Noted.\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	defer eng.Close()

	f := newFixture(t, eng.URL, "")
	chat, err := f.store.Create("Three Images")
	if err != nil {
		t.Fatal(err)
	}
	dataURL := "data:image/png;base64," + base64.StdEncoding.EncodeToString(tinyPNG)
	for i := 1; i <= 3; i++ {
		body, _ := json.Marshal(map[string]any{
			"content": "Image turn",
			"attachments": []map[string]any{
				{"name": "shot.png", "kind": "image", "mime": "image/png", "data_url": dataURL},
			},
		})
		if res := f.do(t, f.api("POST", "/api/chats/"+chat.ID+"/messages", string(body))); res.Code != http.StatusOK {
			t.Fatalf("turn %d status %d: %s", i, res.Code, res.Body.String())
		}
	}
	if res := f.do(t, f.api("POST", "/api/chats/"+chat.ID+"/messages", `{"content":"Compare the last two"}`)); res.Code != http.StatusOK {
		t.Fatalf("turn 4 status %d: %s", res.Code, res.Body.String())
	}
	msgs, _ := lastSeen["messages"].([]any)
	imgCount := 0
	for _, raw := range msgs {
		m, _ := raw.(map[string]any)
		parts, ok := m["content"].([]any)
		if !ok {
			continue
		}
		for _, p := range parts {
			if pm, _ := p.(map[string]any); pm["type"] == "image_url" {
				imgCount++
			}
		}
	}
	if imgCount != maxHistoryImages {
		t.Fatalf("expected %d re-attached history images on turn 4, got %d", maxHistoryImages, imgCount)
	}
}

func TestClipUTF8BytesLinearAndRuneAligned(t *testing.T) {
	const limit = 64 << 10
	for _, tailRune := range []string{"€", "😀"} {
		buf := make([]byte, 70<<10)
		for i := range buf {
			buf[i] = 'a'
		}
		// Single invalid byte at midpoint expands by +2 bytes when replaced with U+FFFD.
		buf[limit/2] = 0xFE
		copy(buf[limit-4:], tailRune)

		start := time.Now()
		out := clipUTF8Bytes(string(buf), limit)
		elapsed := time.Since(start)

		if !utf8.ValidString(out) {
			t.Fatalf("clipUTF8Bytes(%q) returned invalid UTF-8", tailRune)
		}
		if len(out) < limit-4 || len(out) > limit {
			t.Fatalf("clipUTF8Bytes(%q) len = %d, want in [%d, %d]", tailRune, len(out), limit-4, limit)
		}
		if elapsed > time.Second {
			t.Fatalf("clipUTF8Bytes(%q) took %v, expected linear time", tailRune, elapsed)
		}
	}
	if got := clipUTF8Bytes("a\xFFb", 3); !utf8.ValidString(got) || got != "a" {
		t.Fatalf("clipUTF8Bytes short invalid = %q, want %q", got, "a")
	}
}

func TestFormatDocumentNoteUnreadablePDF(t *testing.T) {
	note := formatDocumentNote(sources.Source{ID: "s1", Name: "a.pdf"}, nil)
	if !strings.Contains(note, "could not be read") || strings.Contains(note, "no extracted text") {
		t.Fatalf("note for a PDF without text: %q", note)
	}
	if note := formatDocumentNote(sources.Source{ID: "s2", Name: "a.bin"}, nil); !strings.Contains(note, "no extracted text") {
		t.Fatalf("note for another file: %q", note)
	}
}
