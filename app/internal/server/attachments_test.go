// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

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
	}}, nil, "")
	if err != nil || len(val.meta) != 1 || val.meta[0].Mime != "image/webp" {
		t.Fatalf("valid WebP rejected: val=%+v err=%v", val, err)
	}
}
