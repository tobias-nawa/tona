// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/base64"
	"encoding/json"
	"net/http"
	"os"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/documents"
)

func TestUploadDocumentRefusesUnsupportedType(t *testing.T) {
	f := newDocFixture(t)
	for _, name := range []string{"notes.eml", "data.json", "photo.heic", "clip.mp3", "bundle.zip", "README"} {
		payload, _ := json.Marshal(map[string]string{
			"filename":       name,
			"content_base64": base64.StdEncoding.EncodeToString([]byte("some content")),
		})
		res := f.do(t, f.api(http.MethodPost, "/api/documents", string(payload)))
		if res.Code != http.StatusUnsupportedMediaType {
			t.Fatalf("%s: status %d, want 415", name, res.Code)
		}
		var body struct {
			Error   string `json:"error"`
			Message string `json:"message"`
		}
		if err := json.Unmarshal(res.Body.Bytes(), &body); err != nil {
			t.Fatal(err)
		}
		if body.Error != "unsupported_type" || !strings.HasPrefix(body.Message, "Unsupported file type") {
			t.Fatalf("%s: error %+v", name, body)
		}
	}
	list := f.do(t, f.api(http.MethodGet, "/api/documents", ""))
	var out struct {
		Documents []json.RawMessage `json:"documents"`
	}
	if err := json.Unmarshal(list.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if len(out.Documents) != 0 {
		t.Fatalf("a refused file left %d documents behind", len(out.Documents))
	}
}

// TestDocumentPickerOffersTheIndexableTypes keeps the Documents file picker equal to what Ingest reads.
func TestDocumentPickerOffersTheIndexableTypes(t *testing.T) {
	html, err := os.ReadFile("../../web/index.html")
	if err != nil {
		t.Fatal(err)
	}
	m := regexp.MustCompile(`id="doc-file-input"[^>]*\saccept="([^"]*)"`).FindSubmatch(html)
	if m == nil {
		t.Fatal("doc-file-input has no accept list")
	}
	got := strings.Split(string(m[1]), ",")
	slices.Sort(got)
	if want := documents.IndexableExtensions(); !slices.Equal(got, want) {
		t.Fatalf("picker accepts %v, the extractor reads %v", got, want)
	}
}
