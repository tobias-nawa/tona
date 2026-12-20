// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestOCRPostsImageAndReadsBlocks(t *testing.T) {
	var got map[string]any
	var auth, bg string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/ocr" || r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		auth, bg = r.Header.Get("Authorization"), r.Header.Get("X-Tona-Priority")
		got = nil
		_ = json.NewDecoder(r.Body).Decode(&got)
		_, _ = w.Write([]byte(`{"model":"mineru-2.5-pro","page":2,"width":100,"height":200,"markdown":"# T","blocks":[` +
			`{"type":"title","bbox":[0.1,0.2,0.9,0.3],"angle":90,"content":"T","merge_prev":true}]}`))
	}))
	defer srv.Close()
	c, err := New(srv.URL, "k")
	if err != nil {
		t.Fatal(err)
	}
	res, err := c.OCR(WithBackgroundContext(context.Background()), "data:image/png;base64,AA==", 2, "de")
	if err != nil {
		t.Fatal(err)
	}
	if got["image"] != "data:image/png;base64,AA==" || got["page"] != float64(2) || got["language"] != "de" {
		t.Errorf("request = %v", got)
	}
	if auth != "Bearer k" || bg != "background" {
		t.Errorf("headers: auth=%q priority=%q", auth, bg)
	}
	b := res.Blocks[0]
	if res.Model != "mineru-2.5-pro" || res.Width != 100 || res.Markdown != "# T" || b.Type != "title" ||
		b.BBox != [4]float64{0.1, 0.2, 0.9, 0.3} || b.Angle != 90 || !b.MergePrev {
		t.Errorf("result = %+v", res)
	}
}

func TestOCRSendsPageOneAndNoLanguageByDefault(t *testing.T) {
	var got map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = nil
		_ = json.NewDecoder(r.Body).Decode(&got)
		_, _ = w.Write([]byte(`{"blocks":[]}`))
	}))
	defer srv.Close()
	c, _ := New(srv.URL, "")
	if _, err := c.OCR(context.Background(), "data:image/png;base64,AA==", 0, ""); err != nil || got["page"] != float64(1) || got["language"] != nil {
		t.Errorf("page < 1 sends 1 and no language: err=%v request=%v", err, got)
	}
}

func TestOCRErrors(t *testing.T) {
	status := http.StatusServiceUnavailable
	body := `{"error":{"message":"No model for reading documents is installed.","type":"server_error"}}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()
	c, _ := New(srv.URL, "")
	_, err := c.OCR(context.Background(), "data:image/png;base64,AA==", 1, "")
	var he *HTTPError
	if !errors.As(err, &he) || he.Status != http.StatusServiceUnavailable || he.Message != "No model for reading documents is installed." {
		t.Fatalf("503 error = %v", err)
	}
	status, body = http.StatusOK, `{"blocks":`
	if _, err := c.OCR(context.Background(), "x", 1, ""); err == nil {
		t.Error("a cut answer must be an error")
	}
	status, body = http.StatusOK, `{"blocks":[],"markdown":"`+strings.Repeat("a", maxOCRResponseBytes)+`"}`
	if _, err := c.OCR(context.Background(), "x", 1, ""); err == nil || !strings.Contains(err.Error(), "16 MiB") {
		t.Errorf("an oversized answer must be refused, got %v", err)
	}
}
