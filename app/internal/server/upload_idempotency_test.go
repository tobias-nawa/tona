// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"regexp"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/documents"
)

type uploadIdemVectors struct {
	Header        string   `json:"header"`
	KeyPattern    string   `json:"key_pattern"`
	ValidKeys     []string `json:"valid_keys"`
	InvalidKeys   []string `json:"invalid_keys"`
	InvalidStatus int      `json:"invalid_key_status"`
	InvalidCode   string   `json:"invalid_key_code"`
	First         struct {
		Status int `json:"status"`
	} `json:"first_request"`
	Repeat struct {
		Status int `json:"status"`
	} `json:"repeat_same_content"`
	Conflict struct {
		Status int    `json:"status"`
		Code   string `json:"code"`
	} `json:"repeat_different_content"`
}

func loadUploadIdemVectors(t *testing.T) uploadIdemVectors {
	t.Helper()
	raw, err := os.ReadFile("../../../data/contracts/vectors/upload_idempotency_vectors.json")
	if err != nil {
		t.Fatal(err)
	}
	var v uploadIdemVectors
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatal(err)
	}
	return v
}

func idemUpload(f *fixture, bearer, key, text string) *http.Request {
	payload, _ := json.Marshal(map[string]string{
		"filename":       strings.ReplaceAll(text, " ", "_") + ".txt",
		"content_base64": base64.StdEncoding.EncodeToString([]byte(text)),
	})
	req := f.api(http.MethodPost, "/api/documents", string(payload))
	if bearer != "" {
		req = lanBearerRequest(http.MethodPost, "/api/documents", string(payload), bearer)
	}
	if key != "" {
		req.Header.Set(idempotencyKeyHeader, key)
	}
	return req
}

func docIDOf(t *testing.T, res *httptest.ResponseRecorder) string {
	t.Helper()
	var b struct {
		Document documents.Document `json:"document"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &b); err != nil || b.Document.ID == "" {
		t.Fatalf("bad body %s: %v", res.Body.String(), err)
	}
	return b.Document.ID
}

func TestUploadIdempotencyVectorKeys(t *testing.T) {
	v := loadUploadIdemVectors(t)
	if v.Header != idempotencyKeyHeader {
		t.Fatalf("header %q != %q", v.Header, idempotencyKeyHeader)
	}
	re := regexp.MustCompile(v.KeyPattern)
	for _, k := range v.ValidKeys {
		if !re.MatchString(k) || !documents.ValidIdempotencyKey(k) {
			t.Errorf("valid key rejected: %q", k)
		}
	}
	f := newDocFixture(t)
	for _, k := range v.InvalidKeys {
		if re.MatchString(k) || documents.ValidIdempotencyKey(k) {
			t.Errorf("invalid key accepted: %q", k)
		}
		if k == "" {
			continue
		}
		res := f.do(t, idemUpload(f, "", k, "x"))
		if res.Code != v.InvalidStatus || !strings.Contains(res.Body.String(), v.InvalidCode) {
			t.Errorf("key %q: %d %s", k, res.Code, res.Body.String())
		}
	}
}

func TestUploadIdempotencyVectorStatuses(t *testing.T) {
	v := loadUploadIdemVectors(t)
	f := newDocFixture(t)
	first := f.do(t, idemUpload(f, "", v.ValidKeys[0], "same"))
	repeat := f.do(t, idemUpload(f, "", v.ValidKeys[0], "same"))
	conflict := f.do(t, idemUpload(f, "", v.ValidKeys[0], "different"))
	if first.Code != v.First.Status || repeat.Code != v.Repeat.Status || conflict.Code != v.Conflict.Status ||
		!strings.Contains(conflict.Body.String(), v.Conflict.Code) {
		t.Fatalf("statuses %d %d %d %s", first.Code, repeat.Code, conflict.Code, conflict.Body.String())
	}
	if docIDOf(t, first) != docIDOf(t, repeat) {
		t.Fatal("repeat returned a different document")
	}
}

func TestUploadWithoutKeyStillCreatesEachTime(t *testing.T) {
	f := newDocFixture(t)
	a := docIDOf(t, f.do(t, idemUpload(f, "", "", "same body")))
	_ = a
	res := f.do(t, idemUpload(f, "", "", "same body"))
	if res.Code != http.StatusCreated {
		t.Fatalf("status %d", res.Code)
	}
}

func TestUploadIdempotencyScopedPerPairedDevice(t *testing.T) {
	f, docs, dev1, _ := newPairedPrivacyFixture(t)
	dev2, _ := pairDeviceVia(t, f, "/api/pair/exchange", "Second Phone", "android")
	key := "shared-key-0001"
	r1 := f.do(t, idemUpload(f, dev1.DeviceToken, key, "text one"))
	r2 := f.do(t, idemUpload(f, dev2.DeviceToken, key, "text two"))
	if r1.Code != http.StatusCreated || r2.Code != http.StatusCreated {
		t.Fatalf("devices collided: %d %s / %d %s", r1.Code, r1.Body.String(), r2.Code, r2.Body.String())
	}
	if docIDOf(t, r1) == docIDOf(t, r2) {
		t.Fatal("two devices share one document")
	}
	rep := f.do(t, idemUpload(f, dev1.DeviceToken, key, "text one"))
	if rep.Code != http.StatusOK || docIDOf(t, rep) != docIDOf(t, r1) {
		t.Fatalf("repeat: %d %s", rep.Code, rep.Body.String())
	}
	list, _, err := docs.List(documents.Filter{View: "all"})
	if err != nil || len(list) != 2 {
		t.Fatalf("documents=%d err=%v, want 2", len(list), err)
	}
}
