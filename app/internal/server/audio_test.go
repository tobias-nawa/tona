// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"bytes"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func buildAudioReq(t *testing.T, f *fixture, filename string, payload []byte, fields map[string]string) *http.Request {
	t.Helper()
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	for k, v := range fields {
		if err := mw.WriteField(k, v); err != nil {
			t.Fatal(err)
		}
	}
	if filename != "" {
		fw, err := mw.CreateFormFile("file", filename)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := fw.Write(payload); err != nil {
			t.Fatal(err)
		}
	}
	if err := mw.Close(); err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/api/audio/transcriptions", &buf)
	req.Host = "127.0.0.1:8667"
	req.Header.Set("Origin", "http://127.0.0.1:8667")
	req.Header.Set("Sec-Fetch-Site", "same-origin")
	req.Header.Set("X-Tona-App", "1")
	req.Header.Set("Content-Type", mw.FormDataContentType())
	req.AddCookie(f.cookie)
	return req
}

func TestAudioTranscribeAndDiarize(t *testing.T) {
	var gotLang, gotDiarize, gotFormat, gotName, gotAuth string
	var gotBytes []byte
	eng := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/audio/transcriptions" {
			http.NotFound(w, r)
			return
		}
		gotAuth = r.Header.Get("Authorization")
		if err := r.ParseMultipartForm(4 << 20); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		gotLang = r.FormValue("language")
		gotDiarize = r.FormValue("diarize")
		gotFormat = r.FormValue("response_format")
		file, hdr, err := r.FormFile("file")
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		defer file.Close()
		gotName = hdr.Filename
		gotBytes, _ = io.ReadAll(file)
		w.Header().Set("Content-Type", "application/json")
		if gotDiarize == "true" {
			_, _ = io.WriteString(w, `{"text":"Hello everyone. Let us review the roadmap.","language":"en","duration":18.4,"segments":[{"start":0,"end":4.2,"text":"Hello everyone.","speaker":"Speaker 1"},{"start":14.0,"end":18.4,"text":"Let us review the roadmap.","speaker":"Speaker 2"}]}`)
			return
		}
		_, _ = io.WriteString(w, `{"text":"Remind me to review the budget tomorrow.","language":"en","duration":3.2,"segments":[{"start":0,"end":3.2,"text":"Remind me to review the budget tomorrow."}]}`)
	}))
	defer eng.Close()

	f := newFixture(t, eng.URL, "audio-secret")

	// Single-speaker dictation
	wav := []byte("RIFF\x24\x00\x00\x00WAVEfmt ")
	res := f.do(t, buildAudioReq(t, f, "dictation.wav", wav, map[string]string{"language": "en"}))
	if res.Code != http.StatusOK {
		t.Fatalf("dictation status %d: %s", res.Code, res.Body)
	}
	if gotAuth != "Bearer audio-secret" || gotName != "dictation.wav" || gotLang != "en" || gotFormat != "verbose_json" || gotDiarize != "" {
		t.Errorf("forwarded fields: auth=%q name=%q lang=%q format=%q diarize=%q", gotAuth, gotName, gotLang, gotFormat, gotDiarize)
	}
	if !bytes.Equal(gotBytes, wav) {
		t.Errorf("audio bytes altered: got %x, want %x", gotBytes, wav)
	}

	// Diarized recording
	res = f.do(t, buildAudioReq(t, f, "meeting.mp3", []byte("ID3mockmp3"), map[string]string{"diarize": "true"}))
	if res.Code != http.StatusOK {
		t.Fatalf("diarize status %d: %s", res.Code, res.Body)
	}
	var out struct {
		Text     string `json:"text"`
		Segments []struct {
			Speaker string `json:"speaker"`
		} `json:"segments"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if len(out.Segments) != 2 || out.Segments[0].Speaker != "Speaker 1" || out.Segments[1].Speaker != "Speaker 2" {
		t.Fatalf("unexpected diarized segments: %+v", out)
	}
}

func TestAudioTranscribeErrorsAndValidation(t *testing.T) {
	eng := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, `{"error":{"message":"audio model not installed"}}`)
	}))
	defer eng.Close()
	f := newFixture(t, eng.URL, "")

	// Missing audio runtime surfaces friendly 503 audio_unavailable
	res := f.do(t, buildAudioReq(t, f, "note.wav", []byte("RIFFmock"), nil))
	if res.Code != http.StatusServiceUnavailable || !strings.Contains(res.Body.String(), "audio_unavailable") {
		t.Fatalf("missing runtime: %d %s", res.Code, res.Body)
	}

	// Unsupported file extension is refused before calling engine
	res = f.do(t, buildAudioReq(t, f, "malware.exe", []byte("MZ"), nil))
	if res.Code != http.StatusBadRequest || !strings.Contains(res.Body.String(), "bad_audio") {
		t.Fatalf("bad extension: %d %s", res.Code, res.Body)
	}

	// Missing file field is refused
	res = f.do(t, buildAudioReq(t, f, "", nil, map[string]string{"language": "en"}))
	if res.Code != http.StatusBadRequest || !strings.Contains(res.Body.String(), "missing_file") {
		t.Fatalf("missing file: %d %s", res.Code, res.Body)
	}

	// Missing X-Tona-App guard header is refused
	req := buildAudioReq(t, f, "note.wav", []byte("RIFFmock"), nil)
	req.Header.Del("X-Tona-App")
	if res := f.do(t, req); res.Code != http.StatusForbidden {
		t.Fatalf("missing guard header: %d", res.Code)
	}
}

// A format the engine cannot read on this system reaches the page under its own code, so the page can decode the
// file itself and send a WAV instead.
func TestAudioUnsupportedFormatKeepsItsCode(t *testing.T) {
	eng := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = io.WriteString(w, `{"error":{"code":"unsupported_audio_format","message":"AAC audio is not readable on this system."}}`)
	}))
	defer eng.Close()
	f := newFixture(t, eng.URL, "")
	res := f.do(t, buildAudioReq(t, f, "talk.m4a", []byte("\x00\x00\x00\x18ftypM4A "), nil))
	if res.Code != http.StatusUnsupportedMediaType {
		t.Fatalf("status %d: %s", res.Code, res.Body)
	}
	var body struct {
		Error   string `json:"error"`
		Message string `json:"message"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	if body.Error != "unsupported_audio_format" || !strings.Contains(body.Message, "AAC audio is not readable") {
		t.Fatalf("body %+v", body)
	}
}
