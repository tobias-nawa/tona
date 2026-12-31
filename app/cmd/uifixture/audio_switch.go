// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"encoding/binary"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"strings"
)

func (e *fakeEngine) handleRoute(w http.ResponseWriter, r *http.Request, state string) bool {
	if handleEndedChat(w, r, state) {
		return true
	}
	switch r.URL.Path {
	case "/health", "/status":
		e.writeStatus(w, state)
		return true
	case "/admin/switch":
		e.handleSwitch(w, r, state)
		return true
	case "/admin/yield":
		e.handleYield(w)
		return true
	case "/v1/chat/completions":
		if state == "coding" && r.Header.Get("X-Tona-Force") != "1" {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusConflict)
			_, _ = w.Write([]byte(`{"error":"coding_active","message":"Coding agent is active. Answering here unloads the coding model.","coding_active":true,"coding_model":"ornith-35b","coding_project":"inference-engine"}`))
			return true
		}
		return false
	case "/v1/audio/transcriptions":
		e.handleAudio(w, r, state)
		return true
	case "/tona/v1/context/ledger":
		e.handleLedger(w, state)
		return true
	default:
		return e.mem.handle(w, r)
	}
}

func (e *fakeEngine) writeStatus(w http.ResponseWriter, state string) {
	w.Header().Set("Content-Type", "application/json")
	if state == "coding" {
		_, _ = w.Write([]byte(`{"status":"ok","n_ctx":131072,"model":"ornith-35b","coding_active":true,"coding_model":"ornith-35b","coding_project":"inference-engine","scheduler":{"co_resident":false,"owner":"coding","coding_active":true,"coding_waiting":0,"auto_return_s":30}}`))
		return
	}
	if state == "coding-wait" {
		e.mu.Lock()
		waiting := e.state == "coding-wait"
		e.mu.Unlock()
		if waiting {
			_, _ = w.Write([]byte(`{"status":"ok","n_ctx":131072,"model":"ornith-35b","coding_active":false,"scheduler":{"co_resident":false,"owner":"app","owner_model":"ornith-35b","coding_active":false,"coding_waiting":1,"waiting_since_s":12.0,"waiting_model":"coder-iq1_m","auto_return_s":30}}`))
			return
		}
	}
	_, _ = w.Write([]byte(`{"status":"ok","n_ctx":131072,"model":"ornith-35b","coding_active":false,"scheduler":{"co_resident":false,"owner":"none","coding_active":false,"coding_waiting":0,"auto_return_s":30}}`))
}

func (e *fakeEngine) handleYield(w http.ResponseWriter) {
	e.mu.Lock()
	if e.state == "coding-wait" {
		e.state = "ok"
	}
	e.mu.Unlock()
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(`{"status":"yielded","woken":1}`))
}

func (e *fakeEngine) handleSwitch(w http.ResponseWriter, r *http.Request, state string) {
	w.Header().Set("Content-Type", "application/json")
	var req struct {
		Model  string `json:"model"`
		IfIdle bool   `json:"if_idle"`
		Force  bool   `json:"force"`
	}
	_ = json.NewDecoder(r.Body).Decode(&req)
	if state == "coding" && req.IfIdle && !req.Force {
		w.WriteHeader(http.StatusConflict)
		_, _ = w.Write([]byte(`{"error":"coding_active","message":"A coding agent is active.","coding_active":true,"coding_model":"ornith-35b","coding_project":"inference-engine"}`))
		return
	}
	if e.activeFile != "" && req.Model != "" {
		_ = os.WriteFile(e.activeFile, []byte(req.Model+"\n"), 0o600)
	}
	_, _ = w.Write([]byte(`{"status":"ok","model":"` + req.Model + `"}`))
}

func (e *fakeEngine) handleAudio(w http.ResponseWriter, r *http.Request, state string) {
	w.Header().Set("Content-Type", "application/json")
	if state == "no-audio" {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"error":{"message":"speech model is not installed"}}`))
		return
	}
	if err := r.ParseMultipartForm(4 << 20); err != nil {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"invalid multipart audio upload"}}`))
		return
	}
	defer func() { _ = r.MultipartForm.RemoveAll() }()
	if !e.readableAudio(w, r) {
		return
	}
	diarize := strings.EqualFold(r.FormValue("diarize"), "true")
	if diarize {
		_, _ = w.Write([]byte(`{"text":"Let us review the Q3 deployment timeline. The release candidate is ready for final QA on Thursday.","language":"en","duration":28.5,"segments":[{"start":0.0,"end":13.4,"text":"Let us review the Q3 deployment timeline.","speaker":"Speaker 1"},{"start":14.0,"end":28.5,"text":"The release candidate is ready for final QA on Thursday.","speaker":"Speaker 2"}]}`))
		return
	}
	_, _ = w.Write([]byte(`{"text":"Check the quarterly forecast before Friday.","language":"en","duration":3.4,"segments":[{"start":0.0,"end":3.4,"text":"Check the quarterly forecast before Friday."}]}`))
}

// readableAudio plays an engine without an AAC decoder (Linux without the system library): only 16 kHz mono 16-bit WAV
// is read; any other recording gets the engine's own refusal, so the page has to decode it itself.
func (e *fakeEngine) readableAudio(w http.ResponseWriter, r *http.Request) bool {
	f, _, err := r.FormFile("file")
	if err != nil {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"missing file"}}`))
		return false
	}
	defer func() { _ = f.Close() }()
	head := make([]byte, 44)
	n, _ := io.ReadFull(f, head)
	if n < 44 || string(head[:4]) != "RIFF" || string(head[8:12]) != "WAVE" {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"code":"unsupported_audio_format","message":"AAC audio is not readable on this system: install the fdk-aac library."}}`))
		return false
	}
	channels := binary.LittleEndian.Uint16(head[22:24])
	rate := binary.LittleEndian.Uint32(head[24:28])
	bits := binary.LittleEndian.Uint16(head[34:36])
	if channels != 1 || rate != 16000 || bits != 16 {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"code":"audio_decode_failed","message":"not a 16 kHz mono 16-bit WAV"}}`))
		return false
	}
	return true
}
