// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"log"
	"net/http"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/httpx"
)

const audioUploadReadDeadline = 5 * time.Minute

var langPattern = regexp.MustCompile(`^[a-zA-Z]{2,3}(-[a-zA-Z0-9]{2,8})?$`)

var audioExts = map[string]bool{
	".wav": true, ".mp3": true, ".m4a": true, ".ogg": true, ".opus": true, ".flac": true, ".mp4": true, ".webm": true,
	".aac": true, ".m4b": true, ".aiff": true, ".aif": true, ".caf": true,
}

func (s *api) audioRoutes(r RouteRegistrar) {
	r.HandleScopedStream("POST /api/audio/transcriptions", s.transcribeAudio)
}

// transcribeAudio proxies a multipart audio upload (up to 256 MB) to tona-server's POST /v1/audio/transcriptions.
func (s *api) transcribeAudio(w http.ResponseWriter, r *http.Request) {
	if s.cfg.Engine == nil {
		writeError(w, http.StatusServiceUnavailable, "engine_down", "The Tona engine is not configured.")
		return
	}
	// Bound body reads so a stalled upload cannot pin activeStreams and storeMu.RLock indefinitely.
	defer httpx.WithReadDeadline(w, audioUploadReadDeadline)()
	r.Body = http.MaxBytesReader(w, r.Body, engine.MaxAudioBytes+1<<20)
	if err := r.ParseMultipartForm(4 << 20); err != nil {
		if httpx.IsBodyTooLarge(err) {
			writeError(w, http.StatusRequestEntityTooLarge, "too_large", "Audio file exceeds the 256 MB limit.")
			return
		}
		writeError(w, http.StatusBadRequest, "bad_audio", "Send audio as multipart form data.")
		return
	}
	defer func() { _ = r.MultipartForm.RemoveAll() }()

	file, hdr, err := r.FormFile("file")
	if err != nil {
		writeError(w, http.StatusBadRequest, "missing_file", "Choose an audio recording to transcribe.")
		return
	}
	defer file.Close()

	if hdr.Size <= 0 || hdr.Size > engine.MaxAudioBytes {
		writeError(w, http.StatusRequestEntityTooLarge, "too_large", "Audio file must be between 1 byte and 256 MB.")
		return
	}
	if !allowedAudio(hdr.Filename, hdr.Header.Get("Content-Type")) {
		writeError(w, http.StatusBadRequest, "bad_audio", "Unsupported audio format. Use WAV, MP3, M4A, AAC, AIFF, CAF, OGG, FLAC, or MP4.")
		return
	}
	lang := strings.TrimSpace(r.FormValue("language"))
	if lang != "" && !langPattern.MatchString(lang) {
		writeError(w, http.StatusBadRequest, "bad_language", "Use a short language code such as en or de.")
		return
	}
	diarize := strings.EqualFold(strings.TrimSpace(r.FormValue("diarize")), "true") || r.FormValue("diarize") == "1"
	format := strings.TrimSpace(r.FormValue("response_format"))
	if format == "" {
		format = "verbose_json"
	}

	res, err := s.cfg.Engine.Transcribe(r.Context(), engine.TranscribeRequest{
		Filename:       hdr.Filename,
		ContentType:    hdr.Header.Get("Content-Type"),
		Body:           file,
		Language:       lang,
		Diarize:        diarize,
		ResponseFormat: format,
	})
	if err != nil {
		writeTranscribeErr(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func allowedAudio(filename, contentType string) bool {
	ext := strings.ToLower(filepath.Ext(strings.TrimSpace(filename)))
	if audioExts[ext] {
		return true
	}
	ct := strings.ToLower(strings.TrimSpace(strings.Split(contentType, ";")[0]))
	return strings.HasPrefix(ct, "audio/") || ct == "video/mp4" || ct == "video/webm"
}

func writeTranscribeErr(w http.ResponseWriter, err error) {
	var he *engine.HTTPError
	switch {
	case errors.Is(err, engine.ErrNotRunning):
		writeError(w, http.StatusServiceUnavailable, "engine_down", "The Tona engine is not running.")
	case errors.Is(err, engine.ErrAudioUnavailable):
		writeError(w, http.StatusServiceUnavailable, "audio_unavailable",
			"Speech transcription is not ready yet. Install a speech model or start Tona first.")
	case engine.IsUnsupportedAudio(err):
		errors.As(err, &he)
		writeError(w, http.StatusUnsupportedMediaType, engine.UnsupportedAudioCode, he.Message)
	case errors.As(err, &he):
		if he.Status >= 400 && he.Status < 500 {
			writeError(w, he.Status, "transcribe_failed", he.Message)
			return
		}
		writeError(w, http.StatusBadGateway, "transcribe_failed", he.Message)
	default:
		log.Printf("audio transcribe: %v", err)
		writeError(w, http.StatusBadGateway, "transcribe_failed", "Could not transcribe the audio recording.")
	}
}
