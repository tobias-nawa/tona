// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net"
	"net/http"
	"net/textproto"
	"path/filepath"
	"strings"
)

// MaxAudioBytes matches tona-server's 256 MB cap for uploaded audio recordings (#47).
const MaxAudioBytes = 256 << 20

// ErrAudioUnavailable reports that speech transcription is not installed or enabled on tona-server.
var ErrAudioUnavailable = errors.New("speech transcription is not available on the engine")

// TranscribeRequest holds the audio upload and options forwarded to POST /v1/audio/transcriptions.
type TranscribeRequest struct {
	Filename       string
	ContentType    string
	Body           io.Reader
	Language       string
	Diarize        bool
	ResponseFormat string
}

// TranscriptSegment is one timed (and optionally speaker-labeled) segment of a verbose_json transcript.
type TranscriptSegment struct {
	Start   float64 `json:"start"`
	End     float64 `json:"end"`
	Text    string  `json:"text"`
	Speaker string  `json:"speaker,omitempty"`
}

// Transcript is the response returned by tona-server's OpenAI-compatible transcription endpoint.
type Transcript struct {
	Text     string              `json:"text"`
	Language string              `json:"language,omitempty"`
	Duration float64             `json:"duration,omitempty"`
	Segments []TranscriptSegment `json:"segments,omitempty"`
}

// Transcribe streams a multipart/form-data upload to POST /v1/audio/transcriptions without buffering the file in RAM.
func (c *Client) Transcribe(ctx context.Context, tr TranscribeRequest) (*Transcript, error) {
	if tr.Body == nil {
		return nil, errors.New("audio body is required")
	}
	pr, pw := io.Pipe()
	mw := multipart.NewWriter(pw)
	go writeTranscribeForm(pw, mw, tr)

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.base.JoinPath("/v1/audio/transcriptions").String(), pr)
	if err != nil {
		_ = pr.Close()
		return nil, err
	}
	req.Header.Set("Content-Type", mw.FormDataContentType())
	req.Header.Set("Accept", "application/json")
	if c.key != "" {
		req.Header.Set("Authorization", "Bearer "+c.key)
	}
	if backgroundFromContext(ctx) {
		req.Header.Set("X-Tona-Priority", "background")
	}
	resp, err := c.http.Do(req)
	if err != nil {
		_ = pr.Close()
		var op *net.OpError
		if errors.As(err, &op) && op.Op == "dial" {
			return nil, ErrNotRunning
		}
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, transcribeError(resp)
	}
	var out Transcript
	if err := json.NewDecoder(io.LimitReader(resp.Body, 8<<20)).Decode(&out); err != nil {
		return nil, fmt.Errorf("decode transcript: %w", err)
	}
	return &out, nil
}

func writeTranscribeForm(pw *io.PipeWriter, mw *multipart.Writer, tr TranscribeRequest) {
	format := tr.ResponseFormat
	if format == "" {
		format = "verbose_json"
	}
	if err := mw.WriteField("response_format", format); err != nil {
		_ = pw.CloseWithError(err)
		return
	}
	if tr.Language != "" {
		if err := mw.WriteField("language", tr.Language); err != nil {
			_ = pw.CloseWithError(err)
			return
		}
	}
	if tr.Diarize {
		if err := mw.WriteField("diarize", "true"); err != nil {
			_ = pw.CloseWithError(err)
			return
		}
	}
	name := cleanAudioName(tr.Filename)
	part, err := createAudioPart(mw, name, tr.ContentType)
	if err != nil {
		_ = pw.CloseWithError(err)
		return
	}
	if _, err := io.Copy(part, io.LimitReader(tr.Body, MaxAudioBytes+1)); err != nil {
		_ = pw.CloseWithError(err)
		return
	}
	_ = pw.CloseWithError(mw.Close())
}

func createAudioPart(mw *multipart.Writer, name, contentType string) (io.Writer, error) {
	if contentType == "" {
		contentType = "application/octet-stream"
	}
	h := make(textproto.MIMEHeader)
	h.Set("Content-Disposition", fmt.Sprintf(`form-data; name="file"; filename=%q`, name))
	h.Set("Content-Type", contentType)
	return mw.CreatePart(h)
}

func cleanAudioName(name string) string {
	base := filepath.Base(strings.TrimSpace(name))
	if base == "" || base == "." || base == "/" {
		return "recording.wav"
	}
	return strings.Map(func(r rune) rune {
		if r == '"' || r == '\\' || r < 0x20 || r == 0x7f {
			return '_'
		}
		return r
	}, base)
}

func transcribeError(resp *http.Response) error {
	msg, code := errorMessageCode(resp.Body)
	if resp.StatusCode == http.StatusNotFound ||
		resp.StatusCode == http.StatusNotImplemented ||
		resp.StatusCode == http.StatusServiceUnavailable {
		return fmt.Errorf("%w: %s", ErrAudioUnavailable, msg)
	}
	return &HTTPError{Status: resp.StatusCode, Message: msg, Code: code}
}

// UnsupportedAudioCode is the engine's code for a recording whose format it cannot read on this system.
const UnsupportedAudioCode = "unsupported_audio_format"

// IsUnsupportedAudio reports whether the engine refused the recording because it cannot read its format. The page can
// then decode the file itself and send a WAV.
func IsUnsupportedAudio(err error) bool {
	var he *HTTPError
	return errors.As(err, &he) && he.Code == UnsupportedAudioCode
}
