// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"bytes"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"
)

const aacRefusal = `{"error":{"message":"AAC audio cannot be decoded by the built-in decoder on Linux. Convert it."}}`

type seenUpload struct {
	filename string
	size     int
}

func aacServer(t *testing.T, refuseAAC bool) (*Client, *[]seenUpload) {
	t.Helper()
	var mu sync.Mutex
	var seen []seenUpload
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, params, _ := mime.ParseMediaType(r.Header.Get("Content-Type"))
		mr := multipart.NewReader(r.Body, params["boundary"])
		for {
			p, err := mr.NextPart()
			if err != nil {
				break
			}
			if p.FormName() != "file" {
				continue
			}
			data, _ := io.ReadAll(p)
			mu.Lock()
			seen = append(seen, seenUpload{p.FileName(), len(data)})
			mu.Unlock()
			if refuseAAC && p.FileName() != "recording.wav" {
				w.WriteHeader(http.StatusBadRequest)
				_, _ = io.WriteString(w, aacRefusal)
				return
			}
		}
		_, _ = io.WriteString(w, `{"text":"hello"}`)
	}))
	t.Cleanup(srv.Close)
	c, err := New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	return c, &seen
}

func fakeFFmpeg(t *testing.T, body string) {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("the converter is a Linux path")
	}
	script := filepath.Join(t.TempDir(), "ffmpeg")
	if err := os.WriteFile(script, []byte("#!/bin/sh\n"+body), 0o700); err != nil {
		t.Fatal(err)
	}
	old := lookupFFmpeg
	lookupFFmpeg = func() (string, error) { return script, nil }
	t.Cleanup(func() { lookupFFmpeg = old })
}

func forceLinuxConversion(t *testing.T) {
	t.Helper()
	old := aacConversionOS
	aacConversionOS = true
	t.Cleanup(func() { aacConversionOS = old })
}

func ftypBytes() []byte {
	return append([]byte("\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00"), make([]byte, 64)...)
}

func TestAACConvertedWithFFmpegAndSentAgain(t *testing.T) {
	forceLinuxConversion(t)
	// The last argument is "file:output.wav"; write 100 bytes there.
	fakeFFmpeg(t, "for a; do last=$a; done\nhead -c 100 /dev/zero > \"${last#file:}\"\n")
	c, seen := aacServer(t, true)
	res, err := c.Transcribe(t.Context(), TranscribeRequest{Filename: "talk.m4a", Body: bytes.NewReader(ftypBytes())})
	if err != nil || res.Text != "hello" {
		t.Fatalf("res=%v err=%v", res, err)
	}
	if len(*seen) != 2 || (*seen)[0].filename != "talk.m4a" || (*seen)[1].filename != "recording.wav" || (*seen)[1].size != 100 {
		t.Fatalf("uploads: %+v", *seen)
	}
}

func TestAACWithoutFFmpegSaysWhatToDo(t *testing.T) {
	forceLinuxConversion(t)
	old := lookupFFmpeg
	lookupFFmpeg = func() (string, error) { return "", os.ErrNotExist }
	t.Cleanup(func() { lookupFFmpeg = old })
	c, _ := aacServer(t, true)
	_, err := c.Transcribe(t.Context(), TranscribeRequest{Filename: "talk.m4a", Body: bytes.NewReader(ftypBytes())})
	ce, ok := err.(*AudioConvertError)
	if !ok || ce.Msg != MsgAACConverterMissing || !strings.Contains(ce.Msg, "install the ffmpeg package") {
		t.Fatalf("err = %v", err)
	}
}

func TestFFmpegFailureAndTimeoutAreNamed(t *testing.T) {
	forceLinuxConversion(t)
	fakeFFmpeg(t, "echo 'Invalid data found' >&2\nexit 1\n")
	c, _ := aacServer(t, true)
	_, err := c.Transcribe(t.Context(), TranscribeRequest{Filename: "a.m4a", Body: bytes.NewReader(ftypBytes())})
	if err == nil || !strings.Contains(err.Error(), "Invalid data found") || !strings.Contains(err.Error(), "WAV, MP3, FLAC, or OGG") {
		t.Fatalf("err = %v", err)
	}
	fakeFFmpeg(t, "sleep 5\n")
	old := audioConvertTimeout
	audioConvertTimeout = 100 * time.Millisecond
	t.Cleanup(func() { audioConvertTimeout = old })
	_, err = c.Transcribe(t.Context(), TranscribeRequest{Filename: "a.m4a", Body: bytes.NewReader(ftypBytes())})
	if err == nil || !strings.Contains(err.Error(), "took too long") {
		t.Fatalf("timeout err = %v", err)
	}
}

func TestOtherErrorsAndOtherPlatformsSkipTheConverter(t *testing.T) {
	forceLinuxConversion(t)
	fakeFFmpeg(t, "exit 9\n")
	c, seen := aacServer(t, false)
	if _, err := c.Transcribe(t.Context(), TranscribeRequest{Filename: "a.m4a", Body: bytes.NewReader(ftypBytes())}); err != nil {
		t.Fatal(err)
	}
	aacConversionOS = false
	if _, err := c.Transcribe(t.Context(), TranscribeRequest{Filename: "a.m4a", Body: bytes.NewReader(ftypBytes())}); err != nil {
		t.Fatal(err)
	}
	if len(*seen) != 2 {
		t.Fatalf("uploads: %+v", *seen)
	}
	if mayNeedAACConversion("a.wav") || mayNeedAACConversion("") {
		t.Fatal("wav must never be staged")
	}
}

func TestFFmpegCommandLineIsRestricted(t *testing.T) {
	args := strings.Join(ffmpegArgs("mov"), " ")
	for _, want := range []string{"-nostdin", "-protocol_whitelist file", "-f mov -c:a aac -i file:input", "-map 0:a:0", "-t 7200", "-fs ", "file:output.wav"} {
		if !strings.Contains(args, want) {
			t.Errorf("missing %q in %s", want, args)
		}
	}
	cases := map[string]string{"\x00\x00\x00\x18ftypM4A ": "mov", "caff\x00\x01": "caf", "\xff\xf1\x50\x80": "aac", "RIFF....WAVE": "", "": ""}
	for head, want := range cases {
		if got := ffmpegInputFormat([]byte(head)); got != want {
			t.Errorf("ffmpegInputFormat(%q) = %q, want %q", head, got, want)
		}
	}
	e := &HTTPError{Status: 400, Message: "AAC audio cannot be decoded"}
	if !e.NeedsAACConverter() || (&HTTPError{Status: 400, Message: "Unsupported audio format (WebM/MKV)"}).NeedsAACConverter() {
		t.Fatal("NeedsAACConverter must match only the AAC message")
	}
}
