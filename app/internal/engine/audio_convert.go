// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
)

// The engine decodes AIFF, CAF, and ALAC itself on every platform and AAC through the operating system on macOS and
// Windows. On Linux no AAC decoder is built in (docs/use/media-formats.md), so the app converts AAC to WAV with
// ffmpeg when it is installed and the engine reports AAC with the message prefix below.

const (
	aacEnginePrefix = "aac audio"
	// maxConvertedSeconds matches the engine's two-hour decoded-audio cap (kMaxDecodedSamples).
	maxConvertedSeconds = 2 * 3600
	// maxConvertedBytes is 16 kHz mono 16-bit PCM for maxConvertedSeconds plus the WAV header and slack.
	maxConvertedBytes = int64(maxConvertedSeconds)*16000*2 + (1 << 20)
	audioConvertWait  = 2 * time.Second
	maxConvertLog     = 4 << 10
)

// audioConvertTimeout bounds one ffmpeg run; two hours of AAC decode in well under a minute on a desktop CPU.
var audioConvertTimeout = 5 * time.Minute

var (
	aacConversionOS = runtime.GOOS == "linux"
	lookupFFmpeg    = func() (string, error) { return exec.LookPath("ffmpeg") }
)

var (
	audioTempMu   sync.RWMutex
	audioTempRoot string
)

// SetAudioTempRoot sets the private folder (mode 0700, normally under the app data directory) that holds the
// staging copy of an upload while it is converted. The system temp directory is often a RAM disk and is not used
// unless this is empty.
func SetAudioTempRoot(dir string) {
	if dir != "" {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			dir = ""
		}
	}
	audioTempMu.Lock()
	audioTempRoot = dir
	audioTempMu.Unlock()
}

func audioTempDir() string {
	audioTempMu.RLock()
	defer audioTempMu.RUnlock()
	return audioTempRoot
}

// AudioConvertError is a failure of the AAC conversion step with a message that is safe to show to the user.
type AudioConvertError struct{ Msg string }

func (e *AudioConvertError) Error() string { return e.Msg }

// MsgAACConverterMissing is the one plain sentence shown when AAC audio arrives and ffmpeg is not installed.
const MsgAACConverterMissing = "This recording uses AAC audio. On Linux, Tona converts it with ffmpeg, which is not " +
	"installed: install the ffmpeg package (sudo dnf install ffmpeg-free, or sudo apt install ffmpeg), or convert the " +
	"file to WAV, MP3, FLAC, or OGG."

// NeedsAACConverter reports whether the engine refused the audio because it is AAC and this platform has no AAC
// decoder built in (engine/media/audio/container_decode.cpp).
func (e *HTTPError) NeedsAACConverter() bool {
	return e.Status == 400 && strings.HasPrefix(strings.ToLower(e.Message), aacEnginePrefix)
}

func mayNeedAACConversion(filename string) bool {
	if !aacConversionOS {
		return false
	}
	switch strings.ToLower(filepath.Ext(strings.TrimSpace(filename))) {
	case ".m4a", ".mp4", ".m4b", ".mov", ".aac", ".caf":
		return true
	}
	return false
}

// Transcribe streams a multipart/form-data upload to POST /v1/audio/transcriptions. On Linux an AAC recording that
// the engine cannot decode is converted to WAV with ffmpeg and sent again.
func (c *Client) Transcribe(ctx context.Context, tr TranscribeRequest) (*Transcript, error) {
	if tr.Body == nil || !mayNeedAACConversion(tr.Filename) {
		return c.transcribeOnce(ctx, tr)
	}
	stage, err := newAudioStage(tr.Body)
	if err != nil {
		return nil, err
	}
	defer stage.close()
	f, err := os.Open(stage.input)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	first := tr
	first.Body = f
	res, err := c.transcribeOnce(ctx, first)
	var he *HTTPError
	if err == nil || !errors.As(err, &he) || !he.NeedsAACConverter() {
		return res, err
	}
	wav, cerr := stage.convertToWAV(ctx)
	if cerr != nil {
		return nil, cerr
	}
	defer wav.Close()
	second := tr
	second.Filename = "recording.wav"
	second.ContentType = "audio/wav"
	second.Body = wav
	return c.transcribeOnce(ctx, second)
}

type audioStage struct {
	dir   string
	input string
}

// newAudioStage copies the upload into a private staging directory (the engine and ffmpeg both need the bytes more
// than once) and refuses more than MaxAudioBytes.
func newAudioStage(body io.Reader) (*audioStage, error) {
	dir, err := os.MkdirTemp(audioTempDir(), "tona-audio-")
	if err != nil {
		return nil, err
	}
	s := &audioStage{dir: dir, input: filepath.Join(dir, "input")}
	f, err := os.OpenFile(s.input, os.O_CREATE|os.O_WRONLY|os.O_EXCL, 0o600)
	if err != nil {
		s.close()
		return nil, err
	}
	n, err := io.Copy(f, io.LimitReader(body, MaxAudioBytes+1))
	cerr := f.Close()
	if err == nil {
		err = cerr
	}
	if err == nil && n > MaxAudioBytes {
		err = &AudioConvertError{Msg: "Audio file exceeds the 256 MB limit."}
	}
	if err != nil {
		s.close()
		return nil, err
	}
	return s, nil
}

func (s *audioStage) close() { _ = os.RemoveAll(s.dir) }

// ffmpegInputFormat picks the demuxer from the file's magic bytes so an untrusted name or extension never selects
// one. It returns "" for anything that is not MP4/MOV, CAF, or ADTS.
func ffmpegInputFormat(head []byte) string {
	switch {
	case len(head) >= 8 && string(head[4:8]) == "ftyp":
		return "mov"
	case len(head) >= 4 && string(head[:4]) == "caff":
		return "caf"
	case len(head) >= 2 && head[0] == 0xFF && head[1]&0xF6 == 0xF0:
		return "aac"
	}
	return ""
}

// ffmpegArgs builds the whole command line: no shell, one fixed local input name, only the local file protocol, one
// forced demuxer and the native AAC decoder, audio stream only, bounded duration and output size.
func ffmpegArgs(format string) []string {
	return []string{
		"-nostdin", "-hide_banner", "-nostats", "-loglevel", "error",
		"-protocol_whitelist", "file",
		"-threads", "1",
		"-f", format, "-c:a", "aac", "-i", "file:input",
		"-map", "0:a:0", "-vn", "-sn", "-dn",
		"-t", strconv.Itoa(maxConvertedSeconds),
		"-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
		"-fs", strconv.FormatInt(maxConvertedBytes, 10),
		"-f", "wav", "-y", "file:output.wav",
	}
}

func (s *audioStage) convertToWAV(ctx context.Context) (*os.File, error) {
	head := make([]byte, 12)
	in, err := os.Open(s.input)
	if err != nil {
		return nil, err
	}
	n, _ := io.ReadFull(in, head)
	_ = in.Close()
	format := ffmpegInputFormat(head[:n])
	tool, lerr := lookupFFmpeg()
	if lerr != nil || tool == "" {
		return nil, &AudioConvertError{Msg: MsgAACConverterMissing}
	}
	if format == "" {
		return nil, &AudioConvertError{Msg: "This recording uses AAC audio in a container Tona cannot read. Convert it to WAV, MP3, FLAC, or OGG."}
	}
	cctx, cancel := context.WithTimeout(ctx, audioConvertTimeout)
	defer cancel()
	cmd := exec.CommandContext(cctx, tool, ffmpegArgs(format)...)
	cmd.Dir = s.dir
	cmd.Env = []string{"HOME=" + s.dir, "TMPDIR=" + s.dir, "LANG=C", "LC_ALL=C", "PATH=/usr/bin:/bin"}
	cmd.WaitDelay = audioConvertWait
	var log cappedLog
	cmd.Stdout, cmd.Stderr = &log, &log
	if err := cmd.Run(); err != nil {
		if cctx.Err() != nil {
			return nil, &AudioConvertError{Msg: "Converting this AAC recording with ffmpeg took too long and was stopped."}
		}
		return nil, &AudioConvertError{Msg: fmt.Sprintf("ffmpeg could not convert this AAC recording (%s). Convert it to WAV, MP3, FLAC, or OGG.", log.short())}
	}
	out := filepath.Join(s.dir, "output.wav")
	info, err := os.Stat(out)
	if err != nil || info.Size() <= 44 || info.Size() > maxConvertedBytes {
		return nil, &AudioConvertError{Msg: "ffmpeg produced no audio for this recording. Convert it to WAV, MP3, FLAC, or OGG."}
	}
	return os.Open(out)
}

type cappedLog struct{ buf bytes.Buffer }

func (c *cappedLog) Write(p []byte) (int, error) {
	if room := maxConvertLog - c.buf.Len(); room > 0 {
		c.buf.Write(p[:min(len(p), room)])
	}
	return len(p), nil
}

func (c *cappedLog) short() string {
	msg := strings.Join(strings.Fields(c.buf.String()), " ")
	if msg == "" {
		return "no details"
	}
	return msg[:min(len(msg), 160)]
}
