// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"context"
	"errors"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"sync"
	"time"
)

// imageConvertTimeout bounds one heif-convert or sips run; a 100 MP HEIC decodes in a few seconds.
// errCannotConfine means the kernel lacks a protection the decoder must run under; the decoder did not start.
var errCannotConfine = errors.New("cannot isolate the photo decoder")

// confineConverters is true in every build; tests that use fake converter scripts from outside the system paths turn it off.
var confineConverters = true

var imageConvertTimeout = 20 * time.Second

const (
	// imageConvertWaitDelay bounds the wait for the pipes after the process was killed.
	imageConvertWaitDelay = 2 * time.Second
	// maxConverterOutput caps the diagnostics kept from the converter's stdout and stderr.
	maxConverterOutput = 4 << 10
)

var (
	converterRootMu sync.RWMutex
	converterRoot   string
)

// SetConverterTempRoot sets the private folder, normally under the app data directory, that holds the
// staging directories of the external HEIC converter. The folder is created with mode 0700. An empty
// value or a failure to create it keeps the system temp directory.
func SetConverterTempRoot(dir string) {
	if dir != "" {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			dir = ""
		} else if runtime.GOOS != "windows" {
			_ = os.Chmod(dir, 0o700)
		}
	}
	converterRootMu.Lock()
	converterRoot = dir
	converterRootMu.Unlock()
}

func converterTempRoot() string {
	converterRootMu.RLock()
	defer converterRootMu.RUnlock()
	return converterRoot
}

// converterEnv is the whole environment of the converter. Nothing of the app's environment (tokens,
// proxy settings, library search paths) reaches a decoder that parses untrusted bytes.
func converterEnv(tmpDir string) []string {
	env := []string{"HOME=" + tmpDir, "TMPDIR=" + tmpDir, "LANG=C", "LC_ALL=C"}
	if runtime.GOOS == "windows" {
		env = append(env, "SystemRoot="+os.Getenv("SystemRoot"), "TEMP="+tmpDir, "TMP="+tmpDir)
	} else {
		env = append(env, "PATH=/usr/bin:/bin")
	}
	return env
}

type cappedBuffer struct {
	buf bytes.Buffer
}

func (c *cappedBuffer) Write(p []byte) (int, error) {
	if room := maxConverterOutput - c.buf.Len(); room > 0 {
		c.buf.Write(p[:min(len(p), room)])
	}
	return len(p), nil
}

// runImageConverter starts the tool directly (no shell) in the staging directory with a minimal
// environment, a time limit, and capped diagnostics.
func runImageConverter(ctx context.Context, tool string, args []string, tmpDir, input, outDir string) error {
	cctx, cancel := context.WithTimeout(ctx, imageConvertTimeout)
	defer cancel()
	cmd, err := confinedCommand(cctx, tool, args, input, outDir)
	if err != nil {
		return err
	}
	cmd.Dir = tmpDir
	cmd.Env = converterEnv(tmpDir)
	cmd.WaitDelay = imageConvertWaitDelay
	var out cappedBuffer
	cmd.Stdout, cmd.Stderr = &out, &out
	if err := cmd.Run(); err != nil {
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			if ce := confineError(ee.ExitCode(), strings.TrimSpace(out.buf.String())); ce != nil {
				return ce
			}
		}
		if msg := strings.TrimSpace(out.buf.String()); msg != "" {
			return errors.New(msg)
		}
		return err
	}
	return nil
}
