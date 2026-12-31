// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package apptoken

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
)

// DefaultAppPort of tona-app: next to the engine's 8662, clear of 8663 (the engine's fallback port) and of the test
// ports 8673 to 8676 of the client tests.
const DefaultAppPort = "8667"

// Pattern matches the canonical 256-bit lowercase hex app token.
var Pattern = regexp.MustCompile(`^[0-9a-f]{64}$`)

// NewToken returns 256 random bits as hex, the form of the engine key (SECURITY.md).
func NewToken() (string, error) {
	var b [32]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	return hex.EncodeToString(b[:]), nil
}

// LoadToken reads the app token, creating it (file mode 0600, directory 0700) on first start. renew replaces it,
// which signs every browser out. A file that others can read is refused: the token may have leaked.
func LoadToken(path string, renew bool) (string, error) {
	if !renew {
		tok, err := readToken(path)
		if err == nil || !errors.Is(err, os.ErrNotExist) {
			return tok, err
		}
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return "", fmt.Errorf("token directory: %w", err)
	}
	tok, err := NewToken()
	if err != nil {
		return "", err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".app-token-*") // mode 0600
	if err != nil {
		return "", fmt.Errorf("token file: %w", err)
	}
	defer os.Remove(tmp.Name())
	_, werr := tmp.WriteString(tok + "\n")
	if cerr := tmp.Close(); werr == nil {
		werr = cerr
	}
	if werr != nil {
		return "", fmt.Errorf("token file: %w", err)
	}
	if err := os.Rename(tmp.Name(), path); err != nil {
		return "", fmt.Errorf("token file: %w", err)
	}
	return tok, nil
}

func readToken(path string) (string, error) {
	info, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	// Windows has no mode bits; the file sits in the user's profile, which only the user can read
	if runtime.GOOS != "windows" && info.Mode().Perm()&0o077 != 0 {
		return "", fmt.Errorf("token file %s has mode %#o, others may have read it: start with --new-token", path,
			info.Mode().Perm())
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return "", fmt.Errorf("token file: %w", err)
	}
	tok := strings.TrimSpace(string(data))
	if !Pattern.MatchString(tok) {
		return "", fmt.Errorf("token file %s is damaged: start with --new-token", path)
	}
	return tok, nil
}
