// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package batchjobs

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

const (
	// MaxFilesPerJob caps folder scans so a runaway directory tree cannot exhaust SQLite or memory.
	MaxFilesPerJob = 2000
	// MaxDocFileBytes matches Sources/Documents 50 MiB limit for PDFs, scans, and text.
	MaxDocFileBytes = 50 << 20
	// MaxAudioFileBytes matches tona-server's 256 MiB audio cap.
	MaxAudioFileBytes = 256 << 20
)

// ScannedFile describes one validated read-only regular file inside a user folder.
type ScannedFile struct {
	RelPath string
	Size    int64
	SHA256  string
}

// ValidateFolder checks that folder is a real, non-traversal directory path and returns its canonical real path.
func ValidateFolder(folder string) (string, error) {
	raw := strings.TrimSpace(folder)
	if raw == "" {
		return "", errors.New("folder path is required")
	}
	if strings.ContainsRune(raw, 0) {
		return "", errors.New("folder path contains invalid characters")
	}
	for _, seg := range strings.FieldsFunc(raw, func(r rune) bool { return r == '/' || r == '\\' }) {
		if seg == ".." {
			return "", errors.New("folder path must not contain parent traversal (..)")
		}
	}
	abs, err := filepath.Abs(raw)
	if err != nil {
		return "", fmt.Errorf("invalid folder path: %w", err)
	}
	realPath, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return "", fmt.Errorf("folder cannot be accessed: %w", err)
	}
	info, err := os.Stat(realPath)
	if err != nil {
		return "", fmt.Errorf("folder cannot be read: %w", err)
	}
	if !info.IsDir() {
		return "", errors.New("path must be a folder")
	}
	return realPath, nil
}

// ScanFolder enumerates matching files for task inside folder deterministically without modifying anything.
// Symlinks escaping the validated root folder and hidden dot-directories are skipped.
func ScanFolder(folder, task string) (string, []ScannedFile, error) {
	if !ValidTask(task) {
		return "", nil, fmt.Errorf("unsupported task %q", task)
	}
	rootReal, err := ValidateFolder(folder)
	if err != nil {
		return "", nil, err
	}
	maxSize := maxFileBytesForTask(task)
	var out []ScannedFile
	walkErr := filepath.WalkDir(rootReal, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if p != rootReal && d.IsDir() && strings.HasPrefix(d.Name(), ".") {
			return filepath.SkipDir
		}
		if d.IsDir() || len(out) >= MaxFilesPerJob {
			return nil
		}
		if !matchesTaskExt(task, d.Name()) {
			return nil
		}
		sf, ok := inspectCandidateFile(rootReal, p, maxSize)
		if ok {
			out = append(out, sf)
		}
		return nil
	})
	if walkErr != nil {
		return "", nil, walkErr
	}
	sort.Slice(out, func(i, j int) bool { return out[i].RelPath < out[j].RelPath })
	return rootReal, out, nil
}

func inspectCandidateFile(rootReal, p string, maxSize int64) (ScannedFile, bool) {
	resolved, err := filepath.EvalSymlinks(p)
	if err != nil || !isWithinRoot(rootReal, resolved) {
		return ScannedFile{}, false
	}
	info, err := os.Stat(resolved)
	if err != nil || !info.Mode().IsRegular() || info.Size() <= 0 || info.Size() > maxSize {
		return ScannedFile{}, false
	}
	rel, err := filepath.Rel(rootReal, p)
	if err != nil || strings.HasPrefix(rel, "..") {
		return ScannedFile{}, false
	}
	sum, err := hashFileReadOnly(resolved, maxSize)
	if err != nil {
		return ScannedFile{}, false
	}
	return ScannedFile{
		RelPath: filepath.ToSlash(rel),
		Size:    info.Size(),
		SHA256:  sum,
	}, true
}

// ReadFileSafe reads a file inside rootReal strictly read-only, rejecting traversal or symlink escapes.
func ReadFileSafe(rootReal, relPath string, maxSize int64) ([]byte, error) {
	resolved, err := ResolveFileSafe(rootReal, relPath)
	if err != nil {
		return nil, err
	}
	f, err := os.Open(resolved)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, maxSize+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > maxSize {
		return nil, fmt.Errorf("file exceeds %d MiB limit", maxSize>>20)
	}
	return data, nil
}

// ResolveFileSafe resolves relPath inside rootReal and refuses symlinks escaping rootReal.
func ResolveFileSafe(rootReal, relPath string) (string, error) {
	clean := filepath.Clean(filepath.FromSlash(relPath))
	if filepath.IsAbs(clean) || strings.HasPrefix(clean, "..") {
		return "", errors.New("invalid relative file path")
	}
	joined := filepath.Join(rootReal, clean)
	resolved, err := filepath.EvalSymlinks(joined)
	if err != nil {
		return "", err
	}
	if !isWithinRoot(rootReal, resolved) {
		return "", errors.New("file path escapes job folder")
	}
	info, err := os.Stat(resolved)
	if err != nil || !info.Mode().IsRegular() {
		return "", errors.New("target is not a regular file")
	}
	return resolved, nil
}

func isWithinRoot(rootReal, targetReal string) bool {
	if targetReal == rootReal {
		return false
	}
	sep := string(filepath.Separator)
	prefix := rootReal
	if !strings.HasSuffix(prefix, sep) {
		prefix += sep
	}
	return strings.HasPrefix(targetReal, prefix)
}

func hashFileReadOnly(path string, maxSize int64) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, io.LimitReader(f, maxSize)); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func maxFileBytesForTask(task string) int64 {
	if task == TaskTranscribeAudio {
		return MaxAudioFileBytes
	}
	return MaxDocFileBytes
}

func matchesTaskExt(task, name string) bool {
	ext := strings.ToLower(filepath.Ext(name))
	switch task {
	case TaskExtractInvoices:
		switch ext {
		case ".pdf", ".png", ".jpg", ".jpeg", ".webp", ".txt", ".md", ".csv":
			return true
		}
	case TaskOCRScans:
		switch ext {
		case ".pdf", ".png", ".jpg", ".jpeg", ".webp":
			return true
		}
	case TaskTranscribeAudio:
		switch ext {
		case ".wav", ".mp3", ".m4a", ".flac", ".ogg":
			return true
		}
	case TaskTagSummarize:
		switch ext {
		case ".txt", ".md", ".csv", ".pdf":
			return true
		}
	}
	return false
}
