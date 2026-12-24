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

// ScanFolder enumerates matching files for task inside folder deterministically without modifying anything,
// computing SHA-256 digests for queued job items. Symlinks, special files, and hidden dot-directories are skipped.
func ScanFolder(folder, task string) (string, []ScannedFile, error) {
	return scanFolderLimit(folder, task, MaxFilesPerJob, true)
}

// ScanFolderPreview enumerates matching files for dry-run previews using stat, extension, and size checks only,
// avoiding full-file SHA-256 reads across potentially large folders.
func ScanFolderPreview(folder, task string) (string, []ScannedFile, error) {
	return scanFolderLimit(folder, task, MaxFilesPerJob, false)
}

func scanFolderLimit(folder, task string, maxFiles int, hashFiles bool) (string, []ScannedFile, error) {
	if !ValidTask(task) {
		return "", nil, fmt.Errorf("unsupported task %q", task)
	}
	rootReal, err := ValidateFolder(folder)
	if err != nil {
		return "", nil, err
	}
	root, err := os.OpenRoot(rootReal)
	if err != nil {
		return "", nil, fmt.Errorf("folder cannot be opened: %w", err)
	}
	defer root.Close()

	maxSize := maxFileBytesForTask(task)
	var out []ScannedFile
	walkErr := fs.WalkDir(root.FS(), ".", func(rel string, d fs.DirEntry, err error) error {
		if err != nil || rel == "." {
			return nil
		}
		if d.Type()&fs.ModeSymlink != 0 {
			return nil
		}
		if d.IsDir() {
			if strings.HasPrefix(d.Name(), ".") {
				return fs.SkipDir
			}
			return nil
		}
		if len(out) >= maxFiles {
			return fs.SkipAll
		}
		if d.Type() != 0 && !d.Type().IsRegular() {
			return nil
		}
		if !matchesTaskExt(task, d.Name()) {
			return nil
		}
		sf, ok := inspectCandidateFile(root, rel, maxSize, hashFiles)
		if ok {
			out = append(out, sf)
			if len(out) >= maxFiles {
				return fs.SkipAll
			}
		}
		return nil
	})
	if walkErr != nil {
		return "", nil, walkErr
	}
	sort.Slice(out, func(i, j int) bool { return out[i].RelPath < out[j].RelPath })
	return rootReal, out, nil
}

func inspectCandidateFile(root *os.Root, rel string, maxSize int64, hashFile bool) (ScannedFile, bool) {
	if !hashFile {
		segments, _, err := splitCleanRelPath(rel)
		if err != nil {
			return ScannedFile{}, false
		}
		info, err := verifyNoSymlinkPath(root, segments)
		if err != nil || info.Size() <= 0 || info.Size() > maxSize {
			return ScannedFile{}, false
		}
		return ScannedFile{
			RelPath: filepath.ToSlash(rel),
			Size:    info.Size(),
		}, true
	}
	f, info, err := openRegularInRoot(root, rel)
	if err != nil {
		return ScannedFile{}, false
	}
	defer f.Close()
	if info.Size() <= 0 || info.Size() > maxSize {
		return ScannedFile{}, false
	}
	sum, err := hashReader(f, maxSize)
	if err != nil {
		return ScannedFile{}, false
	}
	return ScannedFile{
		RelPath: filepath.ToSlash(rel),
		Size:    info.Size(),
		SHA256:  sum,
	}, true
}

// OpenFileSafe opens a regular file strictly inside rootReal using os.OpenRoot, rejecting symlinks and special files.
func OpenFileSafe(rootReal, relPath string) (*os.File, os.FileInfo, error) {
	root, err := os.OpenRoot(rootReal)
	if err != nil {
		return nil, nil, err
	}
	defer root.Close()
	return openRegularInRoot(root, relPath)
}

// ReadFileSafe reads a regular file inside rootReal strictly read-only, rejecting traversal, symlinks, and oversized files.
func ReadFileSafe(rootReal, relPath string, maxSize int64) ([]byte, error) {
	f, info, err := OpenFileSafe(rootReal, relPath)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	if info.Size() > maxSize {
		return nil, fmt.Errorf("file exceeds %d MiB limit", maxSize>>20)
	}
	data, err := io.ReadAll(io.LimitReader(f, maxSize+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > maxSize {
		return nil, fmt.Errorf("file exceeds %d MiB limit", maxSize>>20)
	}
	return data, nil
}

func openRegularInRoot(root *os.Root, relPath string) (*os.File, os.FileInfo, error) {
	segments, localRel, err := splitCleanRelPath(relPath)
	if err != nil {
		return nil, nil, err
	}
	linfo, err := verifyNoSymlinkPath(root, segments)
	if err != nil {
		return nil, nil, err
	}
	f, err := openRootFileNoFollow(root, localRel)
	if err != nil {
		return nil, nil, err
	}
	finfo, err := f.Stat()
	if err != nil || !finfo.Mode().IsRegular() || !os.SameFile(linfo, finfo) {
		_ = f.Close()
		if err != nil {
			return nil, nil, err
		}
		return nil, nil, errors.New("target is not a regular file")
	}
	return f, finfo, nil
}

func splitCleanRelPath(relPath string) ([]string, string, error) {
	if relPath == "" || strings.ContainsRune(relPath, 0) {
		return nil, "", errors.New("invalid relative file path")
	}
	if strings.HasPrefix(relPath, "/") || strings.HasPrefix(relPath, "\\") ||
		filepath.IsAbs(relPath) || filepath.IsAbs(filepath.FromSlash(relPath)) ||
		(len(relPath) >= 2 && relPath[1] == ':') {
		return nil, "", errors.New("invalid relative file path")
	}
	rawParts := strings.FieldsFunc(relPath, func(r rune) bool { return r == '/' || r == '\\' })
	if len(rawParts) == 0 {
		return nil, "", errors.New("invalid relative file path")
	}
	for _, seg := range rawParts {
		if seg == "." || seg == ".." {
			return nil, "", errors.New("invalid relative file path")
		}
	}
	return rawParts, filepath.Join(rawParts...), nil
}

func verifyNoSymlinkPath(root *os.Root, segments []string) (os.FileInfo, error) {
	var (
		cur  string
		info os.FileInfo
		err  error
	)
	for i, seg := range segments {
		if cur == "" {
			cur = seg
		} else {
			cur = filepath.Join(cur, seg)
		}
		info, err = root.Lstat(cur)
		if err != nil {
			return nil, err
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return nil, errors.New("symlinks are not allowed in job folder")
		}
		if i < len(segments)-1 && !info.IsDir() {
			return nil, errors.New("path component is not a directory")
		}
	}
	if info == nil || !info.Mode().IsRegular() {
		return nil, errors.New("target is not a regular file")
	}
	return info, nil
}

func hashReader(r io.Reader, maxSize int64) (string, error) {
	h := sha256.New()
	n, err := io.Copy(h, io.LimitReader(r, maxSize+1))
	if err != nil {
		return "", err
	}
	if n > maxSize {
		return "", fmt.Errorf("file exceeds %d byte limit", maxSize)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

type boundedReader struct {
	r        io.Reader
	limit    int64
	read     int64
	exceeded bool
}

func newBoundedReader(r io.Reader, limit int64) *boundedReader {
	return &boundedReader{r: io.LimitReader(r, limit+1), limit: limit}
}

func (b *boundedReader) Read(p []byte) (int, error) {
	n, err := b.r.Read(p)
	b.read += int64(n)
	if b.read > b.limit {
		b.exceeded = true
		return 0, fmt.Errorf("file exceeds %d byte limit", b.limit)
	}
	return n, err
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
		case ".wav", ".mp3", ".m4a", ".aac", ".aiff", ".aif", ".caf", ".flac", ".ogg":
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
