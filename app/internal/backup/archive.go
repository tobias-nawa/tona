// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"archive/zip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"
)

type sourceItem struct {
	relPosix string
	diskPath string
	modTime  time.Time
}

// Create produces a single consistent, verifiable workspace backup archive (.zip or encrypted .tona-backup).
// Live SQLite databases are snapshotted via VACUUM INTO so tona-app does not need to stop.
func Create(opts CreateOptions) (*CreateResult, error) {
	if strings.TrimSpace(opts.DataDir) == "" {
		return nil, fmt.Errorf("%w: data directory is required", ErrInvalidConfig)
	}
	absData, err := filepath.Abs(opts.DataDir)
	if err != nil {
		return nil, fmt.Errorf("resolve data directory: %w", err)
	}
	// WalkDir Lstats its root and never descends into a symlink (or junction), so walk the real directory (#a35).
	if real, err := filepath.EvalSymlinks(absData); err == nil {
		absData = real
	}
	info, err := os.Stat(absData)
	if err != nil || !info.IsDir() {
		return nil, fmt.Errorf("data directory %q is not accessible", opts.DataDir)
	}
	nowFn := opts.Now
	if nowFn == nil {
		nowFn = time.Now
	}
	now := nowFn().UTC()
	encrypted := opts.Passphrase != ""
	finalPath, err := resolveOutputPath(absData, opts.OutPath, now, encrypted)
	if err != nil {
		return nil, err
	}
	stageDir, err := MakeStagingDir(filepath.Dir(finalPath), ".tona-backup-stage-*")
	if err != nil {
		return nil, fmt.Errorf("create staging directory: %w", err)
	}
	defer os.RemoveAll(stageDir)

	items, err := collectWorkspaceItems(absData, filepath.Join(stageDir, "db"))
	if err != nil {
		return nil, err
	}
	if err := guardEmptyArchive(absData, items); err != nil {
		return nil, err
	}
	items, warnings := restorableItems(items)
	if err := guardEmptyArchive(absData, items); err != nil {
		return nil, err
	}
	createdAt := now.Format(time.RFC3339)
	fileCount, size, err := writeFinalArchive(finalPath, items, createdAt, opts.AppVersion, opts.Passphrase)
	if err != nil {
		return nil, err
	}
	return &CreateResult{
		Path:      finalPath,
		Filename:  filepath.Base(finalPath),
		Size:      size,
		Encrypted: encrypted,
		FileCount: fileCount,
		CreatedAt: createdAt,
		Warnings:  warnings,
	}, nil
}

func resolveOutputPath(absData, outPath string, now time.Time, encrypted bool) (string, error) {
	ext := ".zip"
	if encrypted {
		ext = ".tona-backup"
	}
	defaultName := fmt.Sprintf("tona-backup-%s%s", now.Format("2006-01-02-150405"), ext)
	target := strings.TrimSpace(outPath)
	if target == "" {
		target = defaultName
	} else if st, err := os.Stat(target); err == nil && st.IsDir() {
		target = filepath.Join(target, defaultName)
	}
	absTarget, err := filepath.Abs(target)
	if err != nil {
		return "", fmt.Errorf("resolve output path: %w", err)
	}
	if err := checkNotInsideDataDir(absData, absTarget); err != nil {
		return "", err
	}
	if err := os.MkdirAll(filepath.Dir(absTarget), 0o700); err != nil {
		return "", fmt.Errorf("create backup destination directory: %w", err)
	}
	return absTarget, nil
}

func collectWorkspaceItems(absData, dbStageDir string) ([]sourceItem, error) {
	var items []sourceItem
	err := filepath.WalkDir(absData, func(cur string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			if errors.Is(walkErr, os.ErrNotExist) {
				return nil
			}
			return walkErr
		}
		if cur == absData {
			return nil
		}
		relOS, err := filepath.Rel(absData, cur)
		if err != nil {
			return err
		}
		relPosix := filepath.ToSlash(relOS)
		if d.Type()&os.ModeSymlink != 0 {
			return nil
		}
		if d.IsDir() {
			if shouldSkipDir(relPosix, d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		if !d.Type().IsRegular() || shouldSkipFile(relPosix, d.Name()) {
			return nil
		}
		return appendWorkspaceFile(&items, cur, relPosix, dbStageDir, d)
	})
	if err != nil {
		return nil, err
	}
	sort.Slice(items, func(i, j int) bool { return items[i].relPosix < items[j].relPosix })
	return items, nil
}

func appendWorkspaceFile(items *[]sourceItem, cur, relPosix, dbStageDir string, d fs.DirEntry) error {
	info, err := d.Info()
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	diskPath := cur
	if isSQLiteFile(cur) {
		snapPath := filepath.Join(dbStageDir, filepath.FromSlash(relPosix))
		if err := SnapshotSQLite(cur, snapPath); err != nil {
			return err
		}
		diskPath = snapPath
	}
	*items = append(*items, sourceItem{
		relPosix: relPosix,
		diskPath: diskPath,
		modTime:  info.ModTime().UTC(),
	})
	return nil
}

func shouldSkipDir(relPosix, name string) bool {
	lower := strings.ToLower(name)
	if strings.HasPrefix(lower, ".backup-stage-") || strings.HasPrefix(lower, ".tona-restore-") ||
		strings.HasPrefix(lower, ".tona-tmp-") {
		return true
	}
	if relPosix == "models" || strings.HasPrefix(relPosix, "models/") {
		return true
	}
	// Cached PDF thumbnails and rendered pages under .tona/thumbs/ are rebuildable.
	if lower == "thumbs" && path.Base(path.Dir(relPosix)) == ".tona" {
		return true
	}
	return false
}

func shouldSkipFile(relPosix, name string) bool {
	lower := strings.ToLower(name)
	if strings.EqualFold(relPosix, ManifestName) ||
		strings.EqualFold(name, ConfigFilename) ||
		strings.EqualFold(name, PassphraseFilename) ||
		strings.EqualFold(name, RemoteSecretsFilename) {
		return true
	}
	if lower == "index.db" || strings.HasPrefix(lower, "index.db-") {
		return true
	}
	// Paired device credentials are machine-local and must stay out of portable workspace backups,
	// so restoring a backup on another machine cannot carry over or re-enable old device tokens (#710).
	if lower == "devices.db" || strings.HasPrefix(lower, "devices.db-") {
		return true
	}
	for _, prefix := range []string{".tmp-", ".canvas-", ".meta-", ".tona-tmp-", ".notify-policy-", ".web-search-", ".settings-"} {
		if strings.HasPrefix(lower, prefix) {
			return true
		}
	}
	if isSQLiteSidecar(lower) {
		return true
	}
	for _, suffix := range []string{".tmp", ".part", ".lock", ".gguf", ".safetensors"} {
		if strings.HasSuffix(lower, suffix) {
			return true
		}
	}
	return false
}

type countingWriter struct {
	w io.Writer
	n int64
}

func (cw *countingWriter) Write(p []byte) (int, error) {
	n, err := cw.w.Write(p)
	cw.n += int64(n)
	return n, err
}

func writeFinalArchive(finalPath string, items []sourceItem, createdAt, appVersion, passphrase string) (int, int64, error) {
	var fileCount int
	size, err := streamToAtomicFile(finalPath, func(w io.Writer) (int64, error) {
		if passphrase != "" {
			ew, err := newChunkedEncryptWriter(w, passphrase, StreamChunkSize)
			if err != nil {
				return 0, err
			}
			nFiles, err := writeBackupZipTo(ew, items, createdAt, appVersion)
			if err != nil {
				return 0, err
			}
			if err := ew.Close(); err != nil {
				return 0, err
			}
			fileCount = nFiles
			return ew.totalWritten, nil
		}
		cw := &countingWriter{w: w}
		nFiles, err := writeBackupZipTo(cw, items, createdAt, appVersion)
		if err != nil {
			return 0, err
		}
		fileCount = nFiles
		return cw.n, nil
	})
	return fileCount, size, err
}

func writeBackupZipTo(w io.Writer, items []sourceItem, createdAt, appVersion string) (int, error) {
	// Verify rejects archives with more entries than this (manifest included).
	if len(items)+1 > MaxArchiveEntries {
		return 0, fmt.Errorf("%w: %d files exceed the %d entry limit", ErrBackupTooLarge, len(items), MaxArchiveEntries)
	}
	zw := zip.NewWriter(w)
	var total int64
	manifest := Manifest{
		Version:    FormatVersion,
		CreatedAt:  createdAt,
		AppVersion: appVersion,
		Files:      make([]ManifestEntry, 0, len(items)),
	}
	for _, item := range items {
		entry, err := addFileToZip(zw, item, &total)
		if err != nil {
			_ = zw.Close()
			return 0, err
		}
		manifest.Files = append(manifest.Files, entry)
	}
	if err := writeManifestToZip(zw, manifest); err != nil {
		_ = zw.Close()
		return 0, err
	}
	if err := zw.Close(); err != nil {
		return 0, fmt.Errorf("close zip archive: %w", err)
	}
	return len(manifest.Files), nil
}

// addFileToZip copies one file and adds its size to *total, failing once the archive would pass
// MaxUncompressedBytes, the limit Verify and Restore enforce while extracting.
func addFileToZip(zw *zip.Writer, item sourceItem, total *int64) (ManifestEntry, error) {
	src, err := os.Open(item.diskPath)
	if err != nil {
		return ManifestEntry{}, fmt.Errorf("open %s: %w", item.relPosix, err)
	}
	defer src.Close()
	hdr := &zip.FileHeader{
		Name:     item.relPosix,
		Method:   zip.Deflate,
		Modified: item.modTime,
	}
	hdr.SetMode(0o600)
	w, err := zw.CreateHeader(hdr)
	if err != nil {
		return ManifestEntry{}, fmt.Errorf("add %s to zip: %w", item.relPosix, err)
	}
	h := sha256.New()
	remaining := MaxUncompressedBytes - *total
	n, err := io.Copy(io.MultiWriter(w, h), io.LimitReader(src, remaining+1))
	if err != nil {
		return ManifestEntry{}, fmt.Errorf("write %s to zip: %w", item.relPosix, err)
	}
	if n > remaining {
		return ManifestEntry{}, fmt.Errorf("%w: reached the %d byte limit at %q", ErrBackupTooLarge, MaxUncompressedBytes, item.relPosix)
	}
	*total += n
	return ManifestEntry{
		Path:   item.relPosix,
		Size:   n,
		SHA256: hex.EncodeToString(h.Sum(nil)),
	}, nil
}

func writeManifestToZip(zw *zip.Writer, m Manifest) error {
	raw, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return fmt.Errorf("encode manifest: %w", err)
	}
	raw = append(raw, '\n')
	if int64(len(raw)) > MaxManifestBytes {
		return fmt.Errorf("%w: manifest exceeds %d bytes", ErrBackupTooLarge, MaxManifestBytes)
	}
	hdr := &zip.FileHeader{
		Name:   ManifestName,
		Method: zip.Deflate,
	}
	hdr.SetMode(0o600)
	w, err := zw.CreateHeader(hdr)
	if err != nil {
		return fmt.Errorf("add manifest to zip: %w", err)
	}
	_, err = w.Write(raw)
	return err
}

// MakeStagingDir creates a private 0700 temporary staging directory inside preferredParent
// (keeping large backup/verify/download payloads off small /tmp tmpfs mounts), falling back
// to os.TempDir() only when preferredParent is empty or unwritable.
func MakeStagingDir(preferredParent, pattern string) (string, error) {
	if p := strings.TrimSpace(preferredParent); p != "" {
		if dir, err := makePrivateTempDir(p, pattern); err == nil {
			return dir, nil
		}
	}
	return makePrivateTempDir("", pattern)
}

func persistentSiblingDir(path string) string {
	if strings.TrimSpace(path) == "" {
		return ""
	}
	abs, err := filepath.Abs(path)
	if err != nil {
		return ""
	}
	return filepath.Dir(abs)
}

func makePrivateTempDir(parent, pattern string) (string, error) {
	dir, err := os.MkdirTemp(parent, pattern)
	if err != nil {
		return "", err
	}
	if runtime.GOOS != "windows" {
		if err := os.Chmod(dir, 0o700); err != nil {
			_ = os.RemoveAll(dir)
			return "", err
		}
	}
	return dir, nil
}

func atomicWriteBytes(path string, data []byte, perm os.FileMode) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".tona-tmp-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	ok := false
	defer func() {
		if !ok {
			_ = os.Remove(tmpName)
		}
	}()
	if runtime.GOOS != "windows" {
		if err := tmp.Chmod(perm); err != nil {
			_ = tmp.Close()
			return err
		}
	}
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		return err
	}
	ok = true
	return nil
}
