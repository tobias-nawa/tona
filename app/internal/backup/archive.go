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
	stageDir, err := makePrivateTempDir("", "tona-backup-*")
	if err != nil {
		return nil, fmt.Errorf("create staging directory: %w", err)
	}
	defer os.RemoveAll(stageDir)

	items, err := collectWorkspaceItems(absData, filepath.Join(stageDir, "db"))
	if err != nil {
		return nil, err
	}
	stagedZip := filepath.Join(stageDir, "payload.zip")
	createdAt := now.Format(time.RFC3339)
	fileCount, err := writeBackupZip(stagedZip, items, createdAt, opts.AppVersion)
	if err != nil {
		return nil, err
	}
	size, err := finalizeArchive(stagedZip, finalPath, opts.Passphrase)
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
	if strings.HasPrefix(lower, ".backup-stage-") || strings.HasPrefix(lower, ".tona-restore-") {
		return true
	}
	if relPosix == "models" || strings.HasPrefix(relPosix, "models/") {
		return true
	}
	// Cached PDF thumbnails and rendered pages under .tona/thumbs/ are rebuildable.
	if lower == "thumbs" && strings.HasSuffix(path.Dir(relPosix), ".tona") {
		return true
	}
	return false
}

func shouldSkipFile(relPosix, name string) bool {
	lower := strings.ToLower(name)
	if relPosix == ManifestName || relPosix == PassphraseFilename || relPosix == RemoteSecretsFilename {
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
	for _, suffix := range []string{"-wal", "-shm", "-journal", ".tmp", ".part", ".lock", ".gguf", ".safetensors"} {
		if strings.HasSuffix(lower, suffix) {
			return true
		}
	}
	return false
}

func writeBackupZip(zipPath string, items []sourceItem, createdAt, appVersion string) (int, error) {
	f, err := os.OpenFile(zipPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return 0, fmt.Errorf("create staged zip: %w", err)
	}
	zw := zip.NewWriter(f)
	manifest := Manifest{
		Version:    FormatVersion,
		CreatedAt:  createdAt,
		AppVersion: appVersion,
		Files:      make([]ManifestEntry, 0, len(items)),
	}
	for _, item := range items {
		entry, err := addFileToZip(zw, item)
		if err != nil {
			_ = zw.Close()
			_ = f.Close()
			return 0, err
		}
		manifest.Files = append(manifest.Files, entry)
	}
	if err := writeManifestToZip(zw, manifest); err != nil {
		_ = zw.Close()
		_ = f.Close()
		return 0, err
	}
	if err := zw.Close(); err != nil {
		_ = f.Close()
		return 0, fmt.Errorf("close zip archive: %w", err)
	}
	if err := f.Close(); err != nil {
		return 0, fmt.Errorf("flush zip archive: %w", err)
	}
	return len(manifest.Files), nil
}

func addFileToZip(zw *zip.Writer, item sourceItem) (ManifestEntry, error) {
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
	n, err := io.Copy(io.MultiWriter(w, h), src)
	if err != nil {
		return ManifestEntry{}, fmt.Errorf("write %s to zip: %w", item.relPosix, err)
	}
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

func finalizeArchive(stagedZip, finalPath, passphrase string) (int64, error) {
	if passphrase != "" {
		return encryptZipFile(stagedZip, finalPath, passphrase)
	}
	return atomicCopyFile(stagedZip, finalPath, 0o600)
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

func atomicCopyFile(srcPath, dstPath string, perm os.FileMode) (int64, error) {
	src, err := os.Open(srcPath)
	if err != nil {
		return 0, err
	}
	defer src.Close()
	dir := filepath.Dir(dstPath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return 0, err
	}
	tmp, err := os.CreateTemp(dir, ".tona-tmp-*")
	if err != nil {
		return 0, err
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
			return 0, err
		}
	}
	n, err := io.Copy(tmp, src)
	if err != nil {
		_ = tmp.Close()
		return 0, err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return 0, err
	}
	if err := tmp.Close(); err != nil {
		return 0, err
	}
	if err := os.Rename(tmpName, dstPath); err != nil {
		return 0, err
	}
	ok = true
	return n, nil
}
