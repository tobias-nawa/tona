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
	"os"
	"path"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"time"

	"github.com/tobias-nawa/tona/app/internal/notes"
)

// Verify decrypts (when needed), checks all manifest SHA-256 digests, enforces Zip-Slip and zip-bomb limits,
// and runs SQLite PRAGMA integrity_check on every .db inside a private staging directory without touching the workspace.
func Verify(archivePath, passphrase string) (*VerifyResult, error) {
	stageDir, err := MakeStagingDir(persistentSiblingDir(archivePath), ".tona-verify-*")
	if err != nil {
		return nil, fmt.Errorf("create verification temp dir: %w", err)
	}
	defer os.RemoveAll(stageDir)
	return verifyAndExtract(archivePath, passphrase, filepath.Join(stageDir, "files"), stageDir)
}

// Restore verifies the archive first, moves the existing data directory to a timestamped safety copy,
// and atomically swaps in the verified workspace contents with 0700/0600 permissions.
func Restore(archivePath, dataDir, passphrase string) (*RestoreResult, error) {
	if strings.TrimSpace(dataDir) == "" {
		return nil, fmt.Errorf("%w: data directory is required", ErrInvalidConfig)
	}
	absData, err := filepath.Abs(dataDir)
	if err != nil {
		return nil, fmt.Errorf("resolve data directory: %w", err)
	}
	parent := filepath.Dir(absData)
	if err := os.MkdirAll(parent, 0o700); err != nil {
		return nil, fmt.Errorf("create workspace parent directory: %w", err)
	}
	workDir, err := makePrivateTempDir(parent, ".tona-restore-work-*")
	if err != nil {
		return nil, fmt.Errorf("create restore staging directory: %w", err)
	}
	defer os.RemoveAll(workDir)

	extractDir := filepath.Join(workDir, "workspace")
	if err := os.MkdirAll(extractDir, 0o700); err != nil {
		return nil, fmt.Errorf("create extract directory: %w", err)
	}
	summary, err := verifyAndExtract(archivePath, passphrase, extractDir, workDir)
	if err != nil {
		return nil, err
	}
	if err := preserveMachineLocalFiles(absData, extractDir); err != nil {
		return nil, fmt.Errorf("preserve machine-local files: %w", err)
	}
	if err := rotateWorkspaceEpochIfPresent(filepath.Join(extractDir, "todos.db")); err != nil {
		return nil, fmt.Errorf("rotate sync epoch: %w", err)
	}
	safetyPath, err := swapWorkspaceDir(absData, extractDir, time.Now())
	if err != nil {
		return nil, err
	}
	if runtime.GOOS != "windows" {
		_ = os.Chmod(absData, 0o700)
	}
	return &RestoreResult{
		RestoredFiles: summary.FileCount,
		SafetyBackup:  safetyPath,
		CreatedAt:     summary.CreatedAt,
		Encrypted:     summary.Encrypted,
	}, nil
}

// RollbackRestore moves safetyPath back to dataDir when reopening the restored workspace fails.
func RollbackRestore(dataDir, safetyPath string) error {
	if strings.TrimSpace(dataDir) == "" || strings.TrimSpace(safetyPath) == "" {
		return fmt.Errorf("%w: data directory and safety backup path are required", ErrInvalidConfig)
	}
	absData, err := filepath.Abs(dataDir)
	if err != nil {
		return err
	}
	absSafety, err := filepath.Abs(safetyPath)
	if err != nil {
		return err
	}
	if _, err := os.Stat(absSafety); err != nil {
		return fmt.Errorf("inspect safety backup: %w", err)
	}
	var failedPath string
	if _, err := os.Stat(absData); err == nil {
		failedPath = fmt.Sprintf("%s.failed-restore-%s", absData, randomHex8())
		if err := os.Rename(absData, failedPath); err != nil {
			return wrapWorkspaceRenameError("move failed restored workspace aside", err)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("inspect restored workspace: %w", err)
	}
	if err := os.Rename(absSafety, absData); err != nil {
		if failedPath != "" {
			_ = os.Rename(failedPath, absData)
		}
		return wrapWorkspaceRenameError("restore previous workspace from safety backup", err)
	}
	if failedPath != "" {
		_ = os.RemoveAll(failedPath)
	}
	if err := rotateWorkspaceEpochIfPresent(filepath.Join(absData, "todos.db")); err != nil {
		return fmt.Errorf("rotate sync epoch on rollback: %w", err)
	}
	return nil
}

func preserveMachineLocalFiles(absData, extractDir string) error {
	srcDevices := filepath.Join(absData, "devices.db")
	dstDevices := filepath.Join(extractDir, "devices.db")
	if isSQLiteFile(srcDevices) {
		if err := SnapshotSQLite(srcDevices, dstDevices); err != nil {
			return err
		}
	} else if _, err := copyLocalFileIfRegular(srcDevices, dstDevices); err != nil {
		return err
	}
	for _, name := range []string{ConfigFilename, PassphraseFilename, RemoteSecretsFilename} {
		if _, err := copyLocalFileIfRegular(filepath.Join(absData, name), filepath.Join(extractDir, name)); err != nil {
			return err
		}
	}
	return nil
}

func copyLocalFileIfRegular(srcPath, dstPath string) (bool, error) {
	info, err := os.Lstat(srcPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return false, nil
		}
		return false, err
	}
	if !info.Mode().IsRegular() {
		return false, nil
	}
	src, err := os.Open(srcPath)
	if err != nil {
		return false, err
	}
	defer src.Close()
	dst, err := os.OpenFile(dstPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return false, err
	}
	_, copyErr := io.Copy(dst, src)
	closeErr := dst.Close()
	if copyErr != nil {
		return false, copyErr
	}
	if closeErr != nil {
		return false, closeErr
	}
	if runtime.GOOS != "windows" {
		_ = os.Chmod(dstPath, 0o600)
	}
	return true, nil
}

func swapWorkspaceDir(absData, extractDir string, now time.Time) (string, error) {
	var safetyPath string
	if _, err := os.Stat(absData); err == nil {
		safetyPath = uniqueSafetyPath(absData, now)
		if err := os.Rename(absData, safetyPath); err != nil {
			return "", wrapWorkspaceRenameError("move current workspace to safety backup", err)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return "", fmt.Errorf("inspect current workspace: %w", err)
	}
	if err := os.Rename(extractDir, absData); err != nil {
		if safetyPath != "" {
			_ = os.Rename(safetyPath, absData)
		}
		return "", wrapWorkspaceRenameError("activate restored workspace", err)
	}
	return safetyPath, nil
}

func wrapWorkspaceRenameError(op string, err error) error {
	return wrapWorkspaceRenameErrorForOS(runtime.GOOS, op, err)
}

func wrapWorkspaceRenameErrorForOS(goos, op string, err error) error {
	if isWindowsLockError(goos, err) {
		return fmt.Errorf("%s: %w (stop the running tona-app server and tona-agent before restoring from the command line)", op, err)
	}
	return fmt.Errorf("%s: %w", op, err)
}

func isWindowsLockError(goos string, err error) bool {
	if goos != "windows" {
		return false
	}
	if errors.Is(err, os.ErrPermission) {
		return true
	}
	var errno syscall.Errno
	if errors.As(err, &errno) {
		// Win32 System Error Codes: ERROR_ACCESS_DENIED (5), ERROR_SHARING_VIOLATION (32), ERROR_LOCK_VIOLATION (33).
		return errno == 5 || errno == 32 || errno == 33
	}
	return false
}

func uniqueSafetyPath(absData string, now time.Time) string {
	base := fmt.Sprintf("%s.pre-restore-%s", absData, now.Format("20060102-150405"))
	if _, err := os.Stat(base); errors.Is(err, os.ErrNotExist) {
		return base
	}
	for i := 1; i < 1000; i++ {
		cand := fmt.Sprintf("%s-%d", base, i)
		if _, err := os.Stat(cand); errors.Is(err, os.ErrNotExist) {
			return cand
		}
	}
	return fmt.Sprintf("%s-%d", base, now.UnixNano())
}

func verifyAndExtract(archivePath, passphrase, extractDir, workDir string) (*VerifyResult, error) {
	encrypted, err := IsEncryptedFile(archivePath)
	if err != nil {
		return nil, fmt.Errorf("open backup archive: %w", err)
	}
	zipPath := archivePath
	if encrypted {
		zipPath = filepath.Join(workDir, "decrypted.zip")
		if err := decryptFileToZip(archivePath, zipPath, passphrase); err != nil {
			return nil, err
		}
	}
	zr, err := zip.OpenReader(zipPath)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrCorruptArchive, err)
	}
	defer zr.Close()
	if len(zr.File) > MaxArchiveEntries {
		return nil, fmt.Errorf("%w: too many archive entries (%d)", ErrZipBomb, len(zr.File))
	}
	manifest, expected, err := readAndValidateManifest(zr.File)
	if err != nil {
		return nil, err
	}
	res, err := extractVerifiedEntries(zr.File, expected, extractDir)
	if err != nil {
		return nil, err
	}
	res.Encrypted = encrypted
	res.FormatVersion = manifest.Version
	res.CreatedAt = manifest.CreatedAt
	res.AppVersion = manifest.AppVersion
	return res, nil
}

func findManifestFile(files []*zip.File) (*zip.File, error) {
	var manifestFile *zip.File
	for _, f := range files {
		if f.Name == ManifestName {
			if manifestFile != nil {
				return nil, fmt.Errorf("%w: duplicate manifest.json", ErrCorruptArchive)
			}
			manifestFile = f
		}
	}
	if manifestFile == nil {
		return nil, fmt.Errorf("%w: missing manifest.json", ErrCorruptArchive)
	}
	return manifestFile, nil
}

func isForbiddenArchiveEntry(name string) bool {
	lower := strings.ToLower(name)
	base := path.Base(lower)
	if lower == ConfigFilename || base == ConfigFilename ||
		lower == PassphraseFilename || base == PassphraseFilename ||
		lower == RemoteSecretsFilename || base == RemoteSecretsFilename {
		return true
	}
	// Reject paired device token databases so an archive cannot inject or revive device credentials (#710).
	if base == "devices.db" || strings.HasPrefix(base, "devices.db-") {
		return true
	}
	for _, suffix := range []string{"-wal", "-shm", "-journal"} {
		if strings.HasSuffix(lower, suffix) {
			return true
		}
	}
	return false
}

func indexManifestEntries(entries []ManifestEntry) (map[string]ManifestEntry, error) {
	expected := make(map[string]ManifestEntry, len(entries))
	seenLower := make(map[string]string, len(entries))
	for _, entry := range entries {
		if err := validateZipPath(entry.Path); err != nil {
			return nil, err
		}
		if strings.EqualFold(entry.Path, ManifestName) || entry.Size < 0 || len(entry.SHA256) != 64 {
			return nil, fmt.Errorf("%w: invalid manifest entry %q", ErrCorruptArchive, entry.Path)
		}
		if isForbiddenArchiveEntry(entry.Path) {
			return nil, fmt.Errorf("%w: forbidden archive entry %q", ErrCorruptArchive, entry.Path)
		}
		if _, dup := expected[entry.Path]; dup {
			return nil, fmt.Errorf("%w: duplicate manifest entry %q", ErrCorruptArchive, entry.Path)
		}
		folded := strings.ToLower(notes.NormalizeNFC(entry.Path))
		if prev, clash := seenLower[folded]; clash {
			return nil, fmt.Errorf("%w: case-colliding manifest entries %q and %q", ErrCorruptArchive, prev, entry.Path)
		}
		seenLower[folded] = entry.Path
		expected[entry.Path] = entry
	}
	return expected, nil
}

func readAndValidateManifest(files []*zip.File) (*Manifest, map[string]ManifestEntry, error) {
	manifestFile, err := findManifestFile(files)
	if err != nil {
		return nil, nil, err
	}
	rc, err := manifestFile.Open()
	if err != nil {
		return nil, nil, fmt.Errorf("%w: open manifest: %v", ErrCorruptArchive, err)
	}
	raw, err := io.ReadAll(io.LimitReader(rc, MaxManifestBytes+1))
	_ = rc.Close()
	if err != nil {
		return nil, nil, fmt.Errorf("%w: read manifest: %v", ErrCorruptArchive, err)
	}
	if int64(len(raw)) > MaxManifestBytes {
		return nil, nil, fmt.Errorf("%w: manifest.json too large", ErrZipBomb)
	}
	var m Manifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, nil, fmt.Errorf("%w: parse manifest: %v", ErrCorruptArchive, err)
	}
	if m.Version != FormatVersion || strings.TrimSpace(m.CreatedAt) == "" {
		return nil, nil, fmt.Errorf("%w: unsupported manifest version %d", ErrCorruptArchive, m.Version)
	}
	expected, err := indexManifestEntries(m.Files)
	if err != nil {
		return nil, nil, err
	}
	return &m, expected, nil
}

type extractState struct {
	expected   map[string]ManifestEntry
	seen       map[string]bool
	extractDir string
	totalBytes int64
	dbPaths    []string
}

func (st *extractState) handleFile(f *zip.File) error {
	if f.Mode()&os.ModeSymlink != 0 {
		return fmt.Errorf("%w: symlink %q is not allowed", ErrZipSlip, f.Name)
	}
	if f.FileInfo().IsDir() {
		trimmed := strings.TrimSuffix(f.Name, "/")
		if trimmed != "" {
			return validateZipPath(trimmed)
		}
		return nil
	}
	if err := validateZipPath(f.Name); err != nil {
		return err
	}
	if isForbiddenArchiveEntry(f.Name) {
		return fmt.Errorf("%w: forbidden archive entry %q", ErrCorruptArchive, f.Name)
	}
	if f.Name == ManifestName {
		return nil
	}
	entry, ok := st.expected[f.Name]
	if !ok {
		return fmt.Errorf("%w: unexpected file %q not in manifest", ErrCorruptArchive, f.Name)
	}
	if st.seen[f.Name] {
		return fmt.Errorf("%w: duplicate zip entry %q", ErrCorruptArchive, f.Name)
	}
	st.seen[f.Name] = true
	dstPath := filepath.Join(st.extractDir, filepath.FromSlash(f.Name))
	written, err := extractAndVerifyFile(f, entry, dstPath, &st.totalBytes)
	if err != nil {
		return err
	}
	if written > 0 && isSQLiteFile(dstPath) {
		st.dbPaths = append(st.dbPaths, dstPath)
	}
	return nil
}

func extractVerifiedEntries(files []*zip.File, expected map[string]ManifestEntry, extractDir string) (*VerifyResult, error) {
	st := &extractState{
		expected:   expected,
		seen:       make(map[string]bool, len(expected)),
		extractDir: extractDir,
	}
	for _, f := range files {
		if err := st.handleFile(f); err != nil {
			return nil, err
		}
	}
	if len(st.seen) != len(expected) {
		return nil, fmt.Errorf("%w: archive is missing %d manifest files", ErrCorruptArchive, len(expected)-len(st.seen))
	}
	for _, dbPath := range st.dbPaths {
		if err := CheckSQLiteIntegrity(dbPath); err != nil {
			return nil, err
		}
	}
	return &VerifyResult{
		Valid:      true,
		FileCount:  len(expected),
		TotalBytes: st.totalBytes,
		DBCount:    len(st.dbPaths),
		DBChecksOK: true,
	}, nil
}

func extractAndVerifyFile(f *zip.File, entry ManifestEntry, dstPath string, totalBytes *int64) (int64, error) {
	if err := os.MkdirAll(filepath.Dir(dstPath), 0o700); err != nil {
		return 0, fmt.Errorf("create parent dir: %w", err)
	}
	rc, err := f.Open()
	if err != nil {
		return 0, fmt.Errorf("%w: open %s: %v", ErrCorruptArchive, f.Name, err)
	}
	defer rc.Close()
	out, err := os.OpenFile(dstPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return 0, fmt.Errorf("create extracted file: %w", err)
	}
	remaining := MaxUncompressedBytes - *totalBytes
	if remaining < 0 {
		_ = out.Close()
		return 0, ErrZipBomb
	}
	h := sha256.New()
	n, copyErr := io.Copy(io.MultiWriter(out, h), io.LimitReader(rc, remaining+1))
	closeErr := out.Close()
	if copyErr != nil {
		return 0, fmt.Errorf("%w: extract %s: %v", ErrCorruptArchive, f.Name, copyErr)
	}
	if closeErr != nil {
		return 0, closeErr
	}
	if n > remaining {
		return 0, ErrZipBomb
	}
	*totalBytes += n
	if n != entry.Size || !strings.EqualFold(hex.EncodeToString(h.Sum(nil)), entry.SHA256) {
		return 0, fmt.Errorf("%w: checksum mismatch for %q", ErrCorruptArchive, f.Name)
	}
	if runtime.GOOS != "windows" {
		_ = os.Chmod(dstPath, 0o600)
	}
	return n, nil
}

func validateZipPath(name string) error {
	if name == "" || strings.HasPrefix(name, "/") || strings.Contains(name, "\\") {
		return fmt.Errorf("%w: %q", ErrZipSlip, name)
	}
	if len(name) >= 2 && name[1] == ':' {
		return fmt.Errorf("%w: %q", ErrZipSlip, name)
	}
	for i := 0; i < len(name); i++ {
		if name[i] < 0x20 || name[i] == 0x7f {
			return fmt.Errorf("%w: control character in %q", ErrZipSlip, name)
		}
	}
	for _, seg := range strings.Split(name, "/") {
		if seg == "" || seg == "." || seg == ".." {
			return fmt.Errorf("%w: %q", ErrZipSlip, name)
		}
	}
	return nil
}
