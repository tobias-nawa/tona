// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/backup"
	"github.com/tobias-nawa/tona/app/internal/httpx"
)

// maxBackupUploadBytes caps multipart backup archive uploads at 256 MiB.
const maxBackupUploadBytes int64 = 256 << 20

var (
	errRestoreBusy      = errors.New("wait for active chats or streams to finish before restoring a backup")
	errAgentPauseFailed = errors.New("could not pause tona-agent before restore")
)

func (s *api) backupRoutes(r RouteRegistrar) {
	r.HandleDesktop("GET /api/backup/config", s.backupGetConfig)
	r.HandleDesktop("PATCH /api/backup/config", s.backupUpdateConfig)
	r.HandleDesktop("PUT /api/backup/config", s.backupUpdateConfig)
	r.HandleDesktop("POST /api/backup/create", s.backupCreate)
	r.HandleDesktop("POST /api/backup/run", s.backupRun)
	r.HandleDesktop("GET /api/backup/archives", s.backupListArchives)
	r.HandleDesktop("POST /api/backup/remote/test", s.backupRemoteTest)
	r.HandleDesktop("POST /api/backup/remote/verify", s.backupRemoteVerify)
	r.HandleRestore("POST /api/backup/remote/restore", s.backupRemoteRestore)
	r.HandleDesktop("POST /api/backup/verify", s.backupVerify)
	r.HandleRestore("POST /api/backup/restore", s.backupRestore)
}

func (s *api) requireForRestore(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		s.storeMu.RLock()
		devID, ok := s.sessions.authenticate(r)
		s.storeMu.RUnlock()
		if !ok {
			writeError(w, http.StatusUnauthorized, "signed_out", "Open the link that tona-app prints to sign in.")
			return
		}
		if devID != "" {
			writeError(w, http.StatusForbidden, "desktop_only", "This action is only available on the host desktop.")
			return
		}
		next(w, r)
	}
}

func stageParentForDataDir(dataDir string) string {
	if strings.TrimSpace(dataDir) == "" {
		return ""
	}
	abs, err := filepath.Abs(dataDir)
	if err != nil {
		return ""
	}
	return filepath.Dir(abs)
}

type backupConfigResponse struct {
	backup.Config
	HasPassphrase bool                     `json:"has_passphrase"`
	RemoteSecrets backup.RemoteSecretFlags `json:"remote_secrets"`
	Backups       []backup.ArchiveInfo     `json:"backups"`
}

func (s *api) requireBackup(w http.ResponseWriter) bool {
	if s.cfg.Backup == nil {
		writeError(w, http.StatusServiceUnavailable, "unavailable", "Workspace backups are not available.")
		return false
	}
	return true
}

func (s *api) buildBackupConfigResponse() (backupConfigResponse, error) {
	store := s.cfg.Backup.Store()
	cfg, err := store.Load()
	if err != nil {
		return backupConfigResponse{}, err
	}
	sec, err := store.LoadSecrets()
	if err != nil {
		return backupConfigResponse{}, err
	}
	list := []backup.ArchiveInfo{}
	if !cfg.IsRemote() {
		if local, lErr := backup.ListBackups(cfg.TargetDir); lErr == nil && local != nil {
			list = local
		}
	}
	return backupConfigResponse{
		Config:        cfg,
		HasPassphrase: store.HasPassphrase(),
		RemoteSecrets: sec.Flags(),
		Backups:       list,
	}, nil
}

func (s *api) backupGetConfig(w http.ResponseWriter, _ *http.Request) {
	if !s.requireBackup(w) {
		return
	}
	resp, err := s.buildBackupConfigResponse()
	if err != nil {
		writeBackupError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *api) backupUpdateConfig(w http.ResponseWriter, r *http.Request) {
	if !s.requireBackup(w) {
		return
	}
	var patch backupConfigPatch
	if !readJSON(w, r, &patch) {
		return
	}
	store := s.cfg.Backup.Store()
	cfg, err := store.Load()
	if err != nil {
		writeBackupError(w, err)
		return
	}
	sec, err := store.LoadSecrets()
	if err != nil {
		writeBackupError(w, err)
		return
	}
	applyBackupAndSecretsPatch(&cfg, &sec, patch)
	if err := backup.ValidateConfig(s.cfg.Backup.DataDir(), cfg); err != nil {
		writeBackupError(w, err)
		return
	}
	if cfg.IsRemote() {
		if _, err := backup.NewRemoteTarget(cfg, sec); err != nil {
			writeBackupError(w, err)
			return
		}
	}
	if status, code, msg := updateBackupPassphrase(store, cfg, patch); status != 0 {
		writeError(w, status, code, msg)
		return
	}
	if err := store.SaveSecrets(sec); err != nil {
		writeBackupError(w, err)
		return
	}
	if err := store.Save(cfg); err != nil {
		writeBackupError(w, err)
		return
	}
	resp, err := s.buildBackupConfigResponse()
	if err != nil {
		writeBackupError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *api) backupCreate(w http.ResponseWriter, r *http.Request) {
	if !s.requireBackup(w) {
		return
	}
	var body struct {
		Mode       string `json:"mode"`
		Passphrase string `json:"passphrase"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	mode := strings.ToLower(strings.TrimSpace(body.Mode))
	if mode == "" {
		mode = "download"
	}
	switch mode {
	case "folder", "remote":
		s.backupCreateToFolder(w, r, body.Passphrase)
	case "download":
		s.backupCreateDownload(w, body.Passphrase)
	default:
		writeError(w, http.StatusBadRequest, "bad_request", "Mode must be download, folder, or remote.")
	}
}

func (s *api) backupCreateToFolder(w http.ResponseWriter, r *http.Request, passphrase string) {
	res, err := s.cfg.Backup.RunNow(r.Context(), passphrase)
	if err != nil {
		writeBackupError(w, err)
		return
	}
	resp, _ := s.buildBackupConfigResponse()
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":         true,
		"filename":   res.Filename,
		"size":       res.Size,
		"encrypted":  res.Encrypted,
		"file_count": res.FileCount,
		"created_at": res.CreatedAt,
		"config":     resp,
	})
}

func (s *api) backupCreateDownload(w http.ResponseWriter, passphrase string) {
	tmpDir, err := backup.MakeStagingDir(stageParentForDataDir(s.cfg.Backup.DataDir()), ".tona-dl-backup-*")
	if err != nil {
		writeError(w, http.StatusInternalServerError, "backup_error", "Could not prepare backup download.")
		return
	}
	defer os.RemoveAll(tmpDir)
	res, err := backup.Create(backup.CreateOptions{
		DataDir:    s.cfg.Backup.DataDir(),
		OutPath:    tmpDir,
		Passphrase: passphrase,
		AppVersion: s.cfg.Version,
	})
	if err != nil {
		writeBackupError(w, err)
		return
	}
	f, err := os.Open(res.Path)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "backup_error", "Could not open backup archive.")
		return
	}
	defer f.Close()
	ctype := "application/zip"
	if res.Encrypted {
		ctype = "application/octet-stream"
	}
	w.Header().Set("Content-Type", ctype)
	w.Header().Set("Content-Disposition", fmt.Sprintf(`attachment; filename="%s"`, res.Filename))
	w.Header().Set("Content-Length", strconv.FormatInt(res.Size, 10))
	w.Header().Set("X-Backup-Filename", res.Filename)
	w.Header().Set("X-Backup-File-Count", strconv.Itoa(res.FileCount))
	w.WriteHeader(http.StatusOK)
	_, _ = io.Copy(w, f)
}

type backupArchiveInput struct {
	path       string
	passphrase string
	confirm    bool
	cleanup    func()
}

func (s *api) parseArchiveInput(w http.ResponseWriter, r *http.Request, sched *backup.Scheduler) (*backupArchiveInput, bool) {
	ct := r.Header.Get("Content-Type")
	if strings.HasPrefix(ct, "multipart/form-data") {
		return s.parseMultipartArchive(w, r, sched)
	}
	var body struct {
		Filename   string `json:"filename"`
		Passphrase string `json:"passphrase"`
		Confirm    bool   `json:"confirm"`
	}
	if !readJSON(w, r, &body) {
		return nil, false
	}
	name := strings.TrimSpace(body.Filename)
	if !backup.ArchiveNamePattern.MatchString(name) {
		writeError(w, http.StatusBadRequest, "bad_request", "Select a valid backup filename.")
		return nil, false
	}
	cfg, err := sched.Store().Load()
	if errors.Is(err, backup.ErrUnsupportedConfigVersion) {
		writeBackupError(w, err)
		return nil, false
	}
	if err != nil || strings.TrimSpace(cfg.TargetDir) == "" {
		writeError(w, http.StatusBadRequest, "bad_request", "Configure a local backup folder first.")
		return nil, false
	}
	if err := backup.ValidateTargetDir(sched.DataDir(), cfg.TargetDir, true); err != nil {
		writeBackupError(w, err)
		return nil, false
	}
	full := filepath.Join(cfg.TargetDir, name)
	if filepath.Dir(full) != filepath.Clean(cfg.TargetDir) {
		writeError(w, http.StatusBadRequest, "bad_request", "Invalid backup path.")
		return nil, false
	}
	info, err := os.Lstat(full)
	if err != nil || !info.Mode().IsRegular() {
		writeError(w, http.StatusNotFound, "not_found", "Backup file not found in the configured folder.")
		return nil, false
	}
	return &backupArchiveInput{
		path:       full,
		passphrase: body.Passphrase,
		confirm:    body.Confirm,
		cleanup:    func() {},
	}, true
}

func (s *api) parseMultipartArchive(w http.ResponseWriter, r *http.Request, sched *backup.Scheduler) (*backupArchiveInput, bool) {
	defer httpx.WithReadDeadline(w, 2*time.Minute)()
	r.Body = http.MaxBytesReader(w, r.Body, maxBackupUploadBytes)
	if err := r.ParseMultipartForm(8 << 20); err != nil {
		if httpx.IsBodyTooLarge(err) {
			writeError(w, http.StatusRequestEntityTooLarge, "too_large", "Backup file exceeds the 256 MiB upload limit.")
		} else {
			writeError(w, http.StatusBadRequest, "bad_request", "Invalid multipart backup upload.")
		}
		return nil, false
	}
	defer func() { _ = r.MultipartForm.RemoveAll() }()
	src, _, err := r.FormFile("file")
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_request", "Attach a backup file.")
		return nil, false
	}
	defer src.Close()
	stageParent := ""
	if sched != nil {
		stageParent = stageParentForDataDir(sched.DataDir())
	}
	tmpDir, err := backup.MakeStagingDir(stageParent, ".tona-up-backup-*")
	if err != nil {
		writeError(w, http.StatusInternalServerError, "backup_error", "Could not stage uploaded backup.")
		return nil, false
	}
	dstPath := filepath.Join(tmpDir, "upload.archive")
	dst, err := os.OpenFile(dstPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		_ = os.RemoveAll(tmpDir)
		writeError(w, http.StatusInternalServerError, "backup_error", "Could not write uploaded backup.")
		return nil, false
	}
	if _, err := io.Copy(dst, src); err != nil {
		_ = dst.Close()
		_ = os.RemoveAll(tmpDir)
		writeError(w, http.StatusBadRequest, "bad_request", "Could not read uploaded backup.")
		return nil, false
	}
	if err := dst.Close(); err != nil {
		_ = os.RemoveAll(tmpDir)
		writeError(w, http.StatusInternalServerError, "backup_error", "Could not finalize uploaded backup.")
		return nil, false
	}
	confirm := strings.EqualFold(strings.TrimSpace(r.FormValue("confirm")), "true")
	return &backupArchiveInput{
		path:       dstPath,
		passphrase: r.FormValue("passphrase"),
		confirm:    confirm,
		cleanup:    func() { _ = os.RemoveAll(tmpDir) },
	}, true
}

func (s *api) backupVerify(w http.ResponseWriter, r *http.Request) {
	if !s.requireBackup(w) {
		return
	}
	in, ok := s.parseArchiveInput(w, r, s.cfg.Backup)
	if !ok {
		return
	}
	defer in.cleanup()
	res, err := backup.Verify(in.path, in.passphrase)
	if err != nil {
		writeBackupError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *api) backupRestore(w http.ResponseWriter, r *http.Request) {
	s.storeMu.RLock()
	sched := s.cfg.Backup
	s.storeMu.RUnlock()
	if sched == nil {
		writeError(w, http.StatusServiceUnavailable, "unavailable", "Workspace backups are not available.")
		return
	}
	in, ok := s.parseArchiveInput(w, r, sched)
	if !ok {
		return
	}
	defer in.cleanup()
	if !in.confirm {
		writeError(w, http.StatusBadRequest, "confirmation_required", "Confirm restore before replacing the workspace.")
		return
	}
	res, err := s.runRestoreLocked(in.path, in.passphrase)
	if err != nil {
		writeBackupError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":                  true,
		"restored_files":      res.RestoredFiles,
		"safety_backup":       res.SafetyBackup,
		"created_at":          res.CreatedAt,
		"encrypted":           res.Encrypted,
		"restart_recommended": true,
	})
}

// runRestoreLocked takes an exclusive lock over all API requests, closes live workspace handles via WithClosedStores,
// swaps the workspace directory, and applies the reopened stores before unlocking so requests immediately serve restored data.
func (s *api) runRestoreLocked(archivePath, passphrase string) (*backup.RestoreResult, error) {
	if !s.beginRestore() {
		return nil, errRestoreBusy
	}
	defer s.endRestore()
	s.storeMu.Lock()
	defer s.storeMu.Unlock()
	if s.cfg.Backup == nil {
		return nil, fmt.Errorf("%w: workspace backups are not available", backup.ErrInvalidConfig)
	}
	dataDir := s.cfg.Backup.DataDir()
	withClosed := s.cfg.WithClosedStores
	pausedAgent, pauseErr := s.pauseAgentForRestore()
	if pauseErr != nil {
		return nil, pauseErr
	}
	if pausedAgent {
		defer s.resumeAgentAfterRestore()
	}
	var res *backup.RestoreResult
	if withClosed == nil {
		var err error
		res, err = backup.Restore(archivePath, dataDir, passphrase)
		if err == nil {
			s.settings.reload()
		}
		return res, err
	}
	apply, err := withClosed(func() (func() error, error) {
		var rErr error
		res, rErr = backup.Restore(archivePath, dataDir, passphrase)
		if rErr != nil {
			return nil, rErr
		}
		if res != nil && res.SafetyBackup != "" {
			safety := res.SafetyBackup
			return func() error { return backup.RollbackRestore(dataDir, safety) }, nil
		}
		return nil, nil
	})
	if apply != nil {
		apply(&s.cfg)
		s.sessions.setDevices(s.cfg.Devices)
		s.settings.reload()
	}
	return res, err
}

var backupErrMappings = []struct {
	target    error
	status    int
	code, msg string
}{
	{target: errRestoreBusy, status: http.StatusConflict, code: "restore_busy"},
	{target: errAgentPauseFailed, status: http.StatusConflict, code: "agent_busy", msg: "Could not pause tona-agent before restore. Wait for active scheduled jobs to finish and try again."},
	{target: backup.ErrUnsupportedConfigVersion, status: http.StatusConflict, code: "unsupported_config_version"},
	{target: backup.ErrPassphraseRequired, status: http.StatusBadRequest, code: "passphrase_required"},
	{target: backup.ErrBadPassphrase, status: http.StatusBadRequest, code: "bad_passphrase"},
	{target: backup.ErrRecursiveTarget, status: http.StatusBadRequest, code: "recursive_target"},
	{target: backup.ErrRemoteEncryptionRequired, status: http.StatusBadRequest, code: "remote_encryption_required"},
	{target: backup.ErrInsecureScheme, status: http.StatusBadRequest, code: "insecure_scheme"},
	{target: backup.ErrInvalidRemoteFilename, status: http.StatusBadRequest, code: "invalid_filename"},
	{target: backup.ErrHostKeyUnknown, status: http.StatusBadRequest, code: "host_key_unknown"},
	{target: backup.ErrHostKeyMismatch, status: http.StatusBadRequest, code: "host_key_mismatch"},
	{target: backup.ErrRemoteAuth, status: http.StatusBadRequest, code: "remote_auth"},
	{target: backup.ErrRemoteNotFound, status: http.StatusNotFound, code: "not_found"},
	{target: backup.ErrInvalidConfig, status: http.StatusBadRequest, code: "invalid_config"},
	{target: backup.ErrZipSlip, status: http.StatusBadRequest, code: "invalid_backup"},
	{target: backup.ErrBackupTooLarge, status: http.StatusBadRequest, code: "backup_too_large"},
	{target: backup.ErrPlaintextArchive, status: http.StatusBadRequest, code: "plaintext_archive"},
	{target: backup.ErrZipBomb, status: http.StatusBadRequest, code: "invalid_backup"},
	{target: backup.ErrCorruptArchive, status: http.StatusBadRequest, code: "invalid_backup"},
}

func writeBackupError(w http.ResponseWriter, err error) {
	for _, m := range backupErrMappings {
		if errors.Is(err, m.target) {
			msg := m.msg
			if msg == "" {
				msg = err.Error()
			}
			writeError(w, m.status, m.code, msg)
			return
		}
	}
	log.Printf("backup: %v", err)
	writeError(w, http.StatusInternalServerError, "backup_error", "Backup operation failed. Check the tona-app log for details.")
}
