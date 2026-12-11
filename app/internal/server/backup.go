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
)

// maxBackupUploadBytes caps multipart backup archive uploads at 256 MiB.
const maxBackupUploadBytes int64 = 256 << 20

var (
	errRestoreBusy      = errors.New("wait for active chats or streams to finish before restoring a backup")
	errAgentPauseFailed = errors.New("could not pause tona-agent before restore")
)

func (s *api) backupRoutes(mux *http.ServeMux) {
	mux.HandleFunc("GET /api/backup/config", s.sessions.require(s.backupGetConfig))
	mux.HandleFunc("PATCH /api/backup/config", s.sessions.require(s.backupUpdateConfig))
	mux.HandleFunc("PUT /api/backup/config", s.sessions.require(s.backupUpdateConfig))
	mux.HandleFunc("POST /api/backup/create", s.sessions.require(s.backupCreate))
	mux.HandleFunc("POST /api/backup/run", s.sessions.require(s.backupRun))
	mux.HandleFunc("GET /api/backup/archives", s.sessions.require(s.backupListArchives))
	mux.HandleFunc("POST /api/backup/remote/test", s.sessions.require(s.backupRemoteTest))
	mux.HandleFunc("POST /api/backup/remote/verify", s.sessions.require(s.backupRemoteVerify))
	mux.HandleFunc("POST /api/backup/remote/restore", s.requireForRestore(s.backupRemoteRestore))
	mux.HandleFunc("POST /api/backup/verify", s.sessions.require(s.backupVerify))
	mux.HandleFunc("POST /api/backup/restore", s.requireForRestore(s.backupRestore))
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
			r = withDeviceID(r, devID)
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
	list := []backup.ArchiveInfo{}
	if !cfg.IsRemote() {
		if local, lErr := backup.ListBackups(cfg.TargetDir); lErr == nil && local != nil {
			list = local
		}
	}
	return backupConfigResponse{
		Config:        cfg,
		HasPassphrase: store.HasPassphrase(),
		RemoteSecrets: store.SecretFlags(),
		Backups:       list,
	}, nil
}

func (s *api) backupGetConfig(w http.ResponseWriter, _ *http.Request) {
	if !s.requireBackup(w) {
		return
	}
	resp, err := s.buildBackupConfigResponse()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "backup_error", "Could not read backup configuration.")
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
		writeError(w, http.StatusInternalServerError, "backup_error", "Could not read backup configuration.")
		return
	}
	sec, err := store.LoadSecrets()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "backup_error", "Could not read remote backup credentials.")
		return
	}
	applyBackupPatch(&cfg, patch)
	applyRemoteSecretsPatch(&sec, patch)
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
		writeError(w, http.StatusInternalServerError, "backup_error", "Could not save remote backup credentials.")
		return
	}
	if err := store.Save(cfg); err != nil {
		writeError(w, http.StatusInternalServerError, "backup_error", "Could not save backup configuration.")
		return
	}
	resp, err := s.buildBackupConfigResponse()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "backup_error", "Could not reload backup configuration.")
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
	rc := http.NewResponseController(w)
	_ = rc.SetReadDeadline(time.Now().Add(2 * time.Minute))
	defer func() { _ = rc.SetReadDeadline(time.Time{}) }()
	r.Body = http.MaxBytesReader(w, r.Body, maxBackupUploadBytes)
	if err := r.ParseMultipartForm(8 << 20); err != nil {
		var tooBig *http.MaxBytesError
		if errors.As(err, &tooBig) {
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

func writeBackupError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, errRestoreBusy):
		writeError(w, http.StatusConflict, "restore_busy", err.Error())
	case errors.Is(err, errAgentPauseFailed):
		writeError(w, http.StatusConflict, "agent_busy", "Could not pause tona-agent before restore. Wait for active scheduled jobs to finish and try again.")
	case errors.Is(err, backup.ErrPassphraseRequired):
		writeError(w, http.StatusBadRequest, "passphrase_required", err.Error())
	case errors.Is(err, backup.ErrBadPassphrase):
		writeError(w, http.StatusBadRequest, "bad_passphrase", err.Error())
	case errors.Is(err, backup.ErrRecursiveTarget):
		writeError(w, http.StatusBadRequest, "recursive_target", err.Error())
	case errors.Is(err, backup.ErrRemoteEncryptionRequired):
		writeError(w, http.StatusBadRequest, "remote_encryption_required", err.Error())
	case errors.Is(err, backup.ErrInsecureScheme):
		writeError(w, http.StatusBadRequest, "insecure_scheme", err.Error())
	case errors.Is(err, backup.ErrInvalidRemoteFilename):
		writeError(w, http.StatusBadRequest, "invalid_filename", err.Error())
	case errors.Is(err, backup.ErrHostKeyUnknown):
		writeError(w, http.StatusBadRequest, "host_key_unknown", err.Error())
	case errors.Is(err, backup.ErrHostKeyMismatch):
		writeError(w, http.StatusBadRequest, "host_key_mismatch", err.Error())
	case errors.Is(err, backup.ErrRemoteAuth):
		writeError(w, http.StatusBadRequest, "remote_auth", err.Error())
	case errors.Is(err, backup.ErrRemoteNotFound):
		writeError(w, http.StatusNotFound, "not_found", err.Error())
	case errors.Is(err, backup.ErrInvalidConfig):
		writeError(w, http.StatusBadRequest, "invalid_config", err.Error())
	case errors.Is(err, backup.ErrZipSlip), errors.Is(err, backup.ErrZipBomb), errors.Is(err, backup.ErrCorruptArchive):
		writeError(w, http.StatusBadRequest, "invalid_backup", err.Error())
	default:
		log.Printf("backup: %v", err)
		writeError(w, http.StatusInternalServerError, "backup_error", "Backup operation failed. Check the tona-app log for details.")
	}
}
