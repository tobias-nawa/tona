// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agentd"
	"github.com/tobias-nawa/tona/app/internal/backup"
	"github.com/tobias-nawa/tona/app/internal/httpx"
)

type backupConfigPatch struct {
	Enabled            *bool                `json:"enabled"`
	Schedule           *string              `json:"schedule"`
	Hour               *int                 `json:"hour"`
	TargetType         *string              `json:"target_type"`
	TargetDir          *string              `json:"target_dir"`
	S3                 *backup.S3Config     `json:"s3"`
	WebDAV             *backup.WebDAVConfig `json:"webdav"`
	SFTP               *backup.SFTPConfig   `json:"sftp"`
	S3SecretKey        *string              `json:"s3_secret_key"`
	WebDAVPassword     *string              `json:"webdav_password"`
	SFTPPassword       *string              `json:"sftp_password"`
	SFTPPrivateKey     *string              `json:"sftp_private_key"`
	SFTPKeyPassphrase  *string              `json:"sftp_key_passphrase"`
	ClearRemoteSecrets bool                 `json:"clear_remote_secrets"`
	KeepCount          *int                 `json:"keep_count"`
	EncryptEnabled     *bool                `json:"encrypt_enabled"`
	Passphrase         *string              `json:"passphrase"`
	ClearPassphrase    bool                 `json:"clear_passphrase"`
}

func applyBackupPatch(cfg *backup.Config, patch backupConfigPatch) {
	if patch.Schedule != nil {
		cfg.Schedule = strings.ToLower(strings.TrimSpace(*patch.Schedule))
		if patch.Enabled == nil {
			cfg.Enabled = cfg.Schedule != backup.ScheduleOff
		}
	}
	if patch.Enabled != nil {
		cfg.Enabled = *patch.Enabled
	}
	if cfg.Schedule == backup.ScheduleOff {
		cfg.Enabled = false
	}
	if patch.Hour != nil {
		cfg.Hour = *patch.Hour
	}
	if patch.TargetType != nil {
		cfg.TargetType = strings.ToLower(strings.TrimSpace(*patch.TargetType))
	}
	if patch.TargetDir != nil {
		cfg.TargetDir = strings.TrimSpace(*patch.TargetDir)
	}
	applyRemoteConfigPatch(cfg, patch)
	if patch.KeepCount != nil {
		cfg.KeepCount = *patch.KeepCount
	}
	if patch.EncryptEnabled != nil {
		cfg.EncryptEnabled = *patch.EncryptEnabled
	} else if cfg.IsRemote() {
		cfg.EncryptEnabled = true
	}
}

func updateBackupPassphrase(store *backup.ConfigStore, cfg backup.Config, patch backupConfigPatch) (int, string, string) {
	hasNew := patch.Passphrase != nil && *patch.Passphrase != ""
	willHave := hasNew || (!patch.ClearPassphrase && store.HasPassphrase())
	if cfg.EncryptEnabled && !willHave {
		return http.StatusBadRequest, "passphrase_required", "Enter a passphrase to enable backup encryption."
	}
	if hasNew {
		if err := store.SetPassphrase(*patch.Passphrase); err != nil {
			return http.StatusInternalServerError, "backup_error", "Could not save the backup passphrase."
		}
		return 0, "", ""
	}
	if patch.ClearPassphrase {
		if err := store.SetPassphrase(""); err != nil {
			return http.StatusInternalServerError, "backup_error", "Could not clear the saved passphrase."
		}
	}
	return 0, "", ""
}

func applyRemoteConfigPatch(cfg *backup.Config, patch backupConfigPatch) {
	if patch.S3 != nil {
		cfg.S3 = backup.S3Config{
			Endpoint:          strings.TrimSpace(patch.S3.Endpoint),
			Bucket:            strings.TrimSpace(patch.S3.Bucket),
			Region:            strings.TrimSpace(patch.S3.Region),
			Prefix:            strings.TrimSpace(patch.S3.Prefix),
			AccessKey:         strings.TrimSpace(patch.S3.AccessKey),
			PathStyle:         patch.S3.PathStyle,
			AllowInsecureHTTP: patch.S3.AllowInsecureHTTP,
		}
	}
	if patch.WebDAV != nil {
		cfg.WebDAV = backup.WebDAVConfig{
			URL:               strings.TrimSpace(patch.WebDAV.URL),
			Prefix:            strings.TrimSpace(patch.WebDAV.Prefix),
			Username:          strings.TrimSpace(patch.WebDAV.Username),
			AuthMode:          strings.ToLower(strings.TrimSpace(patch.WebDAV.AuthMode)),
			AllowInsecureHTTP: patch.WebDAV.AllowInsecureHTTP,
		}
	}
	if patch.SFTP != nil {
		cfg.SFTP = backup.SFTPConfig{
			Host:               strings.TrimSpace(patch.SFTP.Host),
			Port:               patch.SFTP.Port,
			Username:           strings.TrimSpace(patch.SFTP.Username),
			RemotePath:         strings.TrimSpace(patch.SFTP.RemotePath),
			AuthMode:           strings.ToLower(strings.TrimSpace(patch.SFTP.AuthMode)),
			HostKeyFingerprint: strings.TrimSpace(patch.SFTP.HostKeyFingerprint),
		}
	}
}

func applyBackupAndSecretsPatch(cfg *backup.Config, sec *backup.RemoteSecrets, patch backupConfigPatch) {
	prev := *cfg
	applyBackupPatch(cfg, patch)
	clearSecretsOnDestinationChange(prev, *cfg, sec)
	applyRemoteSecretsPatch(sec, patch)
}

// clearSecretsOnDestinationChange drops persisted remote credentials whenever a
// target's server identity or transport security weakens, so stored write-only
// secrets cannot be redirected to a different host or downgraded endpoint.
func clearSecretsOnDestinationChange(prev, next backup.Config, sec *backup.RemoteSecrets) {
	if webdavDestinationChanged(prev.WebDAV, next.WebDAV) {
		sec.WebDAVPassword = ""
	}
	if sftpDestinationChanged(prev.SFTP, next.SFTP) {
		sec.SFTPPassword = ""
		sec.SFTPPrivateKey = ""
		sec.SFTPKeyPassphrase = ""
	}
	if s3DestinationChanged(prev.S3, next.S3) {
		sec.S3SecretKey = ""
	}
}

type remoteURLOrigin struct {
	scheme string
	host   string
	port   string
}

func parseRemoteURLOrigin(raw string) (remoteURLOrigin, bool) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return remoteURLOrigin{}, false
	}
	u, err := url.Parse(trimmed)
	if err != nil || u.Scheme == "" || u.Hostname() == "" || u.User != nil {
		return remoteURLOrigin{}, false
	}
	scheme := strings.ToLower(u.Scheme)
	port := u.Port()
	if port == "" {
		switch scheme {
		case "http":
			port = "80"
		case "https":
			port = "443"
		}
	}
	return remoteURLOrigin{
		scheme: scheme,
		host:   strings.ToLower(u.Hostname()),
		port:   port,
	}, true
}

func remoteURLOriginChanged(prevRaw, nextRaw string) bool {
	prevTrim := strings.TrimSpace(prevRaw)
	nextTrim := strings.TrimSpace(nextRaw)
	if prevTrim == "" && nextTrim == "" {
		return false
	}
	prevOrigin, prevOK := parseRemoteURLOrigin(prevTrim)
	nextOrigin, nextOK := parseRemoteURLOrigin(nextTrim)
	if !prevOK || !nextOK {
		return prevTrim != nextTrim
	}
	return prevOrigin != nextOrigin
}

func effectiveWebDAVAuthMode(mode string) string {
	m := strings.ToLower(strings.TrimSpace(mode))
	if m == "" {
		return backup.WebDAVAuthBasic
	}
	return m
}

func webdavDestinationChanged(prev, next backup.WebDAVConfig) bool {
	if remoteURLOriginChanged(prev.URL, next.URL) {
		return true
	}
	if !prev.AllowInsecureHTTP && next.AllowInsecureHTTP {
		return true
	}
	return effectiveWebDAVAuthMode(prev.AuthMode) != effectiveWebDAVAuthMode(next.AuthMode)
}

func effectiveSFTPPort(port int) int {
	if port == 0 {
		return backup.DefaultSFTPPort
	}
	return port
}

func sftpDestinationChanged(prev, next backup.SFTPConfig) bool {
	if strings.ToLower(strings.TrimSpace(prev.Host)) != strings.ToLower(strings.TrimSpace(next.Host)) {
		return true
	}
	if effectiveSFTPPort(prev.Port) != effectiveSFTPPort(next.Port) {
		return true
	}
	prevFP := strings.TrimSpace(prev.HostKeyFingerprint)
	nextFP := strings.TrimSpace(next.HostKeyFingerprint)
	return prevFP != "" && prevFP != nextFP
}

func s3DestinationChanged(prev, next backup.S3Config) bool {
	if remoteURLOriginChanged(prev.Endpoint, next.Endpoint) {
		return true
	}
	if strings.TrimSpace(prev.AccessKey) != strings.TrimSpace(next.AccessKey) {
		return true
	}
	return !prev.AllowInsecureHTTP && next.AllowInsecureHTTP
}

func applyRemoteSecretsPatch(sec *backup.RemoteSecrets, patch backupConfigPatch) {
	if patch.ClearRemoteSecrets {
		*sec = backup.RemoteSecrets{}
	}
	if patch.S3SecretKey != nil && *patch.S3SecretKey != "" {
		sec.S3SecretKey = *patch.S3SecretKey
	}
	if patch.WebDAVPassword != nil && *patch.WebDAVPassword != "" {
		sec.WebDAVPassword = *patch.WebDAVPassword
	}
	if patch.SFTPPassword != nil && *patch.SFTPPassword != "" {
		sec.SFTPPassword = *patch.SFTPPassword
	}
	if patch.SFTPPrivateKey != nil && *patch.SFTPPrivateKey != "" {
		sec.SFTPPrivateKey = *patch.SFTPPrivateKey
	}
	if patch.SFTPKeyPassphrase != nil {
		sec.SFTPKeyPassphrase = *patch.SFTPKeyPassphrase
	}
}

func (s *api) backupRun(w http.ResponseWriter, r *http.Request) {
	if !s.requireBackup(w) {
		return
	}
	var body struct {
		Passphrase string `json:"passphrase"`
	}
	if !httpx.ReadOptionalJSON(w, r, &body, 1<<20) {
		return
	}
	s.backupCreateToFolder(w, r, body.Passphrase)
}

func (s *api) backupListArchives(w http.ResponseWriter, r *http.Request) {
	if !s.requireBackup(w) {
		return
	}
	cfg, err := s.cfg.Backup.Store().Load()
	if err != nil {
		writeBackupError(w, err)
		return
	}
	list, err := s.cfg.Backup.ListActiveBackups(r.Context())
	if err != nil {
		writeBackupError(w, err)
		return
	}
	if list == nil {
		list = []backup.ArchiveInfo{}
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"target_type": cfg.EffectiveTargetType(),
		"archives":    list,
	})
}

func (s *api) backupRemoteTest(w http.ResponseWriter, r *http.Request) {
	if !s.requireBackup(w) {
		return
	}
	var patch backupConfigPatch
	if !httpx.ReadOptionalJSON(w, r, &patch, 2<<20) {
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
	if !cfg.IsRemote() {
		writeError(w, http.StatusBadRequest, "invalid_config", "Select S3, WebDAV, or SFTP to test a remote connection.")
		return
	}
	res, err := backup.TestRemoteConnection(r.Context(), cfg, sec)
	if err != nil {
		if errors.Is(err, backup.ErrHostKeyMismatch) {
			writeJSON(w, http.StatusBadRequest, map[string]any{
				"error":                "host_key_mismatch",
				"message":              err.Error(),
				"host_key_fingerprint": res.HostKeyFingerprint,
				"host_key_type":        res.HostKeyType,
			})
			return
		}
		writeBackupError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

type remoteArchiveRequest struct {
	Filename   string `json:"filename"`
	Passphrase string `json:"passphrase"`
	Confirm    bool   `json:"confirm"`
}

func (s *api) backupRemoteVerify(w http.ResponseWriter, r *http.Request) {
	if !s.requireBackup(w) {
		return
	}
	var body remoteArchiveRequest
	if !readJSON(w, r, &body) {
		return
	}
	filename := strings.TrimSpace(body.Filename)
	if err := backup.ValidateEncryptedRemoteFilename(filename); err != nil {
		writeBackupError(w, err)
		return
	}
	target, _, err := s.cfg.Backup.OpenActiveRemote()
	if err != nil {
		writeBackupError(w, err)
		return
	}
	tmpPath, cleanup, err := backup.DownloadRemoteToDir(r.Context(), target, filename, stageParentForDataDir(s.cfg.Backup.DataDir()))
	if err != nil {
		writeBackupError(w, err)
		return
	}
	defer cleanup()
	res, err := backup.Verify(tmpPath, body.Passphrase)
	if err != nil {
		writeBackupError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, res)
}

func (s *api) backupRemoteRestore(w http.ResponseWriter, r *http.Request) {
	s.storeMu.RLock()
	sched := s.cfg.Backup
	s.storeMu.RUnlock()
	if sched == nil {
		writeError(w, http.StatusServiceUnavailable, "unavailable", "Workspace backups are not available.")
		return
	}
	var body remoteArchiveRequest
	if !readJSON(w, r, &body) {
		return
	}
	if !body.Confirm {
		writeError(w, http.StatusBadRequest, "confirmation_required", "Confirm restore before replacing the workspace.")
		return
	}
	filename := strings.TrimSpace(body.Filename)
	if err := backup.ValidateEncryptedRemoteFilename(filename); err != nil {
		writeBackupError(w, err)
		return
	}
	target, _, err := sched.OpenActiveRemote()
	if err != nil {
		writeBackupError(w, err)
		return
	}
	tmpPath, cleanup, err := backup.DownloadRemoteToDir(r.Context(), target, filename, stageParentForDataDir(sched.DataDir()))
	if err != nil {
		writeBackupError(w, err)
		return
	}
	defer cleanup()
	res, err := s.runRestoreLocked(tmpPath, body.Passphrase)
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
		"restart_recommended": !s.restoresLive(),
	})
}

const (
	defaultAgentPauseTimeout  = 15 * time.Second
	defaultAgentResumeTimeout = 15 * time.Second
)

func (s *api) pauseAgentForRestore() (bool, error) {
	if s.cfg.AgentDaemon == nil {
		return false, nil
	}
	timeout := s.agentPauseTimeout
	if timeout <= 0 {
		timeout = defaultAgentPauseTimeout
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	if err := s.cfg.AgentDaemon.PauseStores(ctx); err != nil {
		if errors.Is(err, agentd.ErrDaemonUnavailable) {
			return false, nil
		}
		// Best-effort resume so tona-agent cannot stay paused if pause succeeded right at timeout.
		s.resumeAgentAfterRestore()
		return false, fmt.Errorf("%w: %w", errAgentPauseFailed, err)
	}
	return true, nil
}

func (s *api) resumeAgentAfterRestore() {
	if s.cfg.AgentDaemon == nil {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), defaultAgentResumeTimeout)
	defer cancel()
	if err := s.cfg.AgentDaemon.ResumeStores(ctx); err != nil && !errors.Is(err, agentd.ErrDaemonUnavailable) {
		log.Printf("backup: could not resume tona-agent stores: %v", err)
	}
}
