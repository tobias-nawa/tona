// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"time"
)

func validateRemoteConfig(cfg Config) error {
	if !cfg.EncryptEnabled {
		return ErrRemoteEncryptionRequired
	}
	switch cfg.EffectiveTargetType() {
	case TargetS3:
		return ValidateS3Config(cfg.S3)
	case TargetWebDAV:
		return ValidateWebDAVConfig(cfg.WebDAV)
	case TargetSFTP:
		return ValidateSFTPConfig(cfg.SFTP)
	default:
		return fmt.Errorf("%w: target_type must be local, s3, webdav, or sftp", ErrInvalidConfig)
	}
}

func hasTargetConfigured(cfg Config) bool {
	switch cfg.EffectiveTargetType() {
	case TargetLocal:
		return strings.TrimSpace(cfg.TargetDir) != ""
	case TargetS3:
		return strings.TrimSpace(cfg.S3.Endpoint) != "" && strings.TrimSpace(cfg.S3.Bucket) != ""
	case TargetWebDAV:
		return strings.TrimSpace(cfg.WebDAV.URL) != ""
	case TargetSFTP:
		return strings.TrimSpace(cfg.SFTP.Host) != "" && strings.TrimSpace(cfg.SFTP.Username) != ""
	default:
		return false
	}
}

func (s *Scheduler) runRemoteLocked(ctx context.Context, cfg Config, now time.Time, overridePassphrase string) (*CreateResult, error) {
	if err := validateRemoteConfig(cfg); err != nil {
		s.recordError(now, err)
		return nil, err
	}
	passphrase := overridePassphrase
	if passphrase == "" {
		var err error
		passphrase, err = s.store.Passphrase()
		if err != nil {
			s.recordError(now, err)
			return nil, err
		}
	}
	if passphrase == "" {
		s.recordError(now, ErrPassphraseRequired)
		return nil, ErrPassphraseRequired
	}
	sec, err := s.store.LoadSecrets()
	if err != nil {
		s.recordError(now, err)
		return nil, err
	}
	target, err := NewRemoteTarget(cfg, sec)
	if err != nil {
		s.recordError(now, err)
		return nil, err
	}
	res, err := s.createAndUploadRemote(ctx, target, passphrase, now)
	if err != nil {
		s.recordError(now, err)
		return nil, err
	}
	_, pruneWarn, _ := PruneRemoteKeeping(ctx, target, cfg.KeepCount, res.Filename)
	res.Warnings = appendWarning(res.Warnings, pruneWarn)
	_ = s.store.UpdateStatusWarning(now.UTC().Format(time.RFC3339), "ok", "", res.Filename, warningSummary(res.Warnings))
	return res, nil
}

func (s *Scheduler) createAndUploadRemote(ctx context.Context, target RemoteTarget, passphrase string, now time.Time) (*CreateResult, error) {
	stageDir, err := MakeStagingDir(persistentSiblingDir(s.dataDir), ".tona-remote-up-*")
	if err != nil {
		return nil, fmt.Errorf("create remote staging directory: %w", err)
	}
	defer os.RemoveAll(stageDir)

	res, err := CreateVerified(CreateOptions{
		DataDir:    s.dataDir,
		OutPath:    stageDir,
		Passphrase: passphrase,
		AppVersion: s.appVersion,
		Now:        func() time.Time { return now },
	})
	if err != nil {
		return nil, err
	}
	f, err := os.Open(res.Path)
	if err != nil {
		return nil, fmt.Errorf("open staged remote archive: %w", err)
	}
	defer f.Close()
	if err := target.Upload(ctx, res.Filename, f, res.Size); err != nil {
		return nil, err
	}
	res.Path = ""
	return res, nil
}

// OpenActiveRemote constructs the active RemoteTarget from persisted config and secrets.
func (s *Scheduler) OpenActiveRemote() (RemoteTarget, Config, error) {
	cfg, err := s.store.Load()
	if err != nil {
		return nil, cfg, err
	}
	if !cfg.IsRemote() {
		return nil, cfg, fmt.Errorf("%w: active backup target is local", ErrInvalidConfig)
	}
	sec, err := s.store.LoadSecrets()
	if err != nil {
		return nil, cfg, err
	}
	target, err := NewRemoteTarget(cfg, sec)
	if err != nil {
		return nil, cfg, err
	}
	return target, cfg, nil
}

// ListActiveBackups returns backup archives from either the local folder or the configured remote target.
func (s *Scheduler) ListActiveBackups(ctx context.Context) ([]ArchiveInfo, error) {
	cfg, err := s.store.Load()
	if err != nil {
		return nil, err
	}
	if !cfg.IsRemote() {
		return ListBackups(cfg.TargetDir)
	}
	sec, err := s.store.LoadSecrets()
	if err != nil {
		return nil, err
	}
	target, err := NewRemoteTarget(cfg, sec)
	if err != nil {
		return nil, err
	}
	return target.List(ctx)
}

// TestRemoteConnection validates and tests a candidate remote configuration and secrets without mutating saved state.
func TestRemoteConnection(ctx context.Context, cfg Config, sec RemoteSecrets) (RemoteTestResult, error) {
	tt := cfg.EffectiveTargetType()
	res := RemoteTestResult{TargetType: tt}
	if tt == TargetSFTP && strings.TrimSpace(cfg.SFTP.HostKeyFingerprint) == "" {
		if err := ValidateSFTPConfig(cfg.SFTP); err != nil {
			return res, err
		}
		fp, keyType, err := ProbeSFTPHostKey(ctx, cfg.SFTP.Host, cfg.SFTP.Port)
		if err != nil {
			return res, err
		}
		res.HostKeyFingerprint = fp
		res.HostKeyType = keyType
		res.NeedsHostKeyTrust = true
		res.Message = "Verify and trust this SFTP host key fingerprint before connecting."
		return res, nil
	}
	target, err := NewRemoteTarget(cfg, sec)
	if err != nil {
		return res, err
	}
	if err := target.Test(ctx); err != nil {
		var hkErr *HostKeyError
		if errors.As(err, &hkErr) {
			res.HostKeyFingerprint = hkErr.Fingerprint
			res.HostKeyType = hkErr.KeyType
			res.NeedsHostKeyTrust = errors.Is(err, ErrHostKeyUnknown)
		}
		return res, err
	}
	res.OK = true
	res.Message = "Connection verified."
	return res, nil
}
