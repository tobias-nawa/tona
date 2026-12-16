// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"
)

const (
	defaultRemoteTimeout        = 2 * time.Minute
	remoteDialTimeout           = 30 * time.Second
	remoteTLSHandshakeTimeout   = 15 * time.Second
	remoteResponseHeaderTimeout = 60 * time.Second
	remoteIdleConnTimeout       = 90 * time.Second
	remoteAbortTimeout          = 15 * time.Second
	maxHTTPRedirects            = 5
)

// RemoteTarget abstracts remote backup storage backends (S3, WebDAV, SFTP).
type RemoteTarget interface {
	Test(ctx context.Context) error
	Upload(ctx context.Context, filename string, r io.Reader, size int64) error
	List(ctx context.Context) ([]ArchiveInfo, error)
	Download(ctx context.Context, filename string, w io.Writer, maxBytes int64) (int64, error)
	Delete(ctx context.Context, filename string) error
}

// ValidateRemoteFilename ensures filename strictly matches ArchiveNamePattern (no paths or traversal).
func ValidateRemoteFilename(filename string) error {
	if !ArchiveNamePattern.MatchString(filename) {
		return fmt.Errorf("%w: %q", ErrInvalidRemoteFilename, filename)
	}
	return nil
}

// ValidateEncryptedRemoteFilename ensures a remote upload is a valid .tona-backup archive name.
func ValidateEncryptedRemoteFilename(filename string) error {
	if err := ValidateRemoteFilename(filename); err != nil {
		return err
	}
	if !strings.HasSuffix(filename, ".tona-backup") {
		return ErrRemoteEncryptionRequired
	}
	return nil
}

// verifyEncryptedStream checks that r starts with the TONABKP1 magic header and returns a reader with the full stream.
func verifyEncryptedStream(r io.Reader) (io.Reader, error) {
	if rs, ok := r.(io.ReadSeeker); ok {
		pos, err := rs.Seek(0, io.SeekCurrent)
		if err == nil {
			var head [len(EnvelopeMagic)]byte
			n, readErr := io.ReadFull(rs, head[:])
			if _, seekErr := rs.Seek(pos, io.SeekStart); seekErr != nil {
				return nil, fmt.Errorf("rewind upload stream: %w", seekErr)
			}
			if readErr != nil && !errors.Is(readErr, io.EOF) && !errors.Is(readErr, io.ErrUnexpectedEOF) {
				return nil, fmt.Errorf("read archive header: %w", readErr)
			}
			if !IsEncryptedBytes(head[:n]) {
				return nil, ErrRemoteEncryptionRequired
			}
			return rs, nil
		}
	}
	var head [len(EnvelopeMagic)]byte
	n, err := io.ReadFull(r, head[:])
	if err != nil && !errors.Is(err, io.EOF) && !errors.Is(err, io.ErrUnexpectedEOF) {
		return nil, fmt.Errorf("read archive header: %w", err)
	}
	if !IsEncryptedBytes(head[:n]) {
		return nil, ErrRemoteEncryptionRequired
	}
	return io.MultiReader(bytes.NewReader(head[:n]), r), nil
}

// ValidateRemoteURL parses rawURL, enforces HTTPS unless allowInsecureHTTP is set, and rejects embedded credentials.
func ValidateRemoteURL(rawURL string, allowInsecureHTTP bool) (*url.URL, error) {
	trimmed := strings.TrimSpace(rawURL)
	if trimmed == "" {
		return nil, fmt.Errorf("%w: remote URL is required", ErrInvalidConfig)
	}
	u, err := url.Parse(trimmed)
	if err != nil || u.Host == "" {
		return nil, fmt.Errorf("%w: invalid remote URL %q", ErrInvalidConfig, trimmed)
	}
	scheme := strings.ToLower(u.Scheme)
	switch scheme {
	case "https":
	case "http":
		if !allowInsecureHTTP {
			return nil, ErrInsecureScheme
		}
	default:
		return nil, fmt.Errorf("%w: unsupported URL scheme %q", ErrInvalidConfig, u.Scheme)
	}
	if u.User != nil {
		return nil, fmt.Errorf("%w: do not embed credentials in the remote URL", ErrInvalidConfig)
	}
	u.Scheme = scheme
	u.Fragment = ""
	return u, nil
}

// NormalizeRemotePrefix trims slashes and rejects path traversal segments.
func NormalizeRemotePrefix(prefix string) (string, error) {
	trimmed := strings.TrimSpace(prefix)
	if trimmed == "" {
		return "", nil
	}
	if strings.Contains(trimmed, "\\") {
		return "", fmt.Errorf("%w: remote prefix must use forward slashes", ErrInvalidConfig)
	}
	var parts []string
	for _, seg := range strings.Split(trimmed, "/") {
		if seg == "" || seg == "." {
			continue
		}
		if seg == ".." {
			return "", fmt.Errorf("%w: remote prefix cannot contain '..'", ErrInvalidConfig)
		}
		parts = append(parts, seg)
	}
	return strings.Join(parts, "/"), nil
}

// NewRemoteHTTPClient creates an HTTP client that strips auth headers on cross-host redirects and blocks HTTPS downgrades.
// Pass timeout <= 0 for streaming uploads/downloads so transport dial, TLS, header, and idle timeouts apply without
// aborting large transfers after a fixed whole-body cap.
func NewRemoteHTTPClient(timeout time.Duration) *http.Client {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	dialer := &net.Dialer{Timeout: remoteDialTimeout, KeepAlive: 30 * time.Second}
	transport.DialContext = dialer.DialContext
	transport.TLSHandshakeTimeout = remoteTLSHandshakeTimeout
	transport.ResponseHeaderTimeout = remoteResponseHeaderTimeout
	transport.IdleConnTimeout = remoteIdleConnTimeout
	transport.TLSClientConfig = &tls.Config{MinVersion: tls.VersionTLS12}
	return &http.Client{
		Timeout:   max(timeout, 0),
		Transport: transport,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= maxHTTPRedirects {
				return errors.New("stopped after too many HTTP redirects")
			}
			origin := via[0]
			if strings.EqualFold(origin.URL.Scheme, "https") && !strings.EqualFold(req.URL.Scheme, "https") {
				return ErrInsecureScheme
			}
			if !strings.EqualFold(req.URL.Host, origin.URL.Host) || !strings.EqualFold(req.URL.Scheme, origin.URL.Scheme) {
				req.Header.Del("Authorization")
				req.Header.Del("Proxy-Authorization")
				req.Header.Del("Cookie")
				req.Header.Del("X-Amz-Security-Token")
			}
			return nil
		},
	}
}

// NewRemoteTarget constructs the configured RemoteTarget implementation for S3, WebDAV, or SFTP.
func NewRemoteTarget(cfg Config, sec RemoteSecrets) (RemoteTarget, error) {
	switch cfg.EffectiveTargetType() {
	case TargetS3:
		return NewS3Target(cfg.S3, sec.S3SecretKey)
	case TargetWebDAV:
		return NewWebDAVTarget(cfg.WebDAV, sec.WebDAVPassword)
	case TargetSFTP:
		return NewSFTPTarget(cfg.SFTP, sec)
	default:
		return nil, fmt.Errorf("%w: target_type %q is not a remote target", ErrInvalidConfig, cfg.TargetType)
	}
}

// PruneRemote deletes old Tona backup archives beyond keepCount on a RemoteTarget.
func PruneRemote(ctx context.Context, target RemoteTarget, keepCount int) (int, error) {
	n, _, err := PruneRemoteKeeping(ctx, target, keepCount, "")
	return n, err
}

// PruneRemoteKeeping is PruneRemote that never deletes the archive named protect and reports a
// warning when that archive would otherwise have been removed.
func PruneRemoteKeeping(ctx context.Context, target RemoteTarget, keepCount int, protect string) (int, string, error) {
	if keepCount < MinKeepCount {
		keepCount = MinKeepCount
	}
	list, err := target.List(ctx)
	if err != nil {
		return 0, "", err
	}
	names := make([]string, len(list))
	for i, e := range list {
		names[i] = e.Filename
	}
	victims, warn := pruneVictims(names, keepCount, protect)
	removed := 0
	for _, name := range victims {
		if err := target.Delete(ctx, name); err != nil {
			return removed, warn, err
		}
		removed++
	}
	return removed, warn, nil
}

// DownloadRemoteToTemp fetches filename from target into a private 0700 temp directory capped at MaxEncryptedBytes.
func DownloadRemoteToTemp(ctx context.Context, target RemoteTarget, filename string) (string, func(), error) {
	return DownloadRemoteToDir(ctx, target, filename, "")
}

// DownloadRemoteToDir fetches filename from target into a private 0700 staging directory under parentDir
// (falling back to os.TempDir() only when parentDir is empty or unwritable), capped at MaxEncryptedBytes.
func DownloadRemoteToDir(ctx context.Context, target RemoteTarget, filename, parentDir string) (string, func(), error) {
	if err := ValidateEncryptedRemoteFilename(filename); err != nil {
		return "", nil, err
	}
	tmpDir, err := MakeStagingDir(parentDir, ".tona-remote-dl-*")
	if err != nil {
		return "", nil, fmt.Errorf("create remote download temp dir: %w", err)
	}
	cleanup := func() { _ = os.RemoveAll(tmpDir) }
	dstPath := filepath.Join(tmpDir, filename)
	f, err := os.OpenFile(dstPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		cleanup()
		return "", nil, fmt.Errorf("create download file: %w", err)
	}
	if runtime.GOOS != "windows" {
		_ = f.Chmod(0o600)
	}
	_, dlErr := target.Download(ctx, filename, f, MaxEncryptedBytes)
	closeErr := f.Close()
	if dlErr != nil {
		cleanup()
		return "", nil, dlErr
	}
	if closeErr != nil {
		cleanup()
		return "", nil, closeErr
	}
	// A storage-side attacker can swap in a plaintext zip under an encrypted name; only the
	// client-side envelope authenticates the content, so refuse anything without it.
	enc, err := IsEncryptedFile(dstPath)
	if err != nil {
		cleanup()
		return "", nil, fmt.Errorf("inspect downloaded archive: %w", err)
	}
	if !enc {
		cleanup()
		return "", nil, ErrRemoteEncryptionRequired
	}
	return dstPath, cleanup, nil
}

// copyBounded copies at most maxBytes from r into w and returns ErrZipBomb if r exceeds maxBytes.
func copyBounded(w io.Writer, r io.Reader, maxBytes int64) (int64, error) {
	if maxBytes <= 0 || maxBytes > MaxEncryptedBytes {
		maxBytes = MaxEncryptedBytes
	}
	n, err := io.Copy(w, io.LimitReader(r, maxBytes+1))
	if err != nil {
		return n, err
	}
	if n > maxBytes {
		return n, fmt.Errorf("%w: remote backup exceeds maximum allowed size", ErrZipBomb)
	}
	return n, nil
}

func sortArchivesNewestFirst(list []ArchiveInfo) {
	sort.Slice(list, func(i, j int) bool { return list[i].Filename > list[j].Filename })
}

func (cs *ConfigStore) remoteSecretsPath() string {
	return filepath.Join(cs.dataDir, RemoteSecretsFilename)
}

// LoadSecrets reads remote credentials from backup-remote-secrets.json (mode 0600).
func (cs *ConfigStore) LoadSecrets() (RemoteSecrets, error) {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	return cs.loadSecretsLocked()
}

func (cs *ConfigStore) loadSecretsLocked() (RemoteSecrets, error) {
	var sec RemoteSecrets
	raw, err := os.ReadFile(cs.remoteSecretsPath())
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return sec, nil
		}
		return sec, err
	}
	if err := checkConfigVersion(raw, RemoteSecretsFilename); err != nil {
		return RemoteSecrets{}, err
	}
	if err := json.Unmarshal(raw, &sec); err != nil {
		return RemoteSecrets{}, fmt.Errorf("parse %s: %w", RemoteSecretsFilename, err)
	}
	sec.Version = ConfigVersion
	return sec, nil
}

// SaveSecrets atomically persists remote credentials with mode 0600 (or deletes the file when all fields are empty).
func (cs *ConfigStore) SaveSecrets(sec RemoteSecrets) error {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	if err := refuseUnsupportedExistingVersion(cs.remoteSecretsPath(), RemoteSecretsFilename); err != nil {
		return err
	}
	if sec.IsEmpty() {
		err := os.Remove(cs.remoteSecretsPath())
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	sec.Version = ConfigVersion
	raw, err := json.MarshalIndent(sec, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	return atomicWriteBytes(cs.remoteSecretsPath(), raw, 0o600)
}

// Flags returns booleans indicating which remote secrets are populated without exposing secret values.
func (sec RemoteSecrets) Flags() RemoteSecretFlags {
	return RemoteSecretFlags{
		HasS3SecretKey:       sec.S3SecretKey != "",
		HasWebDAVPassword:    sec.WebDAVPassword != "",
		HasSFTPPassword:      sec.SFTPPassword != "",
		HasSFTPPrivateKey:    sec.SFTPPrivateKey != "",
		HasSFTPKeyPassphrase: sec.SFTPKeyPassphrase != "",
	}
}

// SecretFlags returns booleans indicating which remote secrets are stored without exposing secret values.
func (cs *ConfigStore) SecretFlags() RemoteSecretFlags {
	sec, err := cs.LoadSecrets()
	if err != nil {
		return RemoteSecretFlags{}
	}
	return sec.Flags()
}
