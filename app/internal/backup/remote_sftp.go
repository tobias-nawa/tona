// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"path"
	"strconv"
	"strings"
	"time"

	"github.com/pkg/sftp"
	"golang.org/x/crypto/ssh"
)

const (
	sftpDialTimeout = 30 * time.Second
	sftpIdleTimeout = 60 * time.Second
)

// SFTPTarget implements RemoteTarget over SSH/SFTP using strict SHA-256 host-key pinning.
type SFTPTarget struct {
	host               string
	port               int
	username           string
	remotePath         string
	authMode           string
	hostKeyFingerprint string
	password           string
	privateKey         string
	keyPassphrase      string
	idleTimeout        time.Duration
}

func (t *SFTPTarget) effectiveIdleTimeout() time.Duration {
	if t.idleTimeout > 0 {
		return t.idleTimeout
	}
	return sftpIdleTimeout
}

type idleDeadlineConn struct {
	net.Conn
	ctx  context.Context
	idle time.Duration
}

func (c *idleDeadlineConn) nextDeadline() (time.Time, bool) {
	if c.idle <= 0 {
		return time.Time{}, false
	}
	dl := time.Now().Add(c.idle)
	if ctxDL, ok := c.ctx.Deadline(); ok && ctxDL.Before(dl) {
		dl = ctxDL
	}
	return dl, true
}

func (c *idleDeadlineConn) Read(p []byte) (int, error) {
	if dl, ok := c.nextDeadline(); ok {
		_ = c.Conn.SetReadDeadline(dl)
	}
	return c.Conn.Read(p)
}

func (c *idleDeadlineConn) Write(p []byte) (int, error) {
	if dl, ok := c.nextDeadline(); ok {
		_ = c.Conn.SetWriteDeadline(dl)
	}
	return c.Conn.Write(p)
}

// ValidateSFTPConfig checks non-secret SFTP configuration fields.
func ValidateSFTPConfig(cfg SFTPConfig) error {
	host := strings.TrimSpace(cfg.Host)
	if host == "" || strings.ContainsAny(host, "/\\ \t\r\n") {
		return fmt.Errorf("%w: SFTP host is required", ErrInvalidConfig)
	}
	port := cfg.Port
	if port == 0 {
		port = DefaultSFTPPort
	}
	if port < 1 || port > 65535 {
		return fmt.Errorf("%w: SFTP port must be between 1 and 65535", ErrInvalidConfig)
	}
	if strings.TrimSpace(cfg.Username) == "" {
		return fmt.Errorf("%w: SFTP username is required", ErrInvalidConfig)
	}
	if err := validateSFTPRemotePath(cfg.RemotePath); err != nil {
		return err
	}
	mode := normalizeSFTPAuthMode(cfg.AuthMode)
	if mode != SFTPAuthKey && mode != SFTPAuthPassword {
		return fmt.Errorf("%w: SFTP auth_mode must be key or password", ErrInvalidConfig)
	}
	if fp := strings.TrimSpace(cfg.HostKeyFingerprint); fp != "" && !strings.HasPrefix(fp, "SHA256:") {
		return fmt.Errorf("%w: SFTP host_key_fingerprint must start with SHA256:", ErrInvalidConfig)
	}
	return nil
}

func normalizeSFTPAuthMode(mode string) string {
	m := strings.ToLower(strings.TrimSpace(mode))
	if m == "" {
		return SFTPAuthKey
	}
	return m
}

func validateSFTPRemotePath(raw string) error {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil
	}
	if strings.Contains(trimmed, "\\") {
		return fmt.Errorf("%w: SFTP remote path must use forward slashes", ErrInvalidConfig)
	}
	for _, seg := range strings.Split(trimmed, "/") {
		if seg == ".." {
			return fmt.Errorf("%w: SFTP remote path cannot contain '..'", ErrInvalidConfig)
		}
	}
	return nil
}

// NewSFTPTarget validates cfg and credentials and creates an SFTPTarget.
func NewSFTPTarget(cfg SFTPConfig, sec RemoteSecrets) (*SFTPTarget, error) {
	if err := ValidateSFTPConfig(cfg); err != nil {
		return nil, err
	}
	port := cfg.Port
	if port == 0 {
		port = DefaultSFTPPort
	}
	mode := normalizeSFTPAuthMode(cfg.AuthMode)
	if mode == SFTPAuthKey && strings.TrimSpace(sec.SFTPPrivateKey) == "" {
		return nil, fmt.Errorf("%w: SFTP private key is required", ErrInvalidConfig)
	}
	if mode == SFTPAuthPassword && sec.SFTPPassword == "" {
		return nil, fmt.Errorf("%w: SFTP password is required", ErrInvalidConfig)
	}
	return &SFTPTarget{
		host:               strings.TrimSpace(cfg.Host),
		port:               port,
		username:           strings.TrimSpace(cfg.Username),
		remotePath:         cleanSFTPDir(cfg.RemotePath),
		authMode:           mode,
		hostKeyFingerprint: strings.TrimSpace(cfg.HostKeyFingerprint),
		password:           sec.SFTPPassword,
		privateKey:         sec.SFTPPrivateKey,
		keyPassphrase:      sec.SFTPKeyPassphrase,
	}, nil
}

func cleanSFTPDir(raw string) string {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return "."
	}
	cleaned := path.Clean(trimmed)
	if cleaned == "" {
		return "."
	}
	return cleaned
}

func (t *SFTPTarget) addr() string {
	return net.JoinHostPort(t.host, strconv.Itoa(t.port))
}

func (t *SFTPTarget) filePath(filename string) string {
	if t.remotePath == "." || t.remotePath == "" {
		return filename
	}
	return path.Join(t.remotePath, filename)
}

func (t *SFTPTarget) buildAuthMethods() ([]ssh.AuthMethod, error) {
	if t.authMode == SFTPAuthPassword {
		pw := t.password
		return []ssh.AuthMethod{
			ssh.Password(pw),
			ssh.KeyboardInteractive(func(_, _ string, questions []string, _ []bool) ([]string, error) {
				answers := make([]string, len(questions))
				for i := range questions {
					answers[i] = pw
				}
				return answers, nil
			}),
		}, nil
	}
	var signer ssh.Signer
	var err error
	if t.keyPassphrase != "" {
		signer, err = ssh.ParsePrivateKeyWithPassphrase([]byte(t.privateKey), []byte(t.keyPassphrase))
	} else {
		signer, err = ssh.ParsePrivateKey([]byte(t.privateKey))
	}
	if err != nil {
		return nil, fmt.Errorf("%w: parse SFTP private key: %v", ErrInvalidConfig, err)
	}
	return []ssh.AuthMethod{ssh.PublicKeys(signer)}, nil
}

// hostKeyCallback enforces strict SHA-256 host-key pinning and never accepts unverified host keys.
func (t *SFTPTarget) hostKeyCallback() ssh.HostKeyCallback {
	pinned := t.hostKeyFingerprint
	return func(_ string, _ net.Addr, key ssh.PublicKey) error {
		got := ssh.FingerprintSHA256(key)
		keyType := key.Type()
		if pinned == "" {
			return &HostKeyError{Err: ErrHostKeyUnknown, Fingerprint: got, KeyType: keyType}
		}
		if subtle.ConstantTimeCompare([]byte(got), []byte(pinned)) != 1 {
			return &HostKeyError{Err: ErrHostKeyMismatch, Fingerprint: got, Expected: pinned, KeyType: keyType}
		}
		return nil
	}
}

// ProbeSFTPHostKey connects to host:port only far enough to capture the server's SSH host key SHA-256 fingerprint.
func ProbeSFTPHostKey(ctx context.Context, host string, port int) (string, string, error) {
	if port == 0 {
		port = DefaultSFTPPort
	}
	var gotFP, gotType string
	cfg := &ssh.ClientConfig{
		User:    "tona-probe",
		Timeout: sftpDialTimeout,
		HostKeyCallback: func(_ string, _ net.Addr, key ssh.PublicKey) error {
			gotFP = ssh.FingerprintSHA256(key)
			gotType = key.Type()
			return &HostKeyError{Err: ErrHostKeyUnknown, Fingerprint: gotFP, KeyType: gotType}
		},
	}
	conn, err := dialContextTCP(ctx, net.JoinHostPort(strings.TrimSpace(host), strconv.Itoa(port)))
	if err != nil {
		return "", "", fmt.Errorf("connect to SFTP server: %w", err)
	}
	defer conn.Close()
	stopWatch := context.AfterFunc(ctx, func() { _ = conn.Close() })
	defer stopWatch()
	wrapped := &idleDeadlineConn{Conn: conn, ctx: ctx, idle: sftpDialTimeout}
	c, _, _, _ := ssh.NewClientConn(wrapped, net.JoinHostPort(host, strconv.Itoa(port)), cfg)
	if c != nil {
		_ = c.Close()
	}
	if gotFP == "" {
		if ctx.Err() != nil {
			return "", "", ctx.Err()
		}
		return "", "", fmt.Errorf("could not read SFTP server host key")
	}
	return gotFP, gotType, nil
}

func dialContextTCP(ctx context.Context, addr string) (net.Conn, error) {
	d := &net.Dialer{Timeout: sftpDialTimeout}
	return d.DialContext(ctx, "tcp", addr)
}

func (t *SFTPTarget) dial(ctx context.Context) (*ssh.Client, *sftp.Client, func(), error) {
	auths, err := t.buildAuthMethods()
	if err != nil {
		return nil, nil, nil, err
	}
	sshCfg := &ssh.ClientConfig{
		User:            t.username,
		Auth:            auths,
		HostKeyCallback: t.hostKeyCallback(),
		Timeout:         sftpDialTimeout,
	}
	rawConn, err := dialContextTCP(ctx, t.addr())
	if err != nil {
		return nil, nil, nil, fmt.Errorf("connect to SFTP server: %w", err)
	}
	stopWatch := context.AfterFunc(ctx, func() { _ = rawConn.Close() })
	wrapped := &idleDeadlineConn{Conn: rawConn, ctx: ctx, idle: t.effectiveIdleTimeout()}
	sshConn, chans, reqs, err := ssh.NewClientConn(wrapped, t.addr(), sshCfg)
	if err != nil {
		stopWatch()
		_ = rawConn.Close()
		var hkErr *HostKeyError
		if errors.As(err, &hkErr) {
			return nil, nil, nil, hkErr
		}
		if ctx.Err() != nil {
			return nil, nil, nil, fmt.Errorf("SSH handshake canceled: %w", ctx.Err())
		}
		if strings.Contains(err.Error(), "unable to authenticate") {
			return nil, nil, nil, fmt.Errorf("%w: %v", ErrRemoteAuth, err)
		}
		return nil, nil, nil, fmt.Errorf("SSH handshake failed: %w", err)
	}
	sshClient := ssh.NewClient(sshConn, chans, reqs)
	sftpClient, err := sftp.NewClient(sshClient)
	if err != nil {
		stopWatch()
		_ = sshClient.Close()
		if ctx.Err() != nil {
			return nil, nil, nil, fmt.Errorf("open SFTP subsystem canceled: %w", ctx.Err())
		}
		return nil, nil, nil, fmt.Errorf("open SFTP subsystem: %w", err)
	}
	cleanup := func() {
		stopWatch()
		_ = sftpClient.Close()
		_ = sshClient.Close()
	}
	return sshClient, sftpClient, cleanup, nil
}

func (t *SFTPTarget) withClient(ctx context.Context, fn func(*sftp.Client) error) error {
	_, sftpClient, cleanup, err := t.dial(ctx)
	if err != nil {
		return err
	}
	defer cleanup()
	if err := fn(sftpClient); err != nil {
		if ctx.Err() != nil && !errors.Is(err, ctx.Err()) {
			return fmt.Errorf("%w: %v", ctx.Err(), err)
		}
		return err
	}
	return nil
}

// Test verifies SSH host-key pin, authentication, and SFTP subsystem access.
func (t *SFTPTarget) Test(ctx context.Context) error {
	return t.withClient(ctx, func(sc *sftp.Client) error {
		if _, err := sc.Getwd(); err != nil {
			return fmt.Errorf("SFTP session check failed: %w", err)
		}
		if t.remotePath != "." && t.remotePath != "" {
			if info, err := sc.Stat(t.remotePath); err == nil && !info.IsDir() {
				return fmt.Errorf("%w: remote SFTP path %q is not a directory", ErrInvalidConfig, t.remotePath)
			}
		}
		return nil
	})
}

// Upload writes an encrypted .tona-backup archive atomically via a temporary file and rename.
func (t *SFTPTarget) Upload(ctx context.Context, filename string, r io.Reader, _ int64) error {
	if err := ValidateEncryptedRemoteFilename(filename); err != nil {
		return err
	}
	checked, err := verifyEncryptedStream(r)
	if err != nil {
		return err
	}
	return t.withClient(ctx, func(sc *sftp.Client) error {
		if t.remotePath != "." && t.remotePath != "" {
			if err := sc.MkdirAll(t.remotePath); err != nil {
				return fmt.Errorf("create SFTP directory %q: %w", t.remotePath, err)
			}
		}
		finalPath := t.filePath(filename)
		tmpPath := t.filePath("." + filename + ".tmp." + randomHex8())
		f, err := sc.OpenFile(tmpPath, os.O_WRONLY|os.O_CREATE|os.O_TRUNC)
		if err != nil {
			return fmt.Errorf("create SFTP temp file: %w", err)
		}
		_, copyErr := io.Copy(f, checked)
		closeErr := f.Close()
		if copyErr != nil || closeErr != nil {
			_ = sc.Remove(tmpPath)
			if copyErr != nil {
				return fmt.Errorf("upload SFTP archive: %w", copyErr)
			}
			return fmt.Errorf("close SFTP archive: %w", closeErr)
		}
		if err := renameSFTPFile(sc, tmpPath, finalPath); err != nil {
			_ = sc.Remove(tmpPath)
			return fmt.Errorf("finalize SFTP archive: %w", err)
		}
		return nil
	})
}

func renameSFTPFile(sc *sftp.Client, tmpPath, finalPath string) error {
	if err := sc.PosixRename(tmpPath, finalPath); err == nil {
		return nil
	}
	_ = sc.Remove(finalPath)
	return sc.Rename(tmpPath, finalPath)
}

func randomHex8() string {
	var b [4]byte
	_, _ = io.ReadFull(rand.Reader, b[:])
	return hex.EncodeToString(b[:])
}

// List returns all Tona backup archives in remotePath, sorted newest-first.
func (t *SFTPTarget) List(ctx context.Context) ([]ArchiveInfo, error) {
	var out []ArchiveInfo
	err := t.withClient(ctx, func(sc *sftp.Client) error {
		entries, err := sc.ReadDir(t.remotePath)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return nil
			}
			return fmt.Errorf("list SFTP directory: %w", err)
		}
		for _, info := range entries {
			if info.IsDir() || !info.Mode().IsRegular() || !ArchiveNamePattern.MatchString(info.Name()) {
				continue
			}
			out = append(out, ArchiveInfo{
				Filename:   info.Name(),
				Size:       info.Size(),
				ModifiedAt: info.ModTime().UTC().Format(time.RFC3339),
				Encrypted:  strings.HasSuffix(info.Name(), ".tona-backup"),
			})
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	sortArchivesNewestFirst(out)
	return out, nil
}

// Download streams filename from SFTP into w, enforcing maxBytes.
func (t *SFTPTarget) Download(ctx context.Context, filename string, w io.Writer, maxBytes int64) (int64, error) {
	if err := ValidateRemoteFilename(filename); err != nil {
		return 0, err
	}
	var written int64
	err := t.withClient(ctx, func(sc *sftp.Client) error {
		f, err := sc.Open(t.filePath(filename))
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return ErrRemoteNotFound
			}
			return fmt.Errorf("open SFTP archive: %w", err)
		}
		defer f.Close()
		if info, err := f.Stat(); err == nil && maxBytes > 0 && info.Size() > maxBytes {
			return fmt.Errorf("%w: remote backup exceeds maximum size", ErrZipBomb)
		}
		n, err := copyBounded(w, f, maxBytes)
		written = n
		return err
	})
	return written, err
}

// Delete removes filename from SFTP after strict ArchiveNamePattern validation.
func (t *SFTPTarget) Delete(ctx context.Context, filename string) error {
	if err := ValidateRemoteFilename(filename); err != nil {
		return err
	}
	return t.withClient(ctx, func(sc *sftp.Client) error {
		err := sc.Remove(t.filePath(filename))
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("delete SFTP archive: %w", err)
		}
		return nil
	})
}
