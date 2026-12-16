// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package backup creates, encrypts, verifies, restores, and schedules local workspace backups (#680).
package backup

import (
	"errors"
	"regexp"
	"time"
)

const (
	// FormatVersion is the manifest schema version written into every backup archive.
	FormatVersion = 1
	// ManifestName is the archive-root JSON manifest listing every file and its SHA-256 digest.
	ManifestName = "manifest.json"

	// EnvelopeMagic identifies an AES-256-GCM encrypted backup file (.tona-backup).
	EnvelopeMagic = "TONABKP1"
	// EnvelopeVersion is the binary envelope header version byte.
	EnvelopeVersion = byte(1)
	// SaltSize is the 128-bit PBKDF2 salt length (NIST SP 800-132).
	SaltSize = 16
	// NonceSize is the standard 96-bit AES-GCM nonce length (NIST SP 800-38D).
	NonceSize = 12
	// KeySize is the 256-bit AES-GCM key length.
	KeySize = 32
	// PBKDF2Iterations follows the OWASP 2023 minimum recommendation for PBKDF2-HMAC-SHA256.
	PBKDF2Iterations = 600000

	// HeaderSize is magic (8) + version (1) + salt (16) + nonce (12) = 37 bytes.
	HeaderSize = len(EnvelopeMagic) + 1 + SaltSize + NonceSize
	// StreamChunkSize is the plaintext chunk size (1 MiB) for streaming AES-256-GCM frames.
	StreamChunkSize = 1 << 20
	// MaxEncryptedBytes caps encrypted backup file size before key derivation or decryption.
	MaxEncryptedBytes int64 = (2 << 30) + (1 << 20)

	// MaxArchiveEntries caps the number of zip entries accepted during verification to block entry floods.
	MaxArchiveEntries = 100000
	// MaxManifestBytes caps manifest.json size (32 MiB) when reading an untrusted archive.
	MaxManifestBytes int64 = 32 << 20

	// DefaultKeepCount is the default number of scheduled local backups kept per folder.
	DefaultKeepCount = 7
	// MinKeepCount is the minimum allowed retention count.
	MinKeepCount = 1
	// MaxKeepCount is the maximum allowed retention count.
	MaxKeepCount = 90

	// ConfigVersion is the schema version written to backup-config.json and backup-remote-secrets.json.
	ConfigVersion = 1
	// ConfigFilename stores scheduled local and remote backup settings in the workspace data directory (mode 0600).
	ConfigFilename = "backup-config.json"
	// PassphraseFilename stores the optional scheduled encryption passphrase separately (mode 0600).
	PassphraseFilename = "backup-passphrase"
	// RemoteSecretsFilename stores remote target credentials separately (mode 0600), never in backup-config.json.
	RemoteSecretsFilename = "backup-remote-secrets.json"

	ScheduleOff    = "off"
	ScheduleDaily  = "daily"
	ScheduleWeekly = "weekly"

	TargetLocal  = "local"
	TargetS3     = "s3"
	TargetWebDAV = "webdav"
	TargetSFTP   = "sftp"

	WebDAVAuthBasic  = "basic"
	WebDAVAuthBearer = "bearer"

	SFTPAuthKey      = "key"
	SFTPAuthPassword = "password"

	DefaultS3Region = "us-east-1"
	DefaultSFTPPort = 22
)

// MaxUncompressedBytes caps total decompressed bytes (2 GiB). Create enforces the same limit as Verify and Restore
// so every archive Create writes can be restored. It is a variable only so tests can lower it.
var MaxUncompressedBytes int64 = 2 << 30

// ArchiveNamePattern matches only backup files created by Tona so retention pruning never touches other files.
var ArchiveNamePattern = regexp.MustCompile(`^tona-backup-\d{4}-\d{2}-\d{2}-\d{6}\.(zip|tona-backup)$`)

var (
	ErrPassphraseRequired       = errors.New("this backup is encrypted; enter its passphrase")
	ErrBadPassphrase            = errors.New("wrong passphrase or corrupted backup archive")
	ErrCorruptArchive           = errors.New("backup archive is corrupted or incomplete")
	ErrZipSlip                  = errors.New("backup archive contains an unsafe path")
	ErrBackupTooLarge           = errors.New("workspace is too large for one backup archive")
	ErrPlaintextArchive         = errors.New("backup archive is not encrypted but a passphrase was given")
	ErrZipBomb                  = errors.New("backup archive exceeds the maximum uncompressed size")
	ErrRecursiveTarget          = errors.New("backup folder cannot be inside the Tona data directory")
	ErrInvalidConfig            = errors.New("invalid backup configuration")
	ErrRemoteEncryptionRequired = errors.New("remote backups require client-side encryption (.tona-backup)")
	ErrInsecureScheme           = errors.New("remote endpoint must use HTTPS unless insecure HTTP is explicitly enabled")
	ErrInvalidRemoteFilename    = errors.New("invalid remote backup filename")
	ErrHostKeyUnknown           = errors.New("SFTP server host key is not trusted yet")
	ErrHostKeyMismatch          = errors.New("SFTP server host key does not match the pinned fingerprint")
	ErrRemoteAuth               = errors.New("remote backup authentication failed")
	ErrRemoteNotFound           = errors.New("remote backup target or file not found")
)

// Manifest records the exact contents and SHA-256 digests of a workspace backup archive.
type Manifest struct {
	Version    int             `json:"version"`
	CreatedAt  string          `json:"created_at"`
	AppVersion string          `json:"app_version,omitempty"`
	Files      []ManifestEntry `json:"files"`
}

// ManifestEntry describes one file stored inside the backup zip archive.
type ManifestEntry struct {
	Path   string `json:"path"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
}

// CreateOptions configures a single workspace backup creation run.
type CreateOptions struct {
	DataDir    string
	OutPath    string
	Passphrase string
	AppVersion string
	Now        func() time.Time
}

// CreateResult summarizes a completed backup archive.
type CreateResult struct {
	Path      string `json:"path"`
	Filename  string `json:"filename"`
	Size      int64  `json:"size"`
	Encrypted bool   `json:"encrypted"`
	FileCount int    `json:"file_count"`
	CreatedAt string `json:"created_at"`
	// Warnings lists workspace files left out because their names could not be restored safely on every platform.
	Warnings []string `json:"warnings,omitempty"`
}

// VerifyResult reports the manifest summary and SQLite integrity check outcome of an archive.
type VerifyResult struct {
	Valid         bool   `json:"valid"`
	Encrypted     bool   `json:"encrypted"`
	FormatVersion int    `json:"format_version"`
	CreatedAt     string `json:"created_at"`
	AppVersion    string `json:"app_version,omitempty"`
	FileCount     int    `json:"file_count"`
	TotalBytes    int64  `json:"total_bytes"`
	DBCount       int    `json:"db_count"`
	DBChecksOK    bool   `json:"db_checks_ok"`
}

// RestoreResult summarizes a completed workspace restore and its automatic pre-restore safety copy.
type RestoreResult struct {
	RestoredFiles int    `json:"restored_files"`
	SafetyBackup  string `json:"safety_backup"`
	CreatedAt     string `json:"created_at"`
	Encrypted     bool   `json:"encrypted"`
}

// S3Config holds non-secret settings for an S3-compatible remote backup target.
type S3Config struct {
	Endpoint          string `json:"endpoint,omitempty"`
	Bucket            string `json:"bucket,omitempty"`
	Region            string `json:"region,omitempty"`
	Prefix            string `json:"prefix,omitempty"`
	AccessKey         string `json:"access_key,omitempty"`
	PathStyle         bool   `json:"path_style,omitempty"`
	AllowInsecureHTTP bool   `json:"allow_insecure_http,omitempty"`
}

// WebDAVConfig holds non-secret settings for a WebDAV remote backup target.
type WebDAVConfig struct {
	URL               string `json:"url,omitempty"`
	Prefix            string `json:"prefix,omitempty"`
	Username          string `json:"username,omitempty"`
	AuthMode          string `json:"auth_mode,omitempty"`
	AllowInsecureHTTP bool   `json:"allow_insecure_http,omitempty"`
}

// SFTPConfig holds non-secret settings for an SFTP remote backup target.
type SFTPConfig struct {
	Host               string `json:"host,omitempty"`
	Port               int    `json:"port,omitempty"`
	Username           string `json:"username,omitempty"`
	RemotePath         string `json:"remote_path,omitempty"`
	AuthMode           string `json:"auth_mode,omitempty"`
	HostKeyFingerprint string `json:"host_key_fingerprint,omitempty"`
}

// RemoteSecrets stores sensitive remote credentials in backup-remote-secrets.json (mode 0600).
type RemoteSecrets struct {
	Version           int    `json:"version"`
	S3SecretKey       string `json:"s3_secret_key,omitempty"`
	WebDAVPassword    string `json:"webdav_password,omitempty"`
	SFTPPassword      string `json:"sftp_password,omitempty"`
	SFTPPrivateKey    string `json:"sftp_private_key,omitempty"`
	SFTPKeyPassphrase string `json:"sftp_key_passphrase,omitempty"`
}

// IsEmpty reports whether all stored remote credential fields are empty.
func (s RemoteSecrets) IsEmpty() bool {
	return s.S3SecretKey == "" && s.WebDAVPassword == "" &&
		s.SFTPPassword == "" && s.SFTPPrivateKey == "" && s.SFTPKeyPassphrase == ""
}

// RemoteSecretFlags reports which remote credentials are stored without revealing their values.
type RemoteSecretFlags struct {
	HasS3SecretKey       bool `json:"has_s3_secret_key"`
	HasWebDAVPassword    bool `json:"has_webdav_password"`
	HasSFTPPassword      bool `json:"has_sftp_password"`
	HasSFTPPrivateKey    bool `json:"has_sftp_private_key"`
	HasSFTPKeyPassphrase bool `json:"has_sftp_key_passphrase"`
}

// HostKeyError reports an unpinned or mismatched SFTP server host key along with the presented SHA-256 fingerprint.
type HostKeyError struct {
	Err         error
	Fingerprint string
	Expected    string
	KeyType     string
}

func (e *HostKeyError) Error() string {
	if e.Expected != "" {
		return e.Err.Error() + ": got " + e.Fingerprint + " (" + e.KeyType + "), expected " + e.Expected
	}
	if e.Fingerprint != "" {
		return e.Err.Error() + ": server presented " + e.Fingerprint + " (" + e.KeyType + ")"
	}
	return e.Err.Error()
}

func (e *HostKeyError) Unwrap() error { return e.Err }

// RemoteTestResult summarizes a remote target connectivity and authentication check.
type RemoteTestResult struct {
	OK                 bool   `json:"ok"`
	TargetType         string `json:"target_type"`
	Message            string `json:"message,omitempty"`
	HostKeyFingerprint string `json:"host_key_fingerprint,omitempty"`
	HostKeyType        string `json:"host_key_type,omitempty"`
	NeedsHostKeyTrust  bool   `json:"needs_host_key_trust,omitempty"`
}

// Config is persisted to <dataDir>/backup-config.json (never holds passphrases or remote secrets).
type Config struct {
	Version        int          `json:"version"`
	Enabled        bool         `json:"enabled"`
	Schedule       string       `json:"schedule"`
	Hour           int          `json:"hour"`
	TargetType     string       `json:"target_type"`
	TargetDir      string       `json:"target_dir"`
	S3             S3Config     `json:"s3,omitempty"`
	WebDAV         WebDAVConfig `json:"webdav,omitempty"`
	SFTP           SFTPConfig   `json:"sftp,omitempty"`
	KeepCount      int          `json:"keep_count"`
	EncryptEnabled bool         `json:"encrypt_enabled"`
	LastRunAt      string       `json:"last_run_at,omitempty"`
	LastStatus     string       `json:"last_status,omitempty"`
	LastError      string       `json:"last_error,omitempty"`
	LastFile       string       `json:"last_file,omitempty"`
	LastWarning    string       `json:"last_warning,omitempty"`
}

// EffectiveTargetType returns TargetLocal when TargetType is omitted for backwards compatibility.
func (c Config) EffectiveTargetType() string {
	if c.TargetType == "" {
		return TargetLocal
	}
	return c.TargetType
}

// IsRemote reports whether the configured backup target is S3, WebDAV, or SFTP.
func (c Config) IsRemote() bool {
	return c.EffectiveTargetType() != TargetLocal
}

// ArchiveInfo describes one backup archive found in the configured local or remote target.
type ArchiveInfo struct {
	Filename   string `json:"filename"`
	Size       int64  `json:"size"`
	ModifiedAt string `json:"modified_at"`
	Encrypted  bool   `json:"encrypted"`
}

// DefaultConfig returns the initial backup schedule state (off, local folder, keep 7 backups, 02:00 local).
func DefaultConfig() Config {
	return Config{
		Version:    ConfigVersion,
		Enabled:    false,
		Schedule:   ScheduleOff,
		Hour:       2,
		TargetType: TargetLocal,
		KeepCount:  DefaultKeepCount,
	}
}
