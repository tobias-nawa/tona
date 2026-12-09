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
	MaxEncryptedBytes int64 = MaxUncompressedBytes + (1 << 20)

	// MaxArchiveEntries caps the number of zip entries accepted during verification to block entry floods.
	MaxArchiveEntries = 100000
	// MaxUncompressedBytes caps total decompressed bytes (2 GiB) during verification to block zip bombs.
	MaxUncompressedBytes int64 = 2 << 30
	// MaxManifestBytes caps manifest.json size (32 MiB) when reading an untrusted archive.
	MaxManifestBytes int64 = 32 << 20

	// DefaultKeepCount is the default number of scheduled local backups kept per folder.
	DefaultKeepCount = 7
	// MinKeepCount is the minimum allowed retention count.
	MinKeepCount = 1
	// MaxKeepCount is the maximum allowed retention count.
	MaxKeepCount = 90

	// ConfigFilename stores scheduled local backup settings in the workspace data directory (mode 0600).
	ConfigFilename = "backup-config.json"
	// PassphraseFilename stores the optional scheduled encryption passphrase separately (mode 0600).
	PassphraseFilename = "backup-passphrase"

	ScheduleOff    = "off"
	ScheduleDaily  = "daily"
	ScheduleWeekly = "weekly"
)

// ArchiveNamePattern matches only backup files created by Tona so retention pruning never touches other files.
var ArchiveNamePattern = regexp.MustCompile(`^tona-backup-\d{4}-\d{2}-\d{2}-\d{6}\.(zip|tona-backup)$`)

var (
	ErrPassphraseRequired = errors.New("this backup is encrypted; enter its passphrase")
	ErrBadPassphrase      = errors.New("wrong passphrase or corrupted backup archive")
	ErrCorruptArchive     = errors.New("backup archive is corrupted or incomplete")
	ErrZipSlip            = errors.New("backup archive contains an unsafe path")
	ErrZipBomb            = errors.New("backup archive exceeds the maximum uncompressed size")
	ErrRecursiveTarget    = errors.New("backup folder cannot be inside the Tona data directory")
	ErrInvalidConfig      = errors.New("invalid backup configuration")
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

// Config is persisted to <dataDir>/backup-config.json (never holds a passphrase).
type Config struct {
	Enabled        bool   `json:"enabled"`
	Schedule       string `json:"schedule"`
	Hour           int    `json:"hour"`
	TargetDir      string `json:"target_dir"`
	KeepCount      int    `json:"keep_count"`
	EncryptEnabled bool   `json:"encrypt_enabled"`
	LastRunAt      string `json:"last_run_at,omitempty"`
	LastStatus     string `json:"last_status,omitempty"`
	LastError      string `json:"last_error,omitempty"`
	LastFile       string `json:"last_file,omitempty"`
}

// ArchiveInfo describes one backup archive found in the configured local target folder.
type ArchiveInfo struct {
	Filename   string `json:"filename"`
	Size       int64  `json:"size"`
	ModifiedAt string `json:"modified_at"`
	Encrypted  bool   `json:"encrypted"`
}

// DefaultConfig returns the initial backup schedule state (off, keep 7 backups, 02:00 local).
func DefaultConfig() Config {
	return Config{
		Enabled:   false,
		Schedule:  ScheduleOff,
		Hour:      2,
		KeepCount: DefaultKeepCount,
	}
}
