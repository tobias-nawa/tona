// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

// Package devices persists paired mobile and browser device credentials in a dedicated SQLite database
// (devices.db) storing only SHA-256 hashes of 256-bit bearer tokens (#710).
package devices

import (
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"database/sql"
	"encoding/hex"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"
	"unicode"

	"github.com/tobias-nawa/tona/app/internal/migrate"

	_ "modernc.org/sqlite" // registers the sqlite driver
)

// Supported device platform identifiers.
const (
	PlatformIOS     = "ios"
	PlatformAndroid = "android"
	PlatformWeb     = "web"
	PlatformOther   = "other"
)

// Token, naming, capacity, and timestamp throttling bounds.
const (
	TokenPrefix      = "tona_dev_"
	tokenHexLen      = 64
	MaxPairedDevices = 32
	MaxNameRunes     = 80
	LastSeenThrottle = time.Minute
)

var (
	// ErrDeviceLimit is returned when MaxPairedDevices active devices are already paired.
	ErrDeviceLimit = errors.New("maximum paired devices reached")
	// ErrNotFound is returned when a device ID does not match an active paired device.
	ErrNotFound = errors.New("device not found")
)

// Device describes one paired device returned by listing and authentication APIs.
// Raw tokens and token hashes are never exposed on this struct.
type Device struct {
	ID         string    `json:"id"`
	Name       string    `json:"name"`
	Platform   string    `json:"platform"`
	CreatedAt  time.Time `json:"created_at"`
	LastSeenAt time.Time `json:"last_seen_at"`
}

const ddl = `
CREATE TABLE IF NOT EXISTS devices (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  platform TEXT NOT NULL,
  token_hash BLOB NOT NULL UNIQUE,
  created_at INTEGER NOT NULL,
  last_seen_at INTEGER NOT NULL,
  revoked_at INTEGER
);
CREATE INDEX IF NOT EXISTS devices_active_last_seen ON devices(revoked_at, last_seen_at DESC);
`

// Store manages persistent hashed device tokens in devices.db. It is safe for concurrent use.
type Store struct {
	db  *sql.DB
	mu  sync.Mutex
	now func() time.Time
}

// Open opens or creates devices.db at path with 0700 directory and 0600 file permissions on Unix.
func Open(path string) (*Store, error) {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, fmt.Errorf("devices directory: %w", err)
	}
	if runtime.GOOS != "windows" {
		_ = os.Chmod(dir, 0o700)
	}
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0o600)
	if err != nil {
		return nil, fmt.Errorf("devices database: %w", err)
	}
	_ = f.Close()
	q := url.Values{}
	for _, p := range []string{
		"busy_timeout(5000)",
		"journal_mode(WAL)",
		"synchronous(NORMAL)",
		"secure_delete(1)",
		"cache_size(-16000)",
		"temp_store(MEMORY)",
	} {
		q.Add("_pragma", p)
	}
	dsn := (&url.URL{Scheme: "file", Path: uriPath(path), RawQuery: q.Encode()}).String()
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("devices database: %w", err)
	}
	db.SetMaxOpenConns(4)
	if err := migrate.Run(db, path, schemaSteps()); err != nil {
		_ = db.Close()
		return nil, fmt.Errorf("devices schema: %w", err)
	}
	chmodOwnerOnlyDB(path)
	return &Store{db: db, now: func() time.Time { return time.Now().UTC() }}, nil
}

func schemaSteps() []migrate.Step {
	return []migrate.Step{
		{
			Version: 1,
			Name:    "initial_devices_schema",
			Up: func(tx *sql.Tx) error {
				_, err := tx.Exec(ddl)
				return err
			},
		},
	}
}

// SetNow overrides the wall clock for deterministic unit tests.
func (s *Store) SetNow(fn func() time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if fn == nil {
		s.now = func() time.Time { return time.Now().UTC() }
		return
	}
	s.now = fn
}

// Close checkpoints WAL and closes the underlying SQLite database.
func (s *Store) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.db == nil {
		return nil
	}
	_, _ = s.db.Exec("PRAGMA wal_checkpoint(TRUNCATE)")
	return s.db.Close()
}

// Create mints a new 256-bit device token, persists only its SHA-256 hash, and returns the device
// metadata alongside the raw token (which is never stored or returned again).
func (s *Store) Create(name, platform string) (Device, string, error) {
	plat := NormalizePlatform(platform)
	cleanName := SanitizeName(name, plat)
	id, err := newDeviceID()
	if err != nil {
		return Device{}, "", fmt.Errorf("generate device id: %w", err)
	}
	rawToken, err := newDeviceToken()
	if err != nil {
		return Device{}, "", fmt.Errorf("generate device token: %w", err)
	}
	hash := sha256.Sum256([]byte(rawToken))

	s.mu.Lock()
	defer s.mu.Unlock()
	var active int
	if err := s.db.QueryRow(`SELECT COUNT(*) FROM devices WHERE revoked_at IS NULL`).Scan(&active); err != nil {
		return Device{}, "", fmt.Errorf("count active devices: %w", err)
	}
	if active >= MaxPairedDevices {
		return Device{}, "", ErrDeviceLimit
	}
	now := s.now().UTC().Truncate(time.Second)
	ts := now.Unix()
	_, err = s.db.Exec(
		`INSERT INTO devices (id, name, platform, token_hash, created_at, last_seen_at, revoked_at)
		 VALUES (?, ?, ?, ?, ?, ?, NULL)`,
		id, cleanName, plat, hash[:], ts, ts,
	)
	if err != nil {
		return Device{}, "", fmt.Errorf("insert device: %w", err)
	}
	return Device{
		ID:         id,
		Name:       cleanName,
		Platform:   plat,
		CreatedAt:  now,
		LastSeenAt: now,
	}, rawToken, nil
}

// Authenticate verifies rawToken against non-revoked rows using SHA-256 index lookup plus
// constant-time comparison. When forceTouch is true, last_seen_at is always refreshed; otherwise
// updates are throttled to at most once per LastSeenThrottle.
func (s *Store) Authenticate(rawToken string, forceTouch bool) (Device, bool, error) {
	if !IsDeviceToken(rawToken) {
		return Device{}, false, nil
	}
	want := sha256.Sum256([]byte(rawToken))

	s.mu.Lock()
	defer s.mu.Unlock()
	var (
		dev        Device
		storedHash []byte
		createdSec int64
		lastSec    int64
	)
	err := s.db.QueryRow(
		`SELECT id, name, platform, token_hash, created_at, last_seen_at
		 FROM devices WHERE token_hash = ? AND revoked_at IS NULL`,
		want[:],
	).Scan(&dev.ID, &dev.Name, &dev.Platform, &storedHash, &createdSec, &lastSec)
	if errors.Is(err, sql.ErrNoRows) {
		return Device{}, false, nil
	}
	if err != nil {
		return Device{}, false, fmt.Errorf("query device token: %w", err)
	}
	if len(storedHash) != sha256.Size || subtle.ConstantTimeCompare(want[:], storedHash) != 1 {
		return Device{}, false, nil
	}
	now := s.now().UTC().Truncate(time.Second)
	nowSec := now.Unix()
	if forceTouch || nowSec-lastSec >= int64(LastSeenThrottle.Seconds()) {
		if _, uerr := s.db.Exec(
			`UPDATE devices SET last_seen_at = ? WHERE id = ? AND revoked_at IS NULL`,
			nowSec, dev.ID,
		); uerr == nil {
			lastSec = nowSec
		}
	}
	dev.CreatedAt = time.Unix(createdSec, 0).UTC()
	dev.LastSeenAt = time.Unix(lastSec, 0).UTC()
	return dev, true, nil
}

// IsActive reports whether id identifies a non-revoked paired device.
func (s *Store) IsActive(id string) (bool, error) {
	if !IsValidID(id) {
		return false, nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	var one int
	err := s.db.QueryRow(`SELECT 1 FROM devices WHERE id = ? AND revoked_at IS NULL`, id).Scan(&one)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	if err != nil {
		return false, fmt.Errorf("check active device: %w", err)
	}
	return true, nil
}

// TouchThrottled updates last_seen_at for an active device at most once per LastSeenThrottle.
func (s *Store) TouchThrottled(id string) error {
	if !IsValidID(id) {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	nowSec := s.now().UTC().Truncate(time.Second).Unix()
	cutoff := nowSec - int64(LastSeenThrottle.Seconds())
	_, err := s.db.Exec(
		`UPDATE devices SET last_seen_at = ? WHERE id = ? AND revoked_at IS NULL AND last_seen_at <= ?`,
		nowSec, id, cutoff,
	)
	return err
}

// ListActive returns all non-revoked paired devices ordered by most recently seen first.
func (s *Store) ListActive() ([]Device, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rows, err := s.db.Query(
		`SELECT id, name, platform, created_at, last_seen_at
		 FROM devices WHERE revoked_at IS NULL
		 ORDER BY last_seen_at DESC, created_at DESC, id ASC`,
	)
	if err != nil {
		return nil, fmt.Errorf("list devices: %w", err)
	}
	defer rows.Close()
	out := []Device{}
	for rows.Next() {
		var d Device
		var createdSec, lastSec int64
		if err := rows.Scan(&d.ID, &d.Name, &d.Platform, &createdSec, &lastSec); err != nil {
			return nil, fmt.Errorf("scan device: %w", err)
		}
		d.CreatedAt = time.Unix(createdSec, 0).UTC()
		d.LastSeenAt = time.Unix(lastSec, 0).UTC()
		out = append(out, d)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterate devices: %w", err)
	}
	return out, nil
}

// ActiveCount returns the number of non-revoked paired devices.
func (s *Store) ActiveCount() (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var n int
	if err := s.db.QueryRow(`SELECT COUNT(*) FROM devices WHERE revoked_at IS NULL`).Scan(&n); err != nil {
		return 0, fmt.Errorf("count devices: %w", err)
	}
	return n, nil
}

// Revoke marks one active device as revoked and reports whether a row was updated.
func (s *Store) Revoke(id string) (bool, error) {
	if !IsValidID(id) {
		return false, nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	res, err := s.db.Exec(
		`UPDATE devices SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL`,
		s.now().UTC().Unix(), id,
	)
	if err != nil {
		return false, fmt.Errorf("revoke device: %w", err)
	}
	n, _ := res.RowsAffected()
	return n > 0, nil
}

// RevokeAll marks every active device as revoked and returns how many were revoked.
func (s *Store) RevokeAll() (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	res, err := s.db.Exec(
		`UPDATE devices SET revoked_at = ? WHERE revoked_at IS NULL`,
		s.now().UTC().Unix(),
	)
	if err != nil {
		return 0, fmt.Errorf("revoke all devices: %w", err)
	}
	n, _ := res.RowsAffected()
	return int(n), nil
}

// IsDeviceToken reports whether tok has the exact "tona_dev_" + 64 lowercase hex format.
func IsDeviceToken(tok string) bool {
	if len(tok) != len(TokenPrefix)+tokenHexLen || !strings.HasPrefix(tok, TokenPrefix) {
		return false
	}
	hexPart := tok[len(TokenPrefix):]
	for i := range len(hexPart) {
		c := hexPart[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
			return false
		}
	}
	return true
}

// IsValidID validates a device ID path segment.
func IsValidID(id string) bool {
	if len(id) < 8 || len(id) > 64 {
		return false
	}
	for i := range len(id) {
		c := id[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || c == '_' || c == '-') {
			return false
		}
	}
	return true
}

// NormalizePlatform maps a client-provided platform string to ios, android, web, or other.
func NormalizePlatform(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case PlatformIOS:
		return PlatformIOS
	case PlatformAndroid:
		return PlatformAndroid
	case PlatformWeb:
		return PlatformWeb
	default:
		return PlatformOther
	}
}

// SanitizeName strips control characters, collapses whitespace, caps length at MaxNameRunes, and
// falls back to a plain label for platform when empty.
func SanitizeName(raw, platform string) string {
	var b strings.Builder
	prevSpace := true
	runes := 0
	for _, r := range raw {
		if unicode.IsControl(r) || r == '\u200b' || r == '\ufeff' {
			continue
		}
		if unicode.IsSpace(r) {
			if prevSpace {
				continue
			}
			prevSpace = true
			r = ' '
		} else {
			prevSpace = false
		}
		if runes >= MaxNameRunes {
			break
		}
		b.WriteRune(r)
		runes++
	}
	out := strings.TrimSpace(b.String())
	if out != "" {
		return out
	}
	switch NormalizePlatform(platform) {
	case PlatformIOS:
		return "iOS device"
	case PlatformAndroid:
		return "Android device"
	case PlatformWeb:
		return "Web browser"
	default:
		return "Paired device"
	}
}

// InferFromUserAgent chooses a sensible default device name and platform when a client pairs
// without sending explicit metadata (for example, opening a QR link directly in a phone browser).
func InferFromUserAgent(ua string) (name, platform string) {
	low := strings.ToLower(ua)
	switch {
	case strings.Contains(low, "iphone"):
		return "iPhone", PlatformIOS
	case strings.Contains(low, "ipad"):
		return "iPad", PlatformIOS
	case strings.Contains(low, "android"):
		return "Android device", PlatformAndroid
	case strings.Contains(low, "mozilla/"):
		return "Web browser", PlatformWeb
	default:
		return "Paired device", PlatformOther
	}
}

func newDeviceID() (string, error) {
	var b [12]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	return "dev_" + hex.EncodeToString(b[:]), nil
}

func newDeviceToken() (string, error) {
	var b [32]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	return TokenPrefix + hex.EncodeToString(b[:]), nil
}

func uriPath(p string) string {
	if p != "" && p != ":memory:" {
		if abs, err := filepath.Abs(p); err == nil {
			p = abs
		}
	}
	slashed := filepath.ToSlash(p)
	if runtime.GOOS == "windows" && len(slashed) >= 2 && slashed[1] == ':' {
		return "/" + slashed
	}
	return slashed
}

func chmodOwnerOnlyDB(dbPath string) {
	if runtime.GOOS == "windows" {
		return
	}
	for _, p := range []string{dbPath, dbPath + "-wal", dbPath + "-shm"} {
		if err := os.Chmod(p, 0o600); err != nil && !errors.Is(err, os.ErrNotExist) {
			continue
		}
	}
}
