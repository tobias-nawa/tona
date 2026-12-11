// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

// Package migrate runs forward-only, transactional SQLite schema migrations tracked by PRAGMA user_version.
package migrate

import (
	"context"
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

// ErrSchemaTooNew is returned when a database's PRAGMA user_version is higher than the newest step supported by this binary.
var ErrSchemaTooNew = errors.New("database was created by a newer version of Tona")

// Step describes one forward-only schema migration executed atomically inside a transaction.
type Step struct {
	Version int
	Name    string
	Up      func(*sql.Tx) error
}

// Run validates steps (numbered 1..N with no gaps or duplicates), rejects downgrade opens with ErrSchemaTooNew,
// creates an atomic VACUUM INTO backup before upgrading an existing versioned database, and applies pending steps
// inside BEGIN IMMEDIATE transactions on a dedicated connection with in-tx user_version re-checks.
func Run(db *sql.DB, dbPath string, steps []Step) error {
	if db == nil {
		return errors.New("migrate: nil database")
	}
	if err := validateSteps(steps); err != nil {
		return err
	}
	ctx := context.Background()
	migDB, closeMig, err := openMigrationDB(ctx, db, dbPath)
	if err != nil {
		return err
	}
	defer closeMig()

	conn, err := migDB.Conn(ctx)
	if err != nil {
		return fmt.Errorf("migrate: acquire connection: %w", err)
	}
	defer func() { _ = conn.Close() }()

	current, err := readUserVersionConn(ctx, conn)
	if err != nil {
		return err
	}
	target := len(steps)
	if err := checkVersionBounds(current, target); err != nil {
		return err
	}
	if current == target {
		return nil
	}
	return runPendingSteps(ctx, conn, dbPath, steps, current)
}

func runPendingSteps(ctx context.Context, conn *sql.Conn, dbPath string, steps []Step, current int) error {
	var backupPath string
	var err error
	if current > 0 && strings.TrimSpace(dbPath) != "" {
		backupPath, err = createPreMigrateBackupConn(ctx, conn, dbPath, current)
		if err != nil {
			return err
		}
	}
	appliedAny := false
	for _, step := range steps[current:] {
		applied, err := applyStepConn(ctx, conn, step, len(steps))
		if err != nil {
			return err
		}
		if applied {
			appliedAny = true
		}
	}
	if !appliedAny && backupPath != "" {
		_ = os.Remove(backupPath)
	}
	return nil
}

func checkVersionBounds(current, target int) error {
	if current < 0 {
		return fmt.Errorf("migrate: invalid negative schema version %d", current)
	}
	if current > target {
		return fmt.Errorf("%w (schema version %d, supported %d); refusing to open", ErrSchemaTooNew, current, target)
	}
	return nil
}

func openMigrationDB(ctx context.Context, db *sql.DB, dbPath string) (*sql.DB, func(), error) {
	trimmed := strings.TrimSpace(dbPath)
	if trimmed == "" || trimmed == ":memory:" {
		return db, func() {}, nil
	}
	if err := db.PingContext(ctx); err != nil {
		return nil, nil, fmt.Errorf("migrate: ping database: %w", err)
	}
	if _, err := os.Stat(trimmed); err != nil {
		return db, func() {}, nil
	}
	migDB, err := sql.Open("sqlite", immediateMigrationDSN(trimmed))
	if err != nil {
		return nil, nil, fmt.Errorf("migrate: open immediate connection: %w", err)
	}
	migDB.SetMaxOpenConns(1)
	return migDB, func() { _ = migDB.Close() }, nil
}

// SQLiteDSN builds a SQLite file: URI for dbPath with rawQuery parameters.
// For ":memory:" it uses Opaque=":memory:" so url.URL emits "file::memory:?..." instead of "file://:memory:".
func SQLiteDSN(dbPath, rawQuery string) string {
	trimmed := strings.TrimSpace(dbPath)
	if trimmed == ":memory:" {
		return (&url.URL{Scheme: "file", Opaque: ":memory:", RawQuery: rawQuery}).String()
	}
	if trimmed != "" {
		if abs, err := filepath.Abs(trimmed); err == nil {
			trimmed = abs
		}
	}
	p := filepath.ToSlash(trimmed)
	if len(p) >= 2 && p[1] == ':' {
		p = "/" + p
	}
	return (&url.URL{Scheme: "file", Path: p, RawQuery: rawQuery}).String()
}

func immediateMigrationDSN(dbPath string) string {
	q := url.Values{}
	q.Set("_txlock", "immediate")
	q.Add("_pragma", "busy_timeout(5000)")
	return SQLiteDSN(dbPath, q.Encode())
}

// EnsureColumns idempotently adds any missing columns to table inside tx.
// Callers must pass only trusted static table names and column definitions.
func EnsureColumns(tx *sql.Tx, table string, cols [][2]string) error {
	have := make(map[string]bool, len(cols))
	rows, err := tx.Query(`PRAGMA table_info(` + table + `)`)
	if err != nil {
		return fmt.Errorf("migrate: inspect %s columns: %w", table, err)
	}
	for rows.Next() {
		var cid, notnull, pk int
		var name, ctype string
		var dflt sql.NullString
		if err := rows.Scan(&cid, &name, &ctype, &notnull, &dflt, &pk); err != nil {
			_ = rows.Close()
			return fmt.Errorf("migrate: scan %s column: %w", table, err)
		}
		have[name] = true
	}
	rowsErr := rows.Err()
	// Close cursor before running ALTER TABLE on the same single-connection tx.
	_ = rows.Close()
	if rowsErr != nil {
		return fmt.Errorf("migrate: iterate %s columns: %w", table, rowsErr)
	}
	for _, col := range cols {
		if have[col[0]] {
			continue
		}
		if _, err := tx.Exec(`ALTER TABLE ` + table + ` ADD COLUMN ` + col[0] + ` ` + col[1]); err != nil {
			return fmt.Errorf("migrate: add %s.%s: %w", table, col[0], err)
		}
	}
	return nil
}

func validateSteps(steps []Step) error {
	if len(steps) == 0 {
		return errors.New("migrate: at least one migration step is required")
	}
	for i, s := range steps {
		want := i + 1
		if s.Version != want {
			return fmt.Errorf("migrate: step %d (%q) has version %d, want %d", i, s.Name, s.Version, want)
		}
		if strings.TrimSpace(s.Name) == "" {
			return fmt.Errorf("migrate: step %d has an empty name", s.Version)
		}
		if s.Up == nil {
			return fmt.Errorf("migrate: step %d (%s) has a nil Up function", s.Version, s.Name)
		}
	}
	return nil
}

func readUserVersionConn(ctx context.Context, conn *sql.Conn) (int, error) {
	var v int
	if err := conn.QueryRowContext(ctx, "PRAGMA user_version").Scan(&v); err != nil {
		return 0, fmt.Errorf("migrate: read PRAGMA user_version: %w", err)
	}
	return v, nil
}

func readUserVersionTx(tx *sql.Tx) (int, error) {
	var v int
	if err := tx.QueryRow("PRAGMA user_version").Scan(&v); err != nil {
		return 0, fmt.Errorf("migrate: read PRAGMA user_version: %w", err)
	}
	return v, nil
}

func randomSuffix4() string {
	var b [4]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}

func createPreMigrateBackupConn(ctx context.Context, conn *sql.Conn, dbPath string, current int) (string, error) {
	// Timestamp uses no colons so the filename is valid on Windows and POSIX.
	ts := time.Now().UTC().Format("20060102-150405.000000000Z")
	backupPath := fmt.Sprintf("%s.pre-migrate-v%d-%s-%s.bak", dbPath, current, ts, randomSuffix4())
	if _, err := conn.ExecContext(ctx, "VACUUM INTO ?", backupPath); err != nil {
		_ = os.Remove(backupPath)
		return "", fmt.Errorf("migrate: pre-migration backup failed: %w", err)
	}
	if runtime.GOOS != "windows" {
		if err := os.Chmod(backupPath, 0o600); err != nil {
			return "", fmt.Errorf("migrate: set backup permissions: %w", err)
		}
	}
	return backupPath, nil
}

func applyStepConn(ctx context.Context, conn *sql.Conn, step Step, target int) (bool, error) {
	tx, err := conn.BeginTx(ctx, nil)
	if err != nil {
		return false, fmt.Errorf("migrate: begin step %d (%s): %w", step.Version, step.Name, err)
	}
	defer func() { _ = tx.Rollback() }()
	liveVer, err := readUserVersionTx(tx)
	if err != nil {
		return false, err
	}
	if err := checkVersionBounds(liveVer, target); err != nil {
		return false, err
	}
	if liveVer >= step.Version {
		return false, nil
	}
	if err := step.Up(tx); err != nil {
		return false, fmt.Errorf("migrate: step %d (%s): %w", step.Version, step.Name, err)
	}
	if _, err := tx.Exec(fmt.Sprintf("PRAGMA user_version = %d", step.Version)); err != nil {
		return false, fmt.Errorf("migrate: set user_version=%d (%s): %w", step.Version, step.Name, err)
	}
	if err := tx.Commit(); err != nil {
		return false, fmt.Errorf("migrate: commit step %d (%s): %w", step.Version, step.Name, err)
	}
	return true, nil
}
