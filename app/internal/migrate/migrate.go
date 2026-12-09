// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

// Package migrate runs forward-only, transactional SQLite schema migrations tracked by PRAGMA user_version.
package migrate

import (
	"database/sql"
	"errors"
	"fmt"
	"os"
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
// creates an atomic VACUUM INTO backup before upgrading an existing versioned database, and applies pending steps.
func Run(db *sql.DB, dbPath string, steps []Step) error {
	if db == nil {
		return errors.New("migrate: nil database")
	}
	if err := validateSteps(steps); err != nil {
		return err
	}
	current, err := readUserVersion(db)
	if err != nil {
		return err
	}
	target := len(steps)
	if current < 0 {
		return fmt.Errorf("migrate: invalid negative schema version %d", current)
	}
	if current > target {
		return fmt.Errorf("%w (schema version %d, supported %d); refusing to open", ErrSchemaTooNew, current, target)
	}
	if current == target {
		return nil
	}
	if current > 0 && strings.TrimSpace(dbPath) != "" {
		if err := createPreMigrateBackup(db, dbPath, current); err != nil {
			return err
		}
	}
	for _, step := range steps[current:] {
		if err := applyStep(db, step); err != nil {
			return err
		}
	}
	return nil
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

func readUserVersion(db *sql.DB) (int, error) {
	var v int
	if err := db.QueryRow("PRAGMA user_version").Scan(&v); err != nil {
		return 0, fmt.Errorf("migrate: read PRAGMA user_version: %w", err)
	}
	return v, nil
}

func createPreMigrateBackup(db *sql.DB, dbPath string, current int) error {
	// Timestamp uses no colons so the filename is valid on Windows and POSIX.
	ts := time.Now().UTC().Format("20060102-150405.000000000Z")
	backupPath := fmt.Sprintf("%s.pre-migrate-v%d-%s.bak", dbPath, current, ts)
	if _, err := db.Exec("VACUUM INTO ?", backupPath); err != nil {
		_ = os.Remove(backupPath)
		return fmt.Errorf("migrate: pre-migration backup failed: %w", err)
	}
	if runtime.GOOS != "windows" {
		if err := os.Chmod(backupPath, 0o600); err != nil {
			return fmt.Errorf("migrate: set backup permissions: %w", err)
		}
	}
	return nil
}

func applyStep(db *sql.DB, step Step) error {
	tx, err := db.Begin()
	if err != nil {
		return fmt.Errorf("migrate: begin step %d (%s): %w", step.Version, step.Name, err)
	}
	defer func() { _ = tx.Rollback() }()
	if err := step.Up(tx); err != nil {
		return fmt.Errorf("migrate: step %d (%s): %w", step.Version, step.Name, err)
	}
	if _, err := tx.Exec(fmt.Sprintf("PRAGMA user_version = %d", step.Version)); err != nil {
		return fmt.Errorf("migrate: set user_version=%d (%s): %w", step.Version, step.Name, err)
	}
	if err := tx.Commit(); err != nil {
		return fmt.Errorf("migrate: commit step %d (%s): %w", step.Version, step.Name, err)
	}
	return nil
}
