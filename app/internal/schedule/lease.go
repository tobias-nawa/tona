// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"context"
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"fmt"
	"os"
	"time"
)

// DefaultLeaseTTL bounds how long a claimed due job stays leased to one process before another may recover it.
const DefaultLeaseTTL = 10 * time.Minute

// leaseTimeLayout uses fixed-width 9-digit fractional UTC timestamps so SQL string comparisons match time order.
const leaseTimeLayout = "2006-01-02T15:04:05.000000000Z"

// NewLeaseOwner returns a unique process-scoped owner identifier for SQLite job lease claims.
func NewLeaseOwner(prefix string) string {
	var b [6]byte
	_, _ = rand.Read(b[:])
	return fmt.Sprintf("%s:%d:%s", prefix, os.Getpid(), hex.EncodeToString(b[:]))
}

func fmtLeaseTime(t time.Time) string {
	if t.IsZero() {
		return ""
	}
	return t.UTC().Format(leaseTimeLayout)
}

func (s *Store) withImmediateTx(fn func(ctx context.Context, conn *sql.Conn) error) error {
	ctx := context.Background()
	conn, err := s.db.Conn(ctx)
	if err != nil {
		return err
	}
	defer conn.Close()
	if _, err := conn.ExecContext(ctx, `BEGIN IMMEDIATE`); err != nil {
		return err
	}
	if err := fn(ctx, conn); err != nil {
		_, _ = conn.ExecContext(ctx, `ROLLBACK`)
		return err
	}
	if _, err := conn.ExecContext(ctx, `COMMIT`); err != nil {
		_, _ = conn.ExecContext(ctx, `ROLLBACK`)
		return err
	}
	return nil
}

// ClaimJob atomically leases a due job for expectedDueAt using BEGIN IMMEDIATE so concurrent
// tona-app and tona-agent processes never execute or skip-advance the same occurrence twice.
func (s *Store) ClaimJob(jobID, owner string, expectedDueAt, now time.Time, ttl time.Duration) (bool, error) {
	if !idPattern.MatchString(jobID) || owner == "" {
		return false, ErrInvalid
	}
	if ttl <= 0 {
		ttl = DefaultLeaseTTL
	}
	nowUTC := now.UTC()
	if nowUTC.IsZero() {
		nowUTC = s.now()
	}
	until := nowUTC.Add(ttl)
	s.mu.Lock()
	defer s.mu.Unlock()
	claimed := false
	err := s.withImmediateTx(func(ctx context.Context, conn *sql.Conn) error {
		res, err := conn.ExecContext(ctx, `UPDATE jobs
			SET claimed_by = ?, claimed_until = ?, updated_at = ?
			WHERE id = ? AND done = 0 AND paused = 0 AND due_at = ?
			  AND (claimed_until = '' OR claimed_until <= ?)`,
			owner, fmtLeaseTime(until), fmtTime(s.now()), jobID, fmtTime(expectedDueAt), fmtLeaseTime(nowUTC))
		if err != nil {
			return err
		}
		n, err := res.RowsAffected()
		if err != nil {
			return err
		}
		claimed = n == 1
		return nil
	})
	return claimed, err
}

// ReleaseJobClaim clears an active lease held by owner (used when dispatch cannot proceed).
func (s *Store) ReleaseJobClaim(jobID, owner string) error {
	if !idPattern.MatchString(jobID) || owner == "" {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	_, err := s.db.Exec(`UPDATE jobs SET claimed_by = '', claimed_until = '' WHERE id = ? AND claimed_by = ?`, jobID, owner)
	return err
}
