// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"database/sql"
	"errors"
	"regexp"
	"sync"
	"time"
)

// IdempotencyTTL matches the sync idempotency window so mobile retry logic has one rule.
const IdempotencyTTL = 30 * 24 * time.Hour

// ErrIdempotencyConflict means the key was already used for different file content.
var ErrIdempotencyConflict = errors.New("idempotency key was used with different content")

// ErrInvalidIdempotencyKey means the key is not 8-64 characters of [A-Za-z0-9_-].
var ErrInvalidIdempotencyKey = errors.New("invalid idempotency key")

var idempotencyKeyRE = regexp.MustCompile(`^[A-Za-z0-9_-]{8,64}$`)

// ValidIdempotencyKey reports whether key matches the upload idempotency contract.
func ValidIdempotencyKey(key string) bool { return idempotencyKeyRE.MatchString(key) }

const ddlV3UploadIdempotency = `
CREATE TABLE IF NOT EXISTS upload_idempotency (
	owner TEXT NOT NULL,
	idem_key TEXT NOT NULL,
	doc_id TEXT NOT NULL,
	sha256 TEXT NOT NULL,
	created_at TEXT NOT NULL,
	PRIMARY KEY(owner, idem_key)
);
CREATE INDEX IF NOT EXISTS idx_upload_idempotency_created ON upload_idempotency(created_at);
`

type insertHookKey struct{}

// idemFlight lets a repeat request wait for the first request's insert instead of starting a second ingest.
type idemFlight struct {
	sha      string
	inserted chan struct{} // closed once docID is known or the ingest ended
	once     sync.Once
	docID    string
	err      error
}

func (f *idemFlight) setID(id string) {
	f.once.Do(func() {
		f.docID = id
		close(f.inserted)
	})
}

type idemFlights struct {
	mu sync.Mutex
	m  map[string]*idemFlight
}

// IngestIdempotent ingests data once per (owner, key). A repeat returns the stored document in its current
// state with replayed=true. The ingest runs detached from ctx cancellation so a client that gave up still
// leaves a finished document for its retry to find.
func (s *Store) IngestIdempotent(ctx context.Context, owner, key, origName string, data []byte, parser Parser) (doc Document, replayed bool, err error) {
	if !ValidIdempotencyKey(key) {
		return Document{}, false, ErrInvalidIdempotencyKey
	}
	sha := sha256Hex(data)
	fk := owner + "\x00" + key
	s.flights.mu.Lock()
	if fl, ok := s.flights.m[fk]; ok {
		s.flights.mu.Unlock()
		return s.awaitFlight(ctx, fl, sha)
	}
	if prev, found, err := s.lookupIdempotency(owner, key); err != nil || found {
		s.flights.mu.Unlock()
		if err != nil {
			return Document{}, false, err
		}
		return s.replayStored(prev, sha)
	}
	fl := &idemFlight{sha: sha, inserted: make(chan struct{})}
	if s.flights.m == nil {
		s.flights.m = map[string]*idemFlight{}
	}
	s.flights.m[fk] = fl
	s.flights.mu.Unlock()
	defer func() {
		fl.setID("")
		s.flights.mu.Lock()
		delete(s.flights.m, fk)
		s.flights.mu.Unlock()
	}()

	hook := func(id string) {
		if err := s.recordIdempotency(owner, key, id, sha); err == nil {
			fl.setID(id)
		}
	}
	dctx := context.WithValue(context.WithoutCancel(ctx), insertHookKey{}, hook)
	doc, err = s.Ingest(dctx, origName, data, parser)
	if err != nil {
		fl.err = err
		return Document{}, false, err
	}
	// Auto-attached versions and tabular files do not pass the insert hook; record them here.
	if _, found, _ := s.lookupIdempotency(owner, key); !found {
		_ = s.recordIdempotency(owner, key, doc.ID, sha)
	}
	fl.setID(doc.ID)
	return doc, false, nil
}

func (s *Store) awaitFlight(ctx context.Context, fl *idemFlight, sha string) (Document, bool, error) {
	select {
	case <-fl.inserted:
	case <-ctx.Done():
		return Document{}, false, ctx.Err()
	}
	if fl.sha != sha {
		return Document{}, false, ErrIdempotencyConflict
	}
	if fl.docID == "" {
		if fl.err != nil {
			return Document{}, false, fl.err
		}
		return Document{}, false, errors.New("first upload did not create a document")
	}
	d, err := s.Get(fl.docID)
	return d, true, err
}

func (s *Store) replayStored(prev idemRow, sha string) (Document, bool, error) {
	if prev.sha != sha {
		return Document{}, false, ErrIdempotencyConflict
	}
	d, err := s.Get(prev.docID)
	return d, true, err
}

type idemRow struct{ docID, sha string }

func (s *Store) lookupIdempotency(owner, key string) (idemRow, bool, error) {
	var r idemRow
	cutoff := time.Now().Add(-IdempotencyTTL).UTC().Format(time.RFC3339)
	err := s.db.QueryRow(`SELECT doc_id, sha256 FROM upload_idempotency WHERE owner = ? AND idem_key = ? AND created_at >= ?`,
		owner, key, cutoff).Scan(&r.docID, &r.sha)
	if errors.Is(err, sql.ErrNoRows) {
		return r, false, nil
	}
	return r, err == nil, err
}

func (s *Store) recordIdempotency(owner, key, docID, sha string) error {
	now := time.Now().UTC()
	cutoff := now.Add(-IdempotencyTTL).Format(time.RFC3339)
	if _, err := s.db.Exec(`DELETE FROM upload_idempotency WHERE created_at < ?`, cutoff); err != nil {
		return err
	}
	_, err := s.db.Exec(`INSERT OR REPLACE INTO upload_idempotency(owner, idem_key, doc_id, sha256, created_at) VALUES(?,?,?,?,?)`,
		owner, key, docID, sha, now.Format(time.RFC3339))
	return err
}

// notifyInserted tells an idempotent ingest which row the upload created.
func notifyInserted(ctx context.Context, id string) {
	if h, ok := ctx.Value(insertHookKey{}).(func(string)); ok {
		h(id)
	}
}
