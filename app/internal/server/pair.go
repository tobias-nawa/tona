// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"crypto/sha256"
	"crypto/subtle"
	"sync"
	"time"
)

const (
	// pairTokenLife is how long a single-use phone pairing QR code stays valid.
	pairTokenLife = 5 * time.Minute
	// maxPairTokens bounds in-memory pairing tokens; the earliest-expiring entry is evicted first.
	maxPairTokens = 16
)

type pairEntry struct {
	hash            [sha256.Size]byte
	expires         time.Time
	creatorDeviceID string
}

// PairStore holds short-lived, single-use 256-bit pairing tokens in memory.
type PairStore struct {
	mu      sync.Mutex
	entries []pairEntry
	now     func() time.Time
}

// NewPairStore creates an empty in-memory store for single-use pairing tokens.
func NewPairStore() *PairStore {
	return &PairStore{now: time.Now}
}

// Create mints a fresh 256-bit hex pairing token valid for pairTokenLife with no creator device binding.
func (p *PairStore) Create() (string, time.Time, error) {
	return p.CreateFor("")
}

// CreateFor mints a fresh 256-bit hex pairing token valid for pairTokenLife and records the optional creator device ID.
func (p *PairStore) CreateFor(creatorDeviceID string) (string, time.Time, error) {
	tok, err := NewToken()
	if err != nil {
		return "", time.Time{}, err
	}
	hash := sha256.Sum256([]byte(tok))
	p.mu.Lock()
	defer p.mu.Unlock()
	now := p.now()
	p.pruneLocked(now)
	if len(p.entries) >= maxPairTokens {
		p.evictOldestLocked()
	}
	exp := now.Add(pairTokenLife)
	p.entries = append(p.entries, pairEntry{hash: hash, expires: exp, creatorDeviceID: creatorDeviceID})
	return tok, exp, nil
}

// Clear invalidates all active pairing tokens immediately.
func (p *PairStore) Clear() {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	clear(p.entries)
	p.entries = p.entries[:0]
}

// RevokeByCreator invalidates all active pairing tokens minted by creatorDeviceID.
func (p *PairStore) RevokeByCreator(creatorDeviceID string) {
	if p == nil || creatorDeviceID == "" {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	kept := p.entries[:0]
	for _, e := range p.entries {
		if e.creatorDeviceID != creatorDeviceID {
			kept = append(kept, e)
		}
	}
	clear(p.entries[len(kept):])
	p.entries = kept
}

// Redeem checks token in constant time across active entries and deletes it immediately on first match.
func (p *PairStore) Redeem(token string) bool {
	if !tokenPattern.MatchString(token) {
		return false
	}
	want := sha256.Sum256([]byte(token))
	p.mu.Lock()
	defer p.mu.Unlock()
	now := p.now()
	p.pruneLocked(now)
	matchIdx := -1
	for i := range p.entries {
		if subtle.ConstantTimeCompare(want[:], p.entries[i].hash[:]) == 1 {
			matchIdx = i
		}
	}
	if matchIdx < 0 {
		return false
	}
	p.entries = append(p.entries[:matchIdx], p.entries[matchIdx+1:]...)
	return true
}

func (p *PairStore) pruneLocked(now time.Time) {
	kept := p.entries[:0]
	for _, e := range p.entries {
		if now.Before(e.expires) {
			kept = append(kept, e)
		}
	}
	p.entries = kept
}

func (p *PairStore) evictOldestLocked() {
	if len(p.entries) == 0 {
		return
	}
	oldest := 0
	for i := 1; i < len(p.entries); i++ {
		if p.entries[i].expires.Before(p.entries[oldest].expires) {
			oldest = i
		}
	}
	p.entries = append(p.entries[:oldest], p.entries[oldest+1:]...)
}
