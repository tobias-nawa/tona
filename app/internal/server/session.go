// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"net/http"
	"sync"
	"time"
)

const (
	sessionLife = 30 * 24 * time.Hour
	maxSessions = 32 // browsers and profiles of one user; the oldest goes first
)

// sessions are random ids that live in memory only. The cookie never carries the token: cookies are not isolated by
// port (RFC 6265, section 8.5), so any other server on 127.0.0.1 a browser visits sees it. A restart of tona-app ends
// every session.
type sessions struct {
	token  [sha256.Size]byte // hash of the app token, so the compare takes the same time for every input
	cookie string
	secure bool
	pairs  *PairStore
	mu     sync.Mutex
	ids    map[string]time.Time // id -> expiry
	now    func() time.Time
}

func newSessions(token, port string, secure bool, pairs *PairStore) *sessions {
	if pairs == nil {
		pairs = NewPairStore()
	}
	return &sessions{
		token:  sha256.Sum256([]byte(token)),
		cookie: "tona_app_" + port, // one name per port, so two instances do not overwrite each other's cookie
		secure: secure,
		pairs:  pairs,
		ids:    map[string]time.Time{},
		now:    time.Now,
	}
}

// login checks the app token or a single-use pairing token and starts a session.
func (s *sessions) login(w http.ResponseWriter, token string) bool {
	got := sha256.Sum256([]byte(token))
	validApp := subtle.ConstantTimeCompare(got[:], s.token[:]) == 1
	if !validApp && !s.pairs.Redeem(token) {
		return false
	}
	var b [32]byte
	if _, err := rand.Read(b[:]); err != nil {
		return false
	}
	id := hex.EncodeToString(b[:])
	s.mu.Lock()
	s.prune()
	s.ids[id] = s.now().Add(sessionLife)
	s.mu.Unlock()
	http.SetCookie(w, &http.Cookie{
		Name: s.cookie, Value: id, Path: "/", MaxAge: int(sessionLife.Seconds()),
		HttpOnly: true, Secure: s.secure, SameSite: http.SameSiteStrictMode,
	})
	return true
}

// count returns the number of active non-expired sessions.
func (s *sessions) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	for id, exp := range s.ids {
		if !now.Before(exp) {
			delete(s.ids, id)
		}
	}
	return len(s.ids)
}

// revokeAll immediately invalidates every active session and clears the current cookie.
func (s *sessions) revokeAll(w http.ResponseWriter) int {
	s.mu.Lock()
	n := len(s.ids)
	clear(s.ids)
	s.mu.Unlock()
	http.SetCookie(w, &http.Cookie{
		Name: s.cookie, Value: "", Path: "/", MaxAge: -1,
		HttpOnly: true, Secure: s.secure, SameSite: http.SameSiteStrictMode,
	})
	return n
}

// valid reports whether the request carries a live session.
func (s *sessions) valid(r *http.Request) bool {
	c, err := r.Cookie(s.cookie)
	if err != nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	exp, ok := s.ids[c.Value]
	if !ok || !s.now().Before(exp) {
		delete(s.ids, c.Value)
		return false
	}
	return true
}

func (s *sessions) logout(w http.ResponseWriter, r *http.Request) {
	if c, err := r.Cookie(s.cookie); err == nil {
		s.mu.Lock()
		delete(s.ids, c.Value)
		s.mu.Unlock()
	}
	http.SetCookie(w, &http.Cookie{
		Name: s.cookie, Value: "", Path: "/", MaxAge: -1, HttpOnly: true, Secure: s.secure, SameSite: http.SameSiteStrictMode,
	})
}

// prune drops expired sessions and, above the cap, the one that expires first. The caller holds mu.
func (s *sessions) prune() {
	now := s.now()
	oldest, first := "", time.Time{}
	for id, exp := range s.ids {
		if !now.Before(exp) {
			delete(s.ids, id)
			continue
		}
		if oldest == "" || exp.Before(first) {
			oldest, first = id, exp
		}
	}
	if len(s.ids) >= maxSessions {
		delete(s.ids, oldest)
	}
}

// require answers 401 to a request without a session.
func (s *sessions) require(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if !s.valid(r) {
			writeError(w, http.StatusUnauthorized, "signed_out", "Open the link that tona-app prints to sign in.")
			return
		}
		next(w, r)
	}
}
