// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/tobias-nawa/tona/app/internal/devices"
)

const (
	sessionLife = 30 * 24 * time.Hour
	maxSessions = 32 // browsers and profiles of one user; the oldest goes first
)

type deviceIDContextKey struct{}

func withDeviceID(r *http.Request, id string) *http.Request {
	return r.WithContext(context.WithValue(r.Context(), deviceIDContextKey{}, id))
}

func currentDeviceID(ctx context.Context) string {
	id, _ := ctx.Value(deviceIDContextKey{}).(string)
	return id
}

// isPairedDeviceRequest reports whether the request authenticated as a paired mobile device rather than a local browser.
func isPairedDeviceRequest(r *http.Request) bool {
	return currentDeviceID(r.Context()) != ""
}

func (s *api) sessionRoutes(r RouteRegistrar) {
	r.HandlePublic("POST /api/session", s.loginSession)
	r.HandleScoped("GET /api/session", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	})
	r.HandlePublic("DELETE /api/session", func(w http.ResponseWriter, req *http.Request) {
		s.sessions.logout(w, req)
		w.WriteHeader(http.StatusNoContent)
	})
}

type sessionEntry struct {
	expires  time.Time
	deviceID string // non-empty when created from a paired device or persistent device token
}

// sessions are random ids kept in memory; a browser sign-in is also stored on disk, as a keyed hash with its expiry
// only (SessionStore), so an open tab survives a restart while the app token is unchanged. The cookie never carries the app or device token:
// cookies are not isolated by port (RFC 6265, section 8.5), so any other server on 127.0.0.1 a browser
// visits sees it. Paired mobile devices reconnect seamlessly across restarts using hashed device tokens
// stored in devices.db (#710).
type sessions struct {
	token    [sha256.Size]byte // hash of the app token, so the compare takes the same time for every input
	cookie   string
	secure   bool
	pairs    *PairStore
	revokeMu sync.Mutex // serializes device session issuance against single-device and revoke-all revocation
	mu       sync.Mutex
	devices  *devices.Store
	ids      map[string]sessionEntry // session id -> expiry + optional device_id
	store    *SessionStore           // nil: browser sessions end with the process
	now      func() time.Time
}

func newSessions(token, port string, secure bool, pairs *PairStore, devStore *devices.Store, store *SessionStore) *sessions {
	if pairs == nil {
		pairs = NewPairStore()
	}
	return &sessions{
		token:   sha256.Sum256([]byte(token)),
		cookie:  "tona_app_" + port, // one name per port, so two instances do not overwrite each other's cookie
		secure:  secure,
		pairs:   pairs,
		devices: devStore,
		store:   store,
		ids:     map[string]sessionEntry{},
		now:     time.Now,
	}
}

func (s *sessions) deviceStore() *devices.Store {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.devices
}

// setDevices swaps the devices store after live workspace restore, clears pending pairing tokens,
// and evicts device-bound sessions that belonged to the previous workspace while keeping unbound
// local browser sessions active.
func (s *sessions) setDevices(devStore *devices.Store) {
	s.revokeMu.Lock()
	defer s.revokeMu.Unlock()
	s.pairs.Clear()
	s.mu.Lock()
	defer s.mu.Unlock()
	s.devices = devStore
	for id, e := range s.ids {
		if e.deviceID != "" {
			delete(s.ids, id)
		}
	}
}

func (s *sessions) isMasterToken(token string) bool {
	got := sha256.Sum256([]byte(token))
	return subtle.ConstantTimeCompare(got[:], s.token[:]) == 1
}

// issueSession mints a new random in-memory session cookie optionally bound to deviceID.
func (s *sessions) issueSession(w http.ResponseWriter, deviceID string) bool {
	var b [32]byte
	if _, err := rand.Read(b[:]); err != nil {
		return false
	}
	id := hex.EncodeToString(b[:])
	s.mu.Lock()
	s.prune()
	expires := s.now().Add(sessionLife)
	s.ids[id] = sessionEntry{expires: expires, deviceID: deviceID}
	s.mu.Unlock()
	if s.store != nil && deviceID == "" {
		// A failed write only costs the survival of this session across a restart.
		_ = s.store.Add(id, expires, s.now())
	}
	http.SetCookie(w, &http.Cookie{
		Name: s.cookie, Value: id, Path: "/", MaxAge: int(sessionLife.Seconds()),
		HttpOnly: true, Secure: s.secure, SameSite: http.SameSiteStrictMode,
	})
	return true
}

func (s *sessions) clearCookie(w http.ResponseWriter) {
	http.SetCookie(w, &http.Cookie{
		Name: s.cookie, Value: "", Path: "/", MaxAge: -1,
		HttpOnly: true, Secure: s.secure, SameSite: http.SameSiteStrictMode,
	})
}

// count returns the number of active non-expired sessions.
func (s *sessions) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	for id, e := range s.ids {
		if !now.Before(e.expires) {
			delete(s.ids, id)
		}
	}
	return len(s.ids)
}

// issueDeviceSession verifies deviceID is still active under revokeMu before minting a session cookie,
// closing the TOCTOU window between Authenticate and concurrent device revocation.
func (s *sessions) issueDeviceSession(w http.ResponseWriter, deviceID string) (issued bool, active bool) {
	s.revokeMu.Lock()
	defer s.revokeMu.Unlock()
	if devStore := s.deviceStore(); devStore != nil && deviceID != "" {
		ok, err := devStore.IsActive(deviceID)
		if err != nil || !ok {
			return false, false
		}
	}
	return s.issueSession(w, deviceID), true
}

type pairRedeemResult struct {
	redeemed    bool
	unbound     bool
	sessionOK   bool
	device      devices.Device
	deviceToken string
	err         error
}

// createPairToken mints a pairing token under revokeMu so a concurrently revoked device cannot
// leave behind a live pairing code after revocation completes.
func (s *sessions) createPairToken(creatorDeviceID string) (string, time.Time, bool, error) {
	s.revokeMu.Lock()
	defer s.revokeMu.Unlock()
	if creatorDeviceID != "" {
		if devStore := s.deviceStore(); devStore != nil {
			active, err := devStore.IsActive(creatorDeviceID)
			if err != nil {
				return "", time.Time{}, false, err
			}
			if !active {
				return "", time.Time{}, false, nil
			}
		}
	}
	tok, exp, err := s.pairs.CreateFor(creatorDeviceID)
	if err != nil {
		return "", time.Time{}, true, err
	}
	return tok, exp, true, nil
}

// redeemPair atomically redeems a pairing token, creates the paired device record, and issues
// its session cookie under revokeMu so revokeAll, single-device revoke, and restore cannot race
// with an in-flight pairing exchange.
func (s *sessions) redeemPair(w http.ResponseWriter, tok, name, platform string) pairRedeemResult {
	s.revokeMu.Lock()
	defer s.revokeMu.Unlock()
	if !s.pairs.Redeem(tok) {
		return pairRedeemResult{}
	}
	devStore := s.deviceStore()
	if devStore == nil {
		return pairRedeemResult{
			redeemed:  true,
			unbound:   true,
			sessionOK: s.issueSession(w, ""),
		}
	}
	dev, rawToken, err := devStore.Create(name, platform)
	if err != nil {
		return pairRedeemResult{redeemed: true, err: err}
	}
	return pairRedeemResult{
		redeemed:    true,
		sessionOK:   s.issueSession(w, dev.ID),
		device:      dev,
		deviceToken: rawToken,
	}
}

// revokeDeviceWithStore atomically revokes deviceID in devices.db, invalidates any pairing tokens
// it created, and evicts its sessions under revokeMu.
func (s *sessions) revokeDeviceWithStore(deviceID string) (found bool, evicted int, err error) {
	s.revokeMu.Lock()
	defer s.revokeMu.Unlock()
	devStore := s.deviceStore()
	if devStore == nil {
		return false, 0, nil
	}
	found, err = devStore.Revoke(deviceID)
	if err != nil || !found {
		return found, 0, err
	}
	s.pairs.RevokeByCreator(deviceID)
	return true, s.revokeDevice(deviceID), nil
}

// revokeDevice immediately evicts every in-memory session bound to deviceID.
func (s *sessions) revokeDevice(deviceID string) int {
	if deviceID == "" {
		return 0
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	evicted := 0
	for id, e := range s.ids {
		if e.deviceID == deviceID {
			delete(s.ids, id)
			evicted++
		}
	}
	return evicted
}

// revokeAll clears pending pairing tokens and revokes all persistent device tokens before clearing
// in-memory sessions, preventing concurrent logins or pairing exchanges from surviving revocation.
func (s *sessions) revokeAll(w http.ResponseWriter) (int, int, error) {
	s.revokeMu.Lock()
	defer s.revokeMu.Unlock()
	s.pairs.Clear()
	var revDevices int
	if devStore := s.deviceStore(); devStore != nil {
		var err error
		revDevices, err = devStore.RevokeAll()
		if err != nil {
			return 0, 0, err
		}
	}
	s.mu.Lock()
	n := len(s.ids)
	clear(s.ids)
	s.mu.Unlock()
	if s.store != nil {
		s.store.Clear()
	}
	s.clearCookie(w)
	return n, revDevices, nil
}

// authenticate checks the session cookie first, then an Authorization: Bearer tona_dev_... header.
// It returns the bound device ID (empty for master-token browser sessions) and whether auth succeeded.
func (s *sessions) authenticate(r *http.Request) (string, bool) {
	if devID, ok := s.authenticateCookie(r); ok {
		return devID, true
	}
	return s.authenticateBearer(r)
}

func (s *sessions) authenticateCookie(r *http.Request) (string, bool) {
	c, err := r.Cookie(s.cookie)
	if err != nil {
		return "", false
	}
	s.mu.Lock()
	e, ok := s.ids[c.Value]
	if !ok && s.store != nil {
		// Signed in before a restart: the disk knows the keyed hash of this id.
		if exp, found := s.store.Lookup(c.Value, s.now()); found {
			e, ok = sessionEntry{expires: exp}, true
			s.ids[c.Value] = e
		}
	}
	if !ok || !s.now().Before(e.expires) {
		delete(s.ids, c.Value)
		s.mu.Unlock()
		return "", false
	}
	devStore := s.devices
	s.mu.Unlock()
	if e.deviceID != "" && devStore != nil {
		active, err := devStore.IsActive(e.deviceID)
		if err != nil || !active {
			s.mu.Lock()
			delete(s.ids, c.Value)
			s.mu.Unlock()
			return "", false
		}
		_ = devStore.TouchThrottled(e.deviceID)
	}
	return e.deviceID, true
}

func (s *sessions) authenticateBearer(r *http.Request) (string, bool) {
	tok, ok := parseBearerToken(r.Header.Get("Authorization"))
	if !ok || !devices.IsDeviceToken(tok) {
		return "", false
	}
	devStore := s.deviceStore()
	if devStore == nil {
		return "", false
	}
	dev, valid, err := devStore.Authenticate(tok, false)
	if err != nil || !valid {
		return "", false
	}
	return dev.ID, true
}

func parseBearerToken(header string) (string, bool) {
	if len(header) < 8 || !strings.EqualFold(header[:7], "Bearer ") {
		return "", false
	}
	tok := strings.TrimSpace(header[7:])
	return tok, tok != ""
}

// valid reports whether the request carries a live session or valid persistent device token.
func (s *sessions) valid(r *http.Request) bool {
	_, ok := s.authenticate(r)
	return ok
}

func (s *sessions) logout(w http.ResponseWriter, r *http.Request) {
	if c, err := r.Cookie(s.cookie); err == nil {
		s.mu.Lock()
		delete(s.ids, c.Value)
		s.mu.Unlock()
		if s.store != nil {
			s.store.Delete(c.Value)
		}
	}
	s.clearCookie(w)
}

// prune drops expired sessions and, above the cap, the one that expires first. The caller holds mu.
func (s *sessions) prune() {
	now := s.now()
	oldest, first := "", time.Time{}
	for id, e := range s.ids {
		if !now.Before(e.expires) {
			delete(s.ids, id)
			continue
		}
		if oldest == "" || e.expires.Before(first) {
			oldest, first = id, e.expires
		}
	}
	if len(s.ids) >= maxSessions {
		delete(s.ids, oldest)
	}
}

// require answers 401 to a request without a live session or valid persistent device token.
func (s *sessions) require(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		devID, ok := s.authenticate(r)
		if !ok {
			writeError(w, http.StatusUnauthorized, "signed_out", "Open the link that tona-app prints to sign in.")
			return
		}
		if devID != "" {
			r = withDeviceID(r, devID)
		}
		next(w, r)
	}
}
