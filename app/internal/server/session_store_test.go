// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"testing/fstest"
	"time"
)

// restartable is the app as a user sees it across a restart: the session file stays, everything in memory is new.
type restartable struct {
	t     *testing.T
	path  string
	token string
}

func (r *restartable) start() (*api, http.Handler, *SessionStore) {
	r.t.Helper()
	store, err := OpenSessionStore(r.path, r.token)
	if err != nil {
		r.t.Fatal(err)
	}
	r.t.Cleanup(func() { _ = store.Close() })
	web := fstest.MapFS{"index.html": {Data: []byte("<!doctype html><title>tona</title>")}}
	s, h := newServer(Config{Port: testPort, Token: r.token, Web: web, SessionStore: store})
	return s, h, store
}

func (r *restartable) request(method, path, body string, cookie *http.Cookie) *http.Request {
	req := httptest.NewRequest(method, "http://"+testHost+path, strings.NewReader(body))
	req.Host = testHost
	req.Header.Set("X-Tona-App", "1")
	req.Header.Set("Sec-Fetch-Site", "same-origin")
	if method != http.MethodGet {
		req.Header.Set("Origin", testOrigin)
		req.Header.Set("Content-Type", "application/json")
	}
	if cookie != nil {
		req.AddCookie(cookie)
	}
	return req
}

func (r *restartable) signIn(h http.Handler) *http.Cookie {
	r.t.Helper()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, r.request(http.MethodPost, "/api/session", `{"token":"`+r.token+`"}`, nil))
	if rec.Code != http.StatusNoContent {
		r.t.Fatalf("sign in: %d %s", rec.Code, rec.Body)
	}
	for _, c := range rec.Result().Cookies() {
		if c.Name == "tona_app_"+testPort {
			return c
		}
	}
	r.t.Fatal("no session cookie")
	return nil
}

func (r *restartable) status(h http.Handler, cookie *http.Cookie) int {
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, r.request(http.MethodGet, "/api/session", "", cookie))
	return rec.Code
}

func newRestartable(t *testing.T) *restartable {
	t.Helper()
	return &restartable{t: t, path: filepath.Join(t.TempDir(), "config", "app-sessions.db"), token: testToken}
}

func TestSessionSurvivesRestart(t *testing.T) {
	r := newRestartable(t)
	_, h1, store1 := r.start()
	cookie := r.signIn(h1)
	if got := r.status(h1, cookie); got != http.StatusNoContent {
		t.Fatalf("before the restart: %d", got)
	}
	_ = store1.Close()

	_, h2, _ := r.start() // a new process: no session in memory
	if got := r.status(h2, cookie); got != http.StatusNoContent {
		t.Fatalf("after the restart the same cookie must still sign in: %d", got)
	}
	if got := r.status(h2, &http.Cookie{Name: cookie.Name, Value: strings.Repeat("0", len(cookie.Value))}); got != http.StatusUnauthorized {
		t.Fatalf("an unknown session id must stay signed out: %d", got)
	}
}

func TestSessionCookieStaysHardened(t *testing.T) {
	r := newRestartable(t)
	_, h, _ := r.start()
	c := r.signIn(h)
	if !c.HttpOnly || c.SameSite != http.SameSiteStrictMode {
		t.Fatalf("cookie must be HttpOnly and SameSite=Strict: %+v", c)
	}
}

func TestSessionFileHoldsNoRawIDOrToken(t *testing.T) {
	r := newRestartable(t)
	_, h, store := r.start()
	cookie := r.signIn(h)
	_ = store.Close() // checkpoints the WAL into the main file
	for _, name := range []string{r.path, r.path + "-wal"} {
		raw, err := os.ReadFile(name)
		if err != nil {
			continue
		}
		if bytes.Contains(raw, []byte(cookie.Value)) {
			t.Fatalf("%s holds the raw session id", name)
		}
		if bytes.Contains(raw, []byte(r.token)) {
			t.Fatalf("%s holds the app token", name)
		}
	}
	if runtime.GOOS == "windows" {
		return
	}
	if fi, err := os.Stat(r.path); err != nil || fi.Mode().Perm() != 0o600 {
		t.Fatalf("session file mode: %v %v", fi, err)
	}
	if fi, err := os.Stat(filepath.Dir(r.path)); err != nil || fi.Mode().Perm() != 0o700 {
		t.Fatalf("session directory mode: %v %v", fi, err)
	}
}

func TestRotatedTokenEndsStoredSessions(t *testing.T) {
	r := newRestartable(t)
	_, h1, store1 := r.start()
	cookie := r.signIn(h1)
	_ = store1.Close()

	r.token = strings.Repeat("cd", 32) // tona-app --new-token
	_, h2, _ := r.start()
	if got := r.status(h2, cookie); got != http.StatusUnauthorized {
		t.Fatalf("a session of the old token must not survive a new token: %d", got)
	}
	// And it does not come back when the old token is restored: the new start deleted the rows.
	r.token = testToken
	_, h3, _ := r.start()
	if got := r.status(h3, cookie); got != http.StatusUnauthorized {
		t.Fatalf("rows of a replaced token were not deleted: %d", got)
	}
}

func TestStoredSessionExpires(t *testing.T) {
	r := newRestartable(t)
	_, h1, store1 := r.start()
	cookie := r.signIn(h1)
	_ = store1.Close()

	s2, h2, store2 := r.start()
	if _, ok := store2.Lookup(cookie.Value, time.Now()); !ok {
		t.Fatal("the stored session is missing before its expiry")
	}
	s2.sessions.now = func() time.Time { return time.Now().Add(sessionLife + time.Minute) }
	if got := r.status(h2, cookie); got != http.StatusUnauthorized {
		t.Fatalf("an expired stored session must be refused: %d", got)
	}
}

func TestSignOutAndRevokeAllEndStoredSessions(t *testing.T) {
	r := newRestartable(t)
	_, h1, store1 := r.start()
	a, b := r.signIn(h1), r.signIn(h1)
	rec := httptest.NewRecorder()
	h1.ServeHTTP(rec, r.request(http.MethodDelete, "/api/session", "", a))
	if rec.Code != http.StatusNoContent {
		t.Fatalf("sign out: %d", rec.Code)
	}
	_ = store1.Close()

	_, h2, store2 := r.start()
	if got := r.status(h2, a); got != http.StatusUnauthorized {
		t.Fatalf("a signed-out session came back after a restart: %d", got)
	}
	if got := r.status(h2, b); got != http.StatusNoContent {
		t.Fatalf("the other session must remain: %d", got)
	}
	rec = httptest.NewRecorder()
	h2.ServeHTTP(rec, r.request(http.MethodPost, "/api/sessions/revoke-all", "{}", b))
	if rec.Code >= 300 {
		t.Fatalf("revoke all: %d %s", rec.Code, rec.Body)
	}
	_ = store2.Close()
	_, h3, _ := r.start()
	if got := r.status(h3, b); got != http.StatusUnauthorized {
		t.Fatalf("revoke-all left a stored session: %d", got)
	}
}

func TestSessionStoreRefusesAnEmptyToken(t *testing.T) {
	if _, err := OpenSessionStore(filepath.Join(t.TempDir(), "s.db"), ""); err == nil {
		t.Fatal("an empty token would make the stored hashes guessable")
	}
}

func TestStoredSessionsAreCapped(t *testing.T) {
	st, err := OpenSessionStore(filepath.Join(t.TempDir(), "s.db"), testToken)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	now := time.Now()
	for i := 0; i < maxStoredSessions+10; i++ {
		id := strings.Repeat("a", 60) + string(rune('A'+i%26)) + string(rune('a'+i/26))
		if err := st.Add(id, now.Add(time.Duration(i+1)*time.Hour), now); err != nil {
			t.Fatal(err)
		}
	}
	var n int
	if err := st.db.QueryRow(`SELECT count(*) FROM sessions`).Scan(&n); err != nil || n != maxStoredSessions {
		t.Fatalf("rows = %d, %v; want %d", n, err, maxStoredSessions)
	}
}
