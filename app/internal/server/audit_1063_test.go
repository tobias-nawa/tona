// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"sync"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/devices"
	"github.com/tobias-nawa/tona/app/internal/documents"
)

func TestPairTokenInvalidatedOnRevokeAll(t *testing.T) {
	f, devStore := newPersistentLANFixture(t, filepath.Join(t.TempDir(), "devices.db"))
	defer devStore.Close()

	pairTok := createPairToken(t, f)
	revRes := f.do(t, f.api(http.MethodPost, "/api/sessions/revoke-all", `{}`))
	if revRes.Code != http.StatusOK {
		t.Fatalf("revoke-all: %d %s", revRes.Code, revRes.Body)
	}

	payload := `{"token":"` + pairTok + `","device_name":"Late Phone","platform":"ios"}`
	exRes := f.do(t, lanAPIRequest(http.MethodPost, "/api/pair/exchange", payload, nil))
	if exRes.Code != http.StatusUnauthorized {
		t.Fatalf("pair/exchange after revoke-all = %d, want 401 (body=%s)", exRes.Code, exRes.Body)
	}
	n, err := devStore.ActiveCount()
	if err != nil || n != 0 {
		t.Fatalf("active devices after rejected exchange = %d (err=%v), want 0", n, err)
	}
}

func TestPairTokenInvalidatedOnCreatorDeviceRevoke(t *testing.T) {
	f, devStore := newPersistentLANFixture(t, filepath.Join(t.TempDir(), "devices.db"))
	defer devStore.Close()

	// Paired devices cannot mint new pairing codes over HTTP (PairedDesktopOnly -> 403).
	devA, _ := pairDeviceVia(t, f, "/api/pair/exchange", "Phone A", "ios")
	if res := f.do(t, lanBearerRequest(http.MethodPost, "/api/pair/create", `{}`, devA.DeviceToken)); res.Code != http.StatusForbidden {
		t.Fatalf("paired POST /api/pair/create = %d %s, want 403", res.Code, res.Body)
	}

	// Verify store-level creator-bound pairing token invalidation when a device is revoked.
	ps := NewPairStore()
	sess := newSessions(testToken, testPort, false, ps, devStore, nil)
	devAPairTok, _, active, err := sess.createPairToken(devA.DeviceID)
	if err != nil || !active {
		t.Fatalf("createPairToken(devA): active=%v err=%v", active, err)
	}
	masterPairTok, _, active, err := sess.createPairToken("")
	if err != nil || !active {
		t.Fatalf("createPairToken(master): active=%v err=%v", active, err)
	}

	// Revoking device A must invalidate device A's pending pairing token without breaking master's token.
	found, _, err := sess.revokeDeviceWithStore(devA.DeviceID)
	if err != nil || !found {
		t.Fatalf("revokeDeviceWithStore(%s): found=%v err=%v", devA.DeviceID, found, err)
	}
	if res := sess.redeemPair(httptest.NewRecorder(), devAPairTok, "Phone B", "android"); res.redeemed {
		t.Fatalf("redeemPair succeeded for revoked creator: %+v", res)
	}
	if res := sess.redeemPair(httptest.NewRecorder(), masterPairTok, "Tablet C", "ios"); !res.redeemed || res.err != nil {
		t.Fatalf("redeemPair failed for master token: %+v", res)
	}
}

func TestPairTokenInvalidatedOnRestoreSetDevices(t *testing.T) {
	dir := t.TempDir()
	store1, err := devices.Open(filepath.Join(dir, "devices1.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer store1.Close()
	store2, err := devices.Open(filepath.Join(dir, "devices2.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer store2.Close()

	ps := NewPairStore()
	sess := newSessions(testToken, testPort, false, ps, store1, nil)
	tok, _, active, err := sess.createPairToken("")
	if err != nil || !active {
		t.Fatalf("createPairToken: active=%v err=%v", active, err)
	}

	// Simulate workspace restore swapping the device store.
	sess.setDevices(store2)

	rec := httptest.NewRecorder()
	res := sess.redeemPair(rec, tok, "Restored Phone", "android")
	if res.redeemed {
		t.Fatalf("redeemPair succeeded after setDevices restore: %+v", res)
	}
	if n, err := store2.ActiveCount(); err != nil || n != 0 {
		t.Fatalf("store2 active count = %d (err=%v), want 0", n, err)
	}
}

func TestConcurrentPairExchangeAndRevokeAllLeavesNoOrphanedDevice(t *testing.T) {
	f, devStore := newPersistentLANFixture(t, filepath.Join(t.TempDir(), "devices.db"))
	defer devStore.Close()

	for i := range 25 {
		f.login(t)
		pairTok := createPairToken(t, f)
		payload := `{"token":"` + pairTok + `","device_name":"Race Phone","platform":"ios"}`

		start := make(chan struct{})
		var wg sync.WaitGroup
		wg.Add(2)

		var exCode int
		go func() {
			defer wg.Done()
			<-start
			res := f.do(t, lanAPIRequest(http.MethodPost, "/api/pair/exchange", payload, nil))
			exCode = res.Code
		}()

		var revCode int
		go func() {
			defer wg.Done()
			<-start
			res := f.do(t, f.api(http.MethodPost, "/api/sessions/revoke-all", `{}`))
			revCode = res.Code
		}()

		close(start)
		wg.Wait()

		if revCode != http.StatusOK {
			t.Fatalf("iter %d: revoke-all status %d, want 200", i, revCode)
		}
		if exCode != http.StatusOK && exCode != http.StatusUnauthorized {
			t.Fatalf("iter %d: unexpected pair/exchange status %d", i, exCode)
		}
		activeCount, err := devStore.ActiveCount()
		if err != nil {
			t.Fatalf("iter %d: ActiveCount: %v", i, err)
		}
		if activeCount != 0 {
			t.Fatalf("iter %d: orphaned active device survived revoke-all (count=%d, exCode=%d)", i, activeCount, exCode)
		}
	}
}

func TestResolveDuplicateHTTPEnforcesOwnerScopeVisibility(t *testing.T) {
	f, docs, _ := newScopeFixture(t, "http://127.0.0.1:1")
	ctx := context.Background()

	docA, err := docs.Ingest(ctx, "lease-a.txt", []byte("Commercial office lease terms for Building Nine 2026."), nil)
	if err != nil {
		t.Fatal(err)
	}
	docB, err := docs.Ingest(ctx, "lease-b.txt", []byte("Commercial office lease terms for Building Nine 2026."), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := docs.SetScope(docB.ID, documents.ScopeLocal, "chat-owner"); err != nil {
		t.Fatal(err)
	}

	// Non-owner querying with ?owner=chat-other must get 404 from loadVisibleDocument.
	res := f.do(t, f.api(http.MethodPost, "/api/documents/"+docB.ID+"/resolve-duplicate?owner=chat-other", `{"action":"keep_existing"}`))
	if res.Code != http.StatusNotFound {
		t.Fatalf("resolve-duplicate with wrong owner = %d, want 404 (body=%s)", res.Code, res.Body)
	}

	// Marking docA local clears docB's duplicate link and rejects cross-scope resolution even for valid owner.
	if _, err := docs.SetScope(docA.ID, documents.ScopeLocal, "chat-a"); err != nil {
		t.Fatal(err)
	}
	res2 := f.do(t, f.api(http.MethodPost, "/api/documents/"+docB.ID+"/resolve-duplicate?owner=chat-owner", `{"action":"keep_existing"}`))
	if res2.Code != http.StatusBadRequest {
		t.Fatalf("resolve-duplicate after link cleared = %d, want 400 (body=%s)", res2.Code, res2.Body)
	}
}
