// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package syncstore

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
)

type tsRecorder struct {
	fakeNoteDomain
	got []string
}

func (r *tsRecorder) ApplyOp(store *Store, op syncpkg.PushOp, clientTS string, now time.Time) syncpkg.OpResult {
	r.got = append(r.got, clientTS)
	return r.fakeNoteDomain.ApplyOp(store, op, clientTS, now)
}

func TestPushBoundsClientTS(t *testing.T) {
	st := openTestStore(t)
	dom := &tsRecorder{}
	coord := NewCoordinator(st, dom)
	farFuture := "2999-01-01T00:00:00Z"
	cases := []struct {
		name, ts string
		status   string
	}{
		{"oversized", "2026-12-10T10:00:00.000000000Z-" + strings.Repeat("a", 4096), syncpkg.StatusRejected},
		{"bad suffix chars", "2026-12-10T10:00:00Z-a b!", syncpkg.StatusRejected},
		{"long suffix", "2026-12-10T10:00:00Z-" + strings.Repeat("a", 17), syncpkg.StatusRejected},
		{"far future clamps", farFuture, syncpkg.StatusApplied},
		{"hlc ok", "2026-12-10T10:00:00.000000000Z-ab12", syncpkg.StatusApplied},
	}
	for i, tc := range cases {
		resp, err := coord.Push(syncpkg.PushRequest{
			ProtocolVersion: syncpkg.ProtocolVersion, ClientID: "c",
			Ops: []syncpkg.PushOp{{
				OpID: "op-" + string(rune('a'+i)), Kind: syncpkg.OpNoteSave, EntityID: "Daily",
				ClientTS: tc.ts, Payload: json.RawMessage(`{"text":"x"}`),
			}},
		})
		if err != nil || resp.Results[0].Status != tc.status {
			t.Fatalf("%s: (%+v, %v), want %s", tc.name, resp, err, tc.status)
		}
	}
	if len(dom.got) != 2 {
		t.Fatalf("domain saw %d ops, want 2", len(dom.got))
	}
	if dom.got[0] >= "2100" {
		t.Fatalf("far-future client_ts was not clamped: %q", dom.got[0])
	}
}
