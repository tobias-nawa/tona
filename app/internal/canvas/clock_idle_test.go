// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package canvas

import (
	"testing"
	"time"
)

func TestFireDueClocksUsesInMemoryArmedIndex(t *testing.T) {
	dir := t.TempDir()
	st, err := Open(dir, nil)
	if err != nil {
		t.Fatal(err)
	}
	now := time.Date(2026, 12, 10, 12, 0, 0, 0, time.UTC)
	st.now = func() time.Time { return now }

	// No armed clocks -> returns empty immediately without disk scan.
	if due, err := st.FireDueClocks(now); err != nil || len(due) != 0 {
		t.Fatalf("idle FireDueClocks = (%+v, %v)", due, err)
	}

	cid := "0123456789abcdef0123456789abcdef"
	target := now.Add(30 * time.Second).UnixMilli()
	_, err = st.Add(cid, You, Clock, "Tea timer", Content{
		Clock: &ClockState{Mode: ClockTimer, DurationSec: 30, Running: true, StartedAt: now.UnixMilli(), TargetAt: target},
	}, "")
	if err != nil {
		t.Fatal(err)
	}
	// Reopen from disk: armed clock index must be populated on Open.
	reopened, err := Open(dir, nil)
	if err != nil {
		t.Fatal(err)
	}
	reopened.now = func() time.Time { return now.Add(31 * time.Second) }

	// Before target: nothing fires.
	if due, err := reopened.FireDueClocks(now.Add(10 * time.Second)); err != nil || len(due) != 0 {
		t.Fatalf("pre-due FireDueClocks = (%+v, %v)", due, err)
	}
	// At target: fires once and removes from armedClocks.
	due, err := reopened.FireDueClocks(now.Add(31 * time.Second))
	if err != nil || len(due) != 1 {
		t.Fatalf("due FireDueClocks = (%+v, %v); want 1", due, err)
	}
	if len(reopened.armedClocks) != 0 {
		t.Fatalf("armedClocks still non-empty after firing: %+v", reopened.armedClocks)
	}
}
