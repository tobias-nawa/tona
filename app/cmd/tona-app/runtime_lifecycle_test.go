// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"errors"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/server"
)

type spyComponent struct {
	name     string
	events   *[]string
	openErr  error
	closeErr error
	applied  bool
}

func (s *spyComponent) Name() string { return s.name }

func (s *spyComponent) Open(_ workspaceDeps, _ *workspaceState) error {
	*s.events = append(*s.events, "open:"+s.name)
	return s.openErr
}

func (s *spyComponent) Close() error {
	*s.events = append(*s.events, "close:"+s.name)
	return s.closeErr
}

func (s *spyComponent) Apply(_ *server.Config) {
	s.applied = true
	*s.events = append(*s.events, "apply:"+s.name)
}

func TestComponentRegistryOrderedOpenCloseAndErrorAggregation(t *testing.T) {
	var events []string
	errB := errors.New("close-b-failed")
	errA := errors.New("close-a-failed")

	cA := &spyComponent{name: "alpha", events: &events, closeErr: errA}
	cB := &spyComponent{name: "beta", events: &events, closeErr: errB}
	cC := &spyComponent{name: "gamma", events: &events}

	reg := newComponentRegistry(cA, cB, cC)
	if err := reg.Open(workspaceDeps{}, &workspaceState{}); err != nil {
		t.Fatalf("Open: %v", err)
	}
	var cfg server.Config
	reg.Apply(&cfg)

	closeErr := reg.Close()
	if !errors.Is(closeErr, errA) || !errors.Is(closeErr, errB) {
		t.Fatalf("Close error = %v; want both errA and errB aggregated", closeErr)
	}

	want := []string{
		"open:alpha", "open:beta", "open:gamma",
		"apply:alpha", "apply:beta", "apply:gamma",
		"close:gamma", "close:beta", "close:alpha",
	}
	if !reflect.DeepEqual(events, want) {
		t.Fatalf("lifecycle events = %v, want %v", events, want)
	}
}

func TestComponentRegistryRollsBackOnPartialOpenFailure(t *testing.T) {
	var events []string
	openFail := errors.New("db locked")

	reg := newComponentRegistry(
		&spyComponent{name: "one", events: &events},
		&spyComponent{name: "two", events: &events},
		&spyComponent{name: "three", events: &events, openErr: openFail},
		&spyComponent{name: "four", events: &events},
	)
	err := reg.Open(workspaceDeps{}, &workspaceState{})
	if !errors.Is(err, openFail) || !strings.Contains(err.Error(), "open three") {
		t.Fatalf("Open error = %v; want wrapped openFail naming three", err)
	}
	want := []string{"open:one", "open:two", "open:three", "close:two", "close:one"}
	if !reflect.DeepEqual(events, want) {
		t.Fatalf("rollback events = %v, want %v", events, want)
	}
}

func TestWorkspaceRuntimePauseAndReopenLifecycle(t *testing.T) {
	var events []string
	gen := 0
	openSpy := func(deps workspaceDeps) (*workspaceState, error) {
		gen++
		tag := "g1"
		if gen == 2 {
			tag = "g2"
		}
		return openWorkspaceWithComponents(deps, []Component{
			&spyComponent{name: tag + "-store", events: &events},
			&spyComponent{name: tag + "-worker", events: &events},
		})
	}
	ws, err := openSpy(workspaceDeps{})
	if err != nil {
		t.Fatalf("initial open: %v", err)
	}
	rt := &workspaceRuntime{openFn: openSpy, current: ws}

	apply, err := rt.withClosedStores(func() (func() error, error) {
		events = append(events, "restore-swap")
		return nil, nil
	})
	if err != nil || apply == nil {
		t.Fatalf("withClosedStores: apply=%v err=%v", apply != nil, err)
	}
	var cfg server.Config
	apply(&cfg)
	if err := rt.closeErr(); err != nil {
		t.Fatalf("closeErr: %v", err)
	}

	want := []string{
		"open:g1-store", "open:g1-worker",
		"close:g1-worker", "close:g1-store",
		"restore-swap",
		"open:g2-store", "open:g2-worker",
		"apply:g2-store", "apply:g2-worker",
		"close:g2-worker", "close:g2-store",
	}
	if !reflect.DeepEqual(events, want) {
		t.Fatalf("pause/reopen events = %v, want %v", events, want)
	}
}

func TestDefaultWorkspaceComponentsFullRoundTrip(t *testing.T) {
	dataDir := filepath.Join(t.TempDir(), "data")
	eng, err := engine.New("http://127.0.0.1:1", "")
	if err != nil {
		t.Fatal(err)
	}
	rt, err := newWorkspaceRuntime(workspaceDeps{
		dataDir:        dataDir,
		eng:            eng,
		schedApprovals: &schedule.Approvals{},
	})
	if err != nil {
		t.Fatalf("newWorkspaceRuntime: %v", err)
	}

	var cfg server.Config
	rt.applyToConfig(&cfg)
	checks := []struct {
		name string
		ok   bool
	}{
		{"Chats", cfg.Chats != nil},
		{"Notes", cfg.Notes != nil},
		{"Sources", cfg.Sources != nil},
		{"Canvas", cfg.Canvas != nil},
		{"Documents", cfg.Documents != nil},
		{"Sync", cfg.Sync != nil},
		{"Todos", cfg.Todos != nil},
		{"Devices", cfg.Devices != nil},
		{"Knowledge", cfg.Knowledge != nil},
		{"Schedule", cfg.Schedule != nil},
		{"Backup", cfg.Backup != nil},
		{"Agent", cfg.Agent != nil},
		{"ChatAgent", cfg.ChatAgent != nil},
		{"BatchJobs", cfg.BatchJobs != nil},
		{"NotifyPolicy", cfg.NotifyPolicy != nil},
		{"Search", cfg.Search != nil},
	}
	for _, c := range checks {
		if !c.ok {
			t.Errorf("server.Config.%s is nil after applyToConfig", c.name)
		}
	}
	if err := rt.closeErr(); err != nil {
		t.Fatalf("closeErr: %v", err)
	}
}
