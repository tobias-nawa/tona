// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"context"
	"fmt"
	"log"
	"path/filepath"
	"sync"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/backup"
	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/devices"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/enginectl"
	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/knowledge"
	"github.com/tobias-nawa/tona/app/internal/modelctl"
	"github.com/tobias-nawa/tona/app/internal/notify"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/server"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

func asPDFRenderer(p documents.Parser) parseclient.PDFRenderer {
	r, _ := p.(parseclient.PDFRenderer)
	return r
}

func openControlAndModels(o options, engURL string) (*enginectl.Controller, *modelctl.Controller, func(), error) {
	ctl, err := openControl(o, engURL)
	if err != nil || ctl == nil {
		return nil, nil, func() {}, err
	}
	models := modelctl.New(ctl.Bin())
	return ctl, models, func() {
		models.Close()
		ctl.Close()
	}, nil
}

func openNotifyPolicy(dataDir string, sheets *canvas.Store, osNotifier notify.Notifier) (*notify.Policy, func(), error) {
	pol, err := notify.OpenPolicy(filepath.Join(dataDir, "notify-policy.json"))
	if err != nil {
		return nil, nil, err
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { server.WatchClocks(ctx, sheets, osNotifier, canvasClockTickEvery); close(done) }()
	cleanup := func() {
		cancel()
		<-done
	}
	return pol, cleanup, nil
}

type workspaceDeps struct {
	dataDir        string
	eng            *engine.Client
	parser         documents.Parser
	schedApprovals *schedule.Approvals
	osNotifier     notify.Notifier
}

type workspaceState struct {
	stores      appStores
	devices     *devices.Store
	hist        *agent.History
	syncer      *index.Syncer
	kg          *knowledge.Syncer
	sched       *schedule.Store
	clk         *schedule.Clock
	exec        *schedule.Executor
	webSvc      *websearch.Service
	notifyPol   *notify.Policy
	batch       batchServices
	backupSched *backup.Scheduler
	runner      *agent.Runner
	chatAgent   *agent.ChatRunner
	registry    *ComponentRegistry
}

func (ws *workspaceState) close() error {
	if ws.registry == nil {
		return nil
	}
	return ws.registry.Close()
}

func (ws *workspaceState) wireAgents(deps workspaceDeps) {
	ws.runner = &agent.Runner{
		Engine: deps.eng, Notes: ws.stores.notes, Sources: ws.stores.sources,
		Find: ws.syncer.FindNotes, History: ws.hist, Confirms: &agent.Confirms{},
	}
	ws.chatAgent = &agent.ChatRunner{
		Engine: deps.eng, Canvas: ws.stores.canvas, Sources: ws.stores.sources, Notes: ws.stores.notes,
		NoteSearch: ws.syncer.FindNotes, Documents: ws.stores.docs, DocSearch: docTextSearcher{ws.syncer},
		Knowledge: ws.kg, Web: ws.webSvc, Schedule: ws.sched, ScheduleApprovals: deps.schedApprovals,
		Todos: ws.stores.todos,
	}
}

func openWorkspaceWithComponents(deps workspaceDeps, components []Component) (*workspaceState, error) {
	ws := &workspaceState{
		registry: newComponentRegistry(components...),
	}
	if err := ws.registry.Open(deps, ws); err != nil {
		return nil, err
	}
	return ws, nil
}

func openWorkspace(deps workspaceDeps) (*workspaceState, error) {
	return openWorkspaceWithComponents(deps, defaultWorkspaceComponents())
}

func (ws *workspaceState) applyToConfig(cfg *server.Config) {
	if ws.registry != nil {
		ws.registry.Apply(cfg)
	}
}

// workspaceRuntime owns all workspace-scoped stores and background workers through a ComponentRegistry
// so live restore can release every SQLite and os.Root handle before swapping dataDir (required on
// Windows) and immediately reopen the workspace afterward.
type workspaceRuntime struct {
	mu      sync.Mutex
	deps    workspaceDeps
	openFn  func(workspaceDeps) (*workspaceState, error)
	current *workspaceState
}

func newWorkspaceRuntime(deps workspaceDeps) (*workspaceRuntime, error) {
	ws, err := openWorkspace(deps)
	if err != nil {
		return nil, err
	}
	return &workspaceRuntime{deps: deps, openFn: openWorkspace, current: ws}, nil
}

func (rt *workspaceRuntime) applyToConfig(cfg *server.Config) {
	rt.mu.Lock()
	defer rt.mu.Unlock()
	if rt.current != nil {
		rt.current.applyToConfig(cfg)
	}
}

func (rt *workspaceRuntime) close() {
	if err := rt.closeErr(); err != nil {
		log.Printf("workspace close: %v", err)
	}
}

func (rt *workspaceRuntime) closeErr() error {
	rt.mu.Lock()
	defer rt.mu.Unlock()
	return rt.closeLocked()
}

func (rt *workspaceRuntime) closeLocked() error {
	if rt.current == nil {
		return nil
	}
	err := rt.current.close()
	rt.current = nil
	return err
}

func (rt *workspaceRuntime) openWorkspaceLocked() (*workspaceState, error) {
	fn := rt.openFn
	if fn == nil {
		fn = openWorkspace
	}
	return fn(rt.deps)
}

func (rt *workspaceRuntime) withClosedStores(fn func() (func() error, error)) (func(*server.Config), error) {
	rt.mu.Lock()
	defer rt.mu.Unlock()
	if err := rt.closeLocked(); err != nil {
		log.Printf("workspace pause before restore: %v", err)
	}
	rollback, fnErr := fn()
	if fnErr != nil {
		return rt.reopenAfterFailureLocked(fnErr)
	}
	next, reopenErr := rt.openWorkspaceLocked()
	if reopenErr == nil {
		rt.current = next
		return next.applyToConfig, nil
	}
	return rt.rollbackAndReopenLocked(rollback, reopenErr)
}

func (rt *workspaceRuntime) reopenAfterFailureLocked(fnErr error) (func(*server.Config), error) {
	next, reopenErr := rt.openWorkspaceLocked()
	if reopenErr != nil {
		return nil, fmt.Errorf("%w (also failed to reopen workspace: %v)", fnErr, reopenErr)
	}
	rt.current = next
	return next.applyToConfig, fnErr
}

func (rt *workspaceRuntime) rollbackAndReopenLocked(rollback func() error, reopenErr error) (func(*server.Config), error) {
	if rollback == nil {
		return nil, fmt.Errorf("reopen workspace after restore: %w", reopenErr)
	}
	if rbErr := rollback(); rbErr != nil {
		return nil, fmt.Errorf("reopen workspace after restore: %w (rollback failed: %v)", reopenErr, rbErr)
	}
	prev, prevErr := rt.openWorkspaceLocked()
	if prevErr != nil {
		return nil, fmt.Errorf("reopen workspace after restore: %w (also failed to reopen previous workspace: %v)", reopenErr, prevErr)
	}
	rt.current = prev
	return prev.applyToConfig, fmt.Errorf("reopen workspace after restore (rolled back): %w", reopenErr)
}
