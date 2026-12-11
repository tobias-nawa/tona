// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"context"
	"fmt"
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
	cleanups    []func()
}

func (ws *workspaceState) addCleanup(fn func()) {
	ws.cleanups = append(ws.cleanups, fn)
}

func (ws *workspaceState) close() {
	for i := len(ws.cleanups) - 1; i >= 0; i-- {
		ws.cleanups[i]()
	}
	ws.cleanups = nil
}

func (ws *workspaceState) openCore(deps workspaceDeps) error {
	st, err := openStores(deps.dataDir)
	if err != nil {
		return err
	}
	ws.stores = st
	ws.addCleanup(st.close)

	devStore, err := devices.Open(filepath.Join(deps.dataDir, "devices.db"))
	if err != nil {
		return err
	}
	ws.devices = devStore
	ws.addCleanup(func() { _ = devStore.Close() })

	hist, err := agent.OpenHistory(filepath.Join(deps.dataDir, "notes-chat.json"))
	if err != nil {
		return err
	}
	ws.hist = hist

	_, syncer, kg, stopIndex, err := openIndexAndKnowledge(deps.dataDir, deps.eng, st)
	if err != nil {
		return err
	}
	ws.syncer = syncer
	ws.kg = kg
	ws.addCleanup(stopIndex)

	sched, clk, exec, stopSched, err := openSchedule(deps.dataDir, deps.eng, st.notes, st.docs, docTextSearcher{syncer})
	if err != nil {
		return err
	}
	ws.sched = sched
	ws.clk = clk
	ws.exec = exec
	ws.addCleanup(stopSched)
	st.docs.DeadlinesSink = scheduleDeadlineSink{sched}
	return nil
}

func (ws *workspaceState) openServices(deps workspaceDeps) error {
	webSvc, err := openWebSearch(deps.dataDir, ws.stores.sources, ws.stores.docs, ws.stores.chats, ws.syncer)
	if err != nil {
		return err
	}
	ws.webSvc = webSvc
	ws.stores.sources.Parser = deps.parser

	notifyPol, stopClocks, err := openNotifyPolicy(deps.dataDir, ws.stores.canvas, deps.osNotifier)
	if err != nil {
		return err
	}
	ws.notifyPol = notifyPol
	ws.addCleanup(stopClocks)

	batch, err := openBatchJobs(deps.dataDir, deps.eng, deps.parser)
	if err != nil {
		return err
	}
	ws.batch = batch
	ws.addCleanup(batch.stop)

	backupSched, stopBackup := openBackupScheduler(deps.dataDir, deps.osNotifier)
	ws.backupSched = backupSched
	ws.addCleanup(stopBackup)
	return nil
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

func openWorkspace(deps workspaceDeps) (*workspaceState, error) {
	ws := &workspaceState{}
	ok := false
	defer func() {
		if !ok {
			ws.close()
		}
	}()
	if err := ws.openCore(deps); err != nil {
		return nil, err
	}
	if err := ws.openServices(deps); err != nil {
		return nil, err
	}
	ws.wireAgents(deps)
	ok = true
	return ws, nil
}

func (ws *workspaceState) applyToConfig(cfg *server.Config) {
	cfg.Chats = ws.stores.chats
	cfg.Notes = ws.stores.notes
	cfg.Sources = ws.stores.sources
	cfg.Canvas = ws.stores.canvas
	cfg.Documents = ws.stores.docs
	cfg.Todos = ws.stores.todos
	cfg.Sync = ws.stores.sync
	cfg.Knowledge = ws.kg
	cfg.ChatAgent = ws.chatAgent
	cfg.WebSearch = ws.webSvc
	cfg.Schedule = ws.sched
	cfg.Clock = ws.clk
	cfg.JobExecutor = ws.exec
	cfg.BatchJobs = ws.batch.store
	cfg.BatchProcessor = ws.batch.proc
	cfg.BatchRunner = ws.batch.runner
	cfg.ForegroundBusy = ws.batch.busy
	cfg.NotifyPolicy = ws.notifyPol
	cfg.Backup = ws.backupSched
	cfg.Agent = ws.runner
	cfg.Search = ws.syncer
	cfg.Devices = ws.devices
}

// workspaceRuntime owns all workspace-scoped stores and background workers so live restore can
// release every SQLite and os.Root handle before swapping dataDir (required on Windows) and
// immediately reopen the workspace afterward.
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
	rt.mu.Lock()
	defer rt.mu.Unlock()
	if rt.current != nil {
		rt.current.close()
		rt.current = nil
	}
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
	if rt.current != nil {
		rt.current.close()
		rt.current = nil
	}
	rollback, fnErr := fn()
	if fnErr != nil {
		next, reopenErr := rt.openWorkspaceLocked()
		if reopenErr != nil {
			return nil, fmt.Errorf("%w (also failed to reopen workspace: %v)", fnErr, reopenErr)
		}
		rt.current = next
		return next.applyToConfig, fnErr
	}
	next, reopenErr := rt.openWorkspaceLocked()
	if reopenErr == nil {
		rt.current = next
		return next.applyToConfig, nil
	}
	if rollback != nil {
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
	return nil, fmt.Errorf("reopen workspace after restore: %w", reopenErr)
}
