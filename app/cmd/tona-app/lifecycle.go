// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"path/filepath"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/devices"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/server"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

// Component is one workspace-scoped store, background worker, or service managed by ComponentRegistry.
// Components open in forward registration order and close in reverse order (LIFO).
type Component interface {
	Name() string
	Open(deps workspaceDeps, ws *workspaceState) error
	Close() error
	Apply(cfg *server.Config)
}

// ComponentRegistry opens an ordered slice of Components, closes them in reverse LIFO order with
// error aggregation, and applies their live handles into server.Config.
type ComponentRegistry struct {
	components []Component
	opened     []Component
}

func newComponentRegistry(components ...Component) *ComponentRegistry {
	return &ComponentRegistry{components: components}
}

// Names returns the registered component names in open order.
func (r *ComponentRegistry) Names() []string {
	out := make([]string, len(r.components))
	for i, c := range r.components {
		out[i] = c.Name()
	}
	return out
}

// Open opens every registered component in order. If any component fails, all previously opened
// components are closed in reverse order before returning the error.
func (r *ComponentRegistry) Open(deps workspaceDeps, ws *workspaceState) error {
	r.opened = r.opened[:0]
	for _, c := range r.components {
		if err := c.Open(deps, ws); err != nil {
			if closeErr := r.Close(); closeErr != nil {
				return fmt.Errorf("open %s: %w (rollback close: %v)", c.Name(), err, closeErr)
			}
			return fmt.Errorf("open %s: %w", c.Name(), err)
		}
		r.opened = append(r.opened, c)
	}
	return nil
}

// Close closes every opened component in reverse order (LIFO), continuing through failures and
// returning all close errors joined together.
func (r *ComponentRegistry) Close() error {
	var errs []error
	for i := len(r.opened) - 1; i >= 0; i-- {
		c := r.opened[i]
		if err := c.Close(); err != nil {
			errs = append(errs, fmt.Errorf("close %s: %w", c.Name(), err))
		}
	}
	r.opened = nil
	return errors.Join(errs...)
}

// Apply wires every opened component into server.Config in registration order.
func (r *ComponentRegistry) Apply(cfg *server.Config) {
	for _, c := range r.opened {
		c.Apply(cfg)
	}
}

type funcComponent struct {
	name    string
	openFn  func(deps workspaceDeps, ws *workspaceState) (func() error, error)
	applyFn func(cfg *server.Config, ws *workspaceState)
	closeFn func() error
	ws      *workspaceState
}

func (c *funcComponent) Name() string { return c.name }

func (c *funcComponent) Open(deps workspaceDeps, ws *workspaceState) error {
	closeFn, err := c.openFn(deps, ws)
	if err != nil {
		return err
	}
	c.closeFn = closeFn
	c.ws = ws
	return nil
}

func (c *funcComponent) Close() error {
	if c.closeFn == nil {
		return nil
	}
	fn := c.closeFn
	c.closeFn = nil
	return fn()
}

func (c *funcComponent) Apply(cfg *server.Config) {
	if c.applyFn != nil && c.ws != nil {
		c.applyFn(cfg, c.ws)
	}
}

func voidClose(fn func()) func() error {
	if fn == nil {
		return nil
	}
	return func() error {
		fn()
		return nil
	}
}

func defaultWorkspaceComponents() []Component {
	var out []Component
	out = append(out, contentStoreComponents()...)
	out = append(out, syncAndTodoComponents()...)
	out = append(out, indexAndScheduleComponents()...)
	out = append(out, serviceComponents()...)
	return out
}

func contentStoreComponents() []Component {
	return []Component{
		&funcComponent{
			name: "chats",
			openFn: func(deps workspaceDeps, ws *workspaceState) (func() error, error) {
				store, err := chats.Open(filepath.Join(deps.dataDir, "chats"))
				if err != nil {
					return nil, err
				}
				for _, skipped := range store.Skipped {
					log.Printf("skipped a chat file: %s", skipped)
				}
				ws.stores.chats = store
				return nil, nil
			},
			applyFn: func(cfg *server.Config, ws *workspaceState) { cfg.Chats = ws.stores.chats },
		},
		&funcComponent{
			name: "notes",
			openFn: func(deps workspaceDeps, ws *workspaceState) (func() error, error) {
				pages, err := notes.Open(filepath.Join(deps.dataDir, "notes"))
				if err != nil {
					return nil, err
				}
				ws.stores.notes = pages
				return pages.Close, nil
			},
			applyFn: func(cfg *server.Config, ws *workspaceState) { cfg.Notes = ws.stores.notes },
		},
		&funcComponent{
			name: "sources",
			openFn: func(deps workspaceDeps, ws *workspaceState) (func() error, error) {
				files, err := sources.Open(filepath.Join(deps.dataDir, "sources"))
				if err != nil {
					return nil, err
				}
				files.Parser = deps.parser
				ws.stores.sources = files
				return nil, nil
			},
			applyFn: func(cfg *server.Config, ws *workspaceState) { cfg.Sources = ws.stores.sources },
		},
		&funcComponent{
			name: "canvas",
			openFn: func(deps workspaceDeps, ws *workspaceState) (func() error, error) {
				sheets, err := canvas.Open(filepath.Join(deps.dataDir, "canvas"), mediaCheck(ws.stores.sources))
				if err != nil {
					return nil, err
				}
				sheets.Used = func(chat, src string) { recordCanvasUse(ws.stores.sources, ws.stores.chats, chat, src) }
				ws.stores.canvas = sheets
				return nil, nil
			},
			applyFn: func(cfg *server.Config, ws *workspaceState) { cfg.Canvas = ws.stores.canvas },
		},
	}
}

func syncAndTodoComponents() []Component {
	return []Component{
		&funcComponent{
			name: "documents",
			openFn: func(deps workspaceDeps, ws *workspaceState) (func() error, error) {
				docs, err := documents.Open(filepath.Join(deps.dataDir, "documents"))
				if err != nil {
					return nil, err
				}
				ws.stores.docs = docs
				return docs.Close, nil
			},
			applyFn: func(cfg *server.Config, ws *workspaceState) { cfg.Documents = ws.stores.docs },
		},
		&funcComponent{
			name: "syncstore",
			openFn: func(deps workspaceDeps, ws *workspaceState) (func() error, error) {
				syncStore, err := syncstore.Open(filepath.Join(deps.dataDir, "sync.db"))
				if err != nil {
					return nil, err
				}
				if err := syncStore.ImportLegacyTodosDB(filepath.Join(deps.dataDir, "todos.db")); err != nil {
					_ = syncStore.Close()
					return nil, err
				}
				ws.stores.sync = syncStore
				return syncStore.Close, nil
			},
			applyFn: func(cfg *server.Config, ws *workspaceState) { cfg.Sync = ws.stores.sync },
		},
		&funcComponent{
			name: "todos",
			openFn: func(deps workspaceDeps, ws *workspaceState) (func() error, error) {
				todoStore, err := todos.Open(filepath.Join(deps.dataDir, "todos.db"))
				if err != nil {
					return nil, err
				}
				todoStore.SetSources(ws.stores.notes, ws.stores.docs)
				todoStore.SetSyncStore(ws.stores.sync)
				ws.stores.todos = todoStore
				return todoStore.Close, nil
			},
			applyFn: func(cfg *server.Config, ws *workspaceState) { cfg.Todos = ws.stores.todos },
		},
		&funcComponent{
			name: "sources-sweep",
			openFn: func(_ workspaceDeps, ws *workspaceState) (func() error, error) {
				ctx, cancel := context.WithCancel(context.Background())
				done := make(chan struct{})
				go func() {
					forgetLoop(ctx, ws.stores.sources)
					close(done)
				}()
				stop := func() {
					cancel()
					<-done
				}
				ws.stores.stopForget = stop
				return voidClose(stop), nil
			},
		},
	}
}

func indexAndScheduleComponents() []Component {
	return []Component{
		&funcComponent{
			name: "devices",
			openFn: func(deps workspaceDeps, ws *workspaceState) (func() error, error) {
				devStore, err := devices.Open(filepath.Join(deps.dataDir, "devices.db"))
				if err != nil {
					return nil, err
				}
				ws.devices = devStore
				return devStore.Close, nil
			},
			applyFn: func(cfg *server.Config, ws *workspaceState) { cfg.Devices = ws.devices },
		},
		&funcComponent{
			name: "agent-history",
			openFn: func(deps workspaceDeps, ws *workspaceState) (func() error, error) {
				hist, err := agent.OpenHistory(filepath.Join(deps.dataDir, "notes-chat.json"))
				if err != nil {
					return nil, err
				}
				ws.hist = hist
				return nil, nil
			},
		},
		&funcComponent{
			name: "index",
			openFn: func(deps workspaceDeps, ws *workspaceState) (func() error, error) {
				_, syncer, stopIdx, err := openIndex(deps.dataDir, deps.eng, ws.stores)
				if err != nil {
					return nil, err
				}
				ws.syncer = syncer
				return voidClose(stopIdx), nil
			},
			applyFn: func(cfg *server.Config, ws *workspaceState) { cfg.Search = ws.syncer },
		},
		&funcComponent{
			name: "knowledge",
			openFn: func(deps workspaceDeps, ws *workspaceState) (func() error, error) {
				kg, closeKG, err := openKnowledge(deps.dataDir, ws.stores)
				if err != nil {
					return nil, err
				}
				ws.kg = kg
				return closeKG, nil
			},
			applyFn: func(cfg *server.Config, ws *workspaceState) { cfg.Knowledge = ws.kg },
		},
		&funcComponent{
			name: "schedule",
			openFn: func(deps workspaceDeps, ws *workspaceState) (func() error, error) {
				sched, clk, exec, stopSched, err := openSchedule(
					deps.dataDir, deps.eng, ws.stores.notes, ws.stores.docs, docTextSearcher{ws.syncer},
				)
				if err != nil {
					return nil, err
				}
				ws.sched = sched
				ws.clk = clk
				ws.exec = exec
				ws.stores.docs.DeadlinesSink = scheduleDeadlineSink{sched}
				return voidClose(stopSched), nil
			},
			applyFn: func(cfg *server.Config, ws *workspaceState) {
				cfg.Schedule = ws.sched
				cfg.Clock = ws.clk
				cfg.JobExecutor = ws.exec
			},
		},
	}
}

func serviceComponents() []Component {
	return []Component{
		&funcComponent{
			name: "websearch",
			openFn: func(deps workspaceDeps, ws *workspaceState) (func() error, error) {
				webSvc, err := openWebSearch(deps.dataDir, ws.stores.sources, ws.stores.docs, ws.stores.chats, ws.syncer)
				if err != nil {
					return nil, err
				}
				ws.webSvc = webSvc
				return nil, nil
			},
			applyFn: func(cfg *server.Config, ws *workspaceState) { cfg.WebSearch = ws.webSvc },
		},
		&funcComponent{
			name: "notify",
			openFn: func(deps workspaceDeps, ws *workspaceState) (func() error, error) {
				notifyPol, stopClocks, err := openNotifyPolicy(deps.dataDir, ws.stores.canvas, deps.osNotifier)
				if err != nil {
					return nil, err
				}
				ws.notifyPol = notifyPol
				return voidClose(stopClocks), nil
			},
			applyFn: func(cfg *server.Config, ws *workspaceState) { cfg.NotifyPolicy = ws.notifyPol },
		},
		&funcComponent{
			name: "batchjobs",
			openFn: func(deps workspaceDeps, ws *workspaceState) (func() error, error) {
				batch, err := openBatchJobs(deps.dataDir, deps.eng, deps.parser)
				if err != nil {
					return nil, err
				}
				ws.batch = batch
				return voidClose(batch.stop), nil
			},
			applyFn: func(cfg *server.Config, ws *workspaceState) {
				cfg.BatchJobs = ws.batch.store
				cfg.BatchProcessor = ws.batch.proc
				cfg.BatchRunner = ws.batch.runner
				cfg.ForegroundBusy = ws.batch.busy
			},
		},
		&funcComponent{
			name: "backup",
			openFn: func(deps workspaceDeps, ws *workspaceState) (func() error, error) {
				backupSched, stopBackup := openBackupScheduler(deps.dataDir, deps.osNotifier)
				ws.backupSched = backupSched
				return voidClose(stopBackup), nil
			},
			applyFn: func(cfg *server.Config, ws *workspaceState) { cfg.Backup = ws.backupSched },
		},
		&funcComponent{
			name: "agents",
			openFn: func(deps workspaceDeps, ws *workspaceState) (func() error, error) {
				ws.wireAgents(deps)
				return nil, nil
			},
			applyFn: func(cfg *server.Config, ws *workspaceState) {
				cfg.Agent = ws.runner
				cfg.ChatAgent = ws.chatAgent
			},
		},
	}
}
