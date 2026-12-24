// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net"
	"net/http"
	"path/filepath"
	"strconv"
	"sync"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/backup"
	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/devices"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/knowledge"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/server"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/todos"
	"github.com/tobias-nawa/tona/app/internal/websearch"
	"github.com/tobias-nawa/tona/app/web"
)

func parsePort(raw string) (int, error) {
	if raw == "" || raw == "8662" || raw == "8667" {
		return 0, errors.New("uifixture: give -port, -control-port and -engine-port, none of them 8662 or 8667")
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < 0 || n > 65535 {
		return 0, fmt.Errorf("uifixture: invalid port %q", raw)
	}
	return n, nil
}

func listenLoopback(port int) (net.Listener, int, error) {
	ln, err := net.Listen("tcp4", fmt.Sprintf("127.0.0.1:%d", port))
	if err != nil {
		return nil, 0, err
	}
	return ln, ln.Addr().(*net.TCPAddr).Port, nil
}

type boundListeners struct {
	appLn   net.Listener
	ctlLn   net.Listener
	appPort int
	ctlPort int
	eng     *fakeEngine
}

func bindListeners(port, ctlPort, enginePort int, activeFile string) (*boundListeners, error) {
	appLn, appPort, err := listenLoopback(port)
	if err != nil {
		return nil, err
	}
	ctlLn, boundCtl, err := listenLoopback(ctlPort)
	if err != nil {
		_ = appLn.Close()
		return nil, err
	}
	eng := &fakeEngine{addr: fmt.Sprintf("127.0.0.1:%d", enginePort), activeFile: activeFile}
	eng.mem.dir = filepath.Join(filepath.Dir(activeFile), "projects")
	eng.mem.reset("default")
	if err := eng.set("up"); err != nil {
		_ = appLn.Close()
		_ = ctlLn.Close()
		return nil, err
	}
	return &boundListeners{appLn: appLn, ctlLn: ctlLn, appPort: appPort, ctlPort: boundCtl, eng: eng}, nil
}

type runningFixture struct {
	appPort    int
	ctlPort    int
	enginePort int
	appSrv     *http.Server
	appMu      sync.Mutex // guards appSrv, which a test restarts over the control port
	ctlSrv     *http.Server
	eng        *fakeEngine
	cleanups   []func()
}

func (f *runningFixture) onClose(fn func()) {
	f.cleanups = append(f.cleanups, fn)
}

func (f *runningFixture) close() {
	f.appMu.Lock()
	if f.appSrv != nil {
		_ = f.appSrv.Close()
	}
	f.appMu.Unlock()
	if f.ctlSrv != nil {
		_ = f.ctlSrv.Close()
	}
	if f.eng != nil {
		_ = f.eng.set("down")
	}
	for i := len(f.cleanups) - 1; i >= 0; i-- {
		f.cleanups[i]()
	}
}

func (f *runningFixture) readyLine() string {
	return fmt.Sprintf(
		"ready http://127.0.0.1:%d/#token=%s control=%d engine=%d",
		f.appPort, token, f.ctlPort, f.enginePort,
	)
}

type coreStores struct {
	chats  *chats.Store
	notes  *notes.Store
	docs   *documents.Store
	syncer *index.Syncer
	hist   *agent.History
	client *engine.Client
	ctx    context.Context
}

type fixtureOpts struct {
	lanTest bool
	fresh   bool
	// stdinEOF ends the fixture, and removes its folder, when its standard input closes: the caller died.
	stdinEOF bool
}

func openEmptyCore(dir string) (*chats.Store, *notes.Store, *documents.Store, error) {
	store, err := chats.Open(filepath.Join(dir, "chats"))
	if err != nil {
		return nil, nil, nil, err
	}
	pages, err := notes.Open(filepath.Join(dir, "notes"))
	if err != nil {
		return nil, nil, nil, err
	}
	docs, err := documents.Open(filepath.Join(dir, "documents"))
	if err != nil {
		_ = pages.Close()
		return nil, nil, nil, err
	}
	return store, pages, docs, nil
}

func openCoreStores(dir string, engAddr string, fx *runningFixture, fresh bool) (*coreStores, error) {
	var (
		store *chats.Store
		pages *notes.Store
		docs  *documents.Store
		err   error
	)
	if fresh {
		store, pages, docs, err = openEmptyCore(dir)
	} else {
		store, pages, docs, err = seed(dir)
	}
	if err != nil {
		return nil, err
	}
	fx.onClose(func() { _ = pages.Close() })
	fx.onClose(func() { _ = docs.Close() })
	client, err := engine.New("http://"+engAddr, "")
	if err != nil {
		return nil, err
	}
	ix, err := index.Open(filepath.Join(dir, "index.db"))
	if err != nil {
		return nil, err
	}
	fx.onClose(func() { _ = ix.Close() })
	docs.Index = ix
	syncer := index.NewSyncer(ix, pages, store)
	syncer.SetDocuments(docIndexSource{docs})
	ctx, stop := context.WithCancel(context.Background())
	syncDone := make(chan struct{})
	go func() {
		syncer.Run(ctx, time.Hour)
		close(syncDone)
	}()
	fx.onClose(func() { stop(); <-syncDone })
	hist, err := agent.OpenHistory(filepath.Join(dir, "notes-chat.json"))
	if err != nil {
		return nil, err
	}
	return &coreStores{
		chats: store, notes: pages, docs: docs, syncer: syncer, hist: hist, client: client, ctx: ctx,
	}, nil
}

type workspaceStores struct {
	sched  *schedule.Store
	clk    *schedule.Clock
	files  *sources.Store
	sheets *canvas.Store
	webSvc *websearch.Service
	batch  fixtureBatch
	kg     *knowledge.Syncer
	todos  *todos.Store
	devs   *devices.Store
}

func openWorkspaceStores(dir string, core *coreStores, fx *runningFixture) (*workspaceStores, error) {
	sched, err := seedSchedule(dir)
	if err != nil {
		return nil, err
	}
	fx.onClose(func() { _ = sched.Close() })
	clk := schedule.NewClock(sched, nil)
	_, _ = clk.CatchUp(core.ctx)
	files, err := seedSources(dir)
	if err != nil {
		return nil, err
	}
	sheets, err := seedCanvas(dir, core.chats, files)
	if err != nil {
		return nil, err
	}
	if err := seedChartData(files, sheets, core.chats); err != nil {
		return nil, err
	}
	webSvc, err := newFixtureWebSearch(dir, files, core.chats, core.syncer)
	if err != nil {
		return nil, err
	}
	batch, err := seedBatchJobs(dir, core.client)
	if err != nil {
		return nil, err
	}
	fx.onClose(batch.stop)
	ks, err := knowledge.Open(filepath.Join(dir, ".tona", "knowledge.db"))
	if err != nil {
		return nil, err
	}
	fx.onClose(func() { _ = ks.Close() })
	kg := knowledge.NewSyncer(ks, core.notes, core.docs, core.chats, files)
	if _, err := kg.Sync(core.ctx); err != nil {
		return nil, err
	}
	todoStore, err := seedTodos(dir, core.notes, core.docs)
	if err != nil {
		return nil, err
	}
	fx.onClose(func() { _ = todoStore.Close() })
	devStore, err := devices.Open(filepath.Join(dir, "devices.db"))
	if err != nil {
		return nil, err
	}
	fx.onClose(func() { _ = devStore.Close() })
	return &workspaceStores{
		sched: sched, clk: clk, files: files, sheets: sheets, webSvc: webSvc, batch: batch, kg: kg, todos: todoStore, devs: devStore,
	}, nil
}

func startFixture(dir string, port, ctlPort, enginePort int) (*runningFixture, error) {
	return startFixtureOpts(dir, port, ctlPort, enginePort, fixtureOpts{})
}

func startFixtureOpts(dir string, port, ctlPort, enginePort int, opts fixtureOpts) (*runningFixture, error) {
	b, err := bindListeners(port, ctlPort, enginePort, filepath.Join(dir, "active-model"))
	if err != nil {
		return nil, err
	}
	fx := &runningFixture{appPort: b.appPort, ctlPort: b.ctlPort, enginePort: b.eng.port, eng: b.eng}
	fx.onClose(func() { _ = b.appLn.Close() })
	fx.onClose(func() { _ = b.ctlLn.Close() })
	ok := false
	defer func() {
		if !ok {
			fx.close()
		}
	}()
	core, err := openCoreStores(dir, b.eng.addr, fx, opts.fresh)
	if err != nil {
		return nil, err
	}
	if opts.lanTest {
		if err := seedPairedProbe(core.notes, core.chats); err != nil {
			return nil, err
		}
	}
	ctl, models, stateFile, err := fakeTona(dir, strconv.Itoa(b.ctlPort))
	if err != nil {
		return nil, err
	}
	fx.onClose(ctl.Close)
	fx.onClose(models.Close)
	ws, err := openWorkspaceStores(dir, core, fx)
	if err != nil {
		return nil, err
	}
	core.syncer.SetTodos(ws.todos)
	schedApprovals := &schedule.Approvals{}
	jobExec := &schedule.Executor{Store: ws.sched, Engine: core.client, Notes: core.notes, Documents: core.docs}
	chatAgent := &agent.ChatRunner{
		Engine: core.client, Canvas: ws.sheets, Sources: ws.files, Documents: core.docs,
		Notes: core.notes, NoteSearch: core.syncer.FindNotes,
		Web: ws.webSvc, Schedule: ws.sched, ScheduleApprovals: schedApprovals, Todos: ws.todos,
	}
	runner := &agent.Runner{
		Engine: core.client, Notes: core.notes, Sources: ws.files, Find: core.syncer.FindNotes,
		History: core.hist, Confirms: &agent.Confirms{},
	}
	stateJSONPath := filepath.Join(dir, "state.json")
	backupSched := backup.NewScheduler(dir, "1.0.0", nil)
	cfg := server.Config{
		Port: strconv.Itoa(b.appPort), Token: token, Engine: core.client, Chats: core.chats, Notes: core.notes,
		Sources: ws.files, Canvas: ws.sheets, Documents: core.docs, Parser: fixturePDFParser{}, PDFRenderer: fixturePDFParser{},
		Knowledge: ws.kg, ChatAgent: chatAgent, WebSearch: ws.webSvc,
		Schedule: ws.sched, Clock: ws.clk, ScheduleApprovals: schedApprovals, JobExecutor: jobExec, Todos: ws.todos,
		BatchJobs: ws.batch.store, BatchProcessor: ws.batch.proc, BatchRunner: ws.batch.runner,
		Search: core.syncer, Control: ctl, Models: models, Backup: backupSched, Agent: runner, Devices: ws.devs, Web: web.Files,
		Version: "1.0.0", StatePath: stateJSONPath, SettingsPath: filepath.Join(dir, "settings.json"),
	}
	if opts.lanTest {
		cfg.LANEnabled = true
		cfg.BaseURL = fmt.Sprintf("http://127.0.0.1:%d", b.appPort)
	}
	sessions, err := server.OpenSessionStore(filepath.Join(dir, "app-sessions.db"), token)
	if err != nil {
		return nil, err
	}
	fx.onClose(func() { _ = sessions.Close() })
	cfg.SessionStore = sessions
	restarter := &appRestarter{fx: fx, cfg: cfg}
	if err := restarter.start(b.appLn); err != nil {
		return nil, err
	}
	fx.ctlSrv = controlServer(controlOpts{
		port: strconv.Itoa(b.ctlPort), stateFile: stateFile, batchFolder: ws.batch.folder,
		stateJSON: stateJSONPath, eng: b.eng, store: core.chats, docs: core.docs, app: restarter.set,
	})
	go serveQuiet(fx.ctlSrv, b.ctlLn)
	ok = true
	return fx, nil
}

func serveQuiet(srv *http.Server, ln net.Listener) {
	if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Println(err)
	}
}

// appRestarter stops and starts the app's HTTP server on its port with a new handler, as a restart of tona-app does:
// the sessions in memory are gone, the ones on disk (cfg.SessionStore) stay. Browser tests drive it over /app.
type appRestarter struct {
	fx  *runningFixture
	cfg server.Config
}

func (a *appRestarter) start(ln net.Listener) error {
	srv := server.NewHTTPServer(server.New(a.cfg))
	srv.Addr = fmt.Sprintf("127.0.0.1:%d", a.fx.appPort)
	a.fx.appMu.Lock()
	a.fx.appSrv = srv
	a.fx.appMu.Unlock()
	go serveQuiet(srv, ln)
	return nil
}

// set takes "down" (close the listener) or "up" (listen again on the same port with a new handler).
func (a *appRestarter) set(state string) error {
	a.fx.appMu.Lock()
	srv := a.fx.appSrv
	a.fx.appMu.Unlock()
	switch state {
	case "down":
		return srv.Close()
	case "up":
		ln, err := net.Listen("tcp4", srv.Addr)
		if err != nil {
			return err
		}
		return a.start(ln)
	}
	return fmt.Errorf("unknown app state %q", state)
}
