// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona-app serves the Tona chat UI on 127.0.0.1 and talks to the engine over its API.
//
//	tona-app [flags]        start; prints the sign-in link when started from a terminal
//	tona-app url [flags]    print the sign-in link of the running app
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"syscall"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agentd"
	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/notify"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/server"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
	"github.com/tobias-nawa/tona/app/internal/todos"
	"github.com/tobias-nawa/tona/app/internal/websearch"
	"github.com/tobias-nawa/tona/app/web"
)

var (
	version = "dev"
	commit  = "unknown"
)

func versionLine() string {
	return fmt.Sprintf("tona-app %s (%s)\n", version, commit)
}

// searchSyncEvery: how often the index looks for pages changed outside the app; changes through the app show at once.
const searchSyncEvery = 30 * time.Second

// scheduleTickEvery: how often the stage-1 in-app clock ticks while tona-app is open.
const scheduleTickEvery = 15 * time.Second

// canvasClockTickEvery: how often tona-app checks armed canvas timers and alarms in the background.
const canvasClockTickEvery = 2 * time.Second

type options struct {
	port, engineURL, keyFile, dataDir, tokenFile string
	engineControl, engineLog                     string
	host, tlsCert, tlsKey, publicURL             string
	newToken, open, printURL                     bool
	serverOnly, lan, qr, showVersion             bool
}

func main() {
	log.SetFlags(0)
	log.SetPrefix("tona-app: ")
	args := os.Args[1:]
	if len(args) > 0 && args[0] == "backup" {
		if err := runBackupCLI(args[1:], os.Stdout); err != nil {
			log.Fatal(err)
		}
		return
	}
	printURL := len(args) > 0 && args[0] == "url"
	if printURL {
		args = args[1:]
	}
	opt, err := parseFlags(args)
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return
		}
		log.Fatal(err)
	}
	if opt.showVersion {
		_, _ = fmt.Fprint(os.Stdout, versionLine())
		return
	}
	if printURL {
		err = showURL(opt)
	} else {
		err = run(opt)
	}
	if err != nil {
		log.Fatal(err)
	}
}

func parseFlags(args []string) (options, error) {
	var o options
	fl := flag.NewFlagSet("tona-app", flag.ContinueOnError)
	fl.StringVar(&o.port, "port", server.DefaultPort, "port on 127.0.0.1")
	fl.StringVar(&o.engineURL, "engine", engine.DefaultEngineURL(), "address of the Tona engine")
	fl.StringVar(&o.keyFile, "engine-key-file", defaultKeyFile(), "file with the engine key (none: no key is sent)")
	fl.StringVar(&o.dataDir, "data-dir", defaultDataDir(), "folder for the chats and notes")
	fl.StringVar(&o.tokenFile, "token-file", configPath("app-token"), "file with the sign-in token (mode 0600)")
	fl.StringVar(&o.engineControl, "engine-control", "auto",
		"start and stop the engine through this tona program: auto (next to tona-app, else on PATH), off, or an absolute path")
	fl.StringVar(&o.engineLog, "engine-log", "", "engine log file whose tail explains a failed start (Linux: the journal of the user service)")
	fl.BoolVar(&o.newToken, "new-token", false, "replace the sign-in token; every browser signs in again")
	fl.BoolVar(&o.open, "open", false, "open the sign-in link in the browser")
	fl.BoolVar(&o.printURL, "print-url", false, "print the sign-in link even when stdout is not a terminal")
	fl.BoolVar(&o.serverOnly, "server-only", false, "headless server mode: never open a window or browser; print pairing URL and QR code")
	fl.BoolVar(&o.lan, "lan", false, "bind on 0.0.0.0 so phones and tablets on your LAN can connect")
	fl.StringVar(&o.host, "host", "", "bind on a specific IP address (default 127.0.0.1)")
	fl.StringVar(&o.tlsCert, "tls-cert", "", "PEM certificate file for native HTTPS (pair with --tls-key)")
	fl.StringVar(&o.tlsKey, "tls-key", "", "PEM private key file for native HTTPS (pair with --tls-cert)")
	fl.StringVar(&o.publicURL, "public-url", "", "external reverse-proxy URL (e.g. https://tona.tailnet.ts.net)")
	fl.BoolVar(&o.qr, "qr", false, "print a compact Unicode QR code for the sign-in URL")
	fl.BoolVar(&o.showVersion, "version", false, "print version and exit")
	if err := fl.Parse(args); err != nil {
		return o, err
	}
	if fl.NArg() > 0 {
		return o, fmt.Errorf("unknown argument %q", fl.Arg(0))
	}
	if o.showVersion {
		return o, nil
	}
	n, err := strconv.Atoi(o.port)
	if err != nil || n < 1024 || n > 65535 || o.port == "8662" {
		return o, fmt.Errorf("--port %q: give a free port from 1024 to 65535, not the engine's 8662", o.port)
	}
	if o.dataDir != "" {
		absDir, err := filepath.Abs(o.dataDir)
		if err != nil {
			return o, fmt.Errorf("--data-dir %q: %w", o.dataDir, err)
		}
		o.dataDir = absDir
	}
	if _, err := resolveNetPlan(o, detectLANIPs, os.Hostname); err != nil {
		return o, err
	}
	return o, nil
}

type appStores struct {
	chats      *chats.Store
	notes      *notes.Store
	sources    *sources.Store
	canvas     *canvas.Store
	docs       *documents.Store
	todos      *todos.Store
	sync       *syncstore.Store
	stopForget func()
}

func (s appStores) close() {
	if s.stopForget != nil {
		s.stopForget()
	}
	if s.todos != nil {
		_ = s.todos.Close()
	}
	if s.sync != nil {
		_ = s.sync.Close()
	}
	if s.docs != nil {
		_ = s.docs.Close()
	}
	if s.notes != nil {
		_ = s.notes.Close()
	}
}

func openStores(dataDir string) (appStores, error) {
	store, err := chats.Open(filepath.Join(dataDir, "chats"))
	if err != nil {
		return appStores{}, err
	}
	for _, s := range store.Skipped {
		log.Printf("skipped a chat file: %s", s)
	}
	pages, err := notes.Open(filepath.Join(dataDir, "notes"))
	if err != nil {
		return appStores{}, err
	}
	files, err := sources.Open(filepath.Join(dataDir, "sources"))
	if err != nil {
		_ = pages.Close()
		return appStores{}, err
	}
	sheets, err := canvas.Open(filepath.Join(dataDir, "canvas"), mediaCheck(files))
	if err != nil {
		_ = pages.Close()
		return appStores{}, err
	}
	docs, err := documents.Open(filepath.Join(dataDir, "documents"))
	if err != nil {
		_ = pages.Close()
		return appStores{}, err
	}
	syncStore, todoStore, err := openSyncAndTodos(dataDir, pages, docs)
	if err != nil {
		_ = docs.Close()
		_ = pages.Close()
		return appStores{}, err
	}
	sheets.Used = func(chat, source string) { recordCanvasUse(files, store, chat, source) }
	ctx, cancel := context.WithCancel(context.Background())
	forgetDone := make(chan struct{})
	go func() {
		forgetLoop(ctx, files)
		close(forgetDone)
	}()
	stopForget := func() {
		cancel()
		<-forgetDone
	}
	return appStores{
		chats: store, notes: pages, sources: files, canvas: sheets,
		docs: docs, todos: todoStore, sync: syncStore, stopForget: stopForget,
	}, nil
}

func openSyncAndTodos(dataDir string, pages *notes.Store, docs *documents.Store) (*syncstore.Store, *todos.Store, error) {
	todosPath := filepath.Join(dataDir, "todos.db")
	syncStore, err := syncstore.Open(filepath.Join(dataDir, "sync.db"))
	if err != nil {
		return nil, nil, err
	}
	if err := syncStore.ImportLegacyTodosDB(todosPath); err != nil {
		_ = syncStore.Close()
		return nil, nil, err
	}
	todoStore, err := todos.Open(todosPath)
	if err != nil {
		_ = syncStore.Close()
		return nil, nil, err
	}
	todoStore.SetSources(pages, docs)
	todoStore.SetSyncStore(syncStore)
	return syncStore, todoStore, nil
}

func openAuthAndEngine(o options) (string, *engine.Client, error) {
	token, err := server.LoadToken(o.tokenFile, o.newToken)
	if err != nil {
		return "", nil, err
	}
	key, err := engine.ReadKeyFile(o.keyFile)
	if err != nil {
		return "", nil, err
	}
	eng, err := engine.New(o.engineURL, key)
	if err != nil {
		return "", nil, err
	}
	return token, eng, nil
}

func run(o options) error {
	token, eng, err := openAuthAndEngine(o)
	if err != nil {
		return err
	}
	ui, err := fs.Sub(web.Files, ".")
	if err != nil {
		return err
	}
	ctl, models, closeCtl, err := openControlAndModels(o, eng.URL())
	if err != nil {
		return err
	}
	defer closeCtl()
	schedApprovals, parser := &schedule.Approvals{}, openParser()
	agentClient := agentd.NewClient(agentd.DefaultPort, configPath("agent-token"))
	osNotifier := notify.NewOSNotifier("Tona", nil)
	defer func() { _ = osNotifier.Close() }()
	rt, err := newWorkspaceRuntime(workspaceDeps{
		dataDir: o.dataDir, eng: eng, parser: parser,
		schedApprovals: schedApprovals, osNotifier: osNotifier,
	})
	if err != nil {
		return err
	}
	defer rt.close()
	// Default is tcp4 on 127.0.0.1 only; --lan or --host opts in to wider binding.
	plan, ln, err := openAppListener(o)
	if err != nil {
		return err
	}
	stopMDNS := startMDNS(plan, ln)
	defer stopMDNS()
	pairStore := server.NewPairStore()
	cfg := server.Config{
		Port: o.port, Token: token, Engine: eng, Parser: parser, PDFRenderer: asPDFRenderer(parser),
		ScheduleApprovals: schedApprovals, Control: ctl, Models: models, AgentDaemon: agentClient,
		Notifier: osNotifier, WithClosedStores: rt.withClosedStores, Web: ui,
		SettingsPath: filepath.Join(o.dataDir, "settings.json"),
	}
	rt.applyToConfig(&cfg)
	applyNetConfig(&cfg, plan, pairStore)
	srv := server.NewHTTPServer(server.New(cfg))
	announceServer(os.Stdout, isTerminal(os.Stdout), o, plan, token, pairStore)
	return serve(srv, ln)
}

func openIndex(dataDir string, eng *engine.Client, st appStores) (*index.Index, *index.Syncer, func(), error) {
	ix, err := index.Open(filepath.Join(dataDir, "index.db"))
	if err != nil {
		return nil, nil, nil, err
	}
	st.docs.Index = ix
	st.docs.Extractor = &documents.ModelExtractor{Client: eng}
	st.docs.QueryPlanner = &documents.ModelQueryPlanner{Client: eng}
	st.docs.Reorganizer = &documents.ModelReorganizer{Client: eng}
	st.docs.VersionDetector = &documents.ModelVersionDetector{Client: eng}
	st.docs.OCR = &documents.ModelOCR{Client: eng}
	transcriber := &documents.ModelTranscriber{Client: eng}
	st.docs.Transcriber = transcriber
	st.sources.Transcriber = transcriber.TranscribeAudio
	syncer := index.NewSyncer(ix, st.notes, st.chats)
	syncer.SetDocuments(docIndexSource{st.docs})
	ctx, stop := context.WithCancel(context.Background())
	synced := make(chan struct{})
	go func() { syncer.Run(ctx, searchSyncEvery); close(synced) }()
	cleanup := func() {
		stop()
		<-synced // before ix.Close: no pass runs on a closed index
		_ = ix.Close()
	}
	return ix, syncer, cleanup, nil
}

func openSchedule(dataDir string, eng *engine.Client, pages *notes.Store, docs *documents.Store, docSearch documents.TextSearcher) (*schedule.Store, *schedule.Clock, *schedule.Executor, func(), error) {
	sched, err := schedule.Open(filepath.Join(dataDir, "scheduled.db"))
	if err != nil {
		return nil, nil, nil, nil, err
	}
	exec := &schedule.Executor{Store: sched, Engine: eng, Notes: pages, Documents: docs, DocSearch: docSearch}
	clk := schedule.NewClock(sched, func(ctx context.Context, job schedule.Job) {
		if _, _, err := exec.RunJob(ctx, job); err != nil {
			log.Printf("scheduled job %s (%q): %v", job.ID, job.Title, err)
		}
	})
	if _, err := clk.CatchUp(context.Background()); err != nil {
		_ = sched.Close()
		return nil, nil, nil, nil, err
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { clk.Run(ctx, scheduleTickEvery); close(done) }()
	cleanup := func() {
		cancel()
		<-done
		_ = sched.Close()
	}
	return sched, clk, exec, cleanup, nil
}

func serve(srv *http.Server, ln net.Listener) error {
	sigCtx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	ctx, cancelWatch := shutdownContext(sigCtx, os.Stdin, os.Getenv(parentStdinShutdownEnv) == "1")
	defer cancelWatch()
	done := make(chan error, 1)
	go func() { done <- srv.Serve(ln) }()
	select {
	case err := <-done:
		return err
	case <-ctx.Done():
	}
	shut, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := srv.Shutdown(shut); err != nil {
		return srv.Close()
	}
	if err := <-done; err != nil && !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

func isTerminal(f *os.File) bool {
	info, err := f.Stat()
	return err == nil && info.Mode()&os.ModeCharDevice != 0
}

// forgetLoop deletes the sources past the "forget after 90 days" setting (off by default): at the start and then every
// hour, which is fine-grained enough for a limit counted in days.
func forgetLoop(ctx context.Context, files *sources.Store) {
	sweep := func() {
		if n, err := files.Sweep(); err != nil {
			log.Printf("sources: forgetting failed: %v", err)
		} else if n > 0 {
			log.Printf("sources: forgot %d sources not used for 90 days", n)
		}
	}
	sweep()
	t := time.NewTicker(time.Hour)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			sweep()
		}
	}
}

// mediaCheck says whether a source id names an image or audio file of the kind a widget asks for.
func mediaCheck(files *sources.Store) canvas.SourceCheck {
	return func(id, kind string) bool {
		src, err := files.Get(id)
		if err != nil {
			return false
		}
		have, _ := sources.MediaType(src.Name)
		return have == kind
	}
}

// recordCanvasUse tells Sources that a chat's canvas shows a source.
func recordCanvasUse(files *sources.Store, store *chats.Store, chat, source string) {
	title := "Chat"
	if c, err := store.Get(chat); err == nil {
		title = c.Title
	}
	if err := files.RecordUse(source, sources.Use{Kind: "chat", Ref: chat, Title: title}); err != nil {
		log.Printf("sources: %v", err)
	}
}

type docIndexSource struct{ s *documents.Store }

func (d docIndexSource) DocStamps() ([]index.DocStamp, error) {
	stamps, err := d.s.Stamps()
	if err != nil {
		return nil, err
	}
	out := make([]index.DocStamp, len(stamps))
	for i, st := range stamps {
		out[i] = index.DocStamp{ID: st.ID, Rev: st.Rev, Title: st.Title}
	}
	return out, nil
}

func (d docIndexSource) PageTexts(id string) ([]string, error) { return d.s.PageTexts(id) }
func (d docIndexSource) Gen() uint64                           { return d.s.Gen() }

type scheduleDeadlineSink struct{ s *schedule.Store }

func (k scheduleDeadlineSink) SyncDocumentDeadline(docID, title, details string, dueDate time.Time) error {
	_, err := k.s.UpsertDocumentDeadline(schedule.DocumentDeadline{
		SourceRef: "doc:" + docID,
		Title:     title,
		Details:   details,
		DueAt:     dueDate,
	})
	return err
}

func (k scheduleDeadlineSink) RemoveDocumentDeadline(docID string) error {
	return k.s.DeleteDocumentDeadline("doc:" + docID)
}

type docTextSearcher struct{ s *index.Syncer }

func (d docTextSearcher) SearchDocuments(query string, limit int) ([]documents.TextHit, error) {
	hits, err := d.s.Search(query, index.Options{Kinds: []string{index.KindDocument}, Limit: limit})
	if err != nil {
		return nil, err
	}
	out := make([]documents.TextHit, len(hits))
	for i, h := range hits {
		out[i] = documents.TextHit{DocID: h.Src, Title: h.Title, Page: h.Page, Snippet: h.Snippet}
	}
	return out, nil
}

func openWebSearch(dataDir string, files *sources.Store, docs *documents.Store, store *chats.Store, syncer *index.Syncer) (*websearch.Service, error) {
	settings, err := websearch.OpenSettings(filepath.Join(dataDir, "web-search.json"))
	if err != nil {
		return nil, err
	}
	searcher := localPrivacySearcher{syncer: syncer, docs: docs, sources: files}
	return &websearch.Service{
		Provider:  &websearch.DDGProvider{},
		Fetcher:   &websearch.HTTPFetcher{},
		Guard:     &websearch.PrivacyGuard{Local: searcher, ChatLocal: searcher},
		Approvals: &websearch.Approvals{},
		Settings:  settings,
		Sources:   files,
		ChatTitle: func(id string) string {
			if c, err := store.Get(id); err == nil {
				return c.Title
			}
			return "Chat"
		},
	}, nil
}
