// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package server is the HTTP side of tona-app: the embedded UI, the chat API and the checks in front of both.
package server

import (
	"io/fs"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/agentd"
	"github.com/tobias-nawa/tona/app/internal/apptoken"
	"github.com/tobias-nawa/tona/app/internal/backup"
	"github.com/tobias-nawa/tona/app/internal/batchjobs"
	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/devices"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/enginectl"
	"github.com/tobias-nawa/tona/app/internal/httpx"
	"github.com/tobias-nawa/tona/app/internal/i18n"
	"github.com/tobias-nawa/tona/app/internal/knowledge"
	"github.com/tobias-nawa/tona/app/internal/modelctl"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/notify"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
	"github.com/tobias-nawa/tona/app/internal/todos"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

// DefaultPort of tona-app: next to the engine's 8662, clear of 8663 (the engine's fallback port) and of the test
// ports 8673 to 8676 of the client tests.
const DefaultPort = apptoken.DefaultAppPort

// maxBody caps every JSON request body: a message (chats.MaxContent) plus its envelope.
const maxBody = chats.MaxContent + 4<<10

// Config is everything the server needs; the caller opens the stores and reads the secrets.
type Config struct {
	Port              string // the port it listens on; the Host and Origin checks are built from it
	Token             string // the app token from LoadToken
	Engine            *engine.Client
	ForgetQueue       *engine.ForgetQueue // nil: deleting a chat does not ask the engine to delete what it stored for it
	Chats             *chats.Store
	Notes             *notes.Store
	Sources           *sources.Store                                               // nil: sources routes answer unavailable
	Canvas            *canvas.Store                                                // nil: canvas routes answer unavailable
	Documents         *documents.Store                                             // nil: documents routes answer unavailable
	Parser            documents.Parser                                             // nil: documents use plain-text fallback
	PDFRenderer       parseclient.PDFRenderer                                      // nil: falls back to Parser if it implements PDFRenderer
	Schedule          *schedule.Store                                              // nil: scheduled routes answer unavailable
	Clock             *schedule.Clock                                              // nil: no startup catch-up summary
	ScheduleApprovals *schedule.Approvals                                          // nil: schedule approval routes answer not found (#292)
	JobExecutor       *schedule.Executor                                           // nil: on-demand scheduled job runs unavailable (#292)
	Todos             *todos.Store                                                 // nil: todos routes answer unavailable (#637)
	Sync              *syncstore.Store                                             // nil: workspace sync routes answer unavailable (#828)
	BatchJobs         *batchjobs.Store                                             // nil: folder batch job routes answer unavailable (#61)
	BatchProcessor    *batchjobs.Processor                                         // nil: constructed from Engine + Parser
	BatchRunner       *batchjobs.Runner                                            // nil: batch jobs stay queued until a runner is wired
	ForegroundBusy    *atomic.Int32                                                // optional counter incremented during foreground chat streams
	Search            Searcher                                                     // nil: the search route answers that it is not available
	Knowledge         *knowledge.Syncer                                            // nil: workspace knowledge graph routes answer unavailable (#638)
	Agent             *agent.Runner                                                // the chat about the notes
	ChatAgent         *agent.ChatRunner                                            // the chats, with the functions for their canvas
	WebSearch         *websearch.Service                                           // nil: web search routes answer unavailable (#106)
	Control           *enginectl.Controller                                        // nil: the app cannot start or stop the engine
	Models            *modelctl.Controller                                         // nil: the app cannot install models
	AgentDaemon       *agentd.Client                                               // nil: tona-agent daemon status unavailable
	NotifyPolicy      *notify.Policy                                               // nil: in-app notification pause/quiet-hours fallback unavailable
	Notifier          notify.Notifier                                              // nil: native OS desktop notifications skipped (tests/headless)
	Backup            *backup.Scheduler                                            // nil: workspace backup routes answer unavailable (#680)
	WithClosedStores  func(fn func() (func() error, error)) (func(*Config), error) // optional: close/reopen workspace stores around live restore (#680)
	Web               fs.FS                                                        // the UI files, index.html at the root
	Version           string                                                       // optional app version for /api/update-status and /api/licenses
	StatePath         string                                                       // optional override for ~/.local/share/tona/state.json
	SettingsPath      string                                                       // optional path for persisted UI settings (locale, onboarded)
	I18n              *i18n.Catalog                                                // optional localization catalog (defaults to embedded app/locales)
	LicensePath       string                                                       // optional override for tona-LICENSES.txt
	AllowedHosts      []string                                                     // optional LAN IPs or hostnames allowed on Port in addition to loopback
	PublicURL         string                                                       // optional reverse-proxy origin (e.g. https://tona.tailnet.ts.net)
	LANEnabled        bool                                                         // true when listening beyond loopback (--lan or non-loopback --host)
	TLS               bool                                                         // true when serving native HTTPS (--tls-cert/--tls-key)
	BaseURL           string                                                       // canonical base URL for QR pairing links
	PairTokens        *PairStore                                                   // optional shared pairing token store (created if nil)
	SessionStore      *SessionStore                                                // optional: keeps browser sign-ins across a restart (hashed, with expiry)
	Devices           *devices.Store                                               // optional persistent paired device store (devices.db, #710)
}

// New returns the handler with every check in front of every route.
func New(cfg Config) http.Handler {
	s, h := newServer(cfg)
	_ = s
	return h
}

func newServer(cfg Config) (*api, http.Handler) {
	secure := cfg.TLS || strings.HasPrefix(strings.ToLower(cfg.PublicURL), "https://")
	cat := cfg.I18n
	if cat == nil {
		var err error
		cat, err = i18n.Default()
		if err != nil {
			panic("server: embedded i18n catalog failed to load: " + err.Error())
		}
	}
	s := &api{
		cfg:      cfg,
		sessions: newSessions(cfg.Token, cfg.Port, secure, cfg.PairTokens, cfg.Devices, cfg.SessionStore),
		catalog:  cat,
		settings: newSettingsStore(cfg.SettingsPath, cat),
		sync:     newSyncState(),
	}
	mux := http.NewServeMux()
	rb := newRouteBuilder(s, mux)
	for _, mod := range s.routeModules() {
		mod.RegisterRoutes(rb)
	}
	s.routes = rb.routes
	mux.HandleFunc("/api/", func(w http.ResponseWriter, _ *http.Request) {
		httpx.WriteError(w, http.StatusNotFound, "not_found", "No such API route.")
	})
	// "/" and not "GET /": a method pattern would overlap with the "/api/" fallback and make the mux panic. The guard
	// lets only GET and HEAD reach the files.
	mux.Handle("/", static(cfg.Web))
	// The standard library's check against cross-origin writes (Go 1.25) sits behind the own, stricter one as a
	// second layer.
	cop := httpx.CrossOriginProtection(cfg.PublicURL)
	g := newGuard(guardConfig{
		port: cfg.Port, allowedHosts: cfg.AllowedHosts, publicURL: cfg.PublicURL, tls: cfg.TLS,
	})
	return s, httpx.SecurityHeaders(g.check(cop.Handler(mux)))
}

// NewHTTPServer wraps the handler with the timeouts of a local server. There is no write timeout: an answer streams
// for as long as the model writes.
func NewHTTPServer(h http.Handler) *http.Server {
	return httpx.NewLocalServer(h)
}

// static serves the embedded UI. Folder listings are refused: only named files exist.
func static(web fs.FS) http.Handler {
	files := http.FileServerFS(web)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" && strings.HasSuffix(r.URL.Path, "/") {
			http.NotFound(w, r)
			return
		}
		files.ServeHTTP(w, r)
	})
}

type api struct {
	cfg               Config
	sessions          *sessions
	storeMu           sync.RWMutex
	streamMu          sync.Mutex
	activeStreams     int
	restoring         bool
	routes            []RouteMeta
	catalog           *i18n.Catalog
	settings          *settingsStore
	sync              *syncState
	agentPauseTimeout time.Duration // defaults to 15s; overridable in tests
}

func (s *api) enterStream() bool {
	s.streamMu.Lock()
	defer s.streamMu.Unlock()
	if s.restoring {
		return false
	}
	s.activeStreams++
	return true
}

func (s *api) leaveStream() {
	s.streamMu.Lock()
	s.activeStreams--
	s.streamMu.Unlock()
}

func (s *api) beginRestore() bool {
	s.streamMu.Lock()
	defer s.streamMu.Unlock()
	if s.restoring || s.activeStreams > 0 {
		return false
	}
	s.restoring = true
	return true
}

func (s *api) endRestore() {
	s.streamMu.Lock()
	s.restoring = false
	s.streamMu.Unlock()
}

// readJSON decodes a JSON body of at most maxBody bytes, sent as application/json.
func readJSON(w http.ResponseWriter, r *http.Request, v any) bool {
	return httpx.ReadJSON(w, r, v, maxBody)
}

// readJSONMax is readJSON with the body limit of the route.
func readJSONMax(w http.ResponseWriter, r *http.Request, v any, limit int64) bool {
	return httpx.ReadJSON(w, r, v, limit)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	httpx.WriteJSON(w, status, v)
}

// writeError answers in one shape: a code for the UI to act on and a sentence for the user.
func writeError(w http.ResponseWriter, status int, code, message string) {
	httpx.WriteError(w, status, code, message)
}
