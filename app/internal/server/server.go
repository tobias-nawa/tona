// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package server is the HTTP side of tona-app: the embedded UI, the chat API and the checks in front of both.
package server

import (
	"encoding/json"
	"errors"
	"io"
	"io/fs"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/agentd"
	"github.com/tobias-nawa/tona/app/internal/backup"
	"github.com/tobias-nawa/tona/app/internal/batchjobs"
	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/devices"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/enginectl"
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
const DefaultPort = "8667"

// maxBody caps every JSON request body: a message (chats.MaxContent) plus its envelope.
const maxBody = chats.MaxContent + 4<<10

// Config is everything the server needs; the caller opens the stores and reads the secrets.
type Config struct {
	Port              string // the port it listens on; the Host and Origin checks are built from it
	Token             string // the app token from LoadToken
	Engine            *engine.Client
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
	Devices           *devices.Store                                               // optional persistent paired device store (devices.db, #710)
}

// New returns the handler with every check in front of every route.
func New(cfg Config) http.Handler {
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
		sessions: newSessions(cfg.Token, cfg.Port, secure, cfg.PairTokens, cfg.Devices),
		catalog:  cat,
		settings: newSettingsStore(cfg.SettingsPath, cat),
		sync:     newSyncState(),
	}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /api/session", s.loginSession)
	mux.HandleFunc("GET /api/session", s.sessions.require(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	}))
	mux.HandleFunc("DELETE /api/session", func(w http.ResponseWriter, r *http.Request) {
		s.sessions.logout(w, r)
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("GET /api/engine", s.sessions.require(s.engineStatus))
	mux.HandleFunc("GET /api/status", s.sessions.require(s.engineStatus))
	mux.HandleFunc("POST /api/engine/start", s.sessions.require(s.engineStart))
	mux.HandleFunc("POST /api/engine/stop", s.sessions.require(s.engineStop))
	mux.HandleFunc("POST /api/engine/yield", s.sessions.require(s.engineYield))
	mux.HandleFunc("GET /api/chats", s.sessions.require(s.listChats))
	mux.HandleFunc("POST /api/chats", s.sessions.require(s.createChat))
	mux.HandleFunc("GET /api/chats/{id}", s.sessions.require(s.getChat))
	mux.HandleFunc("PATCH /api/chats/{id}", s.sessions.require(s.renameChat))
	mux.HandleFunc("DELETE /api/chats/{id}", s.sessions.require(s.deleteChat))
	mux.HandleFunc("POST /api/chats/{id}/messages", s.sessions.require(s.sendMessage))
	mux.HandleFunc("POST /api/chats/{id}/compact", s.sessions.require(s.compactChat))
	s.audioRoutes(mux)
	s.modelRoutes(mux)
	s.notesRoutes(mux)
	s.documentRoutes(mux)
	s.searchRoutes(mux)
	s.noteChatRoutes(mux)
	s.scheduledRoutes(mux)
	s.todoRoutes(mux)
	s.syncRoutes(mux)
	s.agentStatusRoutes(mux)
	s.batchJobRoutes(mux)
	s.sourceRoutes(mux)
	s.canvasRoutes(mux)
	s.webSearchRoutes(mux)
	s.knowledgeRoutes(mux)
	s.workspaceKnowledgeRoutes(mux)
	s.scopeRoutes(mux)
	s.updateStatusRoutes(mux)
	s.licenseRoutes(mux)
	s.deviceRoutes(mux)
	s.backupRoutes(mux)
	s.i18nRoutes(mux)
	mux.HandleFunc("/api/", func(w http.ResponseWriter, _ *http.Request) {
		writeError(w, http.StatusNotFound, "not_found", "No such API route.")
	})
	// "/" and not "GET /": a method pattern would overlap with the "/api/" fallback and make the mux panic. The guard
	// lets only GET and HEAD reach the files.
	mux.Handle("/", static(cfg.Web))
	// The standard library's check against cross-origin writes (Go 1.25) sits behind the own, stricter one as a
	// second layer.
	cop := http.NewCrossOriginProtection()
	if cfg.PublicURL != "" {
		if origin, _, _, err := ParsePublicURL(cfg.PublicURL); err == nil {
			_ = cop.AddTrustedOrigin(origin)
		}
	}
	g := newGuard(guardConfig{
		port: cfg.Port, allowedHosts: cfg.AllowedHosts, publicURL: cfg.PublicURL, tls: cfg.TLS,
	})
	return headers(g.check(cop.Handler(s.withStoreLock(mux))))
}

// NewHTTPServer wraps the handler with the timeouts of a local server. There is no write timeout: an answer streams
// for as long as the model writes.
func NewHTTPServer(h http.Handler) *http.Server {
	return &http.Server{
		Handler:           h,
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       2 * time.Minute,
		MaxHeaderBytes:    32 << 10,
	}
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
	catalog           *i18n.Catalog
	settings          *settingsStore
	sync              *syncState
	agentPauseTimeout time.Duration // defaults to 15s; overridable in tests
}

// withStoreLock serializes live workspace restore (exclusive Lock) against all other requests (shared RLock).
// Long-running SSE/LLM requests are tracked separately so restore returns 409 Conflict instead of blocking
// all subsequent requests behind storeMu.Lock().
func (s *api) withStoreLock(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && (r.URL.Path == "/api/backup/restore" || r.URL.Path == "/api/backup/remote/restore") {
			next.ServeHTTP(w, r)
			return
		}
		if isStreamingRequest(r) {
			if !s.enterStream() {
				writeError(w, http.StatusConflict, "restore_in_progress", "A workspace restore is in progress. Try again in a moment.")
				return
			}
			defer s.leaveStream()
		}
		s.storeMu.RLock()
		defer s.storeMu.RUnlock()
		next.ServeHTTP(w, r)
	})
}

func isStreamingRequest(r *http.Request) bool {
	if r.Method != http.MethodPost {
		return false
	}
	p := r.URL.Path
	switch p {
	case "/api/notes/chat", "/api/todos/ask", "/api/knowledge/ask", "/api/documents/query",
		"/api/documents/reorganize/propose", "/api/audio/transcriptions":
		return true
	}
	if strings.HasPrefix(p, "/api/chats/") && (strings.HasSuffix(p, "/messages") || strings.HasSuffix(p, "/compact")) {
		return true
	}
	return strings.HasPrefix(p, "/api/todos/") && strings.HasSuffix(p, "/ask")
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

// readJSON decodes a JSON body of at most maxBody bytes, sent as application/json (which a cross-origin form cannot
// send without a preflight). It answers the error itself and returns false.
func readJSON(w http.ResponseWriter, r *http.Request, v any) bool {
	return readJSONMax(w, r, v, maxBody)
}

// readJSONMax is readJSON with the body limit of the route.
func readJSONMax(w http.ResponseWriter, r *http.Request, v any, limit int64) bool {
	ct := r.Header.Get("Content-Type")
	if ct != "application/json" && !strings.HasPrefix(ct, "application/json;") {
		writeError(w, http.StatusUnsupportedMediaType, "bad_request", "Send JSON.")
		return false
	}
	// The read deadline is set here, per request, and not on the server: a server-wide one would also end streams
	rc := http.NewResponseController(w)
	_ = rc.SetReadDeadline(time.Now().Add(30 * time.Second))
	defer func() { _ = rc.SetReadDeadline(time.Time{}) }()
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, limit))
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		var tooBig *http.MaxBytesError
		if errors.As(err, &tooBig) {
			writeError(w, http.StatusRequestEntityTooLarge, "too_large", "The message is too long.")
		} else {
			writeError(w, http.StatusBadRequest, "bad_request", "The request is not valid JSON.")
		}
		return false
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		writeError(w, http.StatusBadRequest, "bad_request", "The request carries more than one JSON value.")
		return false
	}
	return true
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

// writeError answers in one shape: a code for the UI to act on and a sentence for the user.
func writeError(w http.ResponseWriter, status int, code, message string) {
	writeJSON(w, status, map[string]string{"error": code, "message": message})
}
