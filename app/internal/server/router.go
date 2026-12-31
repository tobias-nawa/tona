// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"net/http"
	"time"

	"github.com/tobias-nawa/tona/app/internal/httpx"
)

const (
	// defaultWriteDeadline bounds non-streaming HTTP responses so stalled clients cannot pin workers.
	defaultWriteDeadline = 5 * time.Minute
	// defaultNonStreamMaxBody caps non-streaming request bodies above all route-specific limits
	// (such as 256 MiB backup uploads); streaming routes bypass this wrap.
	defaultNonStreamMaxBody int64 = maxBackupUploadBytes + (4 << 20)
)

// PairedPolicy declares whether a route is reachable by paired mobile devices.
type PairedPolicy int

const (
	// PairedPolicyUnset is invalid and rejected by route-table tests so new routes always declare a policy.
	PairedPolicyUnset PairedPolicy = iota
	// PairedDesktopOnly blocks paired mobile devices centrally in router middleware with 403 Forbidden.
	PairedDesktopOnly
	// PairedScoped permits paired mobile devices; the handler enforces local-scope isolation.
	PairedScoped
	// PairedPublic permits unauthenticated bootstrap, login, logout, or pairing-exchange traffic.
	PairedPublic
)

// RouteOpts configures declarative per-route middleware on RouteRegistrar.
type RouteOpts struct {
	Streaming     bool          // long-running SSE/LLM/upload route guarded by streamGuard
	Public        bool          // route handles its own auth (login, logout, pairing exchange)
	Restore       bool          // route acquires exclusive storeMu.Lock after auth; skips shared RLock
	Paired        PairedPolicy  // explicit paired-device access policy (required on every route)
	MaxBodyBytes  int64         // optional non-streaming body cap override; 0 uses defaultNonStreamMaxBody
	WriteDeadline time.Duration // optional non-streaming write deadline override; 0 uses defaultWriteDeadline
}

// RouteMeta describes one route registered through RouteRegistrar.
type RouteMeta struct {
	Pattern   string
	Streaming bool
	Public    bool
	Restore   bool
	Paired    PairedPolicy
}

// RouteRegistrar mounts HTTP routes with declarative authentication, paired-device policy, store locking, and streamGuard.
type RouteRegistrar interface {
	HandleDesktop(pattern string, h http.HandlerFunc)
	HandleDesktopStream(pattern string, h http.HandlerFunc)
	HandleScoped(pattern string, h http.HandlerFunc)
	HandleScopedStream(pattern string, h http.HandlerFunc)
	HandlePublic(pattern string, h http.HandlerFunc)
	HandleRestore(pattern string, h http.HandlerFunc)
	Register(pattern string, h http.HandlerFunc, opts RouteOpts)
}

// RouteModule registers a cohesive domain group of HTTP routes on a RouteRegistrar.
type RouteModule interface {
	Name() string
	RegisterRoutes(r RouteRegistrar)
}

type routeModule struct {
	name     string
	register func(RouteRegistrar)
}

func (m routeModule) Name() string                    { return m.name }
func (m routeModule) RegisterRoutes(r RouteRegistrar) { m.register(r) }

type routeBuilder struct {
	api              *api
	mux              *http.ServeMux
	routes           []RouteMeta
	writeDeadline    time.Duration
	nonStreamMaxBody int64
}

func newRouteBuilder(s *api, mux *http.ServeMux) *routeBuilder {
	return &routeBuilder{
		api:              s,
		mux:              mux,
		writeDeadline:    defaultWriteDeadline,
		nonStreamMaxBody: defaultNonStreamMaxBody,
	}
}

func (b *routeBuilder) HandleDesktop(pattern string, h http.HandlerFunc) {
	b.Register(pattern, h, RouteOpts{Paired: PairedDesktopOnly})
}

func (b *routeBuilder) HandleDesktopStream(pattern string, h http.HandlerFunc) {
	b.Register(pattern, h, RouteOpts{Streaming: true, Paired: PairedDesktopOnly})
}

func (b *routeBuilder) HandleScoped(pattern string, h http.HandlerFunc) {
	b.Register(pattern, h, RouteOpts{Paired: PairedScoped})
}

func (b *routeBuilder) HandleScopedStream(pattern string, h http.HandlerFunc) {
	b.Register(pattern, h, RouteOpts{Streaming: true, Paired: PairedScoped})
}

func (b *routeBuilder) HandlePublic(pattern string, h http.HandlerFunc) {
	b.Register(pattern, h, RouteOpts{Public: true, Paired: PairedPublic})
}

func (b *routeBuilder) HandleRestore(pattern string, h http.HandlerFunc) {
	b.Register(pattern, h, RouteOpts{Restore: true, Public: true, Paired: PairedDesktopOnly})
}

func (b *routeBuilder) Register(pattern string, h http.HandlerFunc, opts RouteOpts) {
	b.routes = append(b.routes, RouteMeta{
		Pattern:   pattern,
		Streaming: opts.Streaming,
		Public:    opts.Public,
		Restore:   opts.Restore,
		Paired:    opts.Paired,
	})
	b.mux.HandleFunc(pattern, b.wrap(h, opts))
}

func requireDesktop(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if isPairedDeviceRequest(r) {
			writeError(w, http.StatusForbidden, "desktop_only", "This action is only available on the host desktop.")
			return
		}
		next(w, r)
	}
}

func (b *routeBuilder) wrap(h http.HandlerFunc, opts RouteOpts) http.HandlerFunc {
	handler := h
	if opts.Paired == PairedDesktopOnly {
		handler = requireDesktop(handler)
	}
	if opts.Restore {
		return b.api.requireForRestore(handler)
	}
	if !opts.Public {
		handler = b.api.sessions.require(handler)
	}
	if opts.Streaming {
		return b.api.streamGuard(handler)
	}
	return b.standardGuard(handler, opts)
}

// streamGuard tracks active long-running SSE/LLM/upload requests so live workspace restore
// rejects with 409 Conflict instead of blocking behind storeMu.Lock, and clears any
// non-streaming write deadline on the response controller.
func (s *api) streamGuard(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if !s.enterStream() {
			httpx.WriteError(w, http.StatusConflict, "restore_in_progress",
				"A workspace restore is in progress. Try again in a moment.")
			return
		}
		defer s.leaveStream()
		httpx.ClearWriteDeadline(w)
		s.storeMu.RLock()
		defer s.storeMu.RUnlock()
		next(w, r)
	}
}

// standardGuard holds the shared workspace read lock and applies the non-streaming write
// deadline and request body limit.
func (b *routeBuilder) standardGuard(next http.HandlerFunc, opts RouteOpts) http.HandlerFunc {
	deadline := opts.WriteDeadline
	if deadline == 0 {
		deadline = b.writeDeadline
	}
	maxBytes := opts.MaxBodyBytes
	if maxBytes == 0 {
		maxBytes = b.nonStreamMaxBody
	}
	return func(w http.ResponseWriter, r *http.Request) {
		b.api.storeMu.RLock()
		defer b.api.storeMu.RUnlock()
		defer httpx.WithWriteDeadline(w, deadline)()
		if maxBytes > 0 && r.Body != nil && r.Body != http.NoBody {
			r.Body = http.MaxBytesReader(w, r.Body, maxBytes)
		}
		next(w, r)
	}
}

func (s *api) routeModules() []RouteModule {
	return []RouteModule{
		routeModule{"session", s.sessionRoutes},
		routeModule{"engine", s.engineRoutes},
		routeModule{"chats", s.chatRoutes},
		routeModule{"audio", s.audioRoutes},
		routeModule{"models", s.modelRoutes},
		routeModule{"notes", s.notesRoutes},
		routeModule{"documents", s.documentRoutes},
		routeModule{"search", s.searchRoutes},
		routeModule{"notes-chat", s.noteChatRoutes},
		routeModule{"scheduled", s.scheduledRoutes},
		routeModule{"todos", s.todoRoutes},
		routeModule{"sync", s.syncRoutes},
		routeModule{"agent", s.agentStatusRoutes},
		routeModule{"batchjobs", s.batchJobRoutes},
		routeModule{"sources", s.sourceRoutes},
		routeModule{"canvas", s.canvasRoutes},
		routeModule{"web-search", s.webSearchRoutes},
		routeModule{"knowledge-ledger", s.knowledgeRoutes},
		routeModule{"knowledge", s.workspaceKnowledgeRoutes},
		routeModule{"memory", s.memoryRoutes},
		routeModule{"scope", s.scopeRoutes},
		routeModule{"update-status", s.updateStatusRoutes},
		routeModule{"licenses", s.licenseRoutes},
		routeModule{"devices", s.deviceRoutes},
		routeModule{"backup", s.backupRoutes},
		routeModule{"settings", s.i18nRoutes},
	}
}
