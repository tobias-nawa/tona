// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

// Domain identifiers reported in Result.ChangedDomains and projected to "<domain>_changed" SSE fields.
const (
	DomainNote     = "note"
	DomainSchedule = "schedule"
	DomainTodo     = "todo"
)

// EmitFunc streams an SSE event during tool execution.
type EmitFunc = Emit

// ToolHandler pairs a model-visible tool schema with its execution logic.
type ToolHandler interface {
	Spec() engine.Tool
	Run(ctx context.Context, rawArgs json.RawMessage, emit EmitFunc) Result
}

type funcHandler struct {
	spec engine.Tool
	run  func(ctx context.Context, rawArgs json.RawMessage, emit EmitFunc) Result
}

func (h funcHandler) Spec() engine.Tool { return h.spec }

func (h funcHandler) Run(ctx context.Context, rawArgs json.RawMessage, emit EmitFunc) Result {
	return h.run(ctx, rawArgs, emit)
}

// NewToolHandler wraps a static tool spec and callback function as a ToolHandler.
func NewToolHandler(spec engine.Tool, run func(ctx context.Context, rawArgs json.RawMessage, emit EmitFunc) Result) ToolHandler {
	return funcHandler{spec: spec, run: run}
}

// ToolRegistry holds ToolHandlers keyed by function name while preserving deterministic registration order for Specs.
type ToolRegistry struct {
	handlers map[string]ToolHandler
	order    []string
}

// NewToolRegistry returns an empty ToolRegistry ready for domain tool registration.
func NewToolRegistry() *ToolRegistry {
	return &ToolRegistry{handlers: make(map[string]ToolHandler)}
}

// Register adds h to the registry, rejecting nil handlers, empty tool names, and duplicate names.
func (r *ToolRegistry) Register(h ToolHandler) error {
	if h == nil {
		return errors.New("agent: nil tool handler")
	}
	name := strings.TrimSpace(h.Spec().Function.Name)
	if name == "" {
		return errors.New("agent: tool handler has empty function name")
	}
	if _, exists := r.handlers[name]; exists {
		return fmt.Errorf("agent: duplicate tool %q", name)
	}
	r.handlers[name] = h
	r.order = append(r.order, name)
	return nil
}

// MustRegister registers h and panics if registration fails (used for static domain wiring).
func (r *ToolRegistry) MustRegister(h ToolHandler) {
	if err := r.Register(h); err != nil {
		panic(err)
	}
}

// RegisterFunc registers a spec and execution callback as a ToolHandler.
func (r *ToolRegistry) RegisterFunc(spec engine.Tool, run func(ctx context.Context, rawArgs json.RawMessage, emit EmitFunc) Result) error {
	return r.Register(NewToolHandler(spec, run))
}

// MustRegisterFunc registers a spec and execution callback and panics on error.
func (r *ToolRegistry) MustRegisterFunc(spec engine.Tool, run func(ctx context.Context, rawArgs json.RawMessage, emit EmitFunc) Result) {
	r.MustRegister(NewToolHandler(spec, run))
}

// Get looks up a registered handler by function name.
func (r *ToolRegistry) Get(name string) (ToolHandler, bool) {
	h, ok := r.handlers[name]
	return h, ok
}

// Specs returns all registered tool schemas in deterministic registration order.
func (r *ToolRegistry) Specs() []engine.Tool {
	out := make([]engine.Tool, 0, len(r.order))
	for _, name := range r.order {
		out = append(out, r.handlers[name].Spec())
	}
	return out
}

// Run dispatches a tool call by function name.
func (r *ToolRegistry) Run(ctx context.Context, name string, rawArgs json.RawMessage, emit EmitFunc) Result {
	h, ok := r.handlers[name]
	if !ok {
		return fail("Unknown function "+name, "There is no function "+name+".")
	}
	return h.Run(ctx, rawArgs, emit)
}

func canceledResult(ctx context.Context) *Result {
	if ctx != nil && ctx.Err() != nil {
		res := fail("Tool canceled", "Error: request canceled.")
		return &res
	}
	return nil
}

// HasChanged reports whether domain is recorded in r.ChangedDomains.
func (r Result) HasChanged(domain string) bool {
	for _, d := range r.ChangedDomains {
		if d == domain {
			return true
		}
	}
	return false
}

// MarkChanged records domain in r.ChangedDomains if non-empty and not already present.
func (r *Result) MarkChanged(domain string) {
	if domain == "" || r.HasChanged(domain) {
		return
	}
	r.ChangedDomains = append(r.ChangedDomains, domain)
}
