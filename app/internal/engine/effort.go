// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"context"
	"errors"
	"strings"
)

// Reasoning effort levels accepted by tona-server's /v1/chat/completions endpoint (engine/server/api_openai.cpp).
const (
	EffortNone   = "none"
	EffortLow    = "low"
	EffortMedium = "medium"
	EffortHigh   = "high"
)

// ErrInvalidEffort reports a reasoning_effort value outside the supported 4-level set.
var ErrInvalidEffort = errors.New("invalid reasoning_effort: use off, none, low, medium, or high")

// ParseReasoningEffort normalizes an optional reasoning effort ("off" maps to "none"; empty stays empty).
func ParseReasoningEffort(raw string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "":
		return "", nil
	case "off", EffortNone:
		return EffortNone, nil
	case EffortLow:
		return EffortLow, nil
	case EffortMedium:
		return EffortMedium, nil
	case EffortHigh:
		return EffortHigh, nil
	default:
		return "", ErrInvalidEffort
	}
}

// WithReasoningEffort returns a shallow copy of c that sends the validated reasoning_effort on every chat call.
func (c *Client) WithReasoningEffort(effort string) (*Client, error) {
	norm, err := ParseReasoningEffort(effort)
	if err != nil {
		return nil, err
	}
	cp := *c
	cp.reasoningEffort = norm
	return &cp, nil
}

type effortCtxKey struct{}

// WithReasoningEffortContext attaches a canonical reasoning_effort value to ctx for a single chat turn.
func WithReasoningEffortContext(ctx context.Context, effort string) context.Context {
	if effort == "" {
		return ctx
	}
	return context.WithValue(ctx, effortCtxKey{}, effort)
}

// ThinkingOff reports whether the turn in ctx asked for no thinking. Some models (Inkling) read the effort as a level
// in the prompt and may still open a thinking block, so the caller drops that text instead of showing "Thought for".
func ThinkingOff(ctx context.Context) bool {
	return reasoningEffortFromContext(ctx) == EffortNone
}

func reasoningEffortFromContext(ctx context.Context) string {
	v, _ := ctx.Value(effortCtxKey{}).(string)
	return v
}
