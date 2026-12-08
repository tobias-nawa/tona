// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"time"
)

type backgroundCtxKey struct{}

// WithBackgroundContext marks a request with polite background priority (X-Tona-Priority: background)
// so foreground chat and coding agent work take precedence (#61).
func WithBackgroundContext(ctx context.Context) context.Context {
	return context.WithValue(ctx, backgroundCtxKey{}, true)
}

func backgroundFromContext(ctx context.Context) bool {
	v, _ := ctx.Value(backgroundCtxKey{}).(bool)
	return v
}

// RegisterJob registers a background job in tona-server's /tona/v1/jobs registry when supported.
// Returns an empty ID without error when the server is older or does not expose the endpoint.
func (c *Client) RegisterJob(ctx context.Context, kind, label, message string) (string, error) {
	if c == nil {
		return "", nil
	}
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	body, err := json.Marshal(map[string]string{
		"kind":    kind,
		"label":   strings.TrimSpace(label),
		"message": strings.TrimSpace(message),
	})
	if err != nil {
		return "", err
	}
	resp, err := c.do(ctx, http.MethodPost, "/tona/v1/jobs", body)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	var out struct {
		Job struct {
			ID string `json:"id"`
		} `json:"job"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 64<<10)).Decode(&out); err != nil {
		return "", err
	}
	return out.Job.ID, nil
}

// CancelJob removes or cancels a registered engine job via DELETE /tona/v1/jobs/{id}.
func (c *Client) CancelJob(ctx context.Context, id string) error {
	if c == nil || strings.TrimSpace(id) == "" {
		return nil
	}
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	resp, err := c.do(ctx, http.MethodDelete, "/tona/v1/jobs/"+strings.TrimSpace(id), nil)
	if err != nil {
		return err
	}
	_ = resp.Body.Close()
	return nil
}
