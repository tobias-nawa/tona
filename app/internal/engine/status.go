// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"time"
)

// SchedulerStatus mirrors tona-server's /status "scheduler" object (#67).
type SchedulerStatus struct {
	CoResident    bool    `json:"co_resident"`
	Owner         string  `json:"owner"`
	OwnerModel    string  `json:"owner_model,omitempty"`
	CodingActive  bool    `json:"coding_active"`
	CodingWaiting int     `json:"coding_waiting"`
	WaitingSinceS float64 `json:"waiting_since_s,omitempty"`
	WaitingModel  string  `json:"waiting_model,omitempty"`
	AutoReturnS   int64   `json:"auto_return_s"`
}

// Status is what the app shows about the engine.
type Status struct {
	Running         bool             `json:"running"`
	Loading         bool             `json:"loading"`
	Busy            bool             `json:"busy,omitempty"` // accepts connections, does not answer in time
	Context         int              `json:"n_ctx,omitempty"`
	Model           string           `json:"model,omitempty"`
	CodingActive    bool             `json:"coding_active,omitempty"`
	CodingModel     string           `json:"coding_model,omitempty"`
	CodingProject   string           `json:"coding_project,omitempty"`
	LookbackEnabled bool             `json:"lookback_enabled,omitempty"`
	Scheduler       *SchedulerStatus `json:"scheduler,omitempty"`
	Error           string           `json:"error,omitempty"`
}

// Health asks /health with a short timeout.
func (c *Client) Health(ctx context.Context) Status {
	return c.probe(ctx, "/health")
}

// StatusInfo asks /status (falling back cleanly to /health on older servers or mocks that only serve /health).
func (c *Client) StatusInfo(ctx context.Context) Status {
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	resp, err := c.do(ctx, http.MethodGet, "/status", nil)
	if err == nil {
		if st, ok := tryDecodeStatus(resp); ok {
			return st
		}
		return c.probe(ctx, "/health")
	}
	var he *HTTPError
	if errors.As(err, &he) && (he.Status == http.StatusNotFound || he.Status == http.StatusMethodNotAllowed) {
		return c.probe(ctx, "/health")
	}
	return statusOf(err)
}

func (c *Client) probe(ctx context.Context, path string) Status {
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	resp, err := c.do(ctx, http.MethodGet, path, nil)
	if err != nil {
		return statusOf(err)
	}
	if st, ok := tryDecodeStatus(resp); ok {
		return st
	}
	return Status{Running: true, Error: "unexpected answer from the engine"}
}

type statusPayload struct {
	Ready   *bool  `json:"ready"`
	NCtx    int    `json:"n_ctx"`
	Model   string `json:"model"`
	ModelID string `json:"model_id"`
	Config  *struct {
		NCtx  int    `json:"n_ctx"`
		Model string `json:"model"`
	} `json:"config"`
	CodingActive  bool             `json:"coding_active"`
	CodingModel   string           `json:"coding_model"`
	CodingProject string           `json:"coding_project"`
	Project       string           `json:"project"`
	Scheduler     *SchedulerStatus `json:"scheduler"`
	Lookback      *struct {
		Enabled bool `json:"enabled"`
	} `json:"lookback"`
}

func tryDecodeStatus(resp *http.Response) (Status, bool) {
	defer resp.Body.Close()
	var body statusPayload
	if err := json.NewDecoder(io.LimitReader(resp.Body, 64<<10)).Decode(&body); err != nil {
		return Status{}, false
	}
	model, nCtx := resolveModelAndCtx(body)
	proj := body.CodingProject
	if proj == "" {
		proj = body.Project
	}
	return Status{
		Running:         true,
		Loading:         body.Ready != nil && !*body.Ready,
		Context:         nCtx,
		Model:           model,
		CodingActive:    body.CodingActive,
		CodingModel:     body.CodingModel,
		CodingProject:   proj,
		LookbackEnabled: body.Lookback != nil && body.Lookback.Enabled,
		Scheduler:       body.Scheduler,
	}, true
}

func resolveModelAndCtx(body statusPayload) (string, int) {
	model, nCtx := body.Model, body.NCtx
	if model == "" {
		model = body.ModelID
	}
	if body.Config != nil {
		if model == "" {
			model = body.Config.Model
		}
		if nCtx == 0 {
			nCtx = body.Config.NCtx
		}
	}
	return model, nCtx
}

func statusOf(err error) Status {
	var he *HTTPError
	switch {
	case errors.As(err, &he) && he.Loading():
		return Status{Running: true, Loading: true}
	case errors.As(err, &he):
		return Status{Running: true, Error: he.Error()}
	case errors.Is(err, ErrNotRunning):
		return Status{}
	case errors.Is(err, ErrBusy):
		return Status{Running: true, Busy: true}
	default:
		return Status{Error: err.Error()}
	}
}
