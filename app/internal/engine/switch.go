// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"strings"
	"time"
)

// ErrCodingActive reports that tona-server refused an idle-only model switch because a coding agent is active.
var ErrCodingActive = errors.New("a coding agent is currently active")

// ErrSwitchUnsupported reports that the connected engine does not expose POST /admin/switch.
var ErrSwitchUnsupported = errors.New("live model switching is not supported by this engine")

// CodingActiveError carries the active coding model/project hint from a 409 coding_active response.
type CodingActiveError struct {
	Message      string
	Model        string
	Project      string
	RetryAfterMS int64
}

func (e *CodingActiveError) Error() string {
	if e.Message != "" {
		return e.Message
	}
	return ErrCodingActive.Error()
}

// Unwrap lets callers match ErrCodingActive with errors.Is.
func (e *CodingActiveError) Unwrap() error { return ErrCodingActive }

// SwitchModel asks tona-server's POST /admin/switch to load model in-process. When force is false, if_idle is true
// so the server returns ErrCodingActive if a coding agent is mid-turn.
func (c *Client) SwitchModel(ctx context.Context, model string, force bool) error {
	payload, err := json.Marshal(struct {
		Model  string `json:"model"`
		IfIdle bool   `json:"if_idle"`
		Force  bool   `json:"force,omitempty"`
	}{
		Model:  model,
		IfIdle: !force,
		Force:  force,
	})
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.base.JoinPath("/admin/switch").String(), bytes.NewReader(payload))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	if c.key != "" {
		req.Header.Set("Authorization", "Bearer "+c.key)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		var op *net.OpError
		if errors.As(err, &op) && op.Op == "dial" {
			return ErrNotRunning
		}
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusOK || resp.StatusCode == http.StatusAccepted {
		return nil
	}
	if resp.StatusCode == http.StatusNotFound || resp.StatusCode == http.StatusMethodNotAllowed ||
		resp.StatusCode == http.StatusNotImplemented {
		return ErrSwitchUnsupported
	}
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 16<<10))
	if resp.StatusCode == http.StatusConflict {
		if ce := parseCodingActive(raw, resp.Header.Get("X-Tona-Error-Code")); ce != nil {
			return ce
		}
	}
	return &HTTPError{Status: resp.StatusCode, Message: errorMessage(bytes.NewReader(raw))}
}

// YieldGPU asks tona-server's POST /admin/yield to hand GPU ownership back to a waiting coding agent (#67).
func (c *Client) YieldGPU(ctx context.Context) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.base.JoinPath("/admin/yield").String(), bytes.NewReader([]byte("{}")))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	if c.key != "" {
		req.Header.Set("Authorization", "Bearer "+c.key)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		var op *net.OpError
		if errors.As(err, &op) && op.Op == "dial" {
			return ErrNotRunning
		}
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusOK || resp.StatusCode == http.StatusAccepted {
		return nil
	}
	if resp.StatusCode == http.StatusNotFound || resp.StatusCode == http.StatusMethodNotAllowed ||
		resp.StatusCode == http.StatusNotImplemented {
		return ErrSwitchUnsupported
	}
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 16<<10))
	return &HTTPError{Status: resp.StatusCode, Message: errorMessage(bytes.NewReader(raw))}
}

type codingConflictDetails struct {
	active       bool
	model        string
	project      string
	retryAfterMS int64
}

func readConflictDetailsMap(m map[string]any, d *codingConflictDetails) {
	if b, ok := m["coding_active"].(bool); ok && b {
		d.active = true
	}
	if s, ok := m["coding_model"].(string); ok && s != "" && d.model == "" {
		d.model = s
	}
	if s, ok := m["coding_project"].(string); ok && s != "" && d.project == "" {
		d.project = s
	}
	if s, ok := m["project"].(string); ok && s != "" && d.project == "" {
		d.project = s
	}
	if f, ok := m["retry_after_ms"].(float64); ok && f > 0 && d.retryAfterMS == 0 {
		d.retryAfterMS = int64(f)
	}
}

func readNestedErrorObject(v map[string]any, code, msg *string, d *codingConflictDetails) {
	if s, ok := v["code"].(string); ok && *code == "" {
		*code = s
	}
	if s, ok := v["type"].(string); ok && *code == "" {
		*code = s
	}
	if s, ok := v["message"].(string); ok && *msg == "" {
		*msg = s
	}
	if dm, ok := v["details"].(map[string]any); ok {
		readConflictDetailsMap(dm, d)
	}
}

func parseCodingActive(raw []byte, headerCode string) *CodingActiveError {
	var flat struct {
		Error         any    `json:"error"`
		Code          string `json:"code"`
		Message       string `json:"message"`
		CodingActive  bool   `json:"coding_active"`
		CodingModel   string `json:"coding_model"`
		CodingProject string `json:"coding_project"`
		Project       string `json:"project"`
		RetryAfterMS  int64  `json:"retry_after_ms"`
	}
	_ = json.Unmarshal(raw, &flat)
	code, msg := strings.TrimSpace(headerCode), flat.Message
	if code == "" {
		code = flat.Code
	}
	details := codingConflictDetails{
		active:       flat.CodingActive,
		model:        flat.CodingModel,
		project:      flat.CodingProject,
		retryAfterMS: flat.RetryAfterMS,
	}
	if details.project == "" {
		details.project = flat.Project
	}
	switch v := flat.Error.(type) {
	case string:
		if code == "" {
			code = v
		}
	case map[string]any:
		readNestedErrorObject(v, &code, &msg, &details)
	}
	low := strings.ToLower(code + " " + msg)
	if !details.active && !strings.Contains(low, "coding_active") && !strings.Contains(low, "coding agent") {
		return nil
	}
	return &CodingActiveError{
		Message:      msg,
		Model:        details.model,
		Project:      details.project,
		RetryAfterMS: details.retryAfterMS,
	}
}

// ListedModel is one entry from tona-server's GET /v1/models endpoint.
type ListedModel struct {
	ID          string `json:"id"`
	DisplayName string `json:"display_name"`
	State       string `json:"state"`
	Loaded      bool   `json:"loaded"`
	Active      bool   `json:"active"`
}

// ListModels queries tona-server's GET /v1/models with a short timeout.
func (c *Client) ListModels(ctx context.Context) ([]ListedModel, error) {
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	resp, err := c.do(ctx, http.MethodGet, "/v1/models", nil)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var body struct {
		Data []ListedModel `json:"data"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 256<<10)).Decode(&body); err != nil {
		return nil, err
	}
	return body.Data, nil
}
