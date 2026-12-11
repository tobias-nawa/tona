// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agentd

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"strings"
	"syscall"

	"github.com/tobias-nawa/tona/app/internal/notify"
)

// ErrDaemonUnavailable indicates tona-agent is not running or its token file is missing.
var ErrDaemonUnavailable = errors.New("tona-agent daemon is not reachable")

// Client talks to a running local tona-agent daemon over 127.0.0.1 using its 0600 token file.
type Client struct {
	baseURL   string
	tokenFile string
	token     string
	http      *http.Client
}

// NewClient builds a local HTTP client for tona-agent. tokenFile is read lazily so tona-agent may start after tona-app.
// Request deadlines are controlled by the caller's context.
func NewClient(port, tokenFile string) *Client {
	if port == "" {
		port = DefaultPort
	}
	return &Client{
		baseURL:   "http://127.0.0.1:" + port,
		tokenFile: tokenFile,
		http:      &http.Client{},
	}
}

// NewClientDirect builds a client targeting an explicit loopback baseURL and token (used in tests).
func NewClientDirect(baseURL, token string) *Client {
	return &Client{
		baseURL: strings.TrimRight(baseURL, "/"),
		token:   token,
		http:    &http.Client{},
	}
}

func (c *Client) loadToken() (string, error) {
	if c.token != "" {
		return c.token, nil
	}
	if c.tokenFile == "" {
		return "", ErrDaemonUnavailable
	}
	raw, err := os.ReadFile(c.tokenFile)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return "", ErrDaemonUnavailable
		}
		return "", fmt.Errorf("read tona-agent token: %w", err)
	}
	tok := strings.TrimSpace(string(raw))
	if tok == "" {
		return "", ErrDaemonUnavailable
	}
	return tok, nil
}

// Health queries GET /agent/v1/health on the local daemon.
func (c *Client) Health(ctx context.Context) (HealthSnapshot, error) {
	var out HealthSnapshot
	if err := c.doJSON(ctx, http.MethodGet, "/agent/v1/health", nil, &out); err != nil {
		return HealthSnapshot{}, err
	}
	return out, nil
}

// NotificationUpdate holds fields to change pause/resume or quiet hours on tona-agent.
type NotificationUpdate struct {
	Minutes    *int               `json:"minutes,omitempty"`
	Resume     bool               `json:"resume,omitempty"`
	QuietHours *notify.QuietHours `json:"quiet_hours,omitempty"`
}

// UpdateNotifications sends POST /agent/v1/notifications/pause to tona-agent.
func (c *Client) UpdateNotifications(ctx context.Context, upd NotificationUpdate) error {
	return c.doJSON(ctx, http.MethodPost, "/agent/v1/notifications/pause", upd, nil)
}

// PauseStores asks tona-agent to drain running jobs and close its workspace database handles before a live restore.
func (c *Client) PauseStores(ctx context.Context) error {
	return c.doJSON(ctx, http.MethodPost, "/agent/v1/stores/pause", nil, nil)
}

// ResumeStores asks tona-agent to reopen its workspace database handles after a live restore or rollback.
func (c *Client) ResumeStores(ctx context.Context) error {
	return c.doJSON(ctx, http.MethodPost, "/agent/v1/stores/resume", nil, nil)
}

func (c *Client) doJSON(ctx context.Context, method, path string, body, out any) error {
	tok, err := c.loadToken()
	if err != nil {
		return err
	}
	var rdr io.Reader
	if body != nil {
		raw, err := json.Marshal(body)
		if err != nil {
			return err
		}
		rdr = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.baseURL+path, rdr)
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+tok)
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.http.Do(req)
	if err != nil {
		if isDaemonDialUnavailable(err) {
			return ErrDaemonUnavailable
		}
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<10))
		return fmt.Errorf("tona-agent %d: %s", resp.StatusCode, strings.TrimSpace(string(msg)))
	}
	if out != nil {
		return json.NewDecoder(io.LimitReader(resp.Body, 64<<10)).Decode(out)
	}
	return nil
}

func isDaemonDialUnavailable(err error) bool {
	if err == nil || errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled) {
		return false
	}
	if errors.Is(err, syscall.ECONNREFUSED) || errors.Is(err, os.ErrNotExist) {
		return true
	}
	var opErr *net.OpError
	return errors.As(err, &opErr) && opErr.Op == "dial" && !opErr.Timeout()
}
