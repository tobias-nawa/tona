// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
)

// ErrForgetUnsupported reports that the connected engine has no POST /admin/forget (an older engine).
var ErrForgetUnsupported = errors.New("this engine version cannot delete stored chats")

type chatCtxKey struct{}

// ChatSessionName is the name the engine knows a chat by (X-Tona-Session and X-Tona-Chat, and the body of the delete
// call): the same text on all three, so the engine's tag matches.
func ChatSessionName(chatID string) string { return "tona-chat-" + strings.TrimSpace(chatID) }

// WithChatID marks requests of ctx as belonging to this chat (X-Tona-Chat), whether or not a session ID is sent.
func WithChatID(ctx context.Context, chatID string) context.Context {
	clean := strings.TrimSpace(strings.NewReplacer("\r", "", "\n", "").Replace(chatID))
	if clean == "" {
		return ctx
	}
	return context.WithValue(ctx, chatCtxKey{}, ChatSessionName(clean))
}

func chatIDFromContext(ctx context.Context) string {
	v, _ := ctx.Value(chatCtxKey{}).(string)
	return v
}

// ForgetResult is what the engine reports after deleting what it stored for one chat or for all chats.
type ForgetResult struct {
	Files      int   `json:"files"`       // prompt cache files removed
	Stash      int   `json:"stash"`       // conversations dropped from memory
	Bytes      int64 `json:"bytes"`       // freed on the disk
	Lookback   int   `json:"lookback"`    // sessions with their summaries and decision lists
	Memory     int   `json:"memory"`      // project notes that came out of the chat
	MemoryKept int   `json:"memory_kept"` // notes from the chat that stay because the user asked for them
}

// Forget asks POST /admin/forget to delete what the engine stored for one chat (session is "tona-chat-<id>") or, with
// all set, for every chat. Nothing to delete is a success.
func (c *Client) Forget(ctx context.Context, session string, all bool) (ForgetResult, error) {
	body := map[string]any{}
	if all {
		body["all"] = true
	} else {
		body["session"] = session
	}
	payload, err := json.Marshal(body)
	if err != nil {
		return ForgetResult{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.base.JoinPath("/admin/forget").String(), bytes.NewReader(payload))
	if err != nil {
		return ForgetResult{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	if c.key != "" {
		req.Header.Set("Authorization", "Bearer "+c.key)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return ForgetResult{}, c.classify(err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 16<<10))
	if resp.StatusCode == http.StatusOK {
		var out ForgetResult
		_ = json.Unmarshal(raw, &out)
		return out, nil
	}
	if resp.StatusCode == http.StatusNotFound || resp.StatusCode == http.StatusMethodNotAllowed ||
		resp.StatusCode == http.StatusNotImplemented {
		return ForgetResult{}, ErrForgetUnsupported
	}
	msg, code := errorMessageCode(bytes.NewReader(raw))
	return ForgetResult{}, &HTTPError{Status: resp.StatusCode, Message: msg, Code: code}
}
