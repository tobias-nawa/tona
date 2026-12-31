// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// maxMemoryBytes caps one answer of the project memory API. 300 entries of a few hundred bytes stay far below it.
const maxMemoryBytes = 4 << 20

// MemoryProject is one row of GET /tona/v1/memory/projects.
type MemoryProject struct {
	Key     string `json:"key"`
	Name    string `json:"name"`
	Path    string `json:"path"`
	Enabled bool   `json:"enabled"`
	Entries int    `json:"entries"`
}

// MemoryProjects is the answer of GET /tona/v1/memory/projects: the setting for every project without its own, and
// the projects.
type MemoryProjects struct {
	DefaultEnabled bool `json:"default_enabled"`
	// LookbackEnabled is nil for an engine that does not say; false means that Lookback is off and so is the memory.
	LookbackEnabled *bool           `json:"lookback_enabled,omitempty"`
	Projects        []MemoryProject `json:"projects"`
}

// MemoryEntry is one remembered item of a project. Strength is "sure" (acts as written) or "noted" (Tona is not
// certain that it was meant to last). Replaced holds the text this entry took the place of; SourceSession is empty
// for an entry made by hand.
type MemoryEntry struct {
	ID            string `json:"id"`
	Kind          string `json:"kind"`
	Text          string `json:"text"`
	Date          string `json:"date"`
	Strength      string `json:"strength"`
	SourceSession string `json:"source_session,omitempty"`
	Status        string `json:"status"`
	Replaced      string `json:"replaced,omitempty"`
}

// MemoryDetail is the answer of GET /tona/v1/memory/{key}.
type MemoryDetail struct {
	Key     string        `json:"key"`
	Name    string        `json:"name"`
	Path    string        `json:"path"`
	Enabled bool          `json:"enabled"`
	Entries []MemoryEntry `json:"entries"`
	// LookbackEnabled as in MemoryProjects.
	LookbackEnabled *bool `json:"lookback_enabled,omitempty"`
}

// MemoryUse is one entry a new chat would start with and why: always (a rule) or match (it fits the request).
type MemoryUse struct {
	ID  string `json:"id"`
	Why string `json:"why"`
}

// MemoryPreview is the answer of the preview call.
type MemoryPreview struct {
	Entries []MemoryUse `json:"entries"`
	Tokens  int         `json:"tokens"`
}

// MemoryError is an answer of the project memory API with a status other than 2xx. Reason is the machine word of a
// refused entry (secret, too_long, empty).
type MemoryError struct {
	Status  int
	Reason  string
	Message string
}

func (e *MemoryError) Error() string {
	return fmt.Sprintf("engine answered %d: %s", e.Status, e.Message)
}

// MemoryProjects lists the projects that have a memory.
func (c *Client) MemoryProjects(ctx context.Context) (MemoryProjects, error) {
	var out MemoryProjects
	if err := c.memoryCall(ctx, http.MethodGet, "/tona/v1/memory/projects", nil, &out); err != nil {
		return MemoryProjects{}, err
	}
	if out.Projects == nil {
		out.Projects = []MemoryProject{}
	}
	return out, nil
}

// MemorySetDefault switches the memory on or off for every project without its own setting, future ones included.
func (c *Client) MemorySetDefault(ctx context.Context, enabled bool) error {
	return c.memoryCall(ctx, http.MethodPut, "/tona/v1/memory/default", map[string]bool{"enabled": enabled}, nil)
}

// MemoryGet reads the switch and the entries of one project.
func (c *Client) MemoryGet(ctx context.Context, key string) (MemoryDetail, error) {
	var out MemoryDetail
	if err := c.memoryCall(ctx, http.MethodGet, "/tona/v1/memory/"+key, nil, &out); err != nil {
		return MemoryDetail{}, err
	}
	if out.Entries == nil {
		out.Entries = []MemoryEntry{}
	}
	return out, nil
}

// MemorySetEnabled switches the memory of one project on or off. Off keeps the list and stops using it.
func (c *Client) MemorySetEnabled(ctx context.Context, key string, enabled bool) error {
	return c.memoryCall(ctx, http.MethodPut, "/tona/v1/memory/"+key, map[string]bool{"enabled": enabled}, nil)
}

// MemoryAdd stores an entry of the user. The engine answers 422 with a reason when it refuses the text.
func (c *Client) MemoryAdd(ctx context.Context, key, kind, text string) error {
	body := map[string]string{"kind": kind, "text": text}
	return c.memoryCall(ctx, http.MethodPost, "/tona/v1/memory/"+key+"/entries", body, nil)
}

// MemoryEditText replaces the text of an entry; the old text becomes its replaced text.
func (c *Client) MemoryEditText(ctx context.Context, key, id, text string) error {
	return c.memoryCall(ctx, http.MethodPatch, "/tona/v1/memory/"+key+"/entries/"+id, map[string]string{"text": text}, nil)
}

// MemoryMakeSure turns a noted entry into a sure one.
func (c *Client) MemoryMakeSure(ctx context.Context, key, id string) error {
	return c.memoryCall(ctx, http.MethodPatch, "/tona/v1/memory/"+key+"/entries/"+id, map[string]string{"strength": "sure"}, nil)
}

// MemoryDelete erases one entry, its replaced text included.
func (c *Client) MemoryDelete(ctx context.Context, key, id string) error {
	return c.memoryCall(ctx, http.MethodDelete, "/tona/v1/memory/"+key+"/entries/"+id, nil, nil)
}

// MemoryDeleteAll erases the whole memory of one project.
func (c *Client) MemoryDeleteAll(ctx context.Context, key string) error {
	return c.memoryCall(ctx, http.MethodDelete, "/tona/v1/memory/"+key, nil, nil)
}

// MemoryAdopt takes over the entries of a project whose folder no longer exists (from) into the project key.
func (c *Client) MemoryAdopt(ctx context.Context, key, from string) error {
	return c.memoryCall(ctx, http.MethodPost, "/tona/v1/memory/"+key+"/adopt", map[string]string{"from": from}, nil)
}

// MemoryPreviewFor asks which entries a new chat with this request would start with.
func (c *Client) MemoryPreviewFor(ctx context.Context, key, text string) (MemoryPreview, error) {
	var out MemoryPreview
	if err := c.memoryCall(ctx, http.MethodPost, "/tona/v1/memory/"+key+"/preview", map[string]string{"text": text}, &out); err != nil {
		return MemoryPreview{}, err
	}
	if out.Entries == nil {
		out.Entries = []MemoryUse{}
	}
	return out, nil
}

// memoryCall sends one request of the project memory API. Every 2xx counts as success (the contract names no code
// for the calls that answer without a body); a status else becomes a *MemoryError.
func (c *Client) memoryCall(ctx context.Context, method, path string, body, out any) error {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	var raw []byte
	if body != nil {
		var err error
		if raw, err = json.Marshal(body); err != nil {
			return fmt.Errorf("encode memory request: %w", err)
		}
	}
	target := c.base.JoinPath(path)
	req, err := http.NewRequestWithContext(ctx, method, target.String(), bytes.NewReader(raw))
	if err != nil {
		return err
	}
	c.applyHeaders(ctx, req, method, path, raw != nil)
	resp, err := c.http.Do(req)
	if err != nil {
		return c.classify(err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxMemoryBytes))
	if err != nil {
		return c.classify(err)
	}
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		return memoryErrorOf(resp.StatusCode, data)
	}
	if out == nil || len(bytes.TrimSpace(data)) == 0 {
		return nil
	}
	if err := json.Unmarshal(data, out); err != nil {
		return fmt.Errorf("decode memory answer: %w", err)
	}
	return nil
}

// memoryErrorOf reads the reason and the message from an error body. The reason may stand at the top or inside an
// OpenAI style error object.
func memoryErrorOf(status int, data []byte) error {
	var body struct {
		Reason  string `json:"reason"`
		Message string `json:"message"`
		Error   any    `json:"error"`
	}
	_ = json.Unmarshal(data, &body)
	me := &MemoryError{Status: status, Reason: body.Reason, Message: body.Message}
	if obj, ok := body.Error.(map[string]any); ok {
		if me.Reason == "" {
			me.Reason, _ = obj["reason"].(string)
		}
		if me.Message == "" {
			me.Message, _ = obj["message"].(string)
		}
	}
	if me.Message == "" {
		if len(data) > 200 {
			data = data[:200]
		}
		me.Message = strings.TrimSpace(string(data))
	}
	return me
}

// IsMemoryStatus reports whether err is a *MemoryError with this status.
func IsMemoryStatus(err error, status int) bool {
	var me *MemoryError
	return errors.As(err, &me) && me.Status == status
}
