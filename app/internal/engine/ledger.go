// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"
)

const maxLedgerBytes = 4 << 20

// LedgerEntry is one typed memory record from the engine's Lookback v2 ledger (/tona/v1/context/ledger).
type LedgerEntry struct {
	ID           string   `json:"id"`
	Kind         string   `json:"kind"`
	Anchor       string   `json:"anchor,omitempty"`
	Anchors      []string `json:"anchors,omitempty"`
	Text         string   `json:"text"`
	Status       string   `json:"status"`
	ValidFrom    int      `json:"valid_from"`
	ValidUntil   *int     `json:"valid_until"`
	SupersededBy *string  `json:"superseded_by"`
	Files        []string `json:"files,omitempty"`
	Section      int      `json:"section"`
	Scope        string   `json:"scope,omitempty"`
	Reason       string   `json:"reason,omitempty"`
	Pinned       bool     `json:"pinned,omitempty"`
}

// LedgerSession groups Lookback v2 ledger entries belonging to one live or persisted session.
type LedgerSession struct {
	SessionID string        `json:"session_id"`
	UpdatedAt int64         `json:"updated_at"`
	Persisted bool          `json:"persisted"`
	Entries   []LedgerEntry `json:"entries"`
}

// LedgerResponse is the wire payload of GET /tona/v1/context/ledger.
type LedgerResponse struct {
	APIVersion      string          `json:"api_version"`
	LookbackEnabled bool            `json:"lookback_enabled"`
	Sessions        []LedgerSession `json:"sessions"`
}

// LedgerMutateEntry is the updated entry summary returned by POST /tona/v1/context/ledger/item.
type LedgerMutateEntry struct {
	ID     string `json:"id"`
	Status string `json:"status"`
	Pinned bool   `json:"pinned"`
	Reason string `json:"reason,omitempty"`
}

// LedgerMutateResponse is the wire payload of POST /tona/v1/context/ledger/item.
type LedgerMutateResponse struct {
	APIVersion string            `json:"api_version"`
	Status     string            `json:"status"`
	Session    string            `json:"session"`
	Action     string            `json:"action"`
	Entry      LedgerMutateEntry `json:"entry"`
}

// Ledger fetches the active and optional persisted Lookback v2 ledger from tona-server.
func (c *Client) Ledger(ctx context.Context, includePersisted bool) (LedgerResponse, error) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	path := "/tona/v1/context/ledger?include_persisted=0"
	if includePersisted {
		path = "/tona/v1/context/ledger?include_persisted=1"
	}
	resp, err := c.do(ctx, http.MethodGet, path, nil)
	if err != nil {
		return LedgerResponse{}, err
	}
	defer resp.Body.Close()
	var out LedgerResponse
	if err := json.NewDecoder(io.LimitReader(resp.Body, maxLedgerBytes)).Decode(&out); err != nil {
		return LedgerResponse{}, fmt.Errorf("decode ledger: %w", err)
	}
	if out.Sessions == nil {
		out.Sessions = []LedgerSession{}
	}
	return out, nil
}

// MutateLedgerItem applies a user action ("pin", "unpin", or "forget") to one Lookback v2 ledger item.
func (c *Client) MutateLedgerItem(ctx context.Context, session, id, action string) (LedgerMutateResponse, error) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	payload, err := json.Marshal(struct {
		Session string `json:"session"`
		ID      string `json:"id"`
		Action  string `json:"action"`
	}{Session: session, ID: id, Action: action})
	if err != nil {
		return LedgerMutateResponse{}, fmt.Errorf("encode ledger mutation: %w", err)
	}
	resp, err := c.do(ctx, http.MethodPost, "/tona/v1/context/ledger/item", payload)
	if err != nil {
		return LedgerMutateResponse{}, err
	}
	defer resp.Body.Close()
	var out LedgerMutateResponse
	if err := json.NewDecoder(io.LimitReader(resp.Body, 64<<10)).Decode(&out); err != nil {
		return LedgerMutateResponse{}, fmt.Errorf("decode ledger mutation: %w", err)
	}
	return out, nil
}
