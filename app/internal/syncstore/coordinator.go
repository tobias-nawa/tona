// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package syncstore

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
)

// DefaultIdempotencyRetention is the retention window for processed push operation keys.
const DefaultIdempotencyRetention = 30 * 24 * time.Hour

// ErrTooManyOps is returned when a push batch exceeds sync.MaxPushOps.
var ErrTooManyOps = errors.New("too many sync operations in one batch")

// ErrInvalidClientID is returned when client_id exceeds sync.MaxClientIDLen.
var ErrInvalidClientID = errors.New("client_id is too long")

// SyncDomain connects one workspace domain (todos, notes, documents, chats, etc.) to SyncCoordinator.
type SyncDomain interface {
	// Name returns a stable domain identifier (for example "notes", "documents", "chats", "todos").
	Name() string
	// Reconcile brings out-of-band or file-backed changes into sync.db before cursor snapshotting.
	Reconcile(store *Store) error
	// CollectBounded appends domain deltas (since < sync_rev <= maxRev) or full snapshot (since == 0) into resp.
	CollectBounded(store *Store, since, maxRev int64, resp *syncpkg.PullResponse) error
	// OpKinds returns the POST /api/sync/push operation kinds owned by this domain.
	OpKinds() []string
	// ApplyOp applies one push operation owned by this domain.
	ApplyOp(store *Store, op syncpkg.PushOp, clientTS string, now time.Time) syncpkg.OpResult
}

// SyncCoordinator orchestrates multi-domain delta pulls and idempotent batched pushes over sync.db.
type SyncCoordinator struct {
	store     *Store
	domains   []SyncDomain
	handlers  map[string]SyncDomain
	retention time.Duration
	now       func() time.Time
}

// NewCoordinator constructs a SyncCoordinator over store with zero or more registered SyncDomain adapters.
func NewCoordinator(store *Store, domains ...SyncDomain) *SyncCoordinator {
	c := &SyncCoordinator{
		store:     store,
		handlers:  map[string]SyncDomain{},
		retention: DefaultIdempotencyRetention,
		now:       func() time.Time { return time.Now().UTC() },
	}
	for _, d := range domains {
		c.Register(d)
	}
	return c
}

// Register adds a domain to the coordinator's reconcile, collect, and push dispatch tables.
func (c *SyncCoordinator) Register(d SyncDomain) {
	if d == nil {
		return
	}
	c.domains = append(c.domains, d)
	for _, kind := range d.OpKinds() {
		c.handlers[kind] = d
	}
}

// Pull reconciles all registered domains, snapshots the workspace cursor, and collects bounded deltas or a full reset snapshot.
func (c *SyncCoordinator) Pull(since int64, reqEpoch string) (syncpkg.PullResponse, error) {
	curEpoch, err := c.store.WorkspaceEpoch()
	if err != nil {
		return syncpkg.PullResponse{}, fmt.Errorf("read workspace epoch: %w", err)
	}
	curSeqBefore, err := c.store.SyncCursor()
	if err != nil {
		return syncpkg.PullResponse{}, fmt.Errorf("read sync cursor: %w", err)
	}
	reset := (since > 0 && since > curSeqBefore) || (reqEpoch != "" && reqEpoch != curEpoch)
	effectiveSince := since
	if reset {
		effectiveSince = 0
	}
	for _, d := range c.domains {
		if err := d.Reconcile(c.store); err != nil {
			return syncpkg.PullResponse{}, fmt.Errorf("reconcile %s: %w", d.Name(), err)
		}
	}
	cursor, err := c.store.SyncCursor()
	if err != nil {
		return syncpkg.PullResponse{}, fmt.Errorf("snapshot sync cursor: %w", err)
	}
	resp := syncpkg.PullResponse{
		ProtocolVersion: syncpkg.ProtocolVersion,
		Cursor:          cursor,
		Epoch:           curEpoch,
		Reset:           reset,
		ServerTime:      c.now().UTC().Format(time.RFC3339),
		Todos:           []syncpkg.TodoSyncItem{},
		Notes:           []syncpkg.NoteSyncItem{},
		Documents:       []syncpkg.DocumentSyncItem{},
		Chats:           []syncpkg.ChatSyncItem{},
	}
	for _, d := range c.domains {
		if err := d.CollectBounded(c.store, effectiveSince, cursor, &resp); err != nil {
			return syncpkg.PullResponse{}, fmt.Errorf("collect %s: %w", d.Name(), err)
		}
	}
	return resp, nil
}

// Push validates a push batch, enforces per-op idempotency, dispatches each op to its registered SyncDomain,
// and returns the canonical Sync v1 PushResponse.
func (c *SyncCoordinator) Push(req syncpkg.PushRequest) (syncpkg.PushResponse, error) {
	if err := syncpkg.ValidateProtocolVersion(req.ProtocolVersion); err != nil {
		return syncpkg.PushResponse{}, err
	}
	if len(req.ClientID) > syncpkg.MaxClientIDLen {
		return syncpkg.PushResponse{}, ErrInvalidClientID
	}
	if len(req.Ops) > syncpkg.MaxPushOps {
		return syncpkg.PushResponse{}, ErrTooManyOps
	}
	_ = c.store.PruneIdempotency(c.retention)
	now := c.now().UTC()
	results := make([]syncpkg.OpResult, 0, len(req.Ops))
	for _, op := range req.Ops {
		results = append(results, c.processOp(op, now))
	}
	cursor, err := c.store.SyncCursor()
	if err != nil {
		return syncpkg.PushResponse{}, fmt.Errorf("read sync cursor: %w", err)
	}
	return syncpkg.PushResponse{
		ProtocolVersion: syncpkg.ProtocolVersion,
		Cursor:          cursor,
		ServerTime:      now.Format(time.RFC3339),
		Results:         results,
	}, nil
}

func (c *SyncCoordinator) processOp(op syncpkg.PushOp, now time.Time) syncpkg.OpResult {
	opID := strings.TrimSpace(op.OpID)
	if opID == "" || len(opID) > syncpkg.MaxOpIDLen {
		return rejectedOp(opID, op.EntityID, "invalid op_id")
	}
	unlock := c.store.LockOp(opID)
	defer unlock()
	if cachedRaw, found, err := c.store.LookupIdempotency(opID); err == nil && found {
		var cached syncpkg.OpResult
		if json.Unmarshal(cachedRaw, &cached) == nil {
			cached.OpID = opID
			cached.Status = syncpkg.StatusDuplicate
			return cached
		}
		return syncpkg.OpResult{OpID: opID, Status: syncpkg.StatusDuplicate, EntityID: op.EntityID}
	}
	clientTS, ok := syncpkg.NormalizeTS(op.ClientTS, now)
	if !ok {
		return rejectedOp(opID, op.EntityID, "invalid client_ts")
	}
	domain, found := c.handlers[op.Kind]
	if !found {
		return rejectedOp(opID, op.EntityID, "unsupported op kind")
	}
	res := domain.ApplyOp(c.store, op, clientTS, now)
	res.OpID = opID
	if res.Status == syncpkg.StatusApplied || res.Status == syncpkg.StatusConflictCopy {
		if raw, err := json.Marshal(res); err == nil {
			_ = c.store.SaveIdempotency(opID, raw)
		}
	}
	return res
}

func rejectedOp(opID, entityID, msg string) syncpkg.OpResult {
	return syncpkg.OpResult{
		OpID:     opID,
		Status:   syncpkg.StatusRejected,
		EntityID: entityID,
		Error:    msg,
	}
}
