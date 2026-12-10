// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package server

import (
	"encoding/json"
	"errors"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/notes"
	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

// maxSyncPushBody caps a POST /api/sync/push batch (up to 200 ops, including Markdown note saves).
const maxSyncPushBody = 4 << 20

const idempotencyRetention = 30 * 24 * time.Hour

func (s *api) syncRoutes(mux *http.ServeMux) {
	r := s.sessions.require
	mux.HandleFunc("GET /api/sync", r(s.syncPull))
	mux.HandleFunc("POST /api/sync/push", r(s.syncPush))
}

func (s *api) syncPull(w http.ResponseWriter, r *http.Request) {
	if !s.requireTodos(w) {
		return
	}
	since, ok := parseSyncSince(w, r)
	if !ok {
		return
	}
	reqEpoch := strings.TrimSpace(r.URL.Query().Get("epoch"))
	curEpoch, err := s.cfg.Todos.WorkspaceEpoch()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "sync", "Could not read workspace sync epoch.")
		return
	}
	curSeqBefore, err := s.cfg.Todos.SyncCursor()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "sync", "Could not read sync cursor.")
		return
	}
	reset := (since > 0 && since > curSeqBefore) || (reqEpoch != "" && reqEpoch != curEpoch)
	effectiveSince := since
	if reset {
		effectiveSince = 0
	}
	noteItems, err := s.collectSyncNotes(effectiveSince)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "sync", "Could not read note sync state.")
		return
	}
	docItems, err := s.collectSyncDocuments(effectiveSince)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "sync", "Could not read document sync state.")
		return
	}
	chatItems, err := s.collectSyncChats(effectiveSince)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "sync", "Could not read chat sync state.")
		return
	}
	todoItems, cursor, err := s.cfg.Todos.SyncTodosSince(effectiveSince)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "sync", "Could not read todo sync state.")
		return
	}
	writeJSON(w, http.StatusOK, syncpkg.PullResponse{
		Cursor:     cursor,
		Epoch:      curEpoch,
		Reset:      reset,
		ServerTime: time.Now().UTC().Format(time.RFC3339),
		Todos:      todoItems,
		Notes:      noteItems,
		Documents:  docItems,
		Chats:      chatItems,
	})
}

func parseSyncSince(w http.ResponseWriter, r *http.Request) (int64, bool) {
	raw := strings.TrimSpace(r.URL.Query().Get("since"))
	if raw == "" {
		return 0, true
	}
	since, err := strconv.ParseInt(raw, 10, 64)
	if err != nil || since < 0 {
		writeError(w, http.StatusBadRequest, "invalid", "Parameter since must be a non-negative integer.")
		return 0, false
	}
	return since, true
}

func (s *api) collectSyncNotes(since int64) ([]syncpkg.NoteSyncItem, error) {
	if s.cfg.Notes == nil {
		return []syncpkg.NoteSyncItem{}, nil
	}
	if gen, needed := s.sync.needsReconcileNotes(s.cfg.Notes); needed {
		pages, err := s.cfg.Notes.SyncPages()
		if err != nil {
			return nil, err
		}
		live := make([]todos.NoteLiveState, 0, len(pages))
		for _, pg := range pages {
			live = append(live, todos.NoteLiveState{
				Path:         pg.Path,
				ContentHash:  pg.ContentRev,
				VersionCount: pg.VersionCount,
				UpdatedAt:    pg.ModTime.UTC().Format(time.RFC3339),
			})
		}
		if err := s.cfg.Todos.ReconcileNotes(live); err != nil {
			return nil, err
		}
		s.sync.markNotesReconciled(s.cfg.Notes, gen)
	}
	return s.cfg.Todos.NotesSince(since)
}

func (s *api) syncPush(w http.ResponseWriter, r *http.Request) {
	if !s.requireTodos(w) {
		return
	}
	var req syncpkg.PushRequest
	if !readJSONMax(w, r, &req, maxSyncPushBody) {
		return
	}
	if len(req.ClientID) > syncpkg.MaxClientIDLen {
		writeError(w, http.StatusBadRequest, "invalid", "client_id is too long.")
		return
	}
	if len(req.Ops) > syncpkg.MaxPushOps {
		writeError(w, http.StatusBadRequest, "too_many_ops", "Too many sync operations in one batch.")
		return
	}
	_ = s.cfg.Todos.PruneIdempotency(idempotencyRetention)
	now := time.Now().UTC()
	results := make([]syncpkg.OpResult, 0, len(req.Ops))
	for _, op := range req.Ops {
		results = append(results, s.processPushOp(op, now))
	}
	cursor, err := s.cfg.Todos.SyncCursor()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "sync", "Could not read sync cursor.")
		return
	}
	writeJSON(w, http.StatusOK, syncpkg.PushResponse{
		Cursor:     cursor,
		ServerTime: now.Format(time.RFC3339),
		Results:    results,
	})
}

func (s *api) processPushOp(op syncpkg.PushOp, now time.Time) syncpkg.OpResult {
	opID := strings.TrimSpace(op.OpID)
	if opID == "" || len(opID) > syncpkg.MaxOpIDLen {
		return rejectedResult(opID, op.EntityID, "invalid op_id")
	}
	unlock := s.sync.lockOp(opID)
	defer unlock()
	if cachedRaw, found, err := s.cfg.Todos.LookupIdempotency(opID); err == nil && found {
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
		return rejectedResult(opID, op.EntityID, "invalid client_ts")
	}
	res := s.dispatchPushOp(op, clientTS, now)
	res.OpID = opID
	if res.Status == syncpkg.StatusApplied || res.Status == syncpkg.StatusConflictCopy {
		if raw, err := json.Marshal(res); err == nil {
			_ = s.cfg.Todos.SaveIdempotency(opID, raw)
		}
	}
	return res
}

func (s *api) dispatchPushOp(op syncpkg.PushOp, clientTS string, now time.Time) syncpkg.OpResult {
	switch op.Kind {
	case syncpkg.OpTodoUpsert:
		return s.applyTodoUpsertOp(op, clientTS)
	case syncpkg.OpTodoPatch:
		return s.applyTodoPatchOp(op, clientTS)
	case syncpkg.OpTodoDelete:
		return s.applyTodoDeleteOp(op, clientTS)
	case syncpkg.OpTodoReorder:
		return s.applyTodoReorderOp(op, clientTS)
	case syncpkg.OpNoteSave:
		return s.applyNoteSaveOp(op, clientTS, now)
	default:
		return rejectedResult(op.OpID, op.EntityID, "unsupported op kind")
	}
}

func (s *api) applyTodoUpsertOp(op syncpkg.PushOp, clientTS string) syncpkg.OpResult {
	var payload todos.SyncTodoPayload
	if len(op.Payload) > 0 {
		if err := json.Unmarshal(op.Payload, &payload); err != nil {
			return rejectedResult(op.OpID, op.EntityID, "invalid todo payload")
		}
	}
	t, err := s.cfg.Todos.ApplySyncUpsert(op.EntityID, payload, clientTS)
	if err != nil {
		return rejectedResult(op.OpID, op.EntityID, syncErrText(err))
	}
	return appliedTodoResult(op.OpID, t)
}

func (s *api) applyTodoPatchOp(op syncpkg.PushOp, clientTS string) syncpkg.OpResult {
	var payload todos.SyncTodoPayload
	if len(op.Payload) > 0 {
		if err := json.Unmarshal(op.Payload, &payload); err != nil {
			return rejectedResult(op.OpID, op.EntityID, "invalid todo payload")
		}
	}
	t, err := s.cfg.Todos.ApplySyncPatch(op.EntityID, payload, clientTS)
	if err != nil {
		return rejectedResult(op.OpID, op.EntityID, syncErrText(err))
	}
	return appliedTodoResult(op.OpID, t)
}

func (s *api) applyTodoDeleteOp(op syncpkg.PushOp, clientTS string) syncpkg.OpResult {
	t, err := s.cfg.Todos.ApplySyncDelete(op.EntityID, clientTS)
	if err != nil {
		return rejectedResult(op.OpID, op.EntityID, syncErrText(err))
	}
	return appliedTodoResult(op.OpID, t)
}

func (s *api) applyTodoReorderOp(op syncpkg.PushOp, clientTS string) syncpkg.OpResult {
	var payload todos.SyncReorderPayload
	if len(op.Payload) > 0 {
		if err := json.Unmarshal(op.Payload, &payload); err != nil {
			return rejectedResult(op.OpID, op.EntityID, "invalid reorder payload")
		}
	}
	t, err := s.cfg.Todos.ApplySyncReorder(op.EntityID, payload, clientTS)
	if err != nil {
		return rejectedResult(op.OpID, op.EntityID, syncErrText(err))
	}
	return appliedTodoResult(op.OpID, t)
}

type parsedNoteSave struct {
	notePath   string
	segs       []string
	text       string
	contentRev string
}

func parseNoteSaveOp(op syncpkg.PushOp) (parsedNoteSave, *syncpkg.OpResult) {
	var payload syncpkg.NoteSavePayload
	if len(op.Payload) == 0 || json.Unmarshal(op.Payload, &payload) != nil {
		res := rejectedResult(op.OpID, op.EntityID, "invalid note payload")
		return parsedNoteSave{}, &res
	}
	notePath := strings.TrimSpace(op.EntityID)
	if notePath == "" {
		notePath = strings.TrimSpace(payload.Path)
	}
	segs, err := notes.ParsePage(notePath)
	if err != nil {
		res := rejectedResult(op.OpID, notePath, "invalid note path")
		return parsedNoteSave{}, &res
	}
	text, ok := extractNoteText(payload)
	if !ok {
		res := rejectedResult(op.OpID, notePath, "missing note text")
		return parsedNoteSave{}, &res
	}
	if err := notes.CleanText(text); err != nil {
		res := rejectedResult(op.OpID, notePath, "invalid note text")
		return parsedNoteSave{}, &res
	}
	return parsedNoteSave{
		notePath:   notePath,
		segs:       segs,
		text:       text,
		contentRev: strings.TrimSpace(payload.ContentRev),
	}, nil
}

func (s *api) applyNoteSaveOp(op syncpkg.PushOp, _ string, now time.Time) syncpkg.OpResult {
	if s.cfg.Notes == nil {
		return rejectedResult(op.OpID, op.EntityID, "notes store unavailable")
	}
	req, rej := parseNoteSaveOp(op)
	if rej != nil {
		return *rej
	}
	actor := notes.Actor{By: "user", Label: "Offline sync"}
	info, isLocal, err := s.cfg.Notes.PageSyncInfo(req.notePath)
	if errors.Is(err, notes.ErrNotFound) {
		return s.createSyncedNote(op.OpID, actor, req.notePath, req.text, now)
	}
	if err != nil {
		return rejectedResult(op.OpID, req.notePath, "could not read note")
	}
	if isLocal {
		return rejectedResult(op.OpID, req.notePath, "note is local-only")
	}
	curRev, err := s.cfg.Todos.SyncNoteRev(todos.NoteLiveState{
		Path: info.Path, ContentHash: info.ContentRev, VersionCount: info.VersionCount,
		UpdatedAt: info.ModTime.UTC().Format(time.RFC3339),
	})
	if err != nil {
		return rejectedResult(op.OpID, info.Path, "could not read note revision")
	}
	if op.BaseRev == curRev || (op.BaseRev == 0 && req.contentRev != "" && req.contentRev == info.ContentRev) {
		saved, saveErr := s.cfg.Notes.SaveAs(actor, info.Path, req.text, info.ContentRev)
		if saveErr == nil {
			return s.finishSyncedNoteSave(op.OpID, saved.Path, now)
		}
		if !errors.Is(saveErr, notes.ErrChanged) {
			return rejectedResult(op.OpID, info.Path, "could not save note")
		}
	}
	return s.saveNoteConflictCopy(noteConflictReq{
		opID: op.OpID, actor: actor, segs: req.segs, origPath: info.Path, text: req.text, curRev: curRev, now: now,
	})
}

type noteConflictReq struct {
	opID     string
	actor    notes.Actor
	segs     []string
	origPath string
	text     string
	curRev   int64
	now      time.Time
}

func (s *api) createSyncedNote(opID string, actor notes.Actor, notePath, text string, now time.Time) syncpkg.OpResult {
	pg, err := s.cfg.Notes.CreatePathAs(actor, notePath, text)
	if err != nil {
		return rejectedResult(opID, notePath, "could not create note")
	}
	return s.finishSyncedNoteSave(opID, pg.Path, now)
}

func (s *api) finishSyncedNoteSave(opID, notePath string, now time.Time) syncpkg.OpResult {
	info, _, err := s.cfg.Notes.PageSyncInfo(notePath)
	if err != nil {
		return rejectedResult(opID, notePath, "could not read saved note")
	}
	rev, err := s.cfg.Todos.SyncNoteRev(todos.NoteLiveState{
		Path: info.Path, ContentHash: info.ContentRev, VersionCount: info.VersionCount,
		UpdatedAt: now.UTC().Format(time.RFC3339),
	})
	if err != nil {
		return rejectedResult(opID, notePath, "could not record note revision")
	}
	return syncpkg.OpResult{
		OpID:     opID,
		Status:   syncpkg.StatusApplied,
		EntityID: info.Path,
		NoteRev:  rev,
	}
}

func (s *api) saveNoteConflictCopy(req noteConflictReq) syncpkg.OpResult {
	parent := strings.Join(req.segs[:len(req.segs)-1], "/")
	base := req.segs[len(req.segs)-1]
	for attempt := 1; attempt <= 99; attempt++ {
		name := syncpkg.ConflictCopyName(base, req.now, attempt, notes.MaxNameRunes)
		conflictPath := name
		if parent != "" {
			conflictPath = parent + "/" + name
		}
		pg, err := s.cfg.Notes.CreatePathAs(req.actor, conflictPath, req.text)
		if errors.Is(err, notes.ErrExists) {
			continue
		}
		if err != nil {
			return rejectedResult(req.opID, req.origPath, "could not create conflict copy")
		}
		if info, _, infoErr := s.cfg.Notes.PageSyncInfo(pg.Path); infoErr == nil {
			_, _ = s.cfg.Todos.SyncNoteRev(todos.NoteLiveState{
				Path: info.Path, ContentHash: info.ContentRev, VersionCount: info.VersionCount,
				UpdatedAt: req.now.UTC().Format(time.RFC3339),
			})
		}
		return syncpkg.OpResult{
			OpID:         req.opID,
			Status:       syncpkg.StatusConflictCopy,
			EntityID:     req.origPath,
			ConflictPath: pg.Path,
			NoteRev:      req.curRev,
		}
	}
	return rejectedResult(req.opID, req.origPath, "could not allocate conflict copy name")
}

func extractNoteText(p syncpkg.NoteSavePayload) (string, bool) {
	if p.Text != nil {
		return *p.Text, true
	}
	if p.Content != nil {
		return *p.Content, true
	}
	return "", false
}

func appliedTodoResult(opID string, t todos.Todo) syncpkg.OpResult {
	raw, _ := json.Marshal(t)
	return syncpkg.OpResult{
		OpID:     opID,
		Status:   syncpkg.StatusApplied,
		EntityID: t.ID,
		Todo:     raw,
	}
}

func rejectedResult(opID, entityID, msg string) syncpkg.OpResult {
	return syncpkg.OpResult{
		OpID:     opID,
		Status:   syncpkg.StatusRejected,
		EntityID: entityID,
		Error:    msg,
	}
}

func syncErrText(err error) string {
	switch {
	case errors.Is(err, todos.ErrNotFound), errors.Is(err, todos.ErrLocalHidden):
		return "todo not found"
	case errors.Is(err, todos.ErrInvalid):
		return "invalid todo data"
	case errors.Is(err, notes.ErrChanged):
		return "linked note changed"
	default:
		return "could not apply operation"
	}
}
