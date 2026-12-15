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
	"github.com/tobias-nawa/tona/app/internal/syncstore"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

// maxSyncPushBody caps a POST /api/sync/push batch (up to 200 ops, including Markdown note saves).
const maxSyncPushBody = 4 << 20

func (s *api) syncRoutes(r RouteRegistrar) {
	r.HandleScoped("GET /api/sync", s.syncPull)
	r.HandleScoped("POST /api/sync/push", s.syncPush)
}

func (s *api) requireSync(w http.ResponseWriter) bool {
	if s.cfg.Sync == nil {
		writeError(w, http.StatusServiceUnavailable, "unavailable", "Workspace sync is not available.")
		return false
	}
	return true
}

func (s *api) syncPull(w http.ResponseWriter, r *http.Request) {
	if !s.requireSync(w) {
		return
	}
	if !s.validateSyncQueryProtocolVersion(w, r) {
		return
	}
	since, ok := s.parseSyncSince(w, r)
	if !ok {
		return
	}
	reqEpoch := strings.TrimSpace(r.URL.Query().Get("epoch"))
	forceRescan := s.syncPullNeedsForceRescan(since, reqEpoch)
	resp, err := s.newSyncCoordinatorForPull(forceRescan).Pull(since, reqEpoch)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "sync", "Could not read workspace sync state.")
		return
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *api) syncPullNeedsForceRescan(since int64, reqEpoch string) bool {
	if since == 0 {
		return true
	}
	if reqEpoch != "" {
		if curEpoch, err := s.cfg.Sync.WorkspaceEpoch(); err == nil && reqEpoch != curEpoch {
			return true
		}
	}
	if curSeq, err := s.cfg.Sync.SyncCursor(); err == nil && since > curSeq {
		return true
	}
	return false
}

func (s *api) validateSyncQueryProtocolVersion(w http.ResponseWriter, r *http.Request) bool {
	raw := strings.TrimSpace(r.URL.Query().Get("protocol_version"))
	if raw == "" {
		return true
	}
	ver, err := strconv.Atoi(raw)
	if err != nil || syncpkg.ValidateProtocolVersion(ver) != nil {
		writeError(w, http.StatusBadRequest, "unsupported_protocol_version", "Parameter protocol_version must be 1.")
		return false
	}
	return true
}

func (s *api) parseSyncSince(w http.ResponseWriter, r *http.Request) (int64, bool) {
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

func (s *api) syncPush(w http.ResponseWriter, r *http.Request) {
	if !s.requireSync(w) {
		return
	}
	var req syncpkg.PushRequest
	if !readJSONMax(w, r, &req, maxSyncPushBody) {
		return
	}
	resp, err := s.newSyncCoordinator().Push(req)
	if err != nil {
		writeSyncPushError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, resp)
}

func writeSyncPushError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, syncpkg.ErrUnsupportedProtocolVersion):
		writeError(w, http.StatusBadRequest, "unsupported_protocol_version", "Unsupported sync protocol_version; expected 1.")
	case errors.Is(err, syncstore.ErrInvalidClientID):
		writeError(w, http.StatusBadRequest, "invalid", "client_id is too long.")
	case errors.Is(err, syncstore.ErrTooManyOps):
		writeError(w, http.StatusBadRequest, "too_many_ops", "Too many sync operations in one batch.")
	default:
		writeError(w, http.StatusInternalServerError, "sync", "Could not read sync cursor.")
	}
}

func (s *api) applyTodoSyncOp(op syncpkg.PushOp, clientTS string) syncpkg.OpResult {
	if s.cfg.Todos == nil {
		return rejectedResult(op.OpID, op.EntityID, "todos store unavailable")
	}
	switch op.Kind {
	case syncpkg.OpTodoUpsert:
		return s.applyTodoUpsertOp(op, clientTS)
	case syncpkg.OpTodoPatch:
		return s.applyTodoPatchOp(op, clientTS)
	case syncpkg.OpTodoDelete:
		return s.applyTodoDeleteOp(op, clientTS)
	case syncpkg.OpTodoReorder:
		return s.applyTodoReorderOp(op, clientTS)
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
		return todoErrResult(op, err)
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
		return todoErrResult(op, err)
	}
	return appliedTodoResult(op.OpID, t)
}

func (s *api) applyTodoDeleteOp(op syncpkg.PushOp, clientTS string) syncpkg.OpResult {
	t, err := s.cfg.Todos.ApplySyncDelete(op.EntityID, clientTS)
	if err != nil {
		return todoErrResult(op, err)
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
		return todoErrResult(op, err)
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
	if notes.HasLocalFrontmatter(text) {
		res := rejectedResult(op.OpID, notePath, msgNoteNotWritable)
		return parsedNoteSave{}, &res
	}
	return parsedNoteSave{
		notePath:   notePath,
		segs:       segs,
		text:       text,
		contentRev: strings.TrimSpace(payload.ContentRev),
	}, nil
}

func noteSaveMatchesBase(baseRev, curRev int64, reqContentRev, curContentRev string) bool {
	return baseRev == curRev || (baseRev == 0 && reqContentRev != "" && reqContentRev == curContentRev)
}

func (s *api) applyNoteSaveOp(store *syncstore.Store, op syncpkg.PushOp, now time.Time) syncpkg.OpResult {
	if s.cfg.Notes == nil {
		return retryResult(op.OpID, op.EntityID, "notes store unavailable")
	}
	req, rej := parseNoteSaveOp(op)
	if rej != nil {
		return *rej
	}
	actor := notes.Actor{By: "user", Label: "Offline sync"}
	info, isLocal, err := s.cfg.Notes.PageSyncInfo(req.notePath)
	if errors.Is(err, notes.ErrNotFound) {
		if s.cfg.Notes.IsLocal(req.notePath) {
			return rejectedResult(op.OpID, req.notePath, msgNoteNotWritable)
		}
		return s.createSyncedNote(store, op.OpID, actor, req.notePath, req.text, now)
	}
	if err != nil {
		return noteErrResult(op.OpID, req.notePath, err, "could not read note")
	}
	if isLocal {
		return rejectedResult(op.OpID, req.notePath, msgNoteNotWritable)
	}
	curRev, err := s.syncNoteRev(store, syncstore.NoteLiveState{
		Path: info.Path, ContentHash: info.ContentRev, VersionCount: info.VersionCount,
		UpdatedAt: info.ModTime.UTC().Format(time.RFC3339),
	})
	if err != nil {
		return retryResult(op.OpID, info.Path, "could not read note revision")
	}
	if noteSaveMatchesBase(op.BaseRev, curRev, req.contentRev, info.ContentRev) {
		saved, saveErr := s.cfg.Notes.SaveAs(actor, info.Path, req.text, info.ContentRev)
		if saveErr == nil {
			return s.finishSyncedNoteSave(store, op.OpID, saved.Path, now)
		}
		if !errors.Is(saveErr, notes.ErrChanged) {
			return noteErrResult(op.OpID, info.Path, saveErr, "could not save note")
		}
	}
	return s.saveNoteConflictCopy(store, noteConflictReq{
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

func (s *api) createSyncedNote(store *syncstore.Store, opID string, actor notes.Actor, notePath, text string, now time.Time) syncpkg.OpResult {
	pg, err := s.cfg.Notes.CreatePathAs(actor, notePath, text)
	if err != nil {
		return noteErrResult(opID, notePath, err, "could not create note")
	}
	return s.finishSyncedNoteSave(store, opID, pg.Path, now)
}

func (s *api) finishSyncedNoteSave(store *syncstore.Store, opID, notePath string, now time.Time) syncpkg.OpResult {
	info, isLocal, err := s.cfg.Notes.PageSyncInfo(notePath)
	if err != nil {
		return rejectedResult(opID, notePath, "could not read saved note")
	}
	if isLocal {
		return rejectedResult(opID, info.Path, msgNoteNotWritable)
	}
	rev, err := s.syncNoteRev(store, syncstore.NoteLiveState{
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

func (s *api) saveNoteConflictCopy(store *syncstore.Store, req noteConflictReq) syncpkg.OpResult {
	if notes.HasLocalFrontmatter(req.text) || s.cfg.Notes.IsLocal(req.origPath) {
		return rejectedResult(req.opID, req.origPath, msgNoteNotWritable)
	}
	parent := strings.Join(req.segs[:len(req.segs)-1], "/")
	base := req.segs[len(req.segs)-1]
	for attempt := 1; attempt <= 99; attempt++ {
		name := syncpkg.ConflictCopyName(base, req.now, attempt, notes.MaxNameRunes)
		conflictPath := name
		if parent != "" {
			conflictPath = parent + "/" + name
		}
		if s.cfg.Notes.IsLocal(conflictPath) {
			return rejectedResult(req.opID, req.origPath, msgNoteNotWritable)
		}
		pg, err := s.cfg.Notes.CreatePathAs(req.actor, conflictPath, req.text)
		if errors.Is(err, notes.ErrExists) {
			continue
		}
		if err != nil {
			return noteErrResult(req.opID, req.origPath, err, "could not create conflict copy")
		}
		info, isLocal, infoErr := s.cfg.Notes.PageSyncInfo(pg.Path)
		if infoErr == nil {
			if isLocal {
				return rejectedResult(req.opID, req.origPath, msgNoteNotWritable)
			}
			_, _ = s.syncNoteRev(store, syncstore.NoteLiveState{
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
	return retryResult(req.opID, req.origPath, "could not allocate conflict copy name")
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

// msgNoteNotWritable is the one rejection text for a note path a paired device may not write, local or otherwise,
// so a push cannot tell a local page from one that cannot be created.
const msgNoteNotWritable = "note cannot be saved here"

// retryResult answers a transient server-side failure; the idempotency store does not keep it.
func retryResult(opID, entityID, msg string) syncpkg.OpResult {
	return syncpkg.OpResult{
		OpID:     opID,
		Status:   syncpkg.StatusRetry,
		EntityID: entityID,
		Error:    msg,
	}
}

// noteErrResult maps a notes store error: rules the store refuses are permanent, anything else (I/O) is transient.
func noteErrResult(opID, entityID string, err error, transientMsg string) syncpkg.OpResult {
	switch {
	case errors.Is(err, notes.ErrInvalid), errors.Is(err, notes.ErrTooLarge):
		return rejectedResult(opID, entityID, "invalid note text")
	case errors.Is(err, notes.ErrNotFound), errors.Is(err, notes.ErrExists), errors.Is(err, notes.ErrConflict),
		errors.Is(err, notes.ErrUnsafe), errors.Is(err, notes.ErrChanged):
		return rejectedResult(opID, entityID, msgNoteNotWritable)
	default:
		return retryResult(opID, entityID, transientMsg)
	}
}

// todoErrResult maps a todo store error: refusals are permanent, anything else is transient.
func todoErrResult(op syncpkg.PushOp, err error) syncpkg.OpResult {
	switch {
	case errors.Is(err, todos.ErrNotFound), errors.Is(err, todos.ErrLocalHidden), errors.Is(err, todos.ErrInvalid),
		errors.Is(err, todos.ErrTooMany), errors.Is(err, todos.ErrExists), errors.Is(err, notes.ErrChanged):
		return rejectedResult(op.OpID, op.EntityID, syncErrText(err))
	default:
		return retryResult(op.OpID, op.EntityID, "could not apply operation")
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
	case errors.Is(err, todos.ErrTooMany):
		return "maximum number of todos reached"
	case errors.Is(err, notes.ErrChanged):
		return "linked note changed"
	default:
		return "could not apply operation"
	}
}
