// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
)

const (
	jobMaxSteps       = 6
	jobMaxCalls       = 16
	jobMaxResult      = 16 << 10
	jobMaxStreamBytes = 64 << 10
	defaultJobTimeout = 5 * time.Minute
)

// Executor runs scheduled agent jobs with strict permission scoping, daily caps, loop prevention, and undo snapshots.
type Executor struct {
	Store      *Store
	Engine     *engine.Client
	Notes      *notes.Store
	Documents  *documents.Store
	DocSearch  documents.TextSearcher
	JobTimeout time.Duration // optional override; defaults to defaultJobTimeout (5 min)
}

// RunJob executes one scheduled agent job now, records run history + undo snapshot, and advances the job schedule.
func (e *Executor) RunJob(ctx context.Context, job Job) (Job, RunRecord, error) {
	if job.Kind != KindAgent {
		return Job{}, RunRecord{}, ErrInvalid
	}
	started := time.Now().UTC()
	release, allowed, used, err := e.Store.ReserveAgentRun(started)
	if err != nil {
		return Job{}, RunRecord{}, err
	}
	if !allowed {
		res := RunResult{
			StartedAt: started,
			At:        time.Now().UTC(),
			Model:     job.Model,
			Status:    "capped",
			Summary:   fmt.Sprintf("Daily limit reached (%d/%d agent job runs today).", used, MaxAgentRunsPerDay),
		}
		j, rec, _ := e.Store.RecordRunHistory(job.ID, res)
		return j, rec, ErrDailyCap
	}
	defer release()
	if e.Engine == nil {
		return Job{}, RunRecord{}, errors.New("schedule executor: engine client is not configured")
	}
	timeout := e.JobTimeout
	if timeout <= 0 {
		timeout = defaultJobTimeout
	}
	runCtx, cancel := context.WithTimeout(engine.WithScopedSessionID(ctx, "tona-agent-"+job.ID, false), timeout)
	defer cancel()
	return e.executeModelJob(runCtx, job, started)
}

func (e *Executor) executeModelJob(ctx context.Context, job Job, started time.Time) (Job, RunRecord, error) {
	taskID, err := newID()
	if err != nil {
		return Job{}, RunRecord{}, err
	}
	runCtx := &jobRunState{
		exec:    e,
		job:     job,
		actor:   notes.Actor{By: "model", Task: taskID, Label: "Scheduled: " + job.Title},
		snap:    UndoSnapshot{TaskID: taskID},
		seenRec: map[string]bool{},
	}
	summary, status, resultRef := runCtx.loop(ctx)
	finished := time.Now().UTC()
	snapJSON := ""
	runCtx.recordFinalTexts()
	if len(runCtx.snap.Notes) > 0 {
		if b, err := json.Marshal(runCtx.snap); err == nil {
			snapJSON = string(b)
		}
	} else {
		taskID = "" // no reversible writes occurred
	}
	return e.Store.RecordRunHistory(job.ID, RunResult{
		StartedAt:        started,
		At:               finished,
		Model:            job.Model,
		DurationMS:       max(1, finished.Sub(started).Milliseconds()),
		Status:           status,
		Summary:          summary,
		ResultRef:        resultRef,
		TaskID:           taskID,
		UndoSnapshotJSON: snapJSON,
		Reserved:         true,
	})
}

type jobRunState struct {
	exec         *Executor
	job          Job
	actor        notes.Actor
	snap         UndoSnapshot
	seenRec      map[string]bool
	lastNotePath string
	pausedWeb    bool
}

func (r *jobRunState) loop(ctx context.Context) (summary, status, resultRef string) {
	tools := r.allowedTools()
	prompt := r.job.Prompt
	if strings.TrimSpace(prompt) == "" {
		prompt = r.job.Title + ". " + r.job.Details
	}
	convo := []engine.Message{
		{Role: "system", Content: jobSystemPrompt(r.job)},
		{Role: "user", Content: prompt},
	}
	var final strings.Builder
	calls := 0
	for step := 0; step < jobMaxSteps; step++ {
		stream, err := r.exec.Engine.ChatModel(ctx, r.job.Model, convo, tools)
		if err != nil {
			return "Engine error: " + err.Error(), "error", r.lastNotePath
		}
		text, toolCalls, err := collectJobStream(stream)
		stream.Close()
		if text != "" && final.Len() < jobMaxStreamBytes {
			rem := jobMaxStreamBytes - final.Len()
			if len(text) > rem {
				text = clipUTF8Bytes(text, rem)
			}
			final.WriteString(text)
		}
		if err != nil {
			return "Run interrupted: " + err.Error(), "error", r.lastNotePath
		}
		if len(toolCalls) == 0 {
			break
		}
		convo = append(convo, engine.Message{Role: "assistant", Content: text, ToolCalls: toolCalls})
		for _, tc := range toolCalls {
			calls++
			out := "Too many tool calls in this scheduled run."
			if calls <= jobMaxCalls {
				out = r.runTool(tc.Function.Name, tc.Function.Arguments)
			}
			if len(out) > jobMaxResult {
				out = clipUTF8Bytes(out, jobMaxResult) + "\n[cut]"
			}
			convo = append(convo, engine.Message{Role: "tool", Content: out, ToolCallID: tc.ID})
		}
		if r.pausedWeb {
			return "Paused: web search requires your approval (#106).", "needs_approval", r.lastNotePath
		}
	}
	msg := strings.TrimSpace(final.String())
	if msg == "" {
		msg = "Completed scheduled job."
	}
	if len([]rune(msg)) > 240 {
		msg = string([]rune(msg)[:240]) + "..."
	}
	return msg, "ok", r.lastNotePath
}

func collectJobStream(s *engine.Stream) (string, []engine.ToolCall, error) {
	var text strings.Builder
	for {
		d, err := s.Next()
		if errors.Is(err, io.EOF) {
			return text.String(), s.Calls(), nil
		}
		if err != nil {
			return text.String(), nil, err
		}
		if len(d.Text) == 0 {
			continue
		}
		rem := jobMaxStreamBytes - text.Len()
		if len(d.Text) >= rem {
			text.WriteString(clipUTF8Bytes(d.Text, rem))
			return text.String(), s.Calls(), nil
		}
		text.WriteString(d.Text)
	}
}

func clipUTF8Bytes(s string, maxBytes int) string {
	if !utf8.ValidString(s) {
		s = strings.ToValidUTF8(s, "\uFFFD")
	}
	if maxBytes <= 0 {
		return ""
	}
	if len(s) <= maxBytes {
		return s
	}
	cut := maxBytes
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut]
}

func jobSystemPrompt(job Job) string {
	return fmt.Sprintf(
		"You are running a scheduled background job (%q). "+
			"Granted permissions: reads=%s, writes=%s. "+
			"Never attempt to schedule new jobs or loops. "+
			"Finish with a concise one-line summary of what you found or wrote.",
		job.Title, job.Permissions.ReadsSummary(), job.Permissions.WritesSummary(),
	)
}

func (r *jobRunState) allowedTools() []engine.Tool {
	var out []engine.Tool
	if r.job.Permissions.ReadDocuments && r.exec.Documents != nil {
		out = append(out, engine.Tool{
			Type: "function",
			Function: engine.ToolDef{
				Name:        "query_documents",
				Description: "Query the user's documents (invoices, deadlines, totals).",
				Parameters:  documents.BuildQueryPlanJSONSchema(),
			},
		})
	}
	if r.job.Permissions.ReadNotes && r.exec.Notes != nil {
		out = append(out,
			makeTool("list_pages", "List note page paths.", `{"type":"object","properties":{}}`),
			makeTool("read_page", "Read a note page.", `{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}`),
		)
	}
	if r.job.Permissions.WriteNotes && r.exec.Notes != nil {
		out = append(out,
			makeTool("write_page", "Write a note page.", `{"type":"object","properties":{"path":{"type":"string"},"text":{"type":"string"}},"required":["path","text"]}`),
			makeTool("append_to_page", "Append Markdown text to a note page.", `{"type":"object","properties":{"path":{"type":"string"},"text":{"type":"string"}},"required":["path","text"]}`),
		)
	}
	return out
}

func makeTool(name, desc, params string) engine.Tool {
	return engine.Tool{Type: "function", Function: engine.ToolDef{Name: name, Description: desc, Parameters: json.RawMessage(params)}}
}

func (r *jobRunState) runTool(name, raw string) string {
	switch name {
	case "schedule":
		return "Error: scheduled jobs cannot create or modify scheduled jobs without user approval."
	case "web_search", "web_fetch":
		r.pausedWeb = true
		return "Error: web search and fetch require interactive user approval (#106)."
	case "query_documents":
		return r.runQueryDocuments(raw)
	case "list_pages":
		return r.runListPages()
	case "read_page":
		return r.runReadPage(raw)
	case "write_page":
		return r.runWritePage(raw, false)
	case "append_to_page":
		return r.runWritePage(raw, true)
	default:
		return "Error: tool " + name + " is not permitted for this scheduled job."
	}
}

func (r *jobRunState) runQueryDocuments(raw string) string {
	if !r.job.Permissions.ReadDocuments || r.exec.Documents == nil {
		return "Error: document reading is not granted to this scheduled job."
	}
	var plan documents.QueryPlan
	if json.Unmarshal([]byte(raw), &plan) != nil {
		return "Error: invalid QueryPlan JSON."
	}
	res, err := r.exec.Documents.ExecuteQueryPlan(plan, r.exec.DocSearch)
	if err != nil {
		return "Error: " + err.Error()
	}
	return res.Summary
}

func (r *jobRunState) runListPages() string {
	if !r.job.Permissions.ReadNotes || r.exec.Notes == nil {
		return "Error: note reading is not granted to this scheduled job."
	}
	paths, err := r.exec.Notes.SharedPaths(200)
	if err != nil {
		return "Error: " + err.Error()
	}
	if len(paths) == 0 {
		return "No notes."
	}
	return strings.Join(paths, "\n")
}

func (r *jobRunState) runReadPage(raw string) string {
	if !r.job.Permissions.ReadNotes || r.exec.Notes == nil {
		return "Error: note reading is not granted to this scheduled job."
	}
	var a struct{ Path string }
	if json.Unmarshal([]byte(raw), &a) != nil || strings.TrimSpace(a.Path) == "" {
		return "Error: path is required."
	}
	p := strings.TrimSuffix(strings.TrimSpace(a.Path), ".md")
	if r.exec.Notes.IsLocal(p) {
		return "Error: that page does not exist or is restricted as local-only."
	}
	text, err := r.exec.Notes.Text(p)
	if err != nil {
		return "Error: " + err.Error()
	}
	return text
}

func (r *jobRunState) runWritePage(raw string, appendMode bool) string {
	if !r.job.Permissions.WriteNotes || r.exec.Notes == nil {
		return "Error: note writing is not granted to this scheduled job."
	}
	var a struct{ Path, Text string }
	if json.Unmarshal([]byte(raw), &a) != nil || strings.TrimSpace(a.Path) == "" {
		return "Error: path and text are required."
	}
	p := strings.TrimSuffix(strings.TrimSpace(a.Path), ".md")
	if r.exec.Notes.IsLocal(p) {
		return "Error: that page is restricted as local-only and cannot be modified by a scheduled job."
	}
	cur, err := r.exec.Notes.Page(p)
	if err != nil && !errors.Is(err, notes.ErrNotFound) {
		return "Error: " + err.Error()
	}
	existed := err == nil
	if !existed {
		parent, name := splitNotePath(p)
		if _, err := r.exec.Notes.CreateAs(r.actor, parent, name, a.Text); err != nil {
			return "Error: " + err.Error()
		}
		r.recordNoteChange(p, false, "")
		r.lastNotePath = p
		return "Created note " + p
	}
	nextText := a.Text
	if appendMode {
		nextText = cur.Text + "\n" + a.Text
	}
	if _, err := r.exec.Notes.SaveAs(r.actor, p, nextText, cur.Rev); err != nil {
		return "Error: " + err.Error()
	}
	r.recordNoteChange(p, true, cur.Text)
	r.lastNotePath = p
	return "Updated note " + p
}

func (r *jobRunState) recordNoteChange(path string, existed bool, prevText string) {
	if r.seenRec[path] {
		return
	}
	r.seenRec[path] = true
	r.snap.Notes = append(r.snap.Notes, NoteChange{
		Path:          path,
		ExistedBefore: existed,
		PreviousText:  prevText,
	})
}

func splitNotePath(p string) (parent, name string) {
	if i := strings.LastIndex(p, "/"); i >= 0 {
		return p[:i], p[i+1:]
	}
	return "", p
}

// recordFinalTexts stores what each touched page holds when the run ends, so a later snapshot undo can tell whether
// the user changed the page since.
func (r *jobRunState) recordFinalTexts() {
	for i := range r.snap.Notes {
		cur, err := r.exec.Notes.Page(r.snap.Notes[i].Path)
		if err != nil {
			r.snap.Notes[i].Gone = errors.Is(err, notes.ErrNotFound)
			continue
		}
		text := cur.Text
		r.snap.Notes[i].Final = &text
	}
}

// UndoNoteChanges restores notes modified during a scheduled agent run back to their exact pre-run state (#292).
// The journal undo refuses with notes.ErrConflict when anything was done after the run; that refusal is returned and
// never replaced by the snapshot path. The snapshot path is only for runs the journal no longer knows, and it also
// refuses when a page differs from what the run left.
func UndoNoteChanges(store *notes.Store, snap UndoSnapshot) error {
	if store == nil {
		return nil
	}
	if snap.TaskID != "" {
		n, err := store.UndoTask(snap.TaskID)
		if err == nil && n > 0 {
			return nil
		}
		if err != nil && !errors.Is(err, notes.ErrNotFound) {
			return err
		}
	}
	if err := checkSnapshotUnchanged(store, snap); err != nil {
		return err
	}
	return restoreSnapshot(store, snap)
}

// checkSnapshotUnchanged verifies every page still holds what the run left before any page is touched.
func checkSnapshotUnchanged(store *notes.Store, snap UndoSnapshot) error {
	for _, ch := range snap.Notes {
		if ch.Final == nil && !ch.Gone {
			continue // snapshot from before final texts were recorded
		}
		cur, err := store.Page(ch.Path)
		switch {
		case errors.Is(err, notes.ErrNotFound):
			if !ch.Gone {
				return notes.ErrConflict
			}
		case err != nil:
			return err
		case ch.Gone || cur.Text != *ch.Final:
			return notes.ErrConflict
		}
	}
	return nil
}

func restoreSnapshot(store *notes.Store, snap UndoSnapshot) error {
	for i := len(snap.Notes) - 1; i >= 0; i-- {
		ch := snap.Notes[i]
		if !ch.ExistedBefore {
			if _, err := store.Delete(ch.Path, false); err != nil && !errors.Is(err, notes.ErrNotFound) {
				return err
			}
			continue
		}
		cur, err := store.Page(ch.Path)
		if errors.Is(err, notes.ErrNotFound) {
			parent, name := splitNotePath(ch.Path)
			if _, err := store.Create(parent, name, ch.PreviousText); err != nil {
				return err
			}
			continue
		}
		if err != nil {
			return err
		}
		if _, err := store.Save(ch.Path, ch.PreviousText, cur.Rev); err != nil {
			return err
		}
	}
	return nil
}
