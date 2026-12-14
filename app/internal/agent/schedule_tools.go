// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

const (
	// maxScheduleBatch caps items proposed in a single schedule tool call against loop/spam prompts (#292).
	maxScheduleBatch = 5
	// maxDirectRemindersPerTurn caps unprompted one-off reminders per chat turn.
	maxDirectRemindersPerTurn = 3
)

func (c *Canvas) registerScheduleTools(reg *ToolRegistry) {
	if c.Schedule == nil {
		return
	}
	reg.MustRegisterFunc(scheduleTool(), func(ctx context.Context, raw json.RawMessage, emit EmitFunc) Result {
		return c.callSchedule(ctx, string(raw), emit)
	})
}

func scheduleTool() engine.Tool {
	params := `{"type":"object","properties":{` +
		`"action":{"type":"string","enum":["add","list","pause","delete"]},` +
		`"id":{"type":"string","description":"Entry id (for pause/delete)."},` +
		`"paused":{"type":"boolean","description":"For pause: true to pause, false to resume."},` +
		`"title":{"type":"string","description":"Entry title."},` +
		`"when":{"type":"string","description":"ISO 8601 date/time, plain words (e.g. tomorrow 9:00, every Friday 8:00), or RRULE."},` +
		`"kind":{"type":"string","enum":["reminder","agent"],"description":"reminder for the user, agent for an automated job."},` +
		`"prompt":{"type":"string","description":"Task instruction for an agent job."},` +
		`"model":{"type":"string","description":"Optional model name for an agent job."},` +
		`"permissions":{"type":"string","description":"Optional permissions (e.g. documents_only, read_notes, write_notes, web_search)."},` +
		`"missed_policy":{"type":"string","enum":["catch_up","skip"],"description":"Behavior if missed while closed."},` +
		`"items":{"type":"array","description":"Optional batch of up to 5 entries.","items":{"type":"object"}}` +
		`},"required":["action"]}`
	return tool("schedule", "Manage scheduled reminders and automated agent jobs (add, list, pause, delete).", params)
}

type scheduleItemArg struct {
	Title               string          `json:"title"`
	Details             string          `json:"details"`
	When                string          `json:"when"`
	Kind                string          `json:"kind"`
	ForWhom             string          `json:"for_whom"`
	Prompt              string          `json:"prompt"`
	Model               string          `json:"model"`
	Permissions         json.RawMessage `json:"permissions"`
	MissedPolicy        string          `json:"missed_policy"`
	ExpectedDurationSec int             `json:"expected_duration_sec"`
}

type scheduleArgs struct {
	Action string            `json:"action"`
	ID     string            `json:"id"`
	Paused *bool             `json:"paused"`
	Items  []scheduleItemArg `json:"items"`
	scheduleItemArg
}

type preparedSchedule struct {
	input    schedule.CreateInput
	proposal schedule.ProposalItem
	needsAsk bool
}

func (c *Canvas) callSchedule(ctx context.Context, raw string, emit Emit) Result {
	if c.Schedule == nil {
		return fail("Scheduling is unavailable", "Error: scheduled store is not configured.")
	}
	var a scheduleArgs
	if len(raw) > 32<<10 || json.Unmarshal([]byte(raw), &a) != nil {
		return fail("Unreadable arguments for schedule", "Error: send a valid JSON object with an action field.")
	}
	switch strings.ToLower(strings.TrimSpace(a.Action)) {
	case "list":
		return c.scheduleList()
	case "pause":
		return c.schedulePause(ctx, a, emit)
	case "delete":
		return c.scheduleDelete(ctx, a, emit)
	case "add":
		return c.scheduleAdd(ctx, a, emit)
	default:
		return fail("Unknown schedule action", "Error: action must be add, list, pause, or delete.")
	}
}

func (c *Canvas) scheduleList() Result {
	jobs, err := c.Schedule.List()
	if err != nil {
		return fail("Listing scheduled entries failed", "Error: "+err.Error())
	}
	if len(jobs) == 0 {
		return Result{Text: "No active scheduled reminders or jobs.", Summary: "Checked scheduled list (0 entries)"}
	}
	var b strings.Builder
	for _, j := range jobs {
		state := "active"
		if j.Paused {
			state = "paused"
		}
		fmt.Fprintf(&b, "%s | %s | %s | %s | due %s | by %s\n",
			j.ID, j.Kind, state, j.Title, j.DueAt.UTC().Format(time.RFC3339), j.Creator)
	}
	return Result{Text: b.String(), Summary: fmt.Sprintf("Listed scheduled entries (%d)", len(jobs))}
}

func (c *Canvas) schedulePause(ctx context.Context, a scheduleArgs, emit Emit) Result {
	paused := true
	if a.Paused != nil {
		paused = *a.Paused
	}
	id := strings.TrimSpace(a.ID)
	existing, err := c.Schedule.Get(id)
	if err != nil {
		return fail("Updating scheduled entry failed", "Error: "+err.Error())
	}
	if !paused {
		if denied, ok := c.confirmScheduleAction(ctx, "resume", existing, emit); !ok {
			return denied
		}
	} else if existing.Kind == schedule.KindDocument {
		if denied, ok := c.confirmScheduleAction(ctx, "pause", existing, emit); !ok {
			return denied
		}
	}
	j, err := c.Schedule.SetPaused(id, paused)
	if err != nil {
		return fail("Updating scheduled entry failed", "Error: "+err.Error())
	}
	verb := "Paused"
	if !paused {
		verb = "Resumed"
	}
	return Result{
		Text:           fmt.Sprintf("%s scheduled entry %s (%q).", verb, j.ID, j.Title),
		Summary:        fmt.Sprintf("%s %q", verb, j.Title),
		ChangedDomains: []string{DomainSchedule},
	}
}

func (c *Canvas) scheduleDelete(ctx context.Context, a scheduleArgs, emit Emit) Result {
	id := strings.TrimSpace(a.ID)
	existing, err := c.Schedule.Get(id)
	if err != nil {
		return fail("Deleting scheduled entry failed", "Error: "+err.Error())
	}
	if denied, ok := c.confirmScheduleAction(ctx, "delete", existing, emit); !ok {
		return denied
	}
	if err := c.Schedule.Delete(id); err != nil {
		return fail("Deleting scheduled entry failed", "Error: "+err.Error())
	}
	return Result{
		Text:           "Deleted scheduled entry " + id + ".",
		Summary:        "Deleted a scheduled entry",
		ChangedDomains: []string{DomainSchedule},
	}
}

func (c *Canvas) confirmScheduleAction(ctx context.Context, action string, job schedule.Job, emit Emit) (Result, bool) {
	if c.ScheduleApprovals == nil {
		return Result{
			Text:    fmt.Sprintf("Action %q on scheduled entry requires user approval, which is unavailable.", action),
			Summary: fmt.Sprintf("Schedule %s declined (approval unavailable)", action),
			Failed:  true,
		}, false
	}
	prefix := "Resume: "
	switch action {
	case "delete":
		prefix = "Delete: "
	case "pause":
		prefix = "Pause: "
	}
	prop := schedule.ProposalItem{
		Title:            prefix + job.Title,
		Kind:             job.Kind,
		WhenSummary:      job.DueAt.UTC().Format(time.RFC3339),
		RRule:            job.RRule,
		Reads:            job.Permissions.ReadsSummary(),
		Writes:           job.Permissions.WritesSummary(),
		Model:            job.Model,
		ExpectedDuration: formatExpectedDuration(job.ExpectedDurationSec),
		MissedPolicy:     job.MissedPolicy,
		Prompt:           job.Prompt,
	}
	allow := c.ScheduleApprovals.Ask(ctx, schedule.ApprovalRequest{
		Action: action,
		Items:  []schedule.ProposalItem{prop},
	}, func(req schedule.ApprovalRequest) {
		if emit != nil {
			emit("schedule_approval", req)
		}
	}, 0)
	if !allow {
		return Result{
			Text:    fmt.Sprintf("The user declined %s for scheduled entry %s. Nothing was changed.", action, job.ID),
			Summary: fmt.Sprintf("Skipped schedule %s (not approved)", action),
			Failed:  true,
		}, false
	}
	return Result{}, true
}

func (c *Canvas) scheduleAdd(ctx context.Context, a scheduleArgs, emit Emit) Result {
	if websearch.LocalScopeFromContext(ctx) {
		return fail(
			"Scheduling blocked in local-only conversation",
			"Error: scheduled reminders and automated jobs are workspace-wide and cannot be created from local-only chats or documents.",
		)
	}
	rawItems := a.Items
	if len(rawItems) == 0 {
		rawItems = []scheduleItemArg{a.scheduleItemArg}
	}
	if len(rawItems) > maxScheduleBatch {
		return fail(
			"Too many scheduled items proposed",
			fmt.Sprintf("Error: at most %d items can be proposed in one schedule call.", maxScheduleBatch),
		)
	}
	prepared, needsAsk, err := prepareScheduleItems(rawItems, time.Now())
	if err != nil {
		return fail("Invalid schedule request", "Error: "+err.Error())
	}
	if !needsAsk && c.directReminders >= maxDirectRemindersPerTurn {
		needsAsk = true
	}
	if needsAsk {
		if c.ScheduleApprovals == nil {
			return Result{Text: "Scheduling requires user approval, which is unavailable.", Summary: "Scheduling declined (approval unavailable)", Failed: true}
		}
		proposals := make([]schedule.ProposalItem, len(prepared))
		for i, p := range prepared {
			proposals[i] = p.proposal
		}
		allow := c.ScheduleApprovals.Ask(ctx, schedule.ApprovalRequest{Items: proposals}, func(req schedule.ApprovalRequest) {
			if emit != nil {
				emit("schedule_approval", req)
			}
		}, 0)
		if !allow {
			return Result{
				Text:    "The user declined scheduling these entries. Nothing was scheduled.",
				Summary: "Skipped scheduling (not approved)",
				Failed:  true,
			}
		}
	} else {
		c.directReminders++
	}
	return c.commitPrepared(prepared)
}

func (c *Canvas) commitPrepared(prepared []preparedSchedule) Result {
	var created []schedule.Job
	for _, p := range prepared {
		j, err := c.Schedule.Create(p.input)
		if err != nil {
			if errors.Is(err, schedule.ErrJobCap) {
				return fail("Scheduled job cap reached", "Error: "+err.Error())
			}
			return fail("Saving scheduled entry failed", "Error: "+err.Error())
		}
		created = append(created, j)
	}
	if len(created) == 1 {
		j := created[0]
		summary := fmt.Sprintf("Scheduled %s %q (%s)", j.Kind, j.Title, prepared[0].proposal.WhenSummary)
		return Result{
			Text:           fmt.Sprintf("Scheduled %s %q (id %s, next %s).", j.Kind, j.Title, j.ID, j.DueAt.UTC().Format(time.RFC3339)),
			Summary:        summary,
			ChangedDomains: []string{DomainSchedule},
		}
	}
	var ids []string
	for _, j := range created {
		ids = append(ids, fmt.Sprintf("%s (%q)", j.ID, j.Title))
	}
	return Result{
		Text:           "Scheduled entries: " + strings.Join(ids, ", "),
		Summary:        fmt.Sprintf("Scheduled %d entries", len(created)),
		ChangedDomains: []string{DomainSchedule},
	}
}

func prepareScheduleItems(rawItems []scheduleItemArg, now time.Time) ([]preparedSchedule, bool, error) {
	out := make([]preparedSchedule, 0, len(rawItems))
	needsAsk := len(rawItems) > 1
	for _, item := range rawItems {
		p, err := prepareOneSchedule(item, now)
		if err != nil {
			return nil, false, err
		}
		if p.needsAsk {
			needsAsk = true
		}
		out = append(out, p)
	}
	return out, needsAsk, nil
}

func prepareOneSchedule(item scheduleItemArg, now time.Time) (preparedSchedule, error) {
	title := strings.TrimSpace(item.Title)
	if title == "" {
		return preparedSchedule{}, errors.New("title is required")
	}
	parsed, err := schedule.ParseWhen(item.When, now)
	if err != nil {
		return preparedSchedule{}, fmt.Errorf("could not parse schedule %q: %w", item.When, err)
	}
	kind := normalizeKind(item.Kind, item.ForWhom, item.Prompt, item.Model)
	policy := normalizePolicy(item.MissedPolicy)
	perms := parsePermissionsArg(item.Permissions)
	durSec := item.ExpectedDurationSec
	if kind == schedule.KindAgent && durSec <= 0 {
		durSec = 45
	}
	model := strings.TrimSpace(item.Model)
	if kind == schedule.KindAgent && model == "" {
		model = "Active model"
	}
	needsAsk := kind == schedule.KindAgent || parsed.RRule != "" || strings.TrimSpace(item.Prompt) != "" || strings.TrimSpace(item.Model) != ""
	details := strings.TrimSpace(item.Details)
	if details == "" && kind == schedule.KindAgent {
		details = buildAgentDetails(model, perms)
	}
	in := schedule.CreateInput{
		Title:               title,
		Details:             details,
		Kind:                kind,
		Creator:             schedule.CreatorAgent,
		RRule:               parsed.RRule,
		DTStart:             parsed.DTStart,
		DueAt:               parsed.DueAt,
		MissedPolicy:        policy,
		Prompt:              strings.TrimSpace(item.Prompt),
		Model:               strings.TrimSpace(item.Model),
		Permissions:         perms,
		ExpectedDurationSec: durSec,
	}
	prop := schedule.ProposalItem{
		Title:            title,
		Kind:             kind,
		WhenSummary:      parsed.Summary,
		RRule:            parsed.RRule,
		Reads:            perms.ReadsSummary(),
		Writes:           perms.WritesSummary(),
		Model:            model,
		ExpectedDuration: formatExpectedDuration(durSec),
		MissedPolicy:     policy,
		Prompt:           strings.TrimSpace(item.Prompt),
	}
	return preparedSchedule{input: in, proposal: prop, needsAsk: needsAsk}, nil
}

func normalizeKind(kind, forWhom, prompt, model string) string {
	k := strings.ToLower(strings.TrimSpace(kind))
	if k == "agent" || k == "agent_job" {
		return schedule.KindAgent
	}
	if strings.EqualFold(strings.TrimSpace(forWhom), "agent") {
		return schedule.KindAgent
	}
	if strings.TrimSpace(prompt) != "" || strings.TrimSpace(model) != "" {
		return schedule.KindAgent
	}
	return schedule.KindReminder
}

func normalizePolicy(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "skip":
		return schedule.MissedSkip
	default:
		return schedule.MissedCatchUp
	}
}

func parsePermissionsArg(raw json.RawMessage) schedule.Permissions {
	if len(raw) == 0 {
		return schedule.Permissions{}
	}
	var p schedule.Permissions
	if json.Unmarshal(raw, &p) == nil {
		return p
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return parsePermissionsList(strings.ToLower(s))
	}
	var list []string
	if json.Unmarshal(raw, &list) == nil {
		return parsePermissionsList(strings.ToLower(strings.Join(list, ",")))
	}
	return schedule.Permissions{}
}

func parsePermissionsList(s string) schedule.Permissions {
	return schedule.Permissions{
		ReadDocuments: strings.Contains(s, "doc"),
		ReadNotes:     strings.Contains(s, "notes_read") || strings.Contains(s, "read_notes") || strings.Contains(s, "notes_and"),
		WriteNotes:    strings.Contains(s, "notes_write") || strings.Contains(s, "write_notes"),
		WebSearch:     strings.Contains(s, "web"),
	}
}

func buildAgentDetails(model string, p schedule.Permissions) string {
	var parts []string
	if model != "" {
		parts = append(parts, model)
	}
	parts = append(parts, "reads "+p.ReadsSummary())
	if p.WriteNotes {
		parts = append(parts, "writes Notes")
	}
	return strings.Join(parts, " · ")
}

func formatExpectedDuration(sec int) string {
	if sec <= 0 {
		return ""
	}
	if sec < 60 {
		return fmt.Sprintf("~%d s", sec)
	}
	return fmt.Sprintf("~%d min", (sec+30)/60)
}
