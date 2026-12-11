// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"fmt"
	"path/filepath"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/schedule"
)

func openTestScheduleStore(t *testing.T) *schedule.Store {
	t.Helper()
	st, err := schedule.Open(filepath.Join(t.TempDir(), "scheduled.db"))
	if err != nil {
		t.Fatalf("open schedule store: %v", err)
	}
	t.Cleanup(func() { _ = st.Close() })
	return st
}

func createTestAgentJob(t *testing.T, st *schedule.Store, paused bool) schedule.Job {
	t.Helper()
	job, err := st.Create(schedule.CreateInput{
		Title:        "Weekly audit",
		Kind:         schedule.KindAgent,
		Creator:      schedule.CreatorAgent,
		RRule:        "FREQ=WEEKLY;BYDAY=FR",
		DueAt:        time.Now().UTC().Add(24 * time.Hour),
		MissedPolicy: schedule.MissedCatchUp,
		Prompt:       "Summarize invoices.",
		Permissions:  schedule.Permissions{ReadDocuments: true, WriteNotes: true},
	})
	if err != nil {
		t.Fatalf("create job: %v", err)
	}
	if paused {
		job, err = st.SetPaused(job.ID, true)
		if err != nil {
			t.Fatalf("pause job: %v", err)
		}
	}
	return job
}

func TestScheduleDeleteRequiresApproval(t *testing.T) {
	st := openTestScheduleStore(t)
	job := createTestAgentJob(t, st, false)
	args := fmt.Sprintf(`{"action":"delete","id":%q}`, job.ID)

	// 1. Unconfigured approvals fail closed.
	noApproval := &Canvas{Schedule: st}
	res := noApproval.callSchedule(context.Background(), args, nil)
	if !res.Failed || res.HasChanged(DomainSchedule) {
		t.Fatalf("expected unconfigured delete to fail closed, got %+v", res)
	}
	if _, err := st.Get(job.ID); err != nil {
		t.Fatalf("job must remain when approvals are unconfigured: %v", err)
	}

	// 2. Declined approval fails closed.
	approvals := &schedule.Approvals{}
	withApproval := &Canvas{Schedule: st, ScheduleApprovals: approvals}
	var declinedReq schedule.ApprovalRequest
	res = withApproval.callSchedule(context.Background(), args, func(ev string, v any) {
		if ev == "schedule_approval" {
			declinedReq = v.(schedule.ApprovalRequest)
			go approvals.Resolve(declinedReq.ID, false)
		}
	})
	if !res.Failed || res.HasChanged(DomainSchedule) || declinedReq.Action != "delete" {
		t.Fatalf("expected declined delete to fail closed, res=%+v req=%+v", res, declinedReq)
	}
	if _, err := st.Get(job.ID); err != nil {
		t.Fatalf("job must remain after decline: %v", err)
	}

	// 3. Approved delete removes the job.
	var approvedReq schedule.ApprovalRequest
	res = withApproval.callSchedule(context.Background(), args, func(ev string, v any) {
		if ev == "schedule_approval" {
			approvedReq = v.(schedule.ApprovalRequest)
			go approvals.Resolve(approvedReq.ID, true)
		}
	})
	if res.Failed || !res.HasChanged(DomainSchedule) || approvedReq.Action != "delete" {
		t.Fatalf("expected approved delete to succeed, res=%+v req=%+v", res, approvedReq)
	}
	if _, err := st.Get(job.ID); err == nil {
		t.Fatal("expected job to be deleted after approval")
	}
}

func runScheduleWithDecision(c *Canvas, approvals *schedule.Approvals, args string, allow bool) (Result, schedule.ApprovalRequest) {
	var gotReq schedule.ApprovalRequest
	res := c.callSchedule(context.Background(), args, func(ev string, v any) {
		if ev == "schedule_approval" {
			gotReq = v.(schedule.ApprovalRequest)
			go approvals.Resolve(gotReq.ID, allow)
		}
	})
	return res, gotReq
}

func assertJobPaused(t *testing.T, st *schedule.Store, id string, wantPaused bool) {
	t.Helper()
	cur, err := st.Get(id)
	if err != nil {
		t.Fatalf("get job %s: %v", id, err)
	}
	if cur.Paused != wantPaused {
		t.Fatalf("job %s paused=%v, want %v", id, cur.Paused, wantPaused)
	}
}

func TestScheduleResumeAgentJobRequiresApproval(t *testing.T) {
	st := openTestScheduleStore(t)
	job := createTestAgentJob(t, st, false)

	// Pausing works directly without requiring approval.
	noApproval := &Canvas{Schedule: st}
	pauseArgs := fmt.Sprintf(`{"action":"pause","id":%q,"paused":true}`, job.ID)
	if res := noApproval.callSchedule(context.Background(), pauseArgs, nil); res.Failed || !res.HasChanged(DomainSchedule) {
		t.Fatalf("expected pause to succeed without approval, got %+v", res)
	}
	assertJobPaused(t, st, job.ID, true)

	resumeArgs := fmt.Sprintf(`{"action":"pause","id":%q,"paused":false}`, job.ID)

	// 1. Unconfigured approvals fail closed on resume.
	res := noApproval.callSchedule(context.Background(), resumeArgs, nil)
	if !res.Failed || res.HasChanged(DomainSchedule) {
		t.Fatalf("expected unconfigured resume to fail closed, got %+v", res)
	}
	assertJobPaused(t, st, job.ID, true)

	// 2. Declined approval keeps job paused.
	approvals := &schedule.Approvals{}
	withApproval := &Canvas{Schedule: st, ScheduleApprovals: approvals}
	res, declinedReq := runScheduleWithDecision(withApproval, approvals, resumeArgs, false)
	if !res.Failed || res.HasChanged(DomainSchedule) || declinedReq.Action != "resume" {
		t.Fatalf("expected declined resume to fail closed, res=%+v req=%+v", res, declinedReq)
	}
	assertJobPaused(t, st, job.ID, true)

	// 3. Approved resume activates the job.
	res, approvedReq := runScheduleWithDecision(withApproval, approvals, resumeArgs, true)
	if res.Failed || !res.HasChanged(DomainSchedule) || approvedReq.Action != "resume" {
		t.Fatalf("expected approved resume to succeed, res=%+v req=%+v", res, approvedReq)
	}
	assertJobPaused(t, st, job.ID, false)
}

func TestSchedulePauseDocumentDeadlineRequiresApproval(t *testing.T) {
	st := openTestScheduleStore(t)
	due := time.Now().Add(48 * time.Hour).UTC()
	docJob, err := st.UpsertDocumentDeadline(schedule.DocumentDeadline{
		SourceRef: "doc:inv-1",
		Title:     "Invoice due",
		DueAt:     due,
	})
	if err != nil {
		t.Fatal(err)
	}
	pauseArgs := fmt.Sprintf(`{"action":"pause","id":%q,"paused":true}`, docJob.ID)

	// Unconfigured approvals must fail closed on pausing a document deadline reminder.
	noApproval := &Canvas{Schedule: st}
	if res := noApproval.callSchedule(context.Background(), pauseArgs, nil); !res.Failed || res.HasChanged(DomainSchedule) {
		t.Fatalf("expected pausing document deadline without approvals to fail closed, got %+v", res)
	}
	assertJobPaused(t, st, docJob.ID, false)

	// Declined approval keeps deadline reminder active.
	approvals := &schedule.Approvals{}
	withApproval := &Canvas{Schedule: st, ScheduleApprovals: approvals}
	res, declinedReq := runScheduleWithDecision(withApproval, approvals, pauseArgs, false)
	if !res.Failed || res.HasChanged(DomainSchedule) || declinedReq.Action != "pause" {
		t.Fatalf("expected declined pause to fail closed, res=%+v req=%+v", res, declinedReq)
	}
	assertJobPaused(t, st, docJob.ID, false)

	// Approved pause pauses the deadline reminder.
	res, approvedReq := runScheduleWithDecision(withApproval, approvals, pauseArgs, true)
	if res.Failed || !res.HasChanged(DomainSchedule) || approvedReq.Action != "pause" {
		t.Fatalf("expected approved pause to succeed, res=%+v req=%+v", res, approvedReq)
	}
	assertJobPaused(t, st, docJob.ID, true)
}
