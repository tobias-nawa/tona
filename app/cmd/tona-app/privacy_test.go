// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"context"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

type privacyGuardFixture struct {
	st       appStores
	guard    *websearch.PrivacyGuard
	chatA    chats.Chat
	chatB    chats.Chat
	localDoc documents.Document
	localSrc sources.Source
}

func mustOK(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func setupPrivacyGuardFixture(t *testing.T) privacyGuardFixture {
	t.Helper()
	dataDir := t.TempDir()
	st, err := openStores(dataDir)
	mustOK(t, err)
	t.Cleanup(st.close)

	eng, err := engine.New("http://127.0.0.1:8662", "")
	mustOK(t, err)
	_, syncer, cleanup, err := openIndex(dataDir, eng, st)
	mustOK(t, err)
	t.Cleanup(cleanup)

	chatA, err := st.chats.Create("Active Chat A")
	mustOK(t, err)
	chatB, err := st.chats.Create("Other Chat B")
	mustOK(t, err)
	_, err = st.chats.Append(chatA.ID, chats.Message{
		Role:    "user",
		Content: "Private bank wire code WIRE-88412 for Dr. Richter.",
		Scope:   chats.ScopeLocal,
	})
	mustOK(t, err)

	seedLocalNotesForPrivacy(t, st.notes)
	otherDoc := seedLocalDocsForPrivacy(t, st.docs, chatB.ID)
	otherSrc := seedLocalSourcesForPrivacy(t, st.sources, chatB.ID)

	svc, err := openWebSearch(dataDir, st, syncer)
	mustOK(t, err)
	return privacyGuardFixture{
		st: st, guard: svc.Guard, chatA: chatA, chatB: chatB,
		localDoc: otherDoc, localSrc: otherSrc,
	}
}

func seedLocalNotesForPrivacy(t *testing.T, ns *notes.Store) {
	t.Helper()
	_, err := ns.Create("", "SecretHealthDiary", "Biopsy code BIO-77319 scheduled.")
	mustOK(t, err)
	_, err = ns.SetScope("SecretHealthDiary", notes.ScopeLocal)
	mustOK(t, err)
	_, err = ns.Create("", "FrontmatterVault", "---\nscope: local\n---\nVault PIN token VLT-55104.\n")
	mustOK(t, err)
}

func seedLocalDocsForPrivacy(t *testing.T, ds *documents.Store, chatBID string) documents.Document {
	t.Helper()
	unownedDoc, err := ds.Ingest(context.Background(), "SalarySlipConfidential.txt",
		[]byte("Payroll reference PAY-90123 for executive bonus.\n"), nil)
	mustOK(t, err)
	_, err = ds.SetScope(unownedDoc.ID, documents.ScopeLocal, "")
	mustOK(t, err)
	otherDoc, err := ds.Ingest(context.Background(), "OtherChatContract.txt",
		[]byte("Cross-chat NDA identifier NDA-66421.\n"), nil)
	mustOK(t, err)
	_, err = ds.SetScope(otherDoc.ID, documents.ScopeLocal, chatBID)
	mustOK(t, err)
	return otherDoc
}

func seedLocalSourcesForPrivacy(t *testing.T, ss *sources.Store, chatBID string) sources.Source {
	t.Helper()
	unownedSrc := mustAddSource(t, ss, "PassportScanPrivate.txt",
		"Passport number PSP-33218 issued in Berlin.\n")
	_, err := ss.SetScope(unownedSrc.ID, sources.ScopeLocal, "")
	mustOK(t, err)
	otherSrc := mustAddSource(t, ss, "OtherChatUpload.txt",
		"Private source key SRC-44109 for chat B.\n")
	_, err = ss.SetScope(otherSrc.ID, sources.ScopeLocal, chatBID)
	mustOK(t, err)
	return otherSrc
}

type redactedPrivacyCase struct {
	name         string
	chatID       string
	query        string
	wantTitle    string
	forbidSubstr string
}

func assertRedactedPrivacyCase(t *testing.T, guard *websearch.PrivacyGuard, tc redactedPrivacyCase) {
	t.Helper()
	res := guard.CheckQueriesForChat(tc.chatID, []string{tc.query})
	if !res.Triggered {
		t.Errorf("%s: expected PrivacyGuard to trigger for %q, got %+v", tc.name, tc.query, res)
		return
	}
	if len(res.Matches) == 0 || res.Matches[0].Title != tc.wantTitle {
		t.Errorf("%s: got matches=%+v, want first title %q", tc.name, res.Matches, tc.wantTitle)
	}
	if strings.Contains(res.Reason, tc.forbidSubstr) {
		t.Errorf("%s: leaked private title/content %q in reason %q", tc.name, tc.forbidSubstr, res.Reason)
	}
	for _, m := range res.Matches {
		if strings.Contains(m.Title, tc.forbidSubstr) {
			t.Errorf("%s: leaked private title %q in match %+v", tc.name, tc.forbidSubstr, m)
		}
	}
}

func TestPrivacyGuardProtectsAllLocalItemsWithRedactedCrossScopeTitles(t *testing.T) {
	f := setupPrivacyGuardFixture(t)
	cases := []redactedPrivacyCase{
		{"sidecar local note", f.chatA.ID, "lookup BIO-77319 status", "local note", "SecretHealthDiary"},
		{"frontmatter local note", f.chatA.ID, "check VLT-55104 details", "local note", "FrontmatterVault"},
		{"unowned local document", f.chatA.ID, "verify PAY-90123 payroll", "local document", "SalarySlipConfidential"},
		{"other-chat local document", f.chatA.ID, "review NDA-66421 clause", "local document", "OtherChatContract"},
		{"unowned local source", f.chatA.ID, "search PSP-33218 renewal", "local source", "PassportScanPrivate"},
		{"other-chat local source", f.chatA.ID, "check SRC-44109 token", "local source", "OtherChatUpload"},
		{"active-chat local message", f.chatA.ID, "wire transfer WIRE-88412", "local chat message", "Dr. Richter"},
		{"empty chatID local note", "", "lookup BIO-77319 status", "local note", "SecretHealthDiary"},
		{"empty chatID unowned doc", "", "verify PAY-90123 payroll", "local document", "SalarySlipConfidential"},
		{"empty chatID unowned source", "", "search PSP-33218 renewal", "local source", "PassportScanPrivate"},
	}
	for _, tc := range cases {
		assertRedactedPrivacyCase(t, f.guard, tc)
	}

	// Owner chat B sees its own local doc/source real title, while chat A got redacted labels above.
	ownedDocRes := f.guard.CheckQueriesForChat(f.chatB.ID, []string{"review NDA-66421 clause"})
	if !ownedDocRes.Triggered || len(ownedDocRes.Matches) == 0 || ownedDocRes.Matches[0].Title != f.localDoc.Title {
		t.Errorf("owner chat should see own local doc title %q, got %+v", f.localDoc.Title, ownedDocRes)
	}
	ownedSrcRes := f.guard.CheckQueriesForChat(f.chatB.ID, []string{"check SRC-44109 token"})
	if !ownedSrcRes.Triggered || len(ownedSrcRes.Matches) == 0 || ownedSrcRes.Matches[0].Title != f.localSrc.Name {
		t.Errorf("owner chat should see own local source name %q, got %+v", f.localSrc.Name, ownedSrcRes)
	}

	// Generic redacted labels must never cause false positives on unrelated web searches.
	for _, safeQuery := range []string{
		"local note taking apps comparison",
		"local document management system",
		"local source build tutorial",
		"local chat message protocol",
	} {
		if res := f.guard.CheckQueriesForChat(f.chatA.ID, []string{safeQuery}); res.Triggered {
			t.Errorf("false positive on %q: %+v", safeQuery, res)
		}
	}
}
