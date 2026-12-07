// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"strings"
	"testing"
)

func TestExactHashDuplicateKeepBothAndExisting(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	if _, err := st.UpdateSettings(Settings{AutoFileWhenSure: true}); err != nil {
		t.Fatal(err)
	}
	body := []byte("Invoice 2025\nFrom: Acme GmbH\nDate: 2025-05-01\nTotal: 99.00 EUR\n")
	d1, err := st.Ingest(ctx, "acme-mail.txt", body, nil)
	if err != nil {
		t.Fatal(err)
	}
	d2, err := st.Ingest(ctx, "scan-0001.txt", body, nil)
	if err != nil {
		t.Fatal(err)
	}
	if d2.DuplicateOf != d1.ID || d2.DuplicateKind != DuplicateExactHash || d2.State != StateNeedsYou {
		t.Fatalf("expected exact duplicate staying in inbox: %+v", d2)
	}
	if keptBoth, err := st.ResolveDuplicate(d2.ID, ResolveKeepBoth); err != nil || keptBoth.DuplicateOf != "" {
		t.Fatalf("keep_both failed: %+v err=%v", keptBoth, err)
	}
	d3, err := st.Ingest(ctx, "scan-0002.txt", body, nil)
	if err != nil {
		t.Fatal(err)
	}
	if resExist, err := st.ResolveDuplicate(d3.ID, ResolveKeepExisting); err != nil || resExist.ID != d1.ID {
		t.Fatalf("keep_existing failed: %+v err=%v", resExist, err)
	}
	if _, err := st.Get(d3.ID); err != ErrNotFound {
		t.Fatalf("expected d3 deleted after keep_existing, err=%v", err)
	}
}

func TestExactHashDuplicateKeepNew(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	body := []byte("Invoice 2025\nFrom: Beta GmbH\nDate: 2025-05-01\nTotal: 42.00 EUR\n")
	d1, err := st.Ingest(ctx, "beta-old.txt", body, nil)
	if err != nil {
		t.Fatal(err)
	}
	d2, err := st.Ingest(ctx, "beta-new.txt", body, nil)
	if err != nil {
		t.Fatal(err)
	}
	resNew, err := st.ResolveDuplicate(d2.ID, ResolveKeepNew)
	if err != nil || resNew.ID != d2.ID || resNew.DuplicateOf != "" {
		t.Fatalf("keep_new failed: %+v err=%v", resNew, err)
	}
	if _, err := st.Get(d1.ID); err != ErrNotFound {
		t.Fatalf("expected d1 deleted after keep_new, err=%v", err)
	}
}

func TestNearTextDuplicateScanVsEmailPDF(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	emailText := []byte("Allianz Versicherung AG\nPolicy Number POL-2025-8841\nDate: 2025-02-14\n" +
		"Annual household insurance renewal statement for glass breakage, storm, and water damage.\n" +
		"Total annual premium due by 2025-03-01 is 284.40 EUR to account DE89370400440532013000.\n")
	scanText := []byte("Allianz Versicherung AG\nPolicy Number: POL-2025-8841\nDate 2025-02-14\n" +
		"Annual household insurance renewal statement for glass breakage, storm, and water damage!\n" +
		"Total annual premium due by 2025-03-01 is 284.40 EUR to account DE89370400440532013000.\nPage 1 of 1\n")
	unrelated := []byte("Allianz Versicherung AG\nTravel insurance cancellation confirmation for winter holiday trip.\n" +
		"Refund of 42.00 EUR processed on 2025-06-12.\n")

	d1, err := st.Ingest(ctx, "allianz-email.txt", emailText, nil)
	if err != nil {
		t.Fatal(err)
	}
	d2, err := st.Ingest(ctx, "allianz-scan.txt", scanText, nil)
	if err != nil {
		t.Fatal(err)
	}
	if d2.DuplicateOf != d1.ID || d2.DuplicateKind != DuplicateNearText || d2.DuplicateScore < nearDupJaccardNormal {
		t.Fatalf("expected near_text duplicate match: %+v", d2)
	}
	d3, err := st.Ingest(ctx, "allianz-travel.txt", unrelated, nil)
	if err != nil {
		t.Fatal(err)
	}
	if d3.DuplicateOf != "" {
		t.Fatalf("unrelated document falsely flagged as duplicate: %+v", d3)
	}
}

func TestLearnedRulesFromUserCorrections(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()

	d1, err := st.Ingest(ctx, "notice-1.txt", []byte("Monthly Statement\nFrom: Stadtwerke\nDate: 2025-01-10\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	wantType := "Invoice"
	wantSender := "Stadtwerke Energy"
	_, err = st.UpdateFields(d1.ID, FieldPatch{
		DocType: &wantType,
		Sender:  &wantSender,
		Tags:    []string{"electricity", "home"},
		HasTags: true,
	}, "user")
	if err != nil {
		t.Fatal(err)
	}
	rules, err := st.Rules()
	if err != nil || len(rules) != 1 || !strings.Contains(rules[0].Summary, "Stadtwerke") {
		t.Fatalf("expected 1 learned rule, got %+v err=%v", rules, err)
	}

	// Next upload mentioning Stadtwerke receives the learned type, normalized sender, and tags automatically.
	d2, err := st.Ingest(ctx, "notice-2.txt", []byte("Monthly Statement\nFrom: Stadtwerke\nDate: 2025-02-10\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if d2.DocType != "Invoice" || d2.Sender != "Stadtwerke Energy" || !strings.Contains(strings.Join(d2.Tags, ","), "electricity") {
		t.Fatalf("learned rule did not apply to second ingest: %+v", d2)
	}
	rulesAfter, _ := st.Rules()
	if rulesAfter[0].HitCount != 1 {
		t.Fatalf("expected rule hit_count=1, got %d", rulesAfter[0].HitCount)
	}
	if err := st.DeleteRule(rules[0].ID); err != nil {
		t.Fatal(err)
	}
	if empty, _ := st.Rules(); len(empty) != 0 {
		t.Fatalf("expected 0 rules after delete, got %d", len(empty))
	}
}
