// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package canvas

import "testing"

func TestRecordCalcScopedPreservesLocalScope(t *testing.T) {
	s, err := Open(t.TempDir(), nil)
	if err != nil {
		t.Fatal(err)
	}
	chat := "0123456789abcdef0123456789abcdef"

	// Creating calculator with local=true marks Content.Local=true.
	w1, _, err := s.RecordCalcScoped(chat, Model, "100 + 25", "Private tax", true)
	if err != nil {
		t.Fatal(err)
	}
	if !w1.Content.Local {
		t.Fatalf("expected initial local calculator widget to have Content.Local=true, got %+v", w1.Content)
	}

	// Subsequent shared RecordCalc call MUST NOT strip Content.Local from the existing widget.
	w2, _, err := s.RecordCalc(chat, Model, "ans * 2", "Followup")
	if err != nil {
		t.Fatal(err)
	}
	if !w2.Content.Local {
		t.Fatalf("expected subsequent RecordCalc to preserve Content.Local=true, got %+v", w2.Content)
	}

	// Opening an empty shared calculator and then updating in a local turn upgrades Local to true.
	chat2 := "fedcba9876543210fedcba9876543210"
	w3, _, err := s.RecordCalc(chat2, Model, "", "")
	if err != nil || w3.Content.Local {
		t.Fatalf("expected shared empty calculator, got local=%v err=%v", w3.Content.Local, err)
	}
	w4, _, err := s.RecordCalcScoped(chat2, Model, "", "", true)
	if err != nil || !w4.Content.Local {
		t.Fatalf("expected empty RecordCalcScoped(local=true) to upgrade Content.Local, got local=%v err=%v", w4.Content.Local, err)
	}
}
