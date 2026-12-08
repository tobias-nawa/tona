// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package canvas

import (
	"fmt"
	"strings"
	"testing"
)

func TestEvalCalcArithmeticAndPrecedence(t *testing.T) {
	cases := []struct {
		expr string
		want string
	}{
		{"1 + 2 * 3", "7"},
		{"(1 + 2) * 3", "9"},
		{"10 - 3 - 2", "5"},
		{"20 / 4 / 2", "2.5"},
		{"-5 + 12", "7"},
		{"+5 * -2", "-10"},
		{"2 ^ 3 ^ 2", "512"},
		{"-2 ^ 2", "-4"},
		{"(-2) ^ 2", "4"},
		{"2 ^ -3", "0.125"},
		{"0.1 + 0.2", "0.3"},
		{"0.3 - 0.1 - 0.2", "0"},
		{"-0", "0"},
		{"10 × 4 ÷ 2 − 5", "15"},
	}
	for _, tc := range cases {
		_, got, err := EvalCalc(tc.expr, nil)
		if err != nil {
			t.Errorf("EvalCalc(%q) unexpected error: %v", tc.expr, err)
			continue
		}
		if got != tc.want {
			t.Errorf("EvalCalc(%q) = %q, want %q", tc.expr, got, tc.want)
		}
	}
}

func TestEvalCalcPercentages(t *testing.T) {
	cases := []struct {
		expr string
		want string
	}{
		{"2450 + 19%", "2915.5"},
		{"2450 - 10%", "2205"},
		{"19% * 2450", "465.5"},
		{"19% of 2450", "465.5"},
		{"19% OF 2450", "465.5"},
		{"50%", "0.5"},
		{"(100 + 20) + 10%", "132"},
		{"100 + 10% + 10%", "121"},
		{"2450 * 19%", "465.5"},
		{"2450 / 50%", "4900"},
	}
	for _, tc := range cases {
		_, got, err := EvalCalc(tc.expr, nil)
		if err != nil {
			t.Errorf("EvalCalc(%q) unexpected error: %v", tc.expr, err)
			continue
		}
		if got != tc.want {
			t.Errorf("EvalCalc(%q) = %q, want %q", tc.expr, got, tc.want)
		}
	}
}

func TestEvalCalcLocaleNumbersAndFunctions(t *testing.T) {
	prev := 2915.5
	cases := []struct {
		expr string
		prev *float64
		want string
	}{
		{"2450,50 * 1,19", nil, "2916.095"},
		{"2.450,50 * 1,19", nil, "2916.095"},
		{"2,450.50 * 1.19", nil, "2916.095"},
		{"2450.50 * 1.19", nil, "2916.095"},
		{"1.234.567 + 1", nil, "1234568"},
		{"1,234,567 + 1", nil, "1234568"},
		{"sqrt(144) * 3", nil, "36"},
		{"sqrt(2,25)", nil, "1.5"},
		{"abs(-42,5)", nil, "42.5"},
		{"round(3,5)", nil, "4"},
		{"round(3.14159, 2)", nil, "3.14"},
		{"round(3,14159; 2)", nil, "3.14"},
		{"floor(3.9) + ceil(3.1)", nil, "7"},
		{"min(3, 5)", nil, "3"},
		{"min(3,5)", nil, "3"},
		{"min(3,5; 4,2)", nil, "3.5"},
		{"max(10, 25, 7)", nil, "25"},
		{"pow(2, 10)", nil, "1024"},
		{"log(1000)", nil, "3"},
		{"ln(e)", nil, "1"},
		{"round(sin(pi / 2), 6)", nil, "1"},
		{"round(cos(0), 6)", nil, "1"},
		{"round(tan(0), 6)", nil, "0"},
		{"ANS / 2", &prev, "1457.75"},
		{"ans + 84.5", &prev, "3000"},
	}
	for _, tc := range cases {
		_, got, err := EvalCalc(tc.expr, tc.prev)
		if err != nil {
			t.Errorf("EvalCalc(%q) unexpected error: %v", tc.expr, err)
			continue
		}
		if got != tc.want {
			t.Errorf("EvalCalc(%q) = %q, want %q", tc.expr, got, tc.want)
		}
	}
}

func TestEvalCalcErrorsAndBounds(t *testing.T) {
	deep := strings.Repeat("(", MaxCalcDepth+1) + "1" + strings.Repeat(")", MaxCalcDepth+1)
	tooLong := strings.Repeat("1+", MaxCalcExpression/2+2) + "1"
	bad := []string{
		"",
		"   ",
		"1 / 0",
		"sqrt(-1)",
		"log(0)",
		"ln(-5)",
		"ans + 1",
		"1e308 * 10",
		"1.2.3",
		"1.2,3.4",
		"(1 + 2",
		"1 + 2)",
		"unknown(5)",
		"pow(2)",
		"min()",
		deep,
		tooLong,
	}
	for _, expr := range bad {
		if _, got, err := EvalCalc(expr, nil); err == nil {
			t.Errorf("EvalCalc(%q) = %q, want error", expr, got)
		}
	}
}

func TestRecordCalcSingleWidgetAndAns(t *testing.T) {
	s, _ := open(t)

	// Opening an empty calculator creates one widget; opening again reuses it.
	w0, _, err := s.RecordCalc(chat, Model, "", "")
	if err != nil || w0.Type != Calculator || w0.Title != "Calculator" || len(w0.Content.History) != 0 {
		t.Fatalf("empty open: %+v (%v)", w0, err)
	}
	w0Again, _, err := s.RecordCalc(chat, Model, "   ", "")
	if err != nil || w0Again.ID != w0.ID {
		t.Fatalf("second empty open created duplicate: %s vs %s (%v)", w0Again.ID, w0.ID, err)
	}

	// Appending calculations updates the same single widget and supports ans.
	w1, e1, err := s.RecordCalc(chat, Model, "2450 + 19%", "Gross invoice")
	if err != nil || w1.ID != w0.ID || e1.Result != "2915.5" {
		t.Fatalf("first calc: %+v %+v (%v)", w1, e1, err)
	}
	w2, e2, err := s.RecordCalc(chat, You, "ans / 12", "Monthly")
	if err != nil || w2.ID != w0.ID || len(w2.Content.History) != 2 {
		t.Fatalf("second calc: %+v %+v (%v)", w2, e2, err)
	}
	if !strings.HasPrefix(e2.Result, "242.95833") {
		t.Errorf("ans / 12 = %q", e2.Result)
	}
}

func TestRecordCalcHistoryCap(t *testing.T) {
	s, _ := open(t)
	for i := 0; i < MaxCalcHistory+5; i++ {
		if _, _, err := s.RecordCalc(chat, You, fmt.Sprintf("%d + 1", i), ""); err != nil {
			t.Fatalf("loop calc %d: %v", i, err)
		}
	}
	widgets, err := s.List(chat)
	if err != nil || len(widgets) != 1 {
		t.Fatalf("expected exactly 1 calculator widget, got %d (%v)", len(widgets), err)
	}
	hist := widgets[0].Content.History
	if len(hist) != MaxCalcHistory {
		t.Fatalf("history len = %d, want %d", len(hist), MaxCalcHistory)
	}
	if hist[len(hist)-1].Expression != fmt.Sprintf("%d + 1", MaxCalcHistory+4) {
		t.Errorf("newest history entry = %+v", hist[len(hist)-1])
	}
}
