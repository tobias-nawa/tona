// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/canvas"
)

func TestCalculateToolPersistentSingleCalculator(t *testing.T) {
	st, err := canvas.Open(filepath.Join(t.TempDir(), "canvas"), func(string, string) bool { return false })
	if err != nil {
		t.Fatal(err)
	}
	chatID := strings.Repeat("12", 16)
	c := &Canvas{Store: st, Chat: chatID}

	// Description length stays within local-tool-design cap (<= 125 chars).
	tl := calculateTool()
	if len(tl.Function.Description) > 125 {
		t.Errorf("calculate description length %d exceeds 125 chars", len(tl.Function.Description))
	}

	// Calling calculate 3 times appends into 1 widget with 3 history entries and zero duplicates.
	calls := []struct {
		raw  string
		want string
	}{
		{`{"expression":"2450 + 19%","label":"Gross total"}`, "2915.5"},
		{`{"expression":"ans - 10%","label":"After discount"}`, "2623.95"},
		{`{"expression":"sqrt(144) * 3","label":"Units"}`, "36"},
	}
	var widgetID string
	for i, tc := range calls {
		res := c.Call("calculate", tc.raw)
		if res.Failed || !res.Changed {
			t.Fatalf("call %d failed: %+v", i, res)
		}
		var out calcToolOutput
		if err := json.Unmarshal([]byte(res.Text), &out); err != nil {
			t.Fatalf("call %d invalid JSON output %q: %v", i, res.Text, err)
		}
		if out.Result != tc.want {
			t.Errorf("call %d result = %q, want %q", i, out.Result, tc.want)
		}
		if widgetID == "" {
			widgetID = out.WidgetID
		} else if out.WidgetID != widgetID {
			t.Errorf("call %d spawned duplicate widget %s != %s", i, out.WidgetID, widgetID)
		}
	}

	widgets, err := st.List(chatID)
	if err != nil || len(widgets) != 1 {
		t.Fatalf("expected 1 calculator widget, got %d (%v)", len(widgets), err)
	}
	if len(widgets[0].Content.History) != 3 {
		t.Fatalf("expected 3 history entries, got %+v", widgets[0].Content.History)
	}
	if widgets[0].Content.History[0].Note != "Gross total" || widgets[0].Content.Result != "36" {
		t.Errorf("unexpected calculator content: %+v", widgets[0].Content)
	}
}

func TestCalculateToolEmptyOpenAndInlineOnly(t *testing.T) {
	st, err := canvas.Open(filepath.Join(t.TempDir(), "canvas"), func(string, string) bool { return false })
	if err != nil {
		t.Fatal(err)
	}
	chatID := strings.Repeat("34", 16)
	c := &Canvas{Store: st, Chat: chatID}

	// Inline-only calculation evaluates without creating a canvas widget.
	inline := c.Call("calculate", `{"expression":"0.1 + 0.2","show_in_canvas":false}`)
	if inline.Failed || inline.Changed {
		t.Fatalf("inline calculate: %+v", inline)
	}
	if !strings.Contains(inline.Text, `"result":"0.3"`) {
		t.Errorf("inline result = %s", inline.Text)
	}
	if widgets, _ := st.List(chatID); len(widgets) != 0 {
		t.Fatalf("show_in_canvas=false created widget: %+v", widgets)
	}

	// Empty expression opens one empty calculator widget.
	opened := c.Call("calculate", `{}`)
	if opened.Failed || !opened.Changed {
		t.Fatalf("empty open failed: %+v", opened)
	}
	widgets, _ := st.List(chatID)
	if len(widgets) != 1 || widgets[0].Type != canvas.Calculator || len(widgets[0].Content.History) != 0 {
		t.Fatalf("unexpected opened widget: %+v", widgets)
	}

	// Invalid expression returns a clean error and leaves canvas untouched.
	bad := c.Call("calculate", `{"expression":"10 / 0"}`)
	if !bad.Failed || bad.Changed {
		t.Fatalf("expected failure on division by zero: %+v", bad)
	}
}
