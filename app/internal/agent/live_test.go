// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
)

// TestLiveEngine runs the notes tools against a running engine. It is off unless TONA_APP_LIVE_ENGINE names the
// engine address (for example http://127.0.0.1:8662); TONA_API_KEY_FILE names the key file when the engine wants a
// key. It starts no engine and puts a few short requests on the one that runs, so run it when the GPU is free:
//
//	TONA_APP_LIVE_ENGINE=http://127.0.0.1:8662 scripts/go.sh -C app test -run TestLiveEngine -v ./internal/agent
//
// The model decides what to call, so the checks are about the result in the notes, not about the words.
func TestLiveEngine(t *testing.T) {
	addr := os.Getenv("TONA_APP_LIVE_ENGINE")
	if addr == "" {
		t.Skip("set TONA_APP_LIVE_ENGINE to run the notes tools against a running engine")
	}
	key := ""
	if f := os.Getenv("TONA_API_KEY_FILE"); f != "" {
		var err error
		if key, err = engine.ReadKeyFile(f); err != nil {
			t.Fatal(err)
		}
	}
	eng, err := engine.New(addr, key)
	if err != nil {
		t.Fatal(err)
	}
	base := t.TempDir()
	st, err := notes.Open(filepath.Join(base, "vault"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	hist, _ := OpenHistory(filepath.Join(base, "chat.json"))
	r := &Runner{Engine: eng, Notes: st, History: hist, Confirms: &Confirms{}, Wait: time.Second}
	for _, p := range [][3]string{
		{"", "Keller GmbH", "Mid-size wholesaler. Main pain: bank matching at month-end takes two people three days."},
		{"", "Brandt and Sons", "Small retailer. Main pain: invoice approval is slow."},
		{"", "Home", "Welcome."},
	} {
		if _, err := st.Create(p[0], p[1], p[2]); err != nil {
			t.Fatal(err)
		}
	}
	ask := func(page, text string) {
		t.Helper()
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
		defer cancel()
		var calls []string
		err := r.Run(ctx, page, text, func(event string, v any) {
			if m, ok := v.(map[string]any); ok && event == "tool" {
				calls = append(calls, m["summary"].(string))
			}
		})
		if err != nil {
			t.Fatalf("%q: %v", text, err)
		}
		t.Logf("%q: %s", text, strings.Join(calls, "; "))
	}
	ask("Home", "Create a page named Customers, move the two customer pages Keller GmbH and Brandt and Sons below it, and add a table to Customers with one row per customer and their main pain.")
	if pg, err := st.Page("Customers"); err != nil || !strings.Contains(pg.Text, "|") {
		t.Errorf("Customers: %+v %v", pg, err)
	}
	if _, err := st.Page("Customers/Keller GmbH"); err != nil {
		t.Errorf("Keller GmbH not moved: %v", err)
	}
	views := hist.Views()
	task := views[len(views)-1].Task
	if _, err := st.UndoTask(task); err != nil {
		t.Errorf("undo of the whole task: %v", err)
	}
	if _, err := st.Page("Keller GmbH"); err != nil {
		t.Errorf("after the undo the customer page is back at the top: %v", err)
	}
	ask("Keller GmbH", "Summarize this page in one sentence and append the summary to it under the heading Summary.")
	if pg, _ := st.Page("Keller GmbH"); !strings.Contains(pg.Text, "Summary") {
		t.Errorf("Keller GmbH: %q", pg.Text)
	}
}
