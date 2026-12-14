// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

var reNextOffset = regexp.MustCompile(`offset=(\d+)\) for more\]$`)

func buildMultiPageManualText() string {
	var manual strings.Builder
	for page := 1; page <= 9; page++ {
		fmt.Fprintf(&manual, "## Seite %d\n", page)
		for line := 1; line <= 25; line++ {
			fmt.Fprintf(&manual, "Helios-9 Betriebshinweis %d.%d: Temperatur pruefen und Lueftung ueberwachen.\n", page, line)
		}
	}
	manual.WriteString("## Seite 10 - Anhang A\nWartungscode: HELIOS-9-ANHANG-A-9942\n")
	return manual.String()
}

func readAllSourcePages(t *testing.T, c *Canvas, srcID string) (string, int) {
	t.Helper()
	var assembled strings.Builder
	offset := 0
	for calls := 1; calls <= 10; calls++ {
		res := c.readSourcePaginated(fmt.Sprintf(`{"id":%q,"offset":%d}`, srcID, offset))
		if res.Failed {
			t.Fatalf("call %d (offset=%d) failed: %+v", calls, offset, res)
		}
		if len(res.Text) >= maxResult || !utf8.ValidString(res.Text) {
			t.Fatalf("call %d invalid chunk: len=%d valid=%v", calls, len(res.Text), utf8.ValidString(res.Text))
		}
		body := stripPaginationFooter(res.Text)
		assembled.WriteString(body)
		m := reNextOffset.FindStringSubmatch(res.Text)
		if m == nil {
			return assembled.String(), calls
		}
		nextOff, err := strconv.Atoi(m[1])
		if err != nil || nextOff <= offset {
			t.Fatalf("invalid next offset %q from %d", m[1], offset)
		}
		offset = nextOff
	}
	t.Fatal("pagination did not terminate after 10 calls")
	return "", 0
}

func stripPaginationFooter(text string) string {
	if idx := strings.LastIndex(text, "\n\n[showing chars "); idx >= 0 {
		return text[:idx]
	}
	return text
}

func TestReadSourcePaginatedMultiPageManualAndScopeIsolation(t *testing.T) {
	srcStore, err := sources.Open(filepath.Join(t.TempDir(), "sources"))
	if err != nil {
		t.Fatal(err)
	}
	fullText := buildMultiPageManualText()
	src, err := srcStore.Add("helios-9-handbuch.txt", sources.Uploaded, "Uploaded", strings.NewReader(fullText))
	if err != nil {
		t.Fatal(err)
	}
	chatA := strings.Repeat("aa", 16)
	chatB := strings.Repeat("bb", 16)
	if _, err := srcStore.SetScope(src.ID, sources.ScopeLocal, chatA); err != nil {
		t.Fatal(err)
	}

	got, calls := readAllSourcePages(t, &Canvas{Sources: srcStore, Chat: chatA}, src.ID)
	if calls < 2 {
		t.Fatalf("expected multi-call pagination for %d-char manual, got %d call(s)", len([]rune(fullText)), calls)
	}
	if got != fullText {
		t.Fatalf("reconstructed manual length=%d != original length=%d", len(got), len(fullText))
	}
	if !strings.Contains(got, "HELIOS-9-ANHANG-A-9942") {
		t.Fatal("page 10 Anhang A was lost during pagination")
	}

	// Scope isolation: chat B must not read chat A's local source at any offset.
	cB := &Canvas{Sources: srcStore, Chat: chatB}
	if blocked := cB.readSourcePaginated(fmt.Sprintf(`{"id":%q,"offset":0}`, src.ID)); !blocked.Failed {
		t.Fatalf("chat B must not read chat A local source: %+v", blocked)
	}
}

func newPaginatedReadEngine(t *testing.T, srcID string, toolResults *[]string) *httptest.Server {
	t.Helper()
	step := 0
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		for _, m := range body.Messages {
			if m.Role == "tool" {
				*toolResults = append(*toolResults, m.Content)
			}
		}
		w.Header().Set("Content-Type", "text/event-stream")
		switch step {
		case 0:
			step++
			_, _ = w.Write([]byte(callStream([2]string{"read_source", fmt.Sprintf(`{"id":%q}`, srcID)})))
		case 1:
			step++
			last := (*toolResults)[len(*toolResults)-1]
			m := reNextOffset.FindStringSubmatch(last)
			if m == nil {
				t.Errorf("step 1 expected pagination hint, got tail: %q", last[max(0, len(last)-120):])
				_, _ = w.Write([]byte(textStream("Missing offset")))
				return
			}
			_, _ = w.Write([]byte(callStream([2]string{"read_source", fmt.Sprintf(`{"id":%q,"offset":%s}`, srcID, m[1])})))
		default:
			_, _ = w.Write([]byte(textStream("Der Notfall-Reset-Code in Anhang A ist 7741.")))
		}
	}))
}

func TestChatRunnerReadSourceOffsetEndToEndAndBudget(t *testing.T) {
	full := &Canvas{
		Documents: &documents.Store{}, Web: &websearch.Service{},
		Schedule: &schedule.Store{}, Notes: &notes.Store{}, Sources: &sources.Store{},
	}
	upgraded := full.Tools()
	checkProfileSchemaInvariants(t, "chat-paginated", upgraded)
	raw, err := json.Marshal(upgraded)
	if err != nil {
		t.Fatal(err)
	}
	if len(raw) > 14500 || !strings.Contains(string(raw), `"offset":{"type":"integer"`) {
		t.Fatalf("upgraded chat tools schema invalid or over 14500 budget: bytes=%d", len(raw))
	}

	dir := t.TempDir()
	srcStore, err := sources.Open(filepath.Join(dir, "sources"))
	if err != nil {
		t.Fatal(err)
	}
	cvsStore, err := canvas.Open(filepath.Join(dir, "canvas"), func(string, string) bool { return false })
	if err != nil {
		t.Fatal(err)
	}
	longBody := strings.Repeat("Kapitel 1-9 Inhalt fuer Helios-9.\n", 450) + "Anhang A: Notfall-Reset-Code 7741\n"
	src, err := srcStore.Add("helios-manual.txt", sources.Uploaded, "Uploaded", strings.NewReader(longBody))
	if err != nil {
		t.Fatal(err)
	}

	var toolResults []string
	srv := newPaginatedReadEngine(t, src.ID, &toolResults)
	defer srv.Close()

	cli, err := engine.New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	runner := &ChatRunner{Engine: cli, Canvas: cvsStore, Sources: srcStore}
	ans, err := runner.Run(context.Background(), strings.Repeat("cc", 16), []engine.Message{{Role: "user", Content: "Was steht in Anhang A?"}}, func(string, any) {})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(ans.Content, "7741") {
		t.Fatalf("unexpected final answer: %+v", ans)
	}
	if len(toolResults) < 2 || !strings.Contains(toolResults[len(toolResults)-1], "Notfall-Reset-Code 7741") {
		t.Fatalf("second read_source call did not deliver Anhang A: %v", toolResults)
	}
}

func setupAttachScopeTest(t *testing.T, chatA string) (*notes.Store, *sources.Store, notes.Page, sources.Source, sources.Source) {
	t.Helper()
	dir := t.TempDir()
	noteStore, err := notes.Open(filepath.Join(dir, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = noteStore.Close() })
	srcStore, err := sources.Open(filepath.Join(dir, "sources"))
	if err != nil {
		t.Fatal(err)
	}
	pg, err := noteStore.Create("", "SharedRoadmap", "# Shared Roadmap\n\nPublic project milestones.\n")
	if err != nil {
		t.Fatal(err)
	}
	localSrc, err := srcStore.Add("private-brief.txt", sources.Uploaded, "Uploaded", strings.NewReader("Secret draft"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := srcStore.SetScope(localSrc.ID, sources.ScopeLocal, chatA); err != nil {
		t.Fatal(err)
	}
	sharedSrc, err := srcStore.Add("public-spec.txt", sources.Uploaded, "Uploaded", strings.NewReader("Public spec"))
	if err != nil {
		t.Fatal(err)
	}
	return noteStore, srcStore, pg, localSrc, sharedSrc
}

func TestAttachSourceToPageBlocksChatLocalSourceOnSharedNote(t *testing.T) {
	chatA := strings.Repeat("aa", 16)
	noteStore, srcStore, pg, localSrc, sharedSrc := setupAttachScopeTest(t, chatA)
	origBody := pg.Text
	c := &Canvas{Notes: noteStore, Sources: srcStore, Chat: chatA}

	// Attaching a chat-local source onto a shared note must fail cleanly without touching the note or recording use.
	blocked := c.attachSourceToPage(context.Background(), fmt.Sprintf(`{"path":%q,"source_id":%q}`, pg.Path, localSrc.ID))
	if !blocked.Failed || !strings.Contains(blocked.Text, "local to another scope") {
		t.Fatalf("expected chat-local source attach onto shared note to fail, got %+v", blocked)
	}
	afterBlocked, err := noteStore.Page(pg.Path)
	if err != nil || afterBlocked.Text != origBody {
		t.Fatalf("shared note modified after blocked attach: err=%v text=%q", err, afterBlocked.Text)
	}
	if gotLocal, err := srcStore.Get(localSrc.ID); err != nil || len(gotLocal.UsedIn) != 0 {
		t.Fatalf("RecordUse must not be called on blocked attach: err=%v uses=%+v", err, gotLocal.UsedIn)
	}

	// Attaching a shared source onto a shared note must still succeed.
	if okRes := c.attachSourceToPage(context.Background(), fmt.Sprintf(`{"path":%q,"source_id":%q}`, pg.Path, sharedSrc.ID)); okRes.Failed {
		t.Fatalf("expected shared source attach onto shared note to succeed, got %+v", okRes)
	}
	if afterOK, err := noteStore.Page(pg.Path); err != nil || !strings.Contains(afterOK.Text, sharedSrc.ID) {
		t.Fatalf("shared note missing attached shared source link: err=%v text=%q", err, afterOK.Text)
	}
	if gotShared, err := srcStore.Get(sharedSrc.ID); err != nil || len(gotShared.UsedIn) != 1 || gotShared.UsedIn[0].Ref != pg.Path {
		t.Fatalf("expected RecordUse for shared source attach: err=%v uses=%+v", err, gotShared.UsedIn)
	}
}
