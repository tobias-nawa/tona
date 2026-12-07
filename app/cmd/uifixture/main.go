// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Command uifixture is tona-app with everything around it made up, for the browser tests (app/uitest): the real server
// and the embedded UI, a data folder with a few chats and pages, a fake engine whose state a test switches over a
// second port, and a fake `tona` program that makes the engine start. It is no part of a release.
//
//	uifixture -port 18701 -control-port 18702 -engine-port 18703
//
// It prints "ready <sign-in link>" when it listens. POST /engine?state=down|loading|up on the control port switches
// the fake engine. Nothing reaches the network, port 8662 is refused.
package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/enginectl"
	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/modelctl"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/server"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/web"
)

// token has the form of a real one and no entropy: the fixture serves nothing worth guarding.
var token = strings.Repeat("ab", 32)

const answer = "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n" +
	"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"The question is short.\"}}]}\n\n" +
	"data: {\"choices\":[{\"delta\":{\"content\":\"The quokka lives on islands off Western Australia.\"}}]}\n\n" +
	"data: [DONE]\n\n"

// fakeEngine listens on its port only while its state is not "down".
type fakeEngine struct {
	addr        string
	activeFile  string
	mu          sync.Mutex
	state       string
	lastChartID string
	srv         *http.Server
}

func (e *fakeEngine) set(state string) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.srv != nil {
		_ = e.srv.Close()
		e.srv = nil
	}
	e.state = state
	if state == "down" {
		return nil
	}
	ln, err := net.Listen("tcp4", e.addr)
	if err != nil {
		return err
	}
	e.srv = &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if state == "loading" {
			http.Error(w, `{"status":"loading"}`, http.StatusServiceUnavailable)
		} else if e.handleRoute(w, r, state) {
			return
		} else if state == "slow" {
			streamSlow(w, r)
		} else if state == "overflow" || state == "overflow-hard" {
			streamOverflow(w, r, state == "overflow-hard")
		} else if e.handleChartChat(w, r) {
			return
		} else if handleWebChat(w, r) {
			return
		} else {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte(answer))
		}
	})}
	go func() { _ = e.srv.Serve(ln) }()
	return nil
}

func waitCtx(ctx context.Context, d time.Duration) bool {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-t.C:
		return true
	}
}

func streamSlow(w http.ResponseWriter, r *http.Request) {
	raw, _ := io.ReadAll(io.LimitReader(r.Body, 64<<10))
	body := string(raw)
	reply := "on islands off Western Australia."
	if strings.Contains(body, "Urgent now") {
		reply = "immediately after Send now."
	} else if strings.Contains(body, "Queued follow-up") {
		reply = "from the queued follow-up turn."
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.WriteHeader(http.StatusOK)
	rc := http.NewResponseController(w)
	_ = rc.Flush()
	if !waitCtx(r.Context(), 450*time.Millisecond) {
		return
	}
	_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Answer \"}}]}\n\n"))
	_ = rc.Flush()
	tailWait := 700 * time.Millisecond
	if strings.Contains(body, "Another slow prompt") {
		tailWait = 5 * time.Second // aborted by Send now; avoids CI timing flake
	} else if strings.Contains(body, "First slow question") {
		tailWait = 1200 * time.Millisecond
	}
	if !waitCtx(r.Context(), tailWait) {
		return
	}
	_, _ = fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%q}}]}\n\ndata: [DONE]\n\n", reply)
	_ = rc.Flush()
}

func streamOverflow(w http.ResponseWriter, r *http.Request, alwaysOverflow bool) {
	raw, _ := io.ReadAll(io.LimitReader(r.Body, 128<<10))
	body := string(raw)
	if strings.Contains(body, "Summarize this conversation concisely") {
		if !alwaysOverflow && !waitCtx(r.Context(), 450*time.Millisecond) {
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"- Discussed Rust borrow lifetimes.\\n- Solution: move the owned value into a longer scope.\"}}]}\n\ndata: [DONE]\n\n"))
		return
	}
	if alwaysOverflow || !strings.Contains(body, "Summary of earlier conversation:") {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"This model's maximum context length is 4096 tokens. However, your messages resulted in 5120 tokens."}}`))
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Conversation continued cleanly after summary.\"}}]}\n\ndata: [DONE]\n\n"))
}

func main() {
	port := flag.String("port", "", "port of the app")
	ctlPort := flag.String("control-port", "", "port that switches the fake engine")
	enginePort := flag.String("engine-port", "", "port of the fake engine")
	flag.Parse()
	for _, p := range []string{*port, *ctlPort, *enginePort} {
		if p == "" || p == "8662" || p == "8667" {
			log.Fatal("uifixture: give -port, -control-port and -engine-port, none of them 8662 or 8667")
		}
	}
	dir, err := os.MkdirTemp("", "tona-uifixture-")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)
	if err := run(dir, *port, *ctlPort, *enginePort); err != nil {
		log.Fatal(err)
	}
}

func run(dir, port, ctlPort, enginePort string) error {
	eng := &fakeEngine{addr: "127.0.0.1:" + enginePort, activeFile: filepath.Join(dir, "active-model")}
	if err := eng.set("up"); err != nil {
		return err
	}
	store, pages, docs, err := seed(dir)
	if err != nil {
		return err
	}
	defer pages.Close()
	defer docs.Close()
	client, err := engine.New("http://"+eng.addr, "")
	if err != nil {
		return err
	}
	ix, err := index.Open(filepath.Join(dir, "index.db"))
	if err != nil {
		return err
	}
	defer ix.Close()
	docs.Index = ix
	syncer := index.NewSyncer(ix, pages, store)
	syncer.SetDocuments(docIndexSource{docs})
	ctx, stop := context.WithCancel(context.Background())
	defer stop()
	go syncer.Run(ctx, time.Hour)
	hist, err := agent.OpenHistory(filepath.Join(dir, "notes-chat.json"))
	if err != nil {
		return err
	}
	ctl, models, stateFile, err := fakeTona(dir, ctlPort)
	if err != nil {
		return err
	}
	defer ctl.Close()
	defer models.Close()
	sched, err := seedSchedule(dir)
	if err != nil {
		return err
	}
	defer sched.Close()
	clk := schedule.NewClock(sched, nil)
	_, _ = clk.CatchUp(ctx)
	files, err := seedSources(dir)
	if err != nil {
		return err
	}
	sheets, err := seedCanvas(dir, store, files)
	if err != nil {
		return err
	}
	if err := seedChartData(files, sheets, store); err != nil {
		return err
	}
	webSvc, err := newFixtureWebSearch(dir, files, store, syncer)
	if err != nil {
		return err
	}
	chatAgent := &agent.ChatRunner{Engine: client, Canvas: sheets, Sources: files, Web: webSvc}
	runner := &agent.Runner{Engine: client, Notes: pages, Find: syncer.FindNotes, History: hist, Confirms: &agent.Confirms{}}
	app := server.NewHTTPServer(server.New(server.Config{Port: port, Token: token, Engine: client, Chats: store, Notes: pages,
		Sources: files, Canvas: sheets, Documents: docs, ChatAgent: chatAgent, WebSearch: webSvc, Schedule: sched, Clock: clk, Search: syncer, Control: ctl, Models: models, Agent: runner, Web: web.Files}))
	app.Addr = "127.0.0.1:" + port
	control := controlServer(ctlPort, stateFile, eng)
	go func() { log.Println(control.ListenAndServe()) }()
	go func() { log.Println(app.ListenAndServe()) }()
	fmt.Printf("ready http://127.0.0.1:%s/#token=%s\n", port, token)
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, os.Interrupt)
	<-sig
	return nil
}

func controlServer(ctlPort, stateFile string, eng *fakeEngine) *http.Server {
	return &http.Server{Addr: "127.0.0.1:" + ctlPort, Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/models" {
			if err := os.WriteFile(stateFile, []byte(r.URL.Query().Get("state")), 0o600); err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
			}
			return
		}
		if err := eng.set(r.URL.Query().Get("state")); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
		}
	})}
}

// fakeTona writes a program that simulates `tona start/stop`, `tona models`, and `tona use` for browser tests.
func fakeTona(dir, ctlPort string) (*enginectl.Controller, *modelctl.Controller, string, error) {
	stateFile := filepath.Join(dir, "model-state")
	if err := os.WriteFile(stateFile, []byte("installed"), 0o600); err != nil {
		return nil, nil, "", err
	}
	activeFile := filepath.Join(dir, "active-model")
	if err := os.WriteFile(activeFile, []byte("ornith-35b"), 0o600); err != nil {
		return nil, nil, "", err
	}
	set := "curl -s -m 5 -X POST 'http://127.0.0.1:" + ctlPort + "/engine?state="
	script := "#!/bin/sh\n" +
		"case \"$1\" in\n" +
		"start) " + set + "loading'; sleep 2; " + set + "up'; echo 'started on port 8662';;\n" +
		"stop) " + set + "down'; echo stopped;;\n" +
		"use)\n" +
		"  echo \"$2\" > '" + activeFile + "'\n" +
		"  echo \"switched to $2\";;\n" +
		"models)\n" +
		"  if [ \"$2\" = \"--json\" ]; then\n" +
		"    st=$(cat '" + stateFile + "' 2>/dev/null || echo installed)\n" +
		"    if [ \"$st\" = \"missing\" ]; then\n" +
		"      printf '[{\"id\":\"coder-iq1_m\",\"name\":\"Coder\",\"state\":\"to_download\",\"size_gb\":41.2,\"tasks\":[\"coding\"],\"decode_tok_s\":55,\"decode_tok_s_high\":72,\"speed_basis\":\"measured\"}]\\n'\n" +
		"    else\n" +
		"      act=$(cat '" + activeFile + "' 2>/dev/null || echo ornith-35b)\n" +
		"      if [ \"$act\" = \"coder-iq1_m\" ]; then os=installed; cs=loaded; else os=loaded; cs=installed; fi\n" +
		"      printf '[{\"id\":\"ornith-35b\",\"name\":\"Ornith 1.5 35B\",\"state\":\"%s\",\"size_gb\":21.7,\"tasks\":[\"coding\",\"vision\"],\"decode_tok_s\":114,\"speed_basis\":\"measured\"},{\"id\":\"coder-iq1_m\",\"name\":\"Coder\",\"state\":\"%s\",\"size_gb\":41.2,\"tasks\":[\"coding\"],\"decode_tok_s\":55,\"decode_tok_s_high\":72,\"speed_basis\":\"measured\"}]\\n' \"$os\" \"$cs\"\n" +
		"    fi\n" +
		"  elif [ \"$2\" = \"get\" ]; then\n" +
		"    case \"$*\" in\n" +
		"      *--yes*) echo '{\"event\":\"progress\",\"line\":\"100 % (41.2 / 41.2 GB)\"}'; echo installed > '" + stateFile + "'; echo '{\"event\":\"done\"}';;\n" +
		"      *) echo '{\"event\":\"licence\",\"size_gb\":41.2,\"licence\":{\"name\":\"NVIDIA Open Model License\",\"url\":\"https://example.org/license\",\"condition\":\"Non-commercial or commercial with attribution\"}}'; echo '{\"event\":\"needs_confirm\"}';;\n" +
		"    esac\n" +
		"  fi;;\n" +
		"esac\n"
	bin := filepath.Join(dir, "tona")
	if err := os.WriteFile(bin, []byte(script), 0o700); err != nil {
		return nil, nil, "", err
	}
	ctl, err := enginectl.New(bin, "")
	if err != nil {
		return nil, nil, "", err
	}
	return ctl, modelctl.New(bin), stateFile, nil
}

// seed fills the data folder: three chats, a small tree of pages, and three documents, the same on every start.
func seed(dir string) (*chats.Store, *notes.Store, *documents.Store, error) {
	store, err := chats.Open(filepath.Join(dir, "chats"))
	if err != nil {
		return nil, nil, nil, err
	}
	pages, err := notes.Open(filepath.Join(dir, "notes"))
	if err != nil {
		return nil, nil, nil, err
	}
	docs, err := documents.Open(filepath.Join(dir, "documents"))
	if err != nil {
		return nil, nil, nil, err
	}
	talk := []struct{ title, q, a string }{
		{"Month-end close", "What belongs in the month-end checklist?", "Reconcile the bank accounts, post the accruals and review the open invoices."},
		{"Rust lifetimes", "Why does this borrow not live long enough?", "The reference outlives the value it points to. Move the value into a longer scope."},
		{"Garden plan", "When do zucchini seeds sprout?", "Seven to ten days at 20 degrees; plant them out in May."},
	}
	for _, c := range talk {
		chat, err := store.Create(c.title)
		if err != nil {
			return nil, nil, nil, err
		}
		now := time.Date(2026, 1, 1, 9, 0, 0, 0, time.UTC)
		if _, err := store.Append(chat.ID, chats.Message{Role: "user", Content: c.q, Time: now},
			chats.Message{Role: "assistant", Content: c.a, Time: now.Add(time.Second)}); err != nil {
			return nil, nil, nil, err
		}
	}
	for _, p := range [][3]string{
		{"", "Home", "# Home\n\nStart here. See [Garden](Home/Garden.md).\n"},
		{"Home", "Garden", "# Garden\n\nPlant the zucchini in May.\n\n- beans\n- tomatoes\n"},
		{"", "Reading list", "# Reading list\n\n1. The Pragmatic Programmer\n2. Designing Data-Intensive Applications\n"},
	} {
		if _, err := pages.Create(p[0], p[1], p[2]); err != nil {
			return nil, nil, nil, err
		}
	}
	if err := seedDocuments(docs); err != nil {
		return nil, nil, nil, err
	}
	return store, pages, docs, nil
}

func seedDocuments(docs *documents.Store) error {
	ctx := context.Background()
	if _, err := docs.Ingest(ctx, "electricity-bill-march.txt", []byte(
		"Electricity Invoice March 2025\nDate: 2025-03-14\nTotal: 148.50 EUR\nDue by: 2025-03-31\n",
	), nil); err != nil {
		return err
	}
	tax, err := docs.Ingest(ctx, "tax-assessment-2025.txt", []byte(
		"Income Tax Assessment 2025\nFrom: Finanzamt\nDate: 2025-02-10\n",
	), nil)
	if err != nil {
		return err
	}
	if _, err := docs.File(tax.ID, "user"); err != nil {
		return err
	}
	if _, err := docs.Ingest(ctx, "corrupt-scan.pdf", []byte("%PDF-1.4\n%broken\n"), nil); err != nil {
		return err
	}
	return nil
}

// seedSchedule fills the Scheduled list with upcoming entries matching the design draft (none overdue at startup).
func seedSchedule(dir string) (*schedule.Store, error) {
	s, err := schedule.Open(filepath.Join(dir, "scheduled.db"))
	if err != nil {
		return nil, err
	}
	base := time.Now().Add(48 * time.Hour).Truncate(time.Hour)
	weekly, err := s.Create(schedule.CreateInput{
		Title: "Weekly deadlines", Details: "Coder small · reads Documents, writes the note Home",
		Kind: schedule.KindAgent, Creator: schedule.CreatorAgent,
		RRule: "FREQ=WEEKLY;BYDAY=FR", DTStart: base, DueAt: base,
	})
	if err != nil {
		return nil, err
	}
	if _, err := s.RecordRun(weekly.ID, schedule.RunResult{
		At: time.Now().Add(-7 * 24 * time.Hour), Summary: "3 deadlines found, 41 s, model unloaded after",
		DurationMS: 41000, ResultRef: "Home.md", Status: "ok",
	}); err != nil {
		return nil, err
	}
	if _, err := s.UpsertDocumentDeadline(schedule.DocumentDeadline{
		SourceRef: "doc:electricity-dec-2025:debit",
		Title:     "Electricity direct debit 87.40 EUR",
		Details:   "From the document Electricity bill December 2025",
		DueAt:     base.Add(5 * 24 * time.Hour),
	}); err != nil {
		return nil, err
	}
	for _, in := range []schedule.CreateInput{
		{Title: "Tax objection: decide", Details: "deadline 2 Jan 2027", DueAt: base.Add(10 * 24 * time.Hour)},
		{Title: "Send invoices", RRule: "FREQ=MONTHLY;BYDAY=1MO", DTStart: base.Add(14 * 24 * time.Hour), DueAt: base.Add(14 * 24 * time.Hour)},
		{Title: "AWS bill: add to costs", Details: "waits for the invoice in Documents, then updates the chart",
			Kind: schedule.KindAgent, Creator: schedule.CreatorAgent,
			RRule: "FREQ=MONTHLY;BYMONTHDAY=1", DTStart: base.Add(20 * 24 * time.Hour), DueAt: base.Add(20 * 24 * time.Hour)},
	} {
		if _, err := s.Create(in); err != nil {
			return nil, err
		}
	}
	return s, nil
}

// seedSources fills the Sources store with a Markdown text source and a binary PDF original for browser tests.
func seedSources(dir string) (*sources.Store, error) {
	files, err := sources.Open(filepath.Join(dir, "sources"))
	if err != nil {
		return nil, err
	}
	samples := []struct{ name, body string }{
		{"quarterly-report.pdf", "%PDF-1.4\n% minimal fixture sample\n"},
		{"borrowing-notes.md", "# Borrowing rules\n\n- Every value has one owner.\n- References cannot outlive their owner.\n"},
	}
	for _, sample := range samples {
		if _, err := files.Add(sample.name, sources.Uploaded, "Uploaded", strings.NewReader(sample.body)); err != nil {
			return nil, err
		}
	}
	return files, nil
}

// seedCanvas opens the canvas store and adds sample blocks to the "Rust lifetimes" chat for browser tests.
func seedCanvas(dir string, store *chats.Store, files *sources.Store) (*canvas.Store, error) {
	sheets, err := canvas.Open(filepath.Join(dir, "canvas"), func(id, kind string) bool {
		src, err := files.Get(id)
		if err != nil {
			return false
		}
		have, _ := sources.MediaType(src.Name)
		return have == kind
	})
	if err != nil {
		return nil, err
	}
	for _, m := range store.List() {
		if m.Title != "Rust lifetimes" {
			continue
		}
		if _, err := sheets.Add(m.ID, canvas.Model, canvas.KeyPoints, "Borrow checker summary", canvas.Content{
			Points: []canvas.Point{
				{Text: "Each value has one owner."},
				{Text: "References must not outlive their owner."},
			},
		}, ""); err != nil {
			return nil, err
		}
		if _, err := sheets.Add(m.ID, canvas.Model, canvas.Table, "Lifetime rules", canvas.Content{
			Columns: []string{"Case", "Fix"},
			Rows:    [][]string{{"Dangling ref", "Move value to outer scope"}, {"Mutable alias", "Shorten borrow scope"}},
		}, ""); err != nil {
			return nil, err
		}
		break
	}
	return sheets, nil
}

type docIndexSource struct{ s *documents.Store }

func (d docIndexSource) DocStamps() ([]index.DocStamp, error) {
	stamps, err := d.s.Stamps()
	if err != nil {
		return nil, err
	}
	out := make([]index.DocStamp, len(stamps))
	for i, st := range stamps {
		out[i] = index.DocStamp{ID: st.ID, Rev: st.Rev, Title: st.Title}
	}
	return out, nil
}

func (d docIndexSource) PageTexts(id string) ([]string, error) { return d.s.PageTexts(id) }
func (d docIndexSource) Gen() uint64                           { return d.s.Gen() }
