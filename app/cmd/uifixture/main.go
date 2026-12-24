// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Command uifixture is tona-app with everything around it made up, for the browser tests (app/uitest): the real server
// and the embedded UI, a data folder with a few chats and pages, a fake engine whose state a test switches over a
// second port, and a fake `tona` program that makes the engine start. It is no part of a release.
//
//	uifixture -port 0 -control-port 0 -engine-port 0
//
// Pass 0 for any port to let the OS bind an ephemeral loopback port, or give explicit ports. It prints
// "ready <sign-in link> control=<port> engine=<port>" once all three listeners are bound. POST
// /engine?state=down|loading|busy|up on the control port switches the fake engine. Nothing reaches the network, port 8662 is
// refused.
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
	"syscall"
	"time"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/enginectl"
	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/modelctl"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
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
	port        int
	activeFile  string
	mu          sync.Mutex
	state       string
	lastChartID string
	mem         memFixture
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
	if e.port == 0 {
		e.port = ln.Addr().(*net.TCPAddr).Port
		e.addr = fmt.Sprintf("127.0.0.1:%d", e.port)
	}
	srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if state == "busy" {
			<-r.Context().Done() // accepts the connection and never answers, like an engine that computes
		} else if state == "loading" {
			http.Error(w, `{"status":"loading"}`, http.StatusServiceUnavailable)
		} else if e.handleRoute(w, r, state) {
			return
		} else if state == "slow" {
			streamSlow(w, r)
		} else if state == "overflow" || state == "overflow-hard" {
			streamOverflow(w, r, state == "overflow-hard")
		} else if handleNoVisionChat(w, r) {
			return
		} else if handleUXPolishChat(w, r) {
			return
		} else if handleCitationsChat(w, r) {
			return
		} else if e.handleChartChat(w, r) {
			return
		} else if handleWebChat(w, r) {
			return
		} else if handleScheduleChat(w, r) {
			return
		} else if handleEffortChat(w, r) {
			return
		} else {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte(answer))
		}
	})}
	e.srv = srv
	go func() { _ = srv.Serve(ln) }()
	return nil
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
	portFlag := flag.String("port", "", "port of the app (0 for an ephemeral port)")
	ctlFlag := flag.String("control-port", "", "port that switches the fake engine (0 for an ephemeral port)")
	engineFlag := flag.String("engine-port", "", "port of the fake engine (0 for an ephemeral port)")
	lanTest := flag.Bool("lan-test", false, "expose LAN pairing UI on loopback for browser tests")
	fresh := flag.Bool("fresh", false, "start with an empty workspace (no seeded chats/notes/docs) for first-run onboarding tests")
	tmpDir := flag.String("tmp-dir", "", "folder that holds the fixture's data folder (default: the system temp folder)")
	stdinEOF := flag.Bool("exit-on-stdin-eof", false, "exit and remove the data folder when standard input closes (the caller was killed)")
	flag.Parse()
	port, err := parsePort(*portFlag)
	if err != nil {
		log.Fatal(err)
	}
	ctlPort, err := parsePort(*ctlFlag)
	if err != nil {
		log.Fatal(err)
	}
	enginePort, err := parsePort(*engineFlag)
	if err != nil {
		log.Fatal(err)
	}
	os.Exit(runMain(*tmpDir, port, ctlPort, enginePort, fixtureOpts{lanTest: *lanTest, fresh: *fresh, stdinEOF: *stdinEOF}))
}

// runMain returns instead of exiting so the data folder is removed on every path, including a signal.
func runMain(tmpDir string, port, ctlPort, enginePort int, opts fixtureOpts) int {
	if tmpDir != "" {
		if err := os.MkdirAll(tmpDir, 0o700); err != nil {
			log.Print(err)
			return 1
		}
	}
	root, err := os.MkdirTemp(tmpDir, "tona-uifixture-")
	if err != nil {
		log.Print(err)
		return 1
	}
	defer os.RemoveAll(root)
	// A restore writes its safety copy next to the data folder; one level down it is removed with the rest.
	dir := filepath.Join(root, "data")
	if err := os.Mkdir(dir, 0o700); err != nil {
		log.Print(err)
		return 1
	}
	if err := run(dir, port, ctlPort, enginePort, opts); err != nil {
		log.Print(err)
		return 1
	}
	return 0
}

func run(dir string, port, ctlPort, enginePort int, opts fixtureOpts) error {
	// A test run that is cancelled or times out sends SIGTERM; without it the data folder stays behind. The handler is
	// in place before the ready line, because a caller may signal as soon as it has read that line.
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, os.Interrupt, syscall.SIGTERM)
	fx, err := startFixtureOpts(dir, port, ctlPort, enginePort, opts)
	if err != nil {
		return err
	}
	defer fx.close()
	if opts.stdinEOF {
		// A caller that is killed cannot send SIGTERM; its pipe closes instead.
		go func() {
			_, _ = io.Copy(io.Discard, os.Stdin)
			sig <- syscall.SIGTERM
		}()
	}
	fmt.Println(fx.readyLine())
	<-sig
	return nil
}

func controlServer(o controlOpts) *http.Server {
	seedCited := seedCitedChatHandler(o.store, o.docs)
	return &http.Server{Addr: "127.0.0.1:" + o.port, Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/seed-cited-chat" {
			seedCited(w, r)
			return
		}
		if r.URL.Path == "/app" {
			if err := o.app(r.URL.Query().Get("state")); err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
			}
			return
		}
		if r.URL.Path == "/memory" {
			memoryControl(o.eng, w, r)
			return
		}
		if r.URL.Path == "/batch-folder" {
			w.Header().Set("Content-Type", "text/plain; charset=utf-8")
			_, _ = w.Write([]byte(o.batchFolder))
			return
		}
		if r.URL.Path == "/models" {
			if err := os.WriteFile(o.stateFile, []byte(r.URL.Query().Get("state")), 0o600); err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
			}
			return
		}
		if r.URL.Path == "/update-status" {
			ver := r.URL.Query().Get("version")
			avail := r.URL.Query().Get("available") == "1"
			body := fmt.Sprintf(`{"available":%t,"version":%q,"current":"1.0.0"}`, avail, ver)
			if err := os.WriteFile(o.stateJSON, []byte(body), 0o600); err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
			}
			return
		}
		state := r.URL.Query().Get("state")
		if err := o.eng.set(state); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		// The fake `tona models` reads it: a stopped engine has no loaded model, as the real program reports.
		if err := os.WriteFile(filepath.Join(filepath.Dir(o.stateFile), "engine-state"), []byte(state), 0o600); err != nil {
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
	engineFile := filepath.Join(dir, "engine-state")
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
		"      printf '[{\"id\":\"coder-iq1_m\",\"name\":\"Qwen3.8 Flash Next Coder\",\"state\":\"to_download\",\"size_gb\":41.2,\"tasks\":[\"coding\"],\"decode_tok_s\":55,\"decode_tok_s_high\":72,\"speed_basis\":\"measured\"}]\\n'\n" +
		"    else\n" +
		"      act=$(cat '" + activeFile + "' 2>/dev/null || echo ornith-35b)\n" +
		"      if [ \"$act\" = \"coder-iq1_m\" ]; then os=installed; cs=loaded; else os=loaded; cs=installed; fi\n" +
		"      if [ \"$(cat '" + engineFile + "' 2>/dev/null)\" = \"down\" ]; then os=installed; cs=installed; fi\n" +
		"      printf '[{\"id\":\"ornith-35b\",\"name\":\"Ornith 1.5 35B\",\"state\":\"%s\",\"size_gb\":21.7,\"tasks\":[\"coding\",\"vision\"],\"decode_tok_s\":114,\"speed_basis\":\"measured\"},{\"id\":\"coder-iq1_m\",\"name\":\"Coder\",\"state\":\"%s\",\"size_gb\":41.2,\"tasks\":[\"coding\"],\"decode_tok_s\":55,\"decode_tok_s_high\":72,\"speed_basis\":\"measured\"},{\"id\":\"cohere-transcribe-2.0\",\"name\":\"Cohere Transcribe 2.0\",\"state\":\"installed\",\"size_gb\":2.4,\"tasks\":[\"transcription\"]},{\"id\":\"nemotron-3-diarization\",\"name\":\"Nemotron 3 Diarization\",\"state\":\"installed\",\"size_gb\":0.1,\"tasks\":[\"transcription\"]}]\\n' \"$os\" \"$cs\"\n" +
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
	elec, err := docs.Ingest(ctx, "electricity-bill-march.pdf", []byte(
		"Electricity Invoice March 2025\nFrom: Stadtwerke\nDate: 2025-03-14\nTotal: 148.50 EUR\nDue by: 2025-03-31\n\f"+
			"Page 2: Meter readings and tariff breakdown\nPrevious meter: 14210 kWh\nCurrent meter: 14635 kWh\nNet consumption: 425 kWh\n",
	), fixturePDFParser{})
	if err != nil {
		return err
	}
	if _, err := docs.MoveDocument(elec.ID, "Finance/Utilities", "model"); err != nil {
		return err
	}
	awsBody := []byte("AWS Europe Invoice March 2026\nFrom: Amazon Web Services\nDate: 2026-03-31\nTotal: 148.20 EUR\nDue by: 2026-04-14\n")
	aws, err := docs.Ingest(ctx, "aws-invoice-2026-03.txt", awsBody, nil)
	if err != nil {
		return err
	}
	if _, err := docs.MoveDocument(aws.ID, "Cloud/AWS", "model"); err != nil {
		return err
	}
	if _, err := docs.Ingest(ctx, "aws-invoice-2026-03-scan.txt", awsBody, nil); err != nil {
		return err
	}
	manual, err := docs.Ingest(ctx, "helios-9-manual.txt", []byte(
		"# Helios-9 Compressor Manual\nOperating and maintenance handbook for the Helios-9 compressor.\nPermitted ambient temperature: -5 C to +40 C. Replace air filter every 400 operating hours.\n",
	), nil)
	if err != nil {
		return err
	}
	if _, err := docs.MoveDocument(manual.ID, "Manuals/Workshop", "model"); err != nil {
		return err
	}
	if _, err := docs.AddFileVersion(ctx, manual.ID, "helios-9-manual.txt", []byte(
		"# Helios-9 Compressor Manual\nOperating and maintenance handbook for the Helios-9 compressor.\nPermitted ambient temperature: -10 C to +45 C. Replace air filter every 500 operating hours.\n",
	), "Updated temperature range", nil); err != nil {
		return err
	}
	if _, err := docs.Ingest(ctx, "tax-assessment-2025.txt", []byte(
		"Income Tax Assessment 2025\nFrom: Finanzamt\nDate: 2025-02-10\n",
	), nil); err != nil {
		return err
	}
	if _, err := docs.Ingest(ctx, "corrupt-scan.pdf", []byte("%PDF-1.4\n%broken\n"), nil); err != nil {
		return err
	}
	return nil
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
	files.Parser = fixturePDFParser{}
	return files, nil
}

// seedCanvas opens the canvas store and adds sample widgets to the "Rust lifetimes" chat for browser tests.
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
