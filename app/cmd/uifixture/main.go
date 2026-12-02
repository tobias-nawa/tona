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
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/enginectl"
	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/server"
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
	addr  string
	mu    sync.Mutex
	state string
	srv   *http.Server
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
		} else if r.URL.Path == "/health" {
			_, _ = w.Write([]byte(`{"status":"ok","n_ctx":131072}`))
		} else {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte(answer))
		}
	})}
	go func() { _ = e.srv.Serve(ln) }()
	return nil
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
	eng := &fakeEngine{addr: "127.0.0.1:" + enginePort}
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
	syncer := index.NewSyncer(ix, pages, store)
	ctx, stop := context.WithCancel(context.Background())
	defer stop()
	go syncer.Run(ctx, time.Hour)
	hist, err := agent.OpenHistory(filepath.Join(dir, "notes-chat.json"))
	if err != nil {
		return err
	}
	ctl, err := fakeTona(dir, ctlPort)
	if err != nil {
		return err
	}
	defer ctl.Close()
	runner := &agent.Runner{Engine: client, Notes: pages, Find: syncer.FindNotes, History: hist, Confirms: &agent.Confirms{}}
	app := server.NewHTTPServer(server.New(server.Config{Port: port, Token: token, Engine: client, Chats: store, Notes: pages,
		Documents: docs, Search: syncer, Control: ctl, Agent: runner, Web: web.Files}))
	app.Addr = "127.0.0.1:" + port
	control := &http.Server{Addr: "127.0.0.1:" + ctlPort, Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := eng.set(r.URL.Query().Get("state")); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
		}
	})}
	go func() { log.Println(control.ListenAndServe()) }()
	go func() { log.Println(app.ListenAndServe()) }()
	fmt.Printf("ready http://127.0.0.1:%s/#token=%s\n", port, token)
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, os.Interrupt)
	<-sig
	return nil
}

// fakeTona writes a program that makes the fake engine load for a moment and then answer: what `tona start` does.
func fakeTona(dir, ctlPort string) (*enginectl.Controller, error) {
	set := "curl -s -m 5 -X POST 'http://127.0.0.1:" + ctlPort + "/engine?state="
	script := "#!/bin/sh\ncase \"$1\" in\nstart) " + set + "loading'; sleep 2; " + set + "up'; echo 'started on port 8662';;\n" +
		"stop) " + set + "down'; echo stopped;;\nesac\n"
	bin := filepath.Join(dir, "tona")
	if err := os.WriteFile(bin, []byte(script), 0o700); err != nil {
		return nil, err
	}
	return enginectl.New(bin, "")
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
