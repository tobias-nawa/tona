// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
)

type controlOpts struct {
	port, stateFile, batchFolder, stateJSON string
	eng                                     *fakeEngine
	store                                   *chats.Store
	docs                                    *documents.Store
	app                                     func(state string) error // POST /app?state=down|up restarts the app server
}

var fixtureDocIDRe = regexp.MustCompile(`/api/documents/([A-Za-z0-9_-]{1,64})`)

func handleCitationsChat(w http.ResponseWriter, r *http.Request) bool {
	if r.URL.Path != "/v1/chat/completions" {
		return false
	}
	raw, _ := io.ReadAll(io.LimitReader(r.Body, 256<<10))
	r.Body = io.NopCloser(strings.NewReader(string(raw)))
	var req struct {
		Messages []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
	}
	if json.Unmarshal(raw, &req) != nil || len(req.Messages) == 0 {
		return false
	}
	last := req.Messages[len(req.Messages)-1]
	if last.Role == "tool" {
		return handleCitationsToolTurn(w, req.Messages, last.Content)
	}
	low := strings.ToLower(last.Content)
	if strings.Contains(low, "cite my invoices") {
		args := `{"mode":"list","table":"documents","filters":{}}`
		writeToolCallSSE(w, "call_cite_docs", "query_documents", args)
		return true
	}
	if strings.Contains(low, "test unsafe citation links") {
		reply := "Checking unsafe links: " +
			"[js link](javascript:alert(1)), " +
			"[doc traversal](/api/documents/../../etc/passwd), " +
			"[note traversal](/api/notes/page?path=../../secret), " +
			"[scheme traversal](note:../secret)."
		writeTextSSE(w, reply)
		return true
	}
	return false
}

func handleCitationsToolTurn(w http.ResponseWriter, msgs []struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}, toolText string) bool {
	if !strings.Contains(toolText, "/api/documents/") {
		return false
	}
	for _, m := range msgs {
		if m.Role == "user" && strings.Contains(strings.ToLower(m.Content), "cite my invoices") {
			docID := ""
			if m := fixtureDocIDRe.FindStringSubmatch(toolText); len(m) == 2 {
				docID = m[1]
			}
			reply := fmt.Sprintf(
				"Your March electricity bill totals **148.50 EUR** in [Electricity Invoice March 2025, p. 1](/api/documents/%s#page=1). "+
					"See also your [Garden notes](/api/notes/page?path=Home%%2FGarden) and [Reading list](note:Reading%%20list).",
				docID,
			)
			writeTextSSE(w, reply)
			return true
		}
	}
	return false
}

func seedCitedChatHandler(store *chats.Store, docs *documents.Store) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		leaseBody := "Annual Office Lease 2025\nLandlord: Nordpark GmbH\nDate: 2025-01-15\nMonthly rent: 1850.00 EUR\n\f" +
			"Page 2: Renewal and Notice Terms\nTermination clause requires 60 days written notice before year end.\nIndex adjustment capped at 3.0% per year.\n"
		lease, err := docs.Ingest(context.Background(), "annual-office-lease-2025.txt", []byte(leaseBody), nil)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		if _, err := docs.File(lease.ID, "user"); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		allDocs, _, err := docs.List(documents.Filter{View: "all"})
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		elecID := lease.ID
		for _, d := range allDocs {
			if strings.Contains(d.Title, "Electricity Invoice") {
				elecID = d.ID
				break
			}
		}
		chat, err := store.Create("Lease renewal and garden notes")
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		now := time.Date(2026, 2, 1, 10, 0, 0, 0, time.UTC)
		answer := fmt.Sprintf(
			"Your office lease requires **60 days written notice** before year end, with annual index adjustments capped at 3.0%%. "+
				"The full clause is on [Annual Office Lease 2025, p. 2](/api/documents/%s#page=2).\n\n"+
				"For your weekend checklist, review [Garden](/api/notes/page?path=Home%%2FGarden) and [Reading list](note:Reading%%20list).",
			lease.ID,
		)
		cites := []chats.Citation{
			{Kind: "document", ID: lease.ID, Title: "Annual Office Lease 2025", Page: 2},
			{Kind: "document", ID: elecID, Title: "Electricity Invoice March 2025", Page: 1},
			{Kind: "note", ID: "Home/Garden", Title: "Home/Garden"},
			{Kind: "note", ID: "Reading list", Title: "Reading list"},
		}
		if _, err := store.Append(chat.ID,
			chats.Message{Role: "user", Content: "What is the termination notice on our office lease, and which notes cover my weekend tasks?", Time: now},
			chats.Message{Role: "assistant", Content: answer, Citations: cites, Time: now.Add(2 * time.Second)},
		); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]string{
			"chat_id":      chat.ID,
			"lease_doc_id": lease.ID,
			"elec_doc_id":  elecID,
		})
	}
}
