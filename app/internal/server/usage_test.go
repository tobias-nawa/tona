// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"net/http"
	"testing"
)

func TestAnswerKeepsContextUseAndSpeed(t *testing.T) {
	head := "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\n"
	last := `{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":900,"completion_tokens":100},"timings":{"predicted_per_second":42.4}}`
	fe := newFakeEngine(t, head+"data: "+last+"\n\ndata: [DONE]\n\n")
	f := newFixture(t, fe.URL, "")
	chat := createChat(t, f)
	f.do(t, f.api(http.MethodPost, "/api/chats/"+chat.ID+"/messages", `{"content":"hi"}`))
	got, _ := f.store.Get(chat.ID)
	if len(got.Messages) != 2 || got.Messages[1].Usage == nil {
		t.Fatalf("stored %+v", got.Messages)
	}
	u := got.Messages[1].Usage
	if u.Prompt != 900 || u.Completion != 100 || u.PerSecond != 42.4 {
		t.Fatalf("usage %+v", u)
	}
	// An engine that sends no numbers leaves the answer without any
	fe2 := newFakeEngine(t, head+"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
	f2 := newFixture(t, fe2.URL, "")
	chat2 := createChat(t, f2)
	f2.do(t, f2.api(http.MethodPost, "/api/chats/"+chat2.ID+"/messages", `{"content":"hi"}`))
	got2, _ := f2.store.Get(chat2.ID)
	if len(got2.Messages) != 2 || got2.Messages[1].Usage != nil {
		t.Fatalf("stored %+v", got2.Messages)
	}
}
