// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"net/http"
	"testing"
)

func TestAnswerKeepsHowTheEngineEndedIt(t *testing.T) {
	head := "data: {\"choices\":[{\"delta\":{\"content\":\"Half\"}}]}\n\n"
	cases := []struct{ name, last, want string }{
		{"length", `{"choices":[{"delta":{},"finish_reason":"length"}]}`, "length"},
		{"loop", `{"choices":[{"delta":{},"finish_reason":"length"}],"tona_stop":"loop"}`, "loop"},
		{"stop", `{"choices":[{"delta":{},"finish_reason":"stop"}]}`, ""},
	}
	for _, c := range cases {
		fe := newFakeEngine(t, head+"data: "+c.last+"\n\ndata: [DONE]\n\n")
		f := newFixture(t, fe.URL, "")
		chat := createChat(t, f)
		f.do(t, f.api(http.MethodPost, "/api/chats/"+chat.ID+"/messages", `{"content":"hi"}`))
		got, _ := f.store.Get(chat.ID)
		if len(got.Messages) != 2 || got.Messages[1].Ended != c.want || got.Messages[1].Stopped {
			t.Errorf("%s: stored %+v, want ended %q", c.name, got.Messages, c.want)
		}
	}
}
