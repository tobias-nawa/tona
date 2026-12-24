// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"net/http"
)

// handleEndedChat answers a chat request the way the engine does when it cuts an answer off: the engine states
// "ended-length" (finish reason length) and "ended-loop" (finish reason length plus the extra tona_stop field of the
// loop guard). Every other state is left to the other handlers.
func handleEndedChat(w http.ResponseWriter, r *http.Request, state string) bool {
	if r.URL.Path != "/v1/chat/completions" || (state != "ended-length" && state != "ended-loop" && state != "usage") {
		return false
	}
	if state == "usage" { // a finished answer with the numbers the engine adds to its last chunk
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"Here is the list.\"}}]}\n\n" +
			"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":12900,\"completion_tokens\":300}," +
			"\"timings\":{\"predicted_per_second\":61.6}}\n\n" + "data: [DONE]\n\n"))
		return true
	}
	extra := ""
	if state == "ended-loop" {
		extra = `,"tona_stop":"loop"`
	}
	w.Header().Set("Content-Type", "text/event-stream")
	_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"The list goes on and on \"}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]" + extra + "}\n\n" +
		"data: [DONE]\n\n"))
	return true
}
