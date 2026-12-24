// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"strings"
)

// maxLine caps one SSE line: a chunk carries a few tokens, so 1 MiB only stops a broken or hostile peer.
const maxLine = 1 << 20

// Delta is one piece of the answer.
type Delta struct {
	Text      string
	Reasoning string
}

// Stream reads the engine's server-sent events. Close it when done.
type Stream struct {
	body  io.ReadCloser
	sc    *bufio.Scanner
	done  bool
	calls []ToolCall
	ended string
	usage *Usage
}

// Usage is what the engine reports about one answer in its last chunk: the prompt and answer tokens (their sum is how
// much of the context window the conversation holds) and the speed of the answer (decode, tokens per second).
type Usage struct {
	Prompt     int     `json:"prompt"`
	Completion int     `json:"completion"`
	PerSecond  float64 `json:"per_second,omitempty"`
}

// Usage returns the numbers of the answer, nil when the engine sent none; valid after Next returned io.EOF.
func (s *Stream) Usage() *Usage { return s.usage }

// maxCalls and maxArgs bound what a model can make the app hold: calls per answer and bytes of arguments per call.
const (
	maxCalls = 16
	maxArgs  = 512 << 10
)

// Calls returns the function calls of the answer; valid after Next returned io.EOF.
func (s *Stream) Calls() []ToolCall { return s.calls }

// Ended says why a cut-off answer ended: EndedLength when it reached its length limit, EndedLoop when the engine ended
// it because it kept repeating itself, and "" for every other end. Valid after Next returned io.EOF.
func (s *Stream) Ended() string { return s.ended }

// The two ends an answer can have without being finished; the same words are stored with the answer.
const (
	EndedLength = "length"
	EndedLoop   = "loop"
)

func newStream(body io.ReadCloser) *Stream {
	sc := bufio.NewScanner(body)
	sc.Buffer(make([]byte, 0, 64<<10), maxLine)
	return &Stream{body: body, sc: sc}
}

// Close ends the request; the engine sees the closed connection and stops generating.
func (s *Stream) Close() error { return s.body.Close() }

// Next returns the next delta, io.EOF after `data: [DONE]`, or an error. Empty deltas (the engine's keep-alive chunks
// during the prefill) are skipped.
func (s *Stream) Next() (Delta, error) {
	for !s.done {
		data, err := s.event()
		if err != nil {
			return Delta{}, err
		}
		if data == "[DONE]" {
			s.done = true
			break
		}
		d, calls, ended, usage, err := parseChunk(data)
		if err != nil {
			return Delta{}, err
		}
		if usage != nil {
			s.usage = usage
		}
		if ended != "" {
			s.ended = ended
		}
		if err := s.addCalls(calls); err != nil {
			return Delta{}, err
		}
		if d.Text != "" || d.Reasoning != "" {
			return d, nil
		}
	}
	return Delta{}, io.EOF
}

// event returns the joined data lines of the next event; comments (`: parked`) and other fields are skipped.
func (s *Stream) event() (string, error) {
	var data []string
	for s.sc.Scan() {
		line := strings.TrimSuffix(s.sc.Text(), "\r")
		if line == "" {
			if len(data) > 0 {
				return strings.Join(data, "\n"), nil
			}
			continue
		}
		if v, ok := strings.CutPrefix(line, "data:"); ok {
			data = append(data, strings.TrimPrefix(v, " "))
		}
	}
	if err := s.sc.Err(); err != nil {
		return "", fmt.Errorf("reading the engine stream: %w", err)
	}
	if len(data) > 0 {
		return strings.Join(data, "\n"), nil
	}
	return "", errors.New("the engine stream ended before the answer was complete")
}

// chunkCall is a piece of a function call: the engine sends each call whole, other servers send the arguments in
// parts, with the same index.
type chunkCall struct {
	Index    int    `json:"index"`
	ID       string `json:"id"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

func (s *Stream) addCalls(parts []chunkCall) error {
	for _, p := range parts {
		if p.Index < 0 || p.Index >= maxCalls {
			return errors.New("the engine sent too many function calls")
		}
		for len(s.calls) <= p.Index {
			s.calls = append(s.calls, ToolCall{Type: "function"})
		}
		c := &s.calls[p.Index]
		if p.ID != "" {
			c.ID = p.ID
		}
		c.Function.Name += p.Function.Name
		c.Function.Arguments += p.Function.Arguments
		if len(c.Function.Arguments) > maxArgs {
			return errors.New("a function call of the engine is too large")
		}
	}
	return nil
}

func parseChunk(data string) (Delta, []chunkCall, string, *Usage, error) {
	var chunk struct {
		Choices []struct {
			Delta struct {
				Content   string      `json:"content"`
				Reasoning string      `json:"reasoning_content"`
				ToolCalls []chunkCall `json:"tool_calls"`
			} `json:"delta"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		TonaStop string `json:"tona_stop"` // the engine's own field, set only when the loop guard ended the answer
		Usage    *struct {
			Prompt     int `json:"prompt_tokens"`
			Completion int `json:"completion_tokens"`
		} `json:"usage"`
		Timings *struct {
			PerSecond float64 `json:"predicted_per_second"`
		} `json:"timings"`
		Error *struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal([]byte(data), &chunk); err != nil {
		return Delta{}, nil, "", nil, fmt.Errorf("engine sent an unreadable chunk: %w", err)
	}
	if chunk.Error != nil {
		return Delta{}, nil, "", nil, fmt.Errorf("engine error: %s", chunk.Error.Message)
	}
	var d Delta
	var calls []chunkCall
	ended := ""
	for _, c := range chunk.Choices {
		if c.FinishReason == "length" {
			ended = EndedLength
			if chunk.TonaStop == EndedLoop {
				ended = EndedLoop
			}
		}
		d.Text += c.Delta.Content
		d.Reasoning += c.Delta.Reasoning
		calls = append(calls, c.Delta.ToolCalls...)
	}
	var usage *Usage
	if chunk.Usage != nil && chunk.Usage.Prompt+chunk.Usage.Completion > 0 {
		usage = &Usage{Prompt: chunk.Usage.Prompt, Completion: chunk.Usage.Completion}
		if chunk.Timings != nil && chunk.Timings.PerSecond > 0 && !math.IsInf(chunk.Timings.PerSecond, 0) {
			usage.PerSecond = chunk.Timings.PerSecond
		}
	}
	return d, calls, ended, usage, nil
}
