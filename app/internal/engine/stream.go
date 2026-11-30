package engine

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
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
	body io.ReadCloser
	sc   *bufio.Scanner
	done bool
}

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
		d, err := parseChunk(data)
		if err != nil {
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

func parseChunk(data string) (Delta, error) {
	var chunk struct {
		Choices []struct {
			Delta struct {
				Content   string `json:"content"`
				Reasoning string `json:"reasoning_content"`
			} `json:"delta"`
		} `json:"choices"`
		Error *struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal([]byte(data), &chunk); err != nil {
		return Delta{}, fmt.Errorf("engine sent an unreadable chunk: %w", err)
	}
	if chunk.Error != nil {
		return Delta{}, fmt.Errorf("engine error: %s", chunk.Error.Message)
	}
	var d Delta
	for _, c := range chunk.Choices {
		d.Text += c.Delta.Content
		d.Reasoning += c.Delta.Reasoning
	}
	return d, nil
}
