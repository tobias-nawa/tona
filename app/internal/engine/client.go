// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package engine talks to the Tona engine over its OpenAI-compatible HTTP API.
package engine

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"runtime"
	"strings"
	"time"
)

// DefaultURL is the address tona-server listens on by default.
const DefaultURL = "http://127.0.0.1:8662"

// ErrNotRunning means nothing answers at the engine address.
var ErrNotRunning = errors.New("the Tona engine is not running")

// ErrBusy means something accepts connections at the engine address and does not answer in time: the engine computes
// or loads a model. It is not "not running": nothing may start a second engine because of it.
var ErrBusy = errors.New("the Tona engine accepts connections but does not answer yet")

// ErrContextTooLong means the conversation exceeded the active model's context window (n_ctx).
var ErrContextTooLong = errors.New("prompt exceeds model context limit")

// HTTPError is an answer of the engine with a status other than 200.
type HTTPError struct {
	Status  int
	Message string
	// Code is the engine's error code (such as unsupported_audio_format); empty when the body had none.
	Code string
}

func (e *HTTPError) Error() string {
	return fmt.Sprintf("engine answered %d: %s", e.Status, e.Message)
}

// Loading reports whether the engine is up but still loading its model.
func (e *HTTPError) Loading() bool { return e.Status == http.StatusServiceUnavailable }

// ContextTooLong reports whether the engine rejected the prompt for exceeding n_ctx.
func (e *HTTPError) ContextTooLong() bool {
	if e.Status != http.StatusBadRequest {
		return false
	}
	msg := strings.ToLower(e.Message)
	return strings.Contains(msg, "prompt is too long") ||
		strings.Contains(msg, "context_length_exceeded") ||
		strings.Contains(msg, "maximum context length")
}

// NoVision reports whether the engine refused the prompt because the loaded model has no vision tower and the prompt
// carries an image (engine/server/prompt_images.cpp).
func (e *HTTPError) NoVision() bool {
	return e.Status == http.StatusBadRequest && strings.Contains(strings.ToLower(e.Message), "cannot read images")
}

// Unwrap lets callers match typed engine errors such as ErrContextTooLong with errors.Is.
func (e *HTTPError) Unwrap() error {
	if e.ContextTooLong() {
		return ErrContextTooLong
	}
	return nil
}

// ImageURL carries a base64 data URI in the OpenAI multimodal format (engine/server/api_image.cpp).
type ImageURL struct {
	URL string `json:"url"`
}

// ContentPart is one element of a multimodal OpenAI message content array.
type ContentPart struct {
	Type     string    `json:"type"`
	Text     string    `json:"text,omitempty"`
	ImageURL *ImageURL `json:"image_url,omitempty"`
}

// Message is one turn of a conversation in the OpenAI format. When Parts is non-empty, MarshalJSON encodes `content`
// as an OpenAI content-part array instead of a plain string.
type Message struct {
	Role       string        `json:"role"`
	Content    string        `json:"content"`
	Parts      []ContentPart `json:"-"`
	ToolCalls  []ToolCall    `json:"tool_calls,omitempty"`
	ToolCallID string        `json:"tool_call_id,omitempty"`
}

// MarshalJSON writes plain string content for text-only turns and an array of content parts for multimodal turns.
func (m Message) MarshalJSON() ([]byte, error) {
	if len(m.Parts) == 0 {
		type plain Message
		return json.Marshal(plain(m))
	}
	return json.Marshal(struct {
		Role       string        `json:"role"`
		Content    []ContentPart `json:"content"`
		ToolCalls  []ToolCall    `json:"tool_calls,omitempty"`
		ToolCallID string        `json:"tool_call_id,omitempty"`
	}{
		Role:       m.Role,
		Content:    m.Parts,
		ToolCalls:  m.ToolCalls,
		ToolCallID: m.ToolCallID,
	})
}

// ToolCall is a function the model wants to call; Arguments is a JSON text that the caller must check.
type ToolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function FunctionCall `json:"function"`
}

// FunctionCall is the name and arguments of a call.
type FunctionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// Tool describes one function the model may call (OpenAI format); Parameters is a JSON schema.
type Tool struct {
	Type     string  `json:"type"`
	Function ToolDef `json:"function"`
}

// ToolDef is the function part of a Tool.
type ToolDef struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
}

// ResponseFormat requests structured output on /v1/chat/completions (OpenAI json_schema format).
type ResponseFormat struct {
	Type       string          `json:"type"`
	JSONSchema *JSONSchemaSpec `json:"json_schema,omitempty"`
}

// JSONSchemaSpec defines a named JSON Schema for constrained generation.
type JSONSchemaSpec struct {
	Name   string          `json:"name"`
	Strict bool            `json:"strict"`
	Schema json.RawMessage `json:"schema"`
}

// Client is safe for concurrent use.
type Client struct {
	base            *url.URL
	key             string
	model           string
	reasoningEffort string
	http            *http.Client
}

// New checks the address and returns a client. Plain HTTP is allowed only to a loopback address, so the engine key
// never crosses a network unencrypted.
func New(raw, key string) (*Client, error) {
	u, err := url.Parse(raw)
	if err != nil {
		return nil, fmt.Errorf("engine address %q: %w", raw, err)
	}
	if u.User != nil || u.RawQuery != "" || u.Fragment != "" || (u.Path != "" && u.Path != "/") {
		return nil, fmt.Errorf("engine address %q: give scheme, host and port only", raw)
	}
	switch {
	case u.Scheme == "https" && u.Host != "":
	case u.Scheme == "http" && isLoopback(u.Hostname()):
	default:
		return nil, fmt.Errorf("engine address %q: use http://127.0.0.1:PORT or an https:// address", raw)
	}
	u.Path = ""
	transport := &http.Transport{
		// Never through a proxy from the environment: the request carries the engine key and the conversation
		Proxy:                 nil,
		DialContext:           (&net.Dialer{Timeout: dialTimeout()}).DialContext,
		TLSHandshakeTimeout:   10 * time.Second,
		ResponseHeaderTimeout: 10 * time.Minute, // the limit of every wait in the project (justfile, _api-test)
		MaxIdleConns:          4,
		IdleConnTimeout:       90 * time.Second,
	}
	return &Client{base: u, key: key, http: &http.Client{Transport: transport}}, nil
}

func isLoopback(host string) bool {
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// URL is the engine address the client uses.
func (c *Client) URL() string { return c.base.String() }

// Model returns the model ID pinned on this client via WithModel, or "" when using the server default.
func (c *Client) Model() string { return c.model }

// WithModel returns a shallow copy of c that requests the named model ID on every chat call.
func (c *Client) WithModel(model string) *Client {
	cp := *c
	cp.model = model
	return &cp
}

// ReadKeyFile returns the engine key from a key file, or "" when there is none (the engine then asks for none).
func ReadKeyFile(path string) (string, error) {
	if path == "" || path == "none" {
		return "", nil
	}
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return "", nil
	}
	if err != nil {
		return "", fmt.Errorf("engine key: %w", err)
	}
	return strings.TrimRight(string(data), "\r\n"), nil
}

type forceCtxKey struct{}

// WithForceContext attaches explicit user confirmation (X-Tona-Force: 1) so chat requests can unload a coding model.
func WithForceContext(ctx context.Context, force bool) context.Context {
	if !force {
		return ctx
	}
	return context.WithValue(ctx, forceCtxKey{}, true)
}

func forceFromContext(ctx context.Context) bool {
	v, _ := ctx.Value(forceCtxKey{}).(bool)
	return v
}

type sessionCtxKey struct{}

type sessionState struct {
	id         string
	suppressed bool
}

// WithoutSessionID marks ctx as local-only so /v1/chat/completions omits X-Tona-Session and downstream wrappers
// cannot re-attach a Lookback session ID.
func WithoutSessionID(ctx context.Context) context.Context {
	return context.WithValue(ctx, sessionCtxKey{}, sessionState{suppressed: true})
}

// WithScopedSessionID attaches X-Tona-Session when local is false, or suppresses it via WithoutSessionID when local is true.
func WithScopedSessionID(ctx context.Context, sessionID string, local bool) context.Context {
	if local {
		return WithoutSessionID(ctx)
	}
	return WithSessionID(ctx, sessionID)
}

// WithSessionID attaches an explicit Lookback session ID (X-Tona-Session) to /v1/chat/completions requests so
// separate chats, notes, todos, documents, and agent jobs stay isolated on tona-server (#767).
// Once suppressed via WithoutSessionID, subsequent calls preserve suppression.
func WithSessionID(ctx context.Context, sessionID string) context.Context {
	if sessionSuppressed(ctx) {
		return ctx
	}
	clean := strings.TrimSpace(strings.NewReplacer("\r", "", "\n", "").Replace(sessionID))
	if clean == "" {
		return ctx
	}
	return context.WithValue(ctx, sessionCtxKey{}, sessionState{id: clean})
}

func sessionSuppressed(ctx context.Context) bool {
	st, ok := ctx.Value(sessionCtxKey{}).(sessionState)
	return ok && st.suppressed
}

func sessionIDFromContext(ctx context.Context) string {
	st, ok := ctx.Value(sessionCtxKey{}).(sessionState)
	if !ok || st.suppressed {
		return ""
	}
	return st.id
}

// Chat starts a streamed completion. It returns once the engine sent its headers, so a stopped or loading engine is
// an error here and never a half-written answer.
func (c *Client) Chat(ctx context.Context, msgs []Message) (*Stream, error) {
	return c.ChatTools(ctx, msgs, nil)
}

// ChatTools is Chat with functions the model may call. The calls come out of the stream with Stream.Calls.
func (c *Client) ChatTools(ctx context.Context, msgs []Message, tools []Tool) (*Stream, error) {
	return c.ChatModel(ctx, c.model, msgs, tools)
}

// ChatModel is ChatTools targeting a specific model ID in the engine's ModelPool (empty uses the server's default).
func (c *Client) ChatModel(ctx context.Context, model string, msgs []Message, tools []Tool) (*Stream, error) {
	req := map[string]any{"messages": msgs, "stream": true}
	if model != "" {
		req["model"] = model
	}
	if len(tools) > 0 {
		req["tools"] = tools
	}
	effort := c.reasoningEffort
	if ctxEffort := reasoningEffortFromContext(ctx); ctxEffort != "" {
		effort = ctxEffort
	}
	if effort != "" {
		req["reasoning_effort"] = effort
	}
	body, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	resp, err := c.do(ctx, http.MethodPost, "/v1/chat/completions", body)
	if err != nil {
		return nil, err
	}
	return newStream(resp.Body), nil
}

// Complete requests one non-streaming completion without a JSON Schema constraint (used for multimodal OCR).
func (c *Client) Complete(ctx context.Context, msgs []Message) (string, error) {
	req := map[string]any{
		"messages":    msgs,
		"stream":      false,
		"temperature": 0,
	}
	return c.completeReq(ctx, req)
}

// CompleteJSON requests one non-streaming completion constrained by a JSON Schema via response_format.
// The answer is bounded by max_tokens: the engine's default is "until the context is full", minutes at local speeds if a
// constrained answer loops (an endless array). See jsonAnswerBudget.
func (c *Client) CompleteJSON(ctx context.Context, msgs []Message, name string, schema json.RawMessage) (string, error) {
	req := map[string]any{
		"messages":    msgs,
		"stream":      false,
		"temperature": 0,
		"max_tokens":  jsonAnswerBudget(msgs, schema),
		"response_format": ResponseFormat{
			Type: "json_schema",
			JSONSchema: &JSONSchemaSpec{
				Name:   name,
				Strict: true,
				Schema: schema,
			},
		},
	}
	return c.completeReq(ctx, req)
}

func (c *Client) completeReq(ctx context.Context, req map[string]any) (string, error) {
	if c.model != "" {
		req["model"] = c.model
	}
	body, err := json.Marshal(req)
	if err != nil {
		return "", err
	}
	resp, err := c.do(ctx, http.MethodPost, "/v1/chat/completions", body)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	var out struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 2<<20)).Decode(&out); err != nil {
		return "", fmt.Errorf("decode completion: %w", err)
	}
	if len(out.Choices) == 0 {
		return "", errors.New("engine returned no choices")
	}
	if _, bounded := req["max_tokens"]; bounded && out.Choices[0].FinishReason == "length" {
		return "", ErrAnswerCut
	}
	return out.Choices[0].Message.Content, nil
}

func (c *Client) applyHeaders(ctx context.Context, req *http.Request, method, path string, hasBody bool) {
	if hasBody {
		req.Header.Set("Content-Type", "application/json")
	}
	req.Header.Set("Accept", "application/json, text/event-stream")
	if method == http.MethodPost && path == "/v1/chat/completions" {
		req.Header.Set("X-Tona-Client", "app")
		if forceFromContext(ctx) {
			req.Header.Set("X-Tona-Force", "1")
		}
		if sid := sessionIDFromContext(ctx); sid != "" {
			req.Header.Set("X-Tona-Session", sid)
		}
		// The chat's own id, also for a chat that sends no session ID: the engine hashes it into a tag so that deleting
		// the chat finds what it stored for it (#1644). It never selects a Lookback session by itself.
		if cid := chatIDFromContext(ctx); cid != "" {
			req.Header.Set("X-Tona-Chat", cid)
		}
	}
	if backgroundFromContext(ctx) {
		req.Header.Set("X-Tona-Priority", "background")
	}
	if c.key != "" {
		req.Header.Set("Authorization", "Bearer "+c.key)
	}
}

// do sends one request and turns a refused connection and a status other than 200 into errors.
func (c *Client) do(ctx context.Context, method, path string, body []byte) (*http.Response, error) {
	p, rawQuery, _ := strings.Cut(path, "?")
	target := c.base.JoinPath(p)
	target.RawQuery = rawQuery
	req, err := http.NewRequestWithContext(ctx, method, target.String(), bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	c.applyHeaders(ctx, req, method, path, body != nil)
	resp, err := c.http.Do(req)
	if err != nil {
		return nil, c.classify(err)
	}
	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusCreated {
		defer resp.Body.Close()
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 16<<10))
		if resp.StatusCode == http.StatusConflict {
			if ce := parseCodingActive(raw, resp.Header.Get("X-Tona-Error-Code")); ce != nil {
				return nil, ce
			}
		}
		return nil, &HTTPError{Status: resp.StatusCode, Message: errorMessage(bytes.NewReader(raw))}
	}
	return resp, nil
}

// errorMessage reads the message of an OpenAI or Anthropic error body, capped so a broken engine cannot flood the
// app.
func errorMessage(r io.Reader) string {
	msg, _ := errorMessageCode(r)
	return msg
}

// errorMessageCode returns the engine's error message and, when the body has one, its error code.
func errorMessageCode(r io.Reader) (string, string) {
	raw, _ := io.ReadAll(io.LimitReader(r, 16<<10))
	var body struct {
		Error struct {
			Message string `json:"message"`
			Code    string `json:"code"`
		} `json:"error"`
	}
	if json.Unmarshal(raw, &body) == nil && body.Error.Message != "" {
		return body.Error.Message, body.Error.Code
	}
	return strings.TrimSpace(string(raw)), ""
}

// classify names the failure of a request. Only a refused connection means that nothing runs. A dial that times out
// on loopback means a full accept queue (the engine is busy); that holds on Windows too because dialTimeout is
// longer than the 2 s after which Windows reports the refusal of a closed local port. A request that was sent and not
// answered in time is a busy engine.
func (c *Client) classify(err error) error {
	var op *net.OpError
	dial := errors.As(err, &op) && op.Op == "dial"
	timeout := errors.Is(err, context.DeadlineExceeded) || os.IsTimeout(err)
	switch {
	case dial && timeout && isLoopback(c.base.Hostname()):
		return ErrBusy
	case dial:
		return ErrNotRunning
	case timeout:
		return ErrBusy
	}
	return err
}

// dialTimeout is 3 s, 4 s on Windows: a closed local port is refused there after about 2 s (SYN retries), and the limit
// must stay above that so that a timeout means "listening but not accepting", not "closed".
func dialTimeout() time.Duration {
	if runtime.GOOS == "windows" {
		return 4 * time.Second
	}
	return 3 * time.Second
}
