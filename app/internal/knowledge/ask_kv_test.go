// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package knowledge

import (
	"context"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

type captureCompleter struct {
	calls [][]engine.Message
}

func (c *captureCompleter) Complete(_ context.Context, msgs []engine.Message) (string, error) {
	cp := make([]engine.Message, len(msgs))
	copy(cp, msgs)
	c.calls = append(c.calls, cp)
	return "Grounded answer [Doc A].", nil
}

func TestAskWithEngineKeepsSystemPromptStatic(t *testing.T) {
	cap := &captureCompleter{}
	hitsA := []ContextHit{{Entity: Entity{Name: "Alpha", Kind: "topic", Summary: "First summary"}}}
	hitsB := []ContextHit{{Entity: Entity{Name: "Beta", Kind: "topic", Summary: "Second summary"}}}

	if ans, ok := askWithEngine(context.Background(), cap, "What is Alpha?", hitsA); !ok || ans == "" {
		t.Fatalf("askWithEngine A failed: %q %v", ans, ok)
	}
	if ans, ok := askWithEngine(context.Background(), cap, "What is Beta?", hitsB); !ok || ans == "" {
		t.Fatalf("askWithEngine B failed: %q %v", ans, ok)
	}
	if len(cap.calls) != 2 {
		t.Fatalf("expected 2 calls, got %d", len(cap.calls))
	}
	sysA, sysB := cap.calls[0][0].Content, cap.calls[1][0].Content
	if sysA != sysB {
		t.Fatalf("knowledge system prompt changed across queries:\nA=%q\nB=%q", sysA, sysB)
	}
	if strings.Contains(sysA, "Workspace knowledge context:") || strings.Contains(sysA, "Alpha") {
		t.Fatalf("dynamic knowledge context leaked into system prompt: %q", sysA)
	}
	usrA := cap.calls[0][1].Content
	if !strings.Contains(usrA, "Workspace knowledge context:") || !strings.Contains(usrA, "Alpha") {
		t.Fatalf("user message missing knowledge context: %q", usrA)
	}
}
