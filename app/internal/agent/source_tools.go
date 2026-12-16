// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

const (
	readSourceWindowRunes = 12000
	readSourceWindowBytes = 14 << 10 // stays below maxResult (16 KiB) with room for pagination hint
)

func readSourceTool() engine.Tool {
	return tool("read_source", "Read the extracted text of a source by id.",
		`{"type":"object","properties":{"id":{"type":"string"},"offset":{"type":"integer","description":"Start char offset (default 0)."}},"required":["id"]}`)
}

func (c *Canvas) registerSourceTools(reg *ToolRegistry) {
	reg.MustRegisterFunc(
		tool("list_sources", "List uploaded files (id, name, kind) to find ids for media, spreadsheets, or reading.",
			jsonObj(jsonStr("query", "Optional substring filter."))),
		func(ctx context.Context, raw json.RawMessage, _ EmitFunc) Result {
			if errRes := canceledResult(ctx); errRes != nil {
				return *errRes
			}
			a, errRes := parseCanvasArgs("list_sources", raw)
			if errRes != nil {
				return *errRes
			}
			return c.listSources(a)
		},
	)
	reg.MustRegisterFunc(readSourceTool(), func(ctx context.Context, raw json.RawMessage, _ EmitFunc) Result {
		if errRes := canceledResult(ctx); errRes != nil {
			return *errRes
		}
		return c.readSourcePaginated(string(raw))
	})
}

func (c *Canvas) readSourcePaginated(raw string) Result {
	if c.Sources == nil {
		return fail("Reading a source failed: unavailable", "Error: sources store is not configured")
	}
	var a struct {
		ID     string `json:"id"`
		Offset int    `json:"offset"`
	}
	if len(raw) > 4<<10 || json.Unmarshal([]byte(raw), &a) != nil {
		return fail("Unreadable arguments for read_source", "The arguments are not valid JSON for this function.")
	}
	id := strings.TrimSpace(a.ID)
	src, err := c.Sources.Get(id)
	if err != nil || !src.VisibleTo(c.scopeOwner()) {
		return fail("Reading a source failed: not available in this chat", "Error: that source does not exist or is restricted to another chat")
	}
	text, err := c.Sources.Text(id)
	if err != nil {
		return fail("Reading a source failed: no text version", "Error: that source does not exist or has no text version")
	}
	out := paginateSourceText(text, id, a.Offset, readSourceWindowRunes, readSourceWindowBytes)
	return Result{Text: out, Summary: "Read a source", Local: src.IsLocal()}
}

func paginateSourceText(text, sourceID string, offset, maxRunes, maxBytes int) string {
	if offset < 0 {
		offset = 0
	}
	runes := []rune(text)
	total := len(runes)
	if total == 0 {
		return ""
	}
	if offset >= total {
		return fmt.Sprintf("[end of source: offset %d >= %d chars]", offset, total)
	}
	end := sliceWindowEnd(runes, offset, maxRunes, maxBytes)
	chunk := string(runes[offset:end])
	if end < total {
		return fmt.Sprintf("%s\n\n[showing chars %d-%d of %d; call read_source(id=%q, offset=%d) for more]",
			chunk, offset, end, total, sourceID, end)
	}
	if offset > 0 {
		return fmt.Sprintf("%s\n\n[showing chars %d-%d of %d (end)]", chunk, offset, end, total)
	}
	return chunk
}

func sliceWindowEnd(runes []rune, start, maxRunes, maxBytes int) int {
	total := len(runes)
	limit := min(total, start+maxRunes)
	end := start
	bytesUsed := 0
	for end < limit {
		n := utf8.RuneLen(runes[end])
		if n < 0 {
			n = 1
		}
		if end > start && bytesUsed+n > maxBytes {
			break
		}
		bytesUsed += n
		end++
	}
	if end < total {
		minCut := start + (end-start)*4/5
		for k := end - 1; k >= minCut; k-- {
			if runes[k] == '\n' {
				return k + 1
			}
		}
	}
	return end
}
