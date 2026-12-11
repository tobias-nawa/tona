// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"encoding/json"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
)

// The functions the model may call. Each is run by tona-app against the notes store, whose path and name checks
// are the same as for the notes routes. There is no function that runs a command, reads a file outside the notes or
// reaches the network.

func tool(name, desc, params string) engine.Tool {
	return engine.Tool{Type: "function", Function: engine.ToolDef{Name: name, Description: desc, Parameters: json.RawMessage(params)}}
}

func jsonObj(props string, required ...string) string {
	req, _ := json.Marshal(append([]string{}, required...)) // [] and not null when none
	return `{"type":"object","properties":{` + props + `},"required":` + string(req) + `}`
}

func jsonStr(name, doc string) string {
	return `"` + name + `":{"type":"string","description":` + quote(doc) + `}`
}

// registerNoteTools registers the lean core note tools (and optionally sidebar-only tools) into reg.
func (e *Env) registerNoteTools(reg *ToolRegistry, includeExtra bool) {
	path := `"path":{"type":"string"}`
	text := `"text":{"type":"string"}`
	add := func(spec engine.Tool, fn func(args) Result) {
		name := spec.Function.Name
		reg.MustRegisterFunc(spec, func(_ context.Context, raw json.RawMessage, _ EmitFunc) Result {
			a, errRes := parseNoteArgs(name, raw)
			if errRes != nil {
				return *errRes
			}
			return fn(a)
		})
	}
	add(tool("list_pages", "List all note page paths.", jsonObj("")), func(args) Result { return e.list() })
	add(tool("search_notes", "Search pages by title or text (supports quoted phrases).",
		jsonObj(jsonStr("query", "Case-insensitive text.")+`,"limit":{"type":"integer","description":"Max hits (1-20)."}`, "query")), e.search)
	add(tool("read_page", "Read a page's Markdown text and outgoing links.", jsonObj(path, "path")), e.read)
	add(tool("create_page", "Create a new page.",
		jsonObj(jsonStr("parent", "Parent page path (empty for top level).")+","+jsonStr("name", "Page name (letters, digits, spaces, - _ . , ( ) ').")+","+text, "name")), e.create)
	add(tool("write_page", "Replace a page's full Markdown text.", jsonObj(path+","+text, "path", "text")), e.write)
	add(tool("append_to_page", "Append Markdown text to a page.", jsonObj(path+","+text, "path", "text")), e.appendTo)
	if !includeExtra {
		return
	}
	add(tool("rename_page", "Rename a page (updates incoming links).", jsonObj(path+`,"name":{"type":"string"}`, "path", "name")), e.rename)
	add(tool("move_page", "Move a page and its children under a new parent (updates links).",
		jsonObj(path+","+jsonStr("parent", "New parent path (empty for top level)."), "path")), e.move)
	add(tool("link_pages", "Append a link from one page to another.",
		jsonObj(jsonStr("from", "Source page path.")+","+jsonStr("to", "Target page path.")+`,"label":{"type":"string"}`, "from", "to")), e.link)
	add(attachSourceTool(), e.attachSource)
	add(tool("delete_page", "Delete a page and its child pages.", jsonObj(path, "path")), e.remove)
}

func parseNoteArgs(name string, raw json.RawMessage) (args, *Result) {
	var a args
	if len(raw) > notes.MaxNoteBytes*2 || json.Unmarshal(raw, &a) != nil {
		res := fail("Unreadable arguments for "+name, "The arguments are not valid JSON. Call again with a JSON object.")
		return args{}, &res
	}
	a.Path, a.Parent, a.From, a.To = cleanPath(a.Path), cleanPath(a.Parent), cleanPath(a.From), cleanPath(a.To)
	return a, nil
}

// Registry returns a ToolRegistry populated with all Notes sidebar tools bound to e.
func (e *Env) Registry() *ToolRegistry {
	reg := NewToolRegistry()
	e.registerNoteTools(reg, true)
	return reg
}

// Tools returns the function list sent to the engine for the Notes sidebar chat.
func Tools() []engine.Tool {
	return (&Env{}).Registry().Specs()
}

func attachSourceTool() engine.Tool {
	return tool("attach_source_to_page", "Attach a source to a page.",
		`{"type":"object","properties":{"path":{"type":"string"},"source_id":{"type":"string"}},"required":["path","source_id"]}`)
}

func quote(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}

// cleanPath makes a path from the model usable: spaces at the ends and a ".md" ending go. A path with other faults
// stays as it is and the store refuses it.
func cleanPath(p string) string {
	p = strings.TrimSpace(p)
	return strings.TrimSuffix(p, ".md")
}
