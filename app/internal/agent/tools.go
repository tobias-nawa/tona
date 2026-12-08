// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"encoding/json"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

// The functions the model may call. Each is run by tona-app against the notes store, whose path and name checks
// are the same as for the notes routes. There is no function that runs a command, reads a file outside the notes or
// reaches the network.

func tool(name, desc, params string) engine.Tool {
	return engine.Tool{Type: "function", Function: engine.ToolDef{Name: name, Description: desc, Parameters: json.RawMessage(params)}}
}

// coreNoteTools returns the lean note reading, search, creation, and editing tools shared by Notes and Main Chat.
func coreNoteTools() []engine.Tool {
	obj := func(props string, required ...string) string {
		req, _ := json.Marshal(append([]string{}, required...)) // [] and not null when none
		return `{"type":"object","properties":{` + props + `},"required":` + string(req) + `}`
	}
	str := func(name, doc string) string {
		return `"` + name + `":{"type":"string","description":` + quote(doc) + `}`
	}
	path := `"path":{"type":"string"}`
	text := `"text":{"type":"string"}`
	return []engine.Tool{
		tool("list_pages", "List all note page paths.", obj("")),
		tool("search_notes", "Search pages by title or text (supports quoted phrases).",
			obj(str("query", "Case-insensitive text.")+`,"limit":{"type":"integer","description":"Max hits (1-20)."}`, "query")),
		tool("read_page", "Read a page's Markdown text and outgoing links.", obj(path, "path")),
		tool("create_page", "Create a new page.",
			obj(str("parent", "Parent page path (empty for top level).")+","+str("name", "Page name (letters, digits, spaces, - _ . , ( ) ').")+","+text, "name")),
		tool("write_page", "Replace a page's full Markdown text.", obj(path+","+text, "path", "text")),
		tool("append_to_page", "Append Markdown text to a page.", obj(path+","+text, "path", "text")),
	}
}

// Tools returns the function list sent to the engine for the Notes sidebar chat.
func Tools() []engine.Tool {
	obj := func(props string, required ...string) string {
		req, _ := json.Marshal(append([]string{}, required...)) // [] and not null when none
		return `{"type":"object","properties":{` + props + `},"required":` + string(req) + `}`
	}
	str := func(name, doc string) string {
		return `"` + name + `":{"type":"string","description":` + quote(doc) + `}`
	}
	path := `"path":{"type":"string"}`
	list := append([]engine.Tool{}, coreNoteTools()...)
	return append(list,
		tool("rename_page", "Rename a page (updates incoming links).", obj(path+`,"name":{"type":"string"}`, "path", "name")),
		tool("move_page", "Move a page and its children under a new parent (updates links).",
			obj(path+","+str("parent", "New parent path (empty for top level)."), "path")),
		tool("link_pages", "Append a link from one page to another.",
			obj(str("from", "Source page path.")+","+str("to", "Target page path.")+`,"label":{"type":"string"}`, "from", "to")),
		attachSourceTool(),
		tool("delete_page", "Delete a page and its child pages.", obj(path, "path")),
	)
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
