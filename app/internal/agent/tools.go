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

const pathDoc = `Page path such as "Customers/Keller GmbH": page names joined by "/", without ".md".`

// Tools returns the function list sent to the engine.
func Tools() []engine.Tool {
	obj := func(props string, required ...string) string {
		req, _ := json.Marshal(append([]string{}, required...)) // [] and not null when none
		return `{"type":"object","properties":{` + props + `},"required":` + string(req) + `}`
	}
	str := func(name, doc string) string {
		return `"` + name + `":{"type":"string","description":` + quote(doc) + `}`
	}
	path := str("path", pathDoc)
	return []engine.Tool{
		tool("list_pages", "List the paths of all pages in the notes.", obj("")),
		tool("search_notes", "Find pages by name or text, also by a part of a word. Pages with all words come first; a quoted phrase must match as written. Returns paths with a snippet.",
			obj(str("query", "Text to look for, without regard to case.")+`,"limit":{"type":"integer","description":"At most this many hits, 1 to 20."}`, "query")),
		tool("read_page", "Read the Markdown text of a page, with the pages it links to.", obj(path, "path")),
		tool("create_page", "Create a page. The parent page must exist; leave parent empty for the top level.",
			obj(str("parent", "Path of the parent page, or empty.")+","+str("name", "Name of the new page: letters, digits, spaces and - _ . , ( ) ' only.")+","+str("text", "Markdown text."), "name")),
		tool("write_page", "Replace the whole text of a page. Read the page first and keep what the user did not ask to change.",
			obj(path+","+str("text", "The complete new Markdown text."), "path", "text")),
		tool("append_to_page", "Add Markdown text at the end of a page.", obj(path+","+str("text", "Markdown text to add."), "path", "text")),
		tool("rename_page", "Give a page a new name. Links to it are updated.", obj(path+","+str("name", "The new name."), "path", "name")),
		tool("move_page", "Move a page, with its child pages, below another page. Links are updated.",
			obj(path+","+str("parent", "Path of the new parent page, or empty for the top level."), "path")),
		tool("link_pages", "Add a link from one page to another at the end of the first page.",
			obj(str("from", "Path of the page that gets the link.")+","+str("to", "Path of the page to link to.")+","+str("label", "Link text; the name of the page when empty."), "from", "to")),
		tool("delete_page", "Delete a page with its child pages. The user is asked first when much would be lost; the user can bring it back.", obj(path, "path")),
	}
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
