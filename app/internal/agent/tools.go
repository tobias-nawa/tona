// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"encoding/json"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/websearch"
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
	add := func(spec engine.Tool, fn func(context.Context, args) Result) {
		name := spec.Function.Name
		reg.MustRegisterFunc(spec, func(ctx context.Context, raw json.RawMessage, _ EmitFunc) Result {
			a, errRes := parseNoteArgs(name, raw)
			if errRes != nil {
				return *errRes
			}
			return fn(ctx, a)
		})
	}
	add(tool("list_pages", "List all note page paths.", jsonObj("")), func(context.Context, args) Result { return e.list() })
	add(tool("search_notes", "Search pages by title or text (supports quoted phrases).",
		jsonObj(jsonStr("query", "Case-insensitive text.")+`,"limit":{"type":"integer","description":"Max hits (1-20)."}`, "query")), func(_ context.Context, a args) Result { return e.search(a) })
	add(tool("read_page", "Read a page's Markdown text and outgoing links.", jsonObj(path, "path")), func(_ context.Context, a args) Result { return e.read(a) })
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

func (e *Env) isLocalTurn(ctx context.Context) bool {
	if websearch.LocalScopeFromContext(ctx) {
		return true
	}
	open := e.openNorm()
	return open != "" && e.Notes != nil && e.Notes.IsLocal(open)
}

func (e *Env) isPathLocal(p string) bool {
	return p != "" && e.Notes != nil && e.Notes.IsLocal(p)
}

func localWriteBlocked(what, path string) Result {
	return fail(
		what+" blocked: cannot modify shared note "+path+" from local-only context",
		"Error: this conversation contains local-only content and cannot modify shared note "+path+". Create a new local note or edit a local-only note instead.",
	)
}

func localLinkBlocked(from, to string) Result {
	return fail(
		"Linking "+from+" blocked: cannot link shared note to local note",
		"Error: cannot add a link from shared note "+from+" to local-only note "+to+".",
	)
}

// withLocalFrontmatter ensures text carries YAML frontmatter `scope: local` so notes.Store.CreateAs writes the page
// as local-only atomically on disk before any search, knowledge, todo, or sync scan can observe it.
func withLocalFrontmatter(text string) string {
	if notes.HasLocalFrontmatter(text) {
		return text
	}
	if nl, ok := leadingFrontmatterNewline(text); ok {
		return "---" + nl + "scope: local" + nl + text[len("---"+nl):]
	}
	return "---\nscope: local\n---\n" + text
}

func leadingFrontmatterNewline(text string) (string, bool) {
	var nl string
	switch {
	case strings.HasPrefix(text, "---\n"):
		nl = "\n"
	case strings.HasPrefix(text, "---\r\n"):
		nl = "\r\n"
	default:
		return "", false
	}
	lines := strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n")
	for i := 1; i < len(lines) && i < 40; i++ {
		t := strings.TrimSpace(lines[i])
		if t == "---" || t == "..." {
			return nl, true
		}
	}
	return "", false
}

type attachNoteReq struct {
	notes     *notes.Store
	sources   *sources.Store
	actor     notes.Actor
	owner     string
	openPage  string
	path      string
	sourceID  string
	localTurn bool
}

func (e *Env) attachSource(ctx context.Context, a args) Result {
	sid := firstNonEmptyStr(a.SourceID, a.Source, a.ID)
	return attachSourceToNote(attachNoteReq{
		notes: e.Notes, sources: e.Sources, actor: e.Actor, owner: a.Path,
		openPage: e.OpenPage, path: a.Path, sourceID: sid, localTurn: e.isLocalTurn(ctx),
	})
}

func firstNonEmptyStr(vals ...string) string {
	for _, v := range vals {
		if s := strings.TrimSpace(v); s != "" {
			return s
		}
	}
	return ""
}

func attachSourceToNote(req attachNoteReq) Result {
	src, pg, noteIsLocal, errRes := loadAttachTargets(req)
	if errRes != nil {
		return *errRes
	}
	path := cleanPath(req.path)
	updated, changed := notes.AppendSourceLink(pg.Text, src.Name, src.ID)
	if changed {
		if _, err := req.notes.SaveAs(req.actor, path, updated, pg.Rev); err != nil {
			return problem("Attaching source to "+path, err)
		}
	}
	isLocal := noteIsLocal || src.IsLocal() || req.localTurn
	if !noteIsLocal || src.IsLocal() {
		_ = req.sources.RecordUse(src.ID, sources.Use{Kind: "note", Ref: pg.Path, Title: pg.Name})
	}
	if !changed {
		return Result{Text: src.Name + " is already attached to " + pg.Path, Summary: src.Name + " already attached to " + pg.Path, Pages: []string{pg.Path}, Local: isLocal}
	}
	return Result{
		Text:           "Attached " + src.Name + " to " + pg.Path,
		Summary:        "Attached " + src.Name + " to " + pg.Path,
		Changed:        true,
		ChangedDomains: []string{DomainNote},
		Pages:          []string{pg.Path},
		Local:          isLocal,
	}
}

func loadAttachTargets(req attachNoteReq) (sources.Source, notes.Page, bool, *Result) {
	if req.notes == nil || req.sources == nil {
		res := fail("Attaching source failed: unavailable", "Error: notes or sources store is not configured")
		return sources.Source{}, notes.Page{}, false, &res
	}
	path := cleanPath(req.path)
	env := &Env{Notes: req.notes, OpenPage: req.openPage}
	if !env.canAccess(path) {
		res := localBlocked("Attaching source to " + path)
		return sources.Source{}, notes.Page{}, false, &res
	}
	src, err := req.sources.Get(strings.TrimSpace(req.sourceID))
	if err != nil || !src.VisibleTo(req.owner) {
		res := fail("Attaching source failed: not available", "Error: that source does not exist or is restricted to another chat")
		return sources.Source{}, notes.Page{}, false, &res
	}
	pg, err := req.notes.Page(path)
	if err != nil {
		res := problem("Attaching source to "+path, err)
		return sources.Source{}, notes.Page{}, false, &res
	}
	noteIsLocal := pg.Scope == notes.ScopeLocal || req.notes.IsLocal(pg.Path)
	if req.localTurn && !noteIsLocal {
		res := localWriteBlocked("Attaching source to "+path, pg.Path)
		return sources.Source{}, notes.Page{}, false, &res
	}
	if !src.VisibleTo(pg.Path) {
		res := fail("Attaching source failed: restricted", "Error: this source is local to another scope and cannot be attached to "+pg.Path)
		return sources.Source{}, notes.Page{}, false, &res
	}
	return src, pg, noteIsLocal, nil
}
