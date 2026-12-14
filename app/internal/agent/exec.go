// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

// Limits of one task and of what a call returns to the model.
const (
	MaxSteps       = 10
	MaxCalls       = 30
	maxResult      = 16 << 10
	maxSearchHits  = 20
	maxListedPages = 300
	askBytes       = 2000 // deleting or cutting more text than this asks first
	askPages       = 3    // deleting this many pages in one task asks first
	askShrinkPct   = 50
)

// Result is what one call gives back: Text for the model, Summary for the page.
type Result struct {
	Text           string
	Summary        string
	Failed         bool
	Changed        bool
	AutoApproved   bool
	ChangedDomains []string
	Sources        []chats.WebSource
	Citations      []chats.Citation
	Pages          []string
	Local          bool
}

// Asker puts a question to the user and returns the answer; false also when nobody answers.
type Asker func(question string) bool

// Finder answers search_notes from the search index: at most limit pages with a snippet, best first.
type Finder func(query string, limit int) ([]notes.Hit, error)

// Env is one task: the notes, who acts, the question channel and what the task has deleted so far.
type Env struct {
	Notes    *notes.Store
	Sources  *sources.Store
	Find     Finder // the search index; nil: the plain scan of the notes
	Actor    notes.Actor
	Ask      Asker
	OpenPage string // open page in the editor; only shared notes plus OpenPage are visible
	deleted  int
}

type args struct {
	Path, Parent, Name, Text, Query, From, To, Label string
	SourceID                                         string `json:"source_id"`
	Source, ID                                       string
	Limit                                            int
}

func fail(summary, text string) Result { return Result{Text: text, Summary: summary, Failed: true} }

// Call runs one function through the declarative notes ToolRegistry.
func (e *Env) Call(name, raw string) Result {
	return e.Registry().Run(context.Background(), name, json.RawMessage(raw), nil)
}

// problem turns a store error into a result the model can act on, without a file path.
func problem(what string, err error) Result {
	var hc *notes.HasChildrenError
	var msg string
	switch {
	case errors.As(err, &hc):
		msg = fmt.Sprintf("the page has %d child pages", hc.Count)
	case errors.Is(err, notes.ErrNotFound):
		msg = "that page does not exist; use list_pages or search_notes to find the path"
	case errors.Is(err, notes.ErrExists):
		msg = "a page with that name is already there"
	case errors.Is(err, notes.ErrInvalid):
		msg = "invalid name, path or text; a name has up to 80 letters, digits, spaces and - _ . , ( ) ' signs, a path is names joined by /"
	case errors.Is(err, notes.ErrTooLarge):
		msg = "the page would be too large (limit 256 KiB)"
	case errors.Is(err, notes.ErrChanged):
		msg = "the page changed meanwhile; read it again"
	default:
		msg = "the notes could not be changed"
	}
	return fail(what+" failed: "+msg, "Error: "+msg)
}

func (e *Env) openNorm() string {
	if e.OpenPage == "" {
		return ""
	}
	segs, err := notes.ParsePage(cleanPath(e.OpenPage))
	if err != nil {
		return ""
	}
	return strings.Join(segs, "/")
}

func (e *Env) canAccess(p string) bool {
	if p == "" || e.Notes == nil {
		return true
	}
	segs, err := notes.ParsePage(p)
	if err != nil {
		return true // let the store report ErrInvalid
	}
	norm := strings.Join(segs, "/")
	if open := e.openNorm(); open != "" && norm == open {
		return true
	}
	return !e.Notes.IsLocal(norm)
}

func (e *Env) hasBlockedSubtree(p string) bool {
	if p == "" || e.Notes == nil {
		return false
	}
	segs, err := notes.ParsePage(p)
	if err != nil {
		return false
	}
	normLow := strings.ToLower(strings.Join(segs, "/"))
	openLow := strings.ToLower(e.openNorm())
	prefix := normLow + "/"
	for _, lp := range e.Notes.LocalPaths() {
		lpLow := strings.ToLower(lp)
		if openLow != "" && lpLow == openLow {
			continue
		}
		if lpLow == normLow || strings.HasPrefix(lpLow, prefix) {
			return true
		}
	}
	return false
}

func localBlocked(what string) Result {
	return fail(what+" failed: page is not available", "Error: that page does not exist or is restricted as local-only")
}

func (e *Env) list() Result {
	paths, err := e.Notes.VisiblePaths(e.OpenPage, maxListedPages)
	if err != nil {
		return problem("Listing", err)
	}
	return Result{Text: strings.Join(paths, "\n"), Summary: fmt.Sprintf("Listed %d pages", len(paths))}
}

func (e *Env) search(a args) Result {
	limit := clamp(a.Limit, 1, maxSearchHits, 10)
	find := e.Notes.Search
	if e.Find != nil {
		find = e.Find
	}
	hits, err := find(a.Query, limit)
	if err != nil {
		return problem("Search", err)
	}
	visible := make([]notes.Hit, 0, len(hits))
	for _, h := range hits {
		if e.canAccess(h.Path) {
			visible = append(visible, h)
		}
	}
	var b strings.Builder
	pages := make([]string, 0, len(visible))
	for _, h := range visible {
		fmt.Fprintf(&b, "%s: %s\n", h.Path, h.Snippet)
		pages = append(pages, h.Path)
	}
	if len(visible) == 0 {
		b.WriteString("No page matches.")
	}
	return Result{Text: b.String(), Summary: fmt.Sprintf("Searched for %q, %d pages", a.Query, len(visible)), Pages: pages}
}

func clamp(v, lo, hi, def int) int {
	if v == 0 {
		return def
	}
	return min(max(v, lo), hi)
}

func noteCitation(path string) []chats.Citation {
	if path == "" {
		return nil
	}
	return []chats.Citation{{Kind: "note", ID: path, Title: path}}
}

func (e *Env) isNoteLocal(pg notes.Page) bool {
	return pg.Scope == notes.ScopeLocal || (e.Notes != nil && e.Notes.IsLocal(pg.Path))
}

func (e *Env) read(a args) Result {
	if !e.canAccess(a.Path) {
		return localBlocked("Reading " + a.Path)
	}
	pg, err := e.Notes.Page(a.Path)
	if err != nil {
		return problem("Reading "+a.Path, err)
	}
	var b strings.Builder
	b.WriteString(pg.Text)
	var links []string
	for _, l := range pg.Links {
		if l.Path != "" {
			links = append(links, l.Path)
		}
	}
	if len(links) > 0 {
		b.WriteString("\n\n[Pages linked from this page: " + strings.Join(links, ", ") + "]")
	}
	return Result{Text: b.String(), Summary: "Read " + a.Path, Citations: noteCitation(pg.Path), Pages: []string{pg.Path}, Local: e.isNoteLocal(pg)}
}

func (e *Env) create(a args) Result {
	if a.Parent != "" {
		if res, failed := e.ensureCreateParents(a.Parent, a.Name, a.Text); failed {
			return res
		}
	}
	pg, err := e.Notes.CreateAs(e.Actor, a.Parent, a.Name, a.Text)
	if err != nil {
		return problem("Creating "+a.Name, err)
	}
	return Result{Text: "Created " + pg.Path, Summary: "Created " + pg.Path, Changed: true, Citations: noteCitation(pg.Path), Pages: []string{pg.Path}, Local: e.isNoteLocal(pg)}
}

// ensureCreateParents validates the full target path and creates missing parent pages after verifying that
// neither the parent nor any ancestor is restricted as local-only (#632).
func (e *Env) ensureCreateParents(parent, name, text string) (Result, bool) {
	ps, err := notes.ParsePath(parent)
	if err != nil {
		return problem("Creating "+name, err), true
	}
	if _, err := notes.CleanName(name); err != nil {
		return problem("Creating "+name, err), true
	}
	if err := notes.CleanText(text); err != nil {
		return problem("Creating "+name, err), true
	}
	if len(ps)+1 > notes.MaxDepth {
		return problem("Creating "+name, notes.ErrInvalid), true
	}
	for i := range ps {
		if !e.canAccess(strings.Join(ps[:i+1], "/")) {
			return localBlocked("Creating " + name), true
		}
	}
	for i, seg := range ps {
		cur := strings.Join(ps[:i+1], "/")
		if _, err := e.Notes.Page(cur); err == nil {
			continue
		} else if !errors.Is(err, notes.ErrNotFound) {
			return problem("Creating "+name, err), true
		}
		if _, err := e.Notes.CreateAs(e.Actor, strings.Join(ps[:i], "/"), seg, ""); err != nil {
			return problem("Creating "+name, err), true
		}
	}
	return Result{}, false
}

func (e *Env) write(a args) Result {
	if !e.canAccess(a.Path) {
		return localBlocked("Writing " + a.Path)
	}
	pg, err := e.Notes.Page(a.Path)
	if err != nil {
		return problem("Writing "+a.Path, err)
	}
	if q := shrink(len(pg.Text), len(a.Text)); q != "" && (e.Ask == nil || !e.Ask(fmt.Sprintf("Replace the text of %s? %s", a.Path, q))) {
		return declined("Kept " + a.Path + " (not allowed)")
	}
	saved, err := e.Notes.SaveAs(e.Actor, a.Path, a.Text, pg.Rev)
	if err != nil {
		return problem("Writing "+a.Path, err)
	}
	return Result{Text: "Wrote " + a.Path, Summary: "Wrote " + a.Path, Changed: true, Citations: noteCitation(pg.Path), Pages: []string{pg.Path}, Local: e.isNoteLocal(saved)}
}

// shrink says how much a rewrite cuts, or "" when that is not much.
func shrink(old, now int) string {
	if old <= askBytes || now*100 >= old*(100-askShrinkPct) {
		return ""
	}
	return fmt.Sprintf("The new text is %d %% shorter.", 100-now*100/old)
}

// declined is not a failure: nothing went wrong, so the page shows a calm line.
func declined(summary string) Result {
	return Result{Summary: summary, Text: "The user declined this change. Do not try it again; say what you did not do."}
}

func (e *Env) appendTo(a args) Result {
	if !e.canAccess(a.Path) {
		return localBlocked("Adding to " + a.Path)
	}
	pg, err := e.Notes.Page(a.Path)
	if err != nil {
		return problem("Adding to "+a.Path, err)
	}
	text := strings.TrimRight(pg.Text, "\n")
	if text != "" {
		text += "\n\n"
	}
	saved, err := e.Notes.SaveAs(e.Actor, a.Path, text+strings.TrimRight(a.Text, "\n")+"\n", pg.Rev)
	if err != nil {
		return problem("Adding to "+a.Path, err)
	}
	return Result{Text: "Added to " + a.Path, Summary: "Added to " + a.Path, Changed: true, Citations: noteCitation(pg.Path), Pages: []string{pg.Path}, Local: e.isNoteLocal(saved)}
}

func (e *Env) rename(a args) Result {
	if !e.canAccess(a.Path) || e.hasBlockedSubtree(a.Path) {
		return localBlocked("Renaming " + a.Path)
	}
	to, err := e.Notes.RenameAs(e.Actor, a.Path, a.Name)
	if err != nil {
		return problem("Renaming "+a.Path, err)
	}
	return Result{Text: "Renamed to " + to + ". Links were updated.", Summary: "Renamed " + a.Path + " to " + to, Changed: true, Pages: []string{a.Path, to}}
}

func (e *Env) move(a args) Result {
	if !e.canAccess(a.Path) || e.hasBlockedSubtree(a.Path) || (a.Parent != "" && !e.canAccess(a.Parent)) {
		return localBlocked("Moving " + a.Path)
	}
	if e.Notes != nil && e.Notes.IsLocal(a.Path) && (a.Parent == "" || !e.Notes.IsLocal(a.Parent)) {
		return localBlocked("Moving " + a.Path)
	}
	to, err := e.Notes.MoveAs(e.Actor, a.Path, a.Parent)
	if err != nil {
		return problem("Moving "+a.Path, err)
	}
	return Result{Text: "Moved to " + to + ". Links were updated.", Summary: "Moved " + a.Path + " to " + to, Changed: true, Pages: []string{a.Path, to}}
}

func (e *Env) link(a args) Result {
	from, err := notes.ParsePage(a.From)
	if err != nil {
		return problem("Linking", err)
	}
	to, err := notes.ParsePage(a.To)
	if err != nil {
		return problem("Linking", err)
	}
	if !e.canAccess(a.From) {
		return localBlocked("Linking " + a.From)
	}
	if !e.canAccess(a.To) {
		return localBlocked("Linking to " + a.To)
	}
	if _, err := e.Notes.Page(a.To); err != nil {
		return problem("Linking to "+a.To, err)
	}
	label := strings.TrimSpace(a.Label)
	if label == "" {
		label = to[len(to)-1]
	}
	label = strings.NewReplacer("[", "(", "]", ")", "\n", " ").Replace(label)
	line := "[" + label + "](" + notes.Relative(from, to) + ")"
	res := e.appendTo(args{Path: a.From, Text: line}).withSummary("Linked " + a.From + " to " + a.To)
	if !res.Failed {
		res.Pages = append(res.Pages, strings.Join(to, "/"))
	}
	return res
}

type attachNoteReq struct {
	notes    *notes.Store
	sources  *sources.Store
	actor    notes.Actor
	owner    string
	openPage string
	path     string
	sourceID string
}

func (e *Env) attachSource(a args) Result {
	sid := firstNonEmptyStr(a.SourceID, a.Source, a.ID)
	return attachSourceToNote(attachNoteReq{
		notes: e.Notes, sources: e.Sources, actor: e.Actor, owner: a.Path,
		openPage: e.OpenPage, path: a.Path, sourceID: sid,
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
	if req.notes == nil || req.sources == nil {
		return fail("Attaching source failed: unavailable", "Error: notes or sources store is not configured")
	}
	path := cleanPath(req.path)
	env := &Env{Notes: req.notes, OpenPage: req.openPage}
	if !env.canAccess(path) {
		return localBlocked("Attaching source to " + path)
	}
	sourceID := strings.TrimSpace(req.sourceID)
	src, err := req.sources.Get(sourceID)
	if err != nil || !src.VisibleTo(req.owner) {
		return fail("Attaching source failed: not available", "Error: that source does not exist or is restricted to another chat")
	}
	pg, err := req.notes.Page(path)
	if err != nil {
		return problem("Attaching source to "+path, err)
	}
	if !src.VisibleTo(pg.Path) {
		return fail("Attaching source failed: restricted", "Error: this source is local to another scope and cannot be attached to "+pg.Path)
	}
	updated, changed := notes.AppendSourceLink(pg.Text, src.Name, src.ID)
	if changed {
		if _, err := req.notes.SaveAs(req.actor, path, updated, pg.Rev); err != nil {
			return problem("Attaching source to "+path, err)
		}
	}
	noteIsLocal := pg.Scope == notes.ScopeLocal || req.notes.IsLocal(pg.Path)
	isLocal := noteIsLocal || src.IsLocal()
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

func (r Result) withSummary(s string) Result {
	if !r.Failed {
		r.Summary = s
	}
	return r
}

func (e *Env) remove(a args) Result {
	if !e.canAccess(a.Path) || e.hasBlockedSubtree(a.Path) {
		return localBlocked("Deleting " + a.Path)
	}
	pages, size, err := e.Notes.Subtree(a.Path)
	if err != nil {
		return problem("Deleting "+a.Path, err)
	}
	if pages > 1 || size > askBytes || e.deleted+pages >= askPages {
		q := fmt.Sprintf("Delete %s, %d pages with %d bytes of text? You can bring them back from Changes.", a.Path, pages, size)
		if e.Ask == nil || !e.Ask(q) {
			return declined("Kept " + a.Path + " (not allowed)")
		}
	}
	if _, err := e.Notes.DeleteAs(e.Actor, a.Path, true); err != nil {
		return problem("Deleting "+a.Path, err)
	}
	e.deleted += pages
	return Result{Text: "Deleted " + a.Path, Summary: fmt.Sprintf("Deleted %s (%d pages)", a.Path, pages), Changed: true, Pages: []string{a.Path}}
}
