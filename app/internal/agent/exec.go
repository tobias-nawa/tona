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
	Summary        string // the step line; empty for a read that found nothing, which shows no step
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
	return e.CallWithContext(context.Background(), name, raw)
}

// CallWithContext runs one function through the declarative notes ToolRegistry with request context.
func (e *Env) CallWithContext(ctx context.Context, name, raw string) Result {
	return e.Registry().Run(ctx, name, json.RawMessage(raw), nil)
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
	hasLocal := false
	for _, h := range hits {
		if e.canAccess(h.Path) {
			visible = append(visible, h)
			if e.isPathLocal(h.Path) {
				hasLocal = true
			}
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
	return Result{Text: b.String(), Summary: fmt.Sprintf("Searched for %q, %d pages", a.Query, len(visible)), Pages: pages, Local: hasLocal}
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

func (e *Env) create(ctx context.Context, a args) Result {
	if PairedDeviceFromContext(ctx) && notes.HasLocalFrontmatter(a.Text) {
		return fail("Creating "+a.Name+" blocked", "Error: local-only notes can only be created on the host desktop.")
	}
	localTurn := e.isLocalTurn(ctx)
	text := a.Text
	needsFrontmatter := localTurn && (a.Parent == "" || !e.isPathLocal(a.Parent))
	if needsFrontmatter {
		text = withLocalFrontmatter(text)
	}
	if a.Parent != "" {
		if res, failed := e.ensureCreateParents(a.Parent, a.Name, text, localTurn); failed {
			return res
		}
	}
	pg, err := e.Notes.CreateAs(e.Actor, a.Parent, a.Name, text)
	if err != nil {
		return problem("Creating "+a.Name, err)
	}
	if needsFrontmatter {
		if scoped, serr := e.Notes.SetScope(pg.Path, notes.ScopeLocal); serr == nil {
			pg = scoped
		}
	}
	return Result{Text: "Created " + pg.Path, Summary: "Created " + pg.Path, Changed: true, Citations: noteCitation(pg.Path), Pages: []string{pg.Path}, Local: localTurn || e.isNoteLocal(pg)}
}

// ensureCreateParents validates the full target path and creates missing parent pages after verifying that
// neither the parent nor any ancestor is restricted as local-only (#632). During local-only turns, newly created
// missing parent pages are written atomically with local frontmatter and scope.
func (e *Env) ensureCreateParents(parent, name, text string, localTurn bool) (Result, bool) {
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
		parentText := ""
		if localTurn {
			parentText = withLocalFrontmatter("")
		}
		if _, err := e.Notes.CreateAs(e.Actor, strings.Join(ps[:i], "/"), seg, parentText); err != nil {
			return problem("Creating "+name, err), true
		}
		if localTurn {
			_, _ = e.Notes.SetScope(cur, notes.ScopeLocal)
		}
	}
	return Result{}, false
}

func (e *Env) validateWriteAccess(ctx context.Context, a args) (notes.Page, bool, bool, *Result) {
	if PairedDeviceFromContext(ctx) && notes.HasLocalFrontmatter(a.Text) {
		r := fail("Writing "+a.Path+" blocked", "Error: local-only notes can only be edited on the host desktop.")
		return notes.Page{}, false, false, &r
	}
	if !e.canAccess(a.Path) {
		r := localBlocked("Writing " + a.Path)
		return notes.Page{}, false, false, &r
	}
	localTurn := e.isLocalTurn(ctx)
	if localTurn && !e.isPathLocal(a.Path) {
		r := localWriteBlocked("Writing "+a.Path, a.Path)
		return notes.Page{}, false, false, &r
	}
	pg, err := e.Notes.Page(a.Path)
	if err != nil {
		r := problem("Writing "+a.Path, err)
		return notes.Page{}, false, false, &r
	}
	noteIsLocal := e.isNoteLocal(pg)
	if localTurn && !noteIsLocal {
		r := localWriteBlocked("Writing "+a.Path, pg.Path)
		return notes.Page{}, false, false, &r
	}
	return pg, localTurn, noteIsLocal, nil
}

func (e *Env) write(ctx context.Context, a args) Result {
	pg, localTurn, noteIsLocal, blocked := e.validateWriteAccess(ctx, a)
	if blocked != nil {
		return *blocked
	}
	if q := shrink(len(pg.Text), len(a.Text)); q != "" && (e.Ask == nil || !e.Ask(fmt.Sprintf("Replace the text of %s? %s", a.Path, q))) {
		return declined("Kept " + a.Path + " (not allowed)")
	}
	// Preserve local scope in sidecar before overwriting a frontmatter-only local note with text lacking frontmatter.
	if noteIsLocal && !notes.HasLocalFrontmatter(a.Text) {
		if _, err := e.Notes.SetScope(pg.Path, notes.ScopeLocal); err != nil {
			return problem("Writing "+a.Path, err)
		}
	}
	saved, err := e.Notes.SaveAs(e.Actor, a.Path, a.Text, pg.Rev)
	if err != nil {
		return problem("Writing "+a.Path, err)
	}
	return Result{Text: "Wrote " + a.Path, Summary: "Wrote " + a.Path, Changed: true, Citations: noteCitation(pg.Path), Pages: []string{pg.Path}, Local: localTurn || e.isNoteLocal(saved)}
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

func (e *Env) appendTo(ctx context.Context, a args) Result {
	if !e.canAccess(a.Path) {
		return localBlocked("Adding to " + a.Path)
	}
	localTurn := e.isLocalTurn(ctx)
	if localTurn && !e.isPathLocal(a.Path) {
		return localWriteBlocked("Adding to "+a.Path, a.Path)
	}
	pg, err := e.Notes.Page(a.Path)
	if err != nil {
		return problem("Adding to "+a.Path, err)
	}
	if localTurn && !e.isNoteLocal(pg) {
		return localWriteBlocked("Adding to "+a.Path, pg.Path)
	}
	text := strings.TrimRight(pg.Text, "\n")
	if text != "" {
		text += "\n\n"
	}
	nextText := text + strings.TrimRight(a.Text, "\n") + "\n"
	if pairedAppendMakesLocal(ctx, a.Text, nextText) {
		return fail("Adding to "+a.Path+" blocked", "Error: local-only notes can only be edited on the host desktop.")
	}
	saved, err := e.Notes.SaveAs(e.Actor, a.Path, nextText, pg.Rev)
	if err != nil {
		return problem("Adding to "+a.Path, err)
	}
	return Result{Text: "Added to " + a.Path, Summary: "Added to " + a.Path, Changed: true, Citations: noteCitation(pg.Path), Pages: []string{pg.Path}, Local: localTurn || e.isNoteLocal(saved)}
}

func (e *Env) rename(ctx context.Context, a args) Result {
	if !e.canAccess(a.Path) || e.hasBlockedSubtree(a.Path) {
		return localBlocked("Renaming " + a.Path)
	}
	localTurn := e.isLocalTurn(ctx)
	wasLocal := e.isPathLocal(a.Path)
	if localTurn && !wasLocal {
		return localWriteBlocked("Renaming "+a.Path, a.Path)
	}
	to, err := e.Notes.RenameAs(e.Actor, a.Path, a.Name)
	if err != nil {
		return problem("Renaming "+a.Path, err)
	}
	return Result{Text: "Renamed to " + to + ". Links were updated.", Summary: "Renamed " + a.Path + " to " + to, Changed: true, Pages: []string{a.Path, to}, Local: localTurn || wasLocal || e.isPathLocal(to)}
}

func (e *Env) move(ctx context.Context, a args) Result {
	if !e.canAccess(a.Path) || e.hasBlockedSubtree(a.Path) || (a.Parent != "" && !e.canAccess(a.Parent)) {
		return localBlocked("Moving " + a.Path)
	}
	localTurn := e.isLocalTurn(ctx)
	wasLocal := e.isPathLocal(a.Path)
	if localTurn && !wasLocal {
		return localWriteBlocked("Moving "+a.Path, a.Path)
	}
	if wasLocal && (a.Parent == "" || !e.isPathLocal(a.Parent)) {
		return localBlocked("Moving " + a.Path)
	}
	to, err := e.Notes.MoveAs(e.Actor, a.Path, a.Parent)
	if err != nil {
		return problem("Moving "+a.Path, err)
	}
	return Result{Text: "Moved to " + to + ". Links were updated.", Summary: "Moved " + a.Path + " to " + to, Changed: true, Pages: []string{a.Path, to}, Local: localTurn || wasLocal || e.isPathLocal(to)}
}

func (e *Env) link(ctx context.Context, a args) Result {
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
	if e.isPathLocal(a.To) && !e.isPathLocal(a.From) {
		return localLinkBlocked(a.From, a.To)
	}
	if e.isLocalTurn(ctx) && !e.isPathLocal(a.From) {
		return localWriteBlocked("Linking "+a.From, a.From)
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
	res := e.appendTo(ctx, args{Path: a.From, Text: line}).withSummary("Linked " + a.From + " to " + a.To)
	if !res.Failed {
		res.Pages = append(res.Pages, strings.Join(to, "/"))
		res.Local = res.Local || e.isPathLocal(a.To)
	}
	return res
}

func (r Result) withSummary(s string) Result {
	if !r.Failed {
		r.Summary = s
	}
	return r
}

func (e *Env) remove(ctx context.Context, a args) Result {
	if !e.canAccess(a.Path) || e.hasBlockedSubtree(a.Path) {
		return localBlocked("Deleting " + a.Path)
	}
	localTurn := e.isLocalTurn(ctx)
	wasLocal := e.isPathLocal(a.Path)
	if localTurn && !wasLocal {
		return localWriteBlocked("Deleting "+a.Path, a.Path)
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
	return Result{Text: "Deleted " + a.Path, Summary: fmt.Sprintf("Deleted %s (%d pages)", a.Path, pages), Changed: true, Pages: []string{a.Path}, Local: localTurn || wasLocal}
}
