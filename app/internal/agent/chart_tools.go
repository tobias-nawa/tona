// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/charts"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

func (c *Canvas) registerChartTools(reg *ToolRegistry) {
	specs := chartTools()
	reg.MustRegisterFunc(specs[0], func(ctx context.Context, raw json.RawMessage, _ EmitFunc) Result {
		if errRes := canceledResult(ctx); errRes != nil {
			return *errRes
		}
		return c.inspectSpreadsheet(string(raw))
	})
	reg.MustRegisterFunc(specs[1], func(ctx context.Context, raw json.RawMessage, _ EmitFunc) Result {
		if errRes := canceledResult(ctx); errRes != nil {
			return *errRes
		}
		return c.createChart(ctx, string(raw))
	})
	reg.MustRegisterFunc(specs[2], func(ctx context.Context, raw json.RawMessage, _ EmitFunc) Result {
		if errRes := canceledResult(ctx); errRes != nil {
			return *errRes
		}
		return c.updateChart(ctx, string(raw))
	})
}

func chartTools() []engine.Tool {
	ops := `["in","not_in","eq","neq","contains","gt","gte","lt","lte"]`
	filterItem := `{"type":"object","properties":{"column":{"type":"string"},"op":{"type":"string","enum":` + ops + `},` +
		`"values":{"type":"array","items":{"type":"string"},"description":"For in/not_in."},` +
		`"value":{"type":"string","description":"For eq/neq/contains/gt/gte/lt/lte."}},"required":["column"]}`
	filterCompact := `{"type":"object","properties":{"column":{"type":"string"},"op":{"type":"string","enum":` + ops + `},` +
		`"values":{"type":"array","items":{"type":"string"}},"value":{"type":"string"}},"required":["column"]}`
	seriesItem := `{"type":"object","properties":{"name":{"type":"string"},"values":{"type":"array","items":{"type":"number"}}},"required":["name","values"]}`
	createProps := `"source":{"type":"string","description":"Spreadsheet source id (or doc:<id>); omit for inline data."},` +
		`"sheet":{"type":"string","description":"Worksheet name (default: first)."},` +
		`"kind":{"type":"string","enum":["bar","line","horizontal_bar"]},` +
		`"title":{"type":"string"},` +
		`"x":{"type":"string","description":"X-axis column (with source)."},` +
		`"y":{"type":"array","items":{"type":"string"},"description":"1 to 6 numeric Y columns (with source)."},` +
		`"agg":{"type":"string","enum":["sum","avg","count","none"],"description":"Default: sum."},` +
		`"filters":{"type":"array","items":` + filterItem + `,"description":"Row filters."},` +
		`"categories":{"type":"array","items":{"type":"string"},"description":"Inline X labels (1 to 60)."},` +
		`"series":{"type":"array","items":` + seriesItem + `,"description":"Inline series (1 to 6); include all series, each matching categories length."},` +
		`"colors":{"type":"array","items":{"type":"string"},"description":"Optional #RRGGBB colors."},` +
		`"unit":{"type":"string","description":"Optional unit (e.g. EUR, %, °C)."}`
	updateProps := `"source":{"type":"string"},"sheet":{"type":"string"},"kind":{"type":"string","enum":["bar","line","horizontal_bar"]},` +
		`"title":{"type":"string"},"x":{"type":"string"},"y":{"type":"array","items":{"type":"string"}},` +
		`"agg":{"type":"string","enum":["sum","avg","count","none"]},"filters":{"type":"array","items":` + filterCompact + `},` +
		`"categories":{"type":"array","items":{"type":"string"}},"series":{"type":"array","items":` + seriesItem + `},` +
		`"colors":{"type":"array","items":{"type":"string"}},"unit":{"type":"string"}`

	return []engine.Tool{
		tool("inspect_spreadsheet",
			"Inspect sheets, columns, and sample rows of a spreadsheet (.xlsx, .csv, .tsv).",
			`{"type":"object","properties":{"source":{"type":"string","description":"Source id (or doc:<id>)."},"sheet":{"type":"string","description":"Optional sheet name."}},"required":["source"]}`),
		tool("create_chart",
			"Create a chart on the canvas from a spreadsheet (source + x) or inline data (categories + series).",
			`{"type":"object","properties":{`+createProps+`,"after":{"type":"string","description":"Widget id to insert after."}},"required":["title","kind"]}`),
		tool("update_chart",
			"Update an existing chart widget by id (pass only changed fields).",
			`{"type":"object","properties":{"id":{"type":"string","description":"Chart widget id."},`+updateProps+`,"clear_filters":{"type":"boolean","description":"Remove all filters."}},"required":["id"]}`),
	}
}

type inspectArgs struct {
	Source string `json:"source"`
	Sheet  string `json:"sheet"`
}

type chartArgs struct {
	ID           string                `json:"id"`
	After        string                `json:"after"`
	Source       string                `json:"source"`
	Sheet        string                `json:"sheet"`
	Kind         string                `json:"kind"`
	Title        string                `json:"title"`
	X            string                `json:"x"`
	Y            []string              `json:"y"`
	Agg          string                `json:"agg"`
	Filters      []charts.Filter       `json:"filters"`
	ClearFilters bool                  `json:"clear_filters"`
	Categories   []string              `json:"categories"`
	Series       []charts.InlineSeries `json:"series"`
	Colors       []string              `json:"colors"`
	Unit         string                `json:"unit"`
}

func (c *Canvas) inspectSpreadsheet(raw string) Result {
	var a inspectArgs
	if json.Unmarshal([]byte(raw), &a) != nil || strings.TrimSpace(a.Source) == "" {
		return fail("Inspecting spreadsheet failed", "Error: give a valid JSON object with source id.")
	}
	wb, _, isLocal, err := c.loadWorkbook(a.Source)
	if err != nil {
		return fail("Inspecting spreadsheet failed", "Error: "+err.Error())
	}
	if strings.TrimSpace(a.Sheet) != "" {
		sh, err := wb.SheetByName(a.Sheet)
		if err != nil {
			res := fail("Inspecting spreadsheet failed", "Error: "+err.Error())
			res.Local = isLocal
			return res
		}
		single := &charts.Workbook{File: wb.File, Sheets: []charts.Sheet{*sh}}
		return Result{
			Text:    fmt.Sprintf("File: %s\n%s", wb.File, single.Summary(5)),
			Summary: fmt.Sprintf("Inspected sheet %q of %s", sh.Name, wb.File),
			Local:   isLocal,
		}
	}
	return Result{
		Text:    fmt.Sprintf("File: %s\n%s", wb.File, wb.Summary(5)),
		Summary: fmt.Sprintf("Inspected spreadsheet %s (%d sheets)", wb.File, len(wb.Sheets)),
		Local:   isLocal,
	}
}

func (c *Canvas) createChart(ctx context.Context, raw string) Result {
	var a chartArgs
	if len(raw) > canvas.MaxFileBytes || json.Unmarshal([]byte(raw), &a) != nil {
		return fail("Creating chart failed", "Error: send a valid JSON chart specification.")
	}
	if strings.TrimSpace(a.Source) == "" {
		return c.createInlineChart(ctx, a)
	}
	wb, sourceRef, isLocal, err := c.loadWorkbook(a.Source)
	if err != nil {
		return fail("Creating chart failed", "Error: "+err.Error())
	}
	local := isLocal || websearch.LocalScopeFromContext(ctx)
	spec := charts.Spec{
		Source:  sourceRef,
		File:    wb.File,
		Sheet:   a.Sheet,
		Kind:    a.Kind,
		Title:   a.Title,
		X:       a.X,
		Y:       a.Y,
		Agg:     a.Agg,
		Filters: a.Filters,
		Colors:  a.Colors,
		Unit:    a.Unit,
	}
	computed, err := charts.Compute(wb, spec)
	if err != nil {
		res := fail("Creating chart failed", "Error: "+err.Error())
		res.Local = local
		return res
	}
	title := strings.TrimSpace(a.Title)
	if title == "" {
		title = computed.Spec.Sheet
	}
	computed.Spec.Title = title
	srcID := ""
	if !strings.HasPrefix(sourceRef, "doc:") {
		srcID = sourceRef
	}
	w, err := c.Store.Add(c.Chat, canvas.Model, canvas.Chart, title, canvas.Content{Source: srcID, Chart: computed, Local: local}, a.After)
	if err != nil {
		res := canvasProblem("Adding chart", err)
		res.Local = local
		return res
	}
	return Result{
		Text:    chartToolReport("Created chart widget "+w.ID, computed),
		Summary: fmt.Sprintf("Added %s chart %q from %s (%s)", computed.Spec.Kind, w.Title, computed.Spec.File, computed.Spec.Sheet),
		Changed: true,
		Local:   local,
	}
}

func (c *Canvas) createInlineChart(ctx context.Context, a chartArgs) Result {
	if len(a.Categories) == 0 && len(a.Series) == 0 {
		return fail("Creating chart failed", "Error: provide either a spreadsheet source with x/y columns, or inline categories and series.")
	}
	isLocal := websearch.LocalScopeFromContext(ctx)
	title := strings.TrimSpace(a.Title)
	if title == "" {
		title = "Chart"
	}
	computed, err := charts.ComputeInline(charts.InlineSpec{
		Kind:       a.Kind,
		Title:      title,
		Categories: a.Categories,
		Series:     a.Series,
		Colors:     a.Colors,
		Unit:       a.Unit,
	})
	if err != nil {
		res := fail("Creating chart failed", "Error: "+err.Error())
		res.Local = isLocal
		return res
	}
	w, err := c.Store.Add(c.Chat, canvas.Model, canvas.Chart, title, canvas.Content{Chart: computed, Local: isLocal}, a.After)
	if err != nil {
		res := canvasProblem("Adding chart", err)
		res.Local = isLocal
		return res
	}
	return Result{
		Text:    chartToolReport("Created chart widget "+w.ID, computed),
		Summary: fmt.Sprintf("Added %s chart %q", computed.Spec.Kind, w.Title),
		Changed: true,
		Local:   isLocal,
	}
}

func (c *Canvas) updateChart(ctx context.Context, raw string) Result {
	var a chartArgs
	if len(raw) > canvas.MaxFileBytes || json.Unmarshal([]byte(raw), &a) != nil || strings.TrimSpace(a.ID) == "" {
		return fail("Updating chart failed", "Error: send a valid JSON object with id and changed chart fields.")
	}
	cur, err := c.Store.Get(c.Chat, a.ID)
	if err != nil {
		return canvasProblem("Updating chart", err)
	}
	if c.Paired && c.widgetIsLocal(cur) {
		return canvasProblem("Updating chart", canvas.ErrNotFound)
	}
	if cur.Type != canvas.Chart || cur.Content.Chart == nil {
		return fail("Updating chart failed", "Error: that widget is not a chart; use edit_widget for other widget types.")
	}
	if strings.TrimSpace(a.Source) == "" && (cur.Content.Chart.Spec.Source == "" || len(a.Categories) > 0 || len(a.Series) > 0) {
		return c.updateInlineChart(ctx, cur, a)
	}
	return c.updateWorkbookChart(ctx, cur, a)
}

func (c *Canvas) updateWorkbookChart(ctx context.Context, cur canvas.Widget, a chartArgs) Result {
	spec := mergeChartSpec(cur.Content.Chart.Spec, a)
	wb, sourceRef, isLocal, err := c.loadWorkbook(spec.Source)
	if err != nil {
		return fail("Updating chart failed", "Error: "+err.Error())
	}
	local := isLocal || cur.Content.Local || websearch.LocalScopeFromContext(ctx)
	spec.Source = sourceRef
	computed, err := charts.Compute(wb, spec)
	if err != nil {
		res := fail("Updating chart failed", "Error: "+err.Error())
		res.Local = local
		return res
	}
	title := cur.Title
	if strings.TrimSpace(a.Title) != "" {
		title = strings.TrimSpace(a.Title)
	}
	computed.Spec.Title = title
	srcID := ""
	if !strings.HasPrefix(sourceRef, "doc:") {
		srcID = sourceRef
	}
	next := canvas.Content{Source: srcID, Chart: computed, Local: local}
	w, err := c.Store.Edit(c.Chat, cur.ID, canvas.Model, &title, &next, 0)
	if err != nil {
		res := canvasProblem("Updating chart", err)
		res.Local = local
		return res
	}
	return Result{
		Text:    chartToolReport(fmt.Sprintf("Updated chart widget %s (v%d)", w.ID, w.Rev), computed),
		Summary: fmt.Sprintf("Updated chart %q (v%d)", w.Title, w.Rev),
		Changed: true,
		Local:   local,
	}
}

func (c *Canvas) updateInlineChart(ctx context.Context, cur canvas.Widget, a chartArgs) Result {
	prev := cur.Content.Chart
	if !c.sourceRefAllowed(cur.Content.Source) || !c.sourceRefAllowed(prev.Spec.Source) {
		return fail("Updating chart failed", "Error: this chart's source is restricted to another chat.")
	}
	isLocal := cur.Content.Local || c.sourceRefIsLocal(cur.Content.Source) || c.sourceRefIsLocal(prev.Spec.Source) || websearch.LocalScopeFromContext(ctx)
	spec := mergeChartSpec(prev.Spec, a)
	cats := prev.Categories
	if len(a.Categories) > 0 {
		cats = a.Categories
	}
	series := a.Series
	if len(series) == 0 {
		series = make([]charts.InlineSeries, len(prev.Series))
		for i, s := range prev.Series {
			series[i] = charts.InlineSeries{Name: s.Name, Values: s.Values}
		}
	}
	title := cur.Title
	if strings.TrimSpace(a.Title) != "" {
		title = strings.TrimSpace(a.Title)
	}
	computed, err := charts.ComputeInline(charts.InlineSpec{
		Kind:       spec.Kind,
		Title:      title,
		Categories: cats,
		Series:     series,
		Colors:     spec.Colors,
		Unit:       spec.Unit,
	})
	if err != nil {
		res := fail("Updating chart failed", "Error: "+err.Error())
		res.Local = isLocal
		return res
	}
	computed.Spec.Source = prev.Spec.Source
	next := canvas.Content{Source: cur.Content.Source, Chart: computed, Local: isLocal}
	w, err := c.Store.Edit(c.Chat, cur.ID, canvas.Model, &title, &next, 0)
	if err != nil {
		res := canvasProblem("Updating chart", err)
		res.Local = isLocal
		return res
	}
	return Result{
		Text:    chartToolReport(fmt.Sprintf("Updated chart widget %s (v%d)", w.ID, w.Rev), computed),
		Summary: fmt.Sprintf("Updated chart %q (v%d)", w.Title, w.Rev),
		Changed: true,
		Local:   isLocal,
	}
}

func mergeChartSpec(base charts.Spec, a chartArgs) charts.Spec {
	if strings.TrimSpace(a.Source) != "" {
		base.Source = strings.TrimSpace(a.Source)
	}
	if strings.TrimSpace(a.Sheet) != "" {
		base.Sheet = strings.TrimSpace(a.Sheet)
	}
	if strings.TrimSpace(a.Kind) != "" {
		base.Kind = strings.TrimSpace(a.Kind)
	}
	if strings.TrimSpace(a.Title) != "" {
		base.Title = strings.TrimSpace(a.Title)
	}
	if strings.TrimSpace(a.X) != "" {
		base.X = strings.TrimSpace(a.X)
	}
	if len(a.Y) > 0 {
		base.Y = a.Y
	}
	if strings.TrimSpace(a.Agg) != "" {
		base.Agg = strings.TrimSpace(a.Agg)
	}
	if a.ClearFilters {
		base.Filters = nil
	} else if a.Filters != nil {
		base.Filters = a.Filters
	}
	if len(a.Colors) > 0 {
		base.Colors = a.Colors
	}
	if strings.TrimSpace(a.Unit) != "" {
		base.Unit = strings.TrimSpace(a.Unit)
	}
	return base
}

func (c *Canvas) sourceRefAllowed(sourceRef string) bool {
	ref := strings.TrimSpace(sourceRef)
	if ref == "" {
		return true
	}
	if docID, isDoc := strings.CutPrefix(ref, "doc:"); isDoc {
		return c.docAllowed(docID)
	}
	if c.Sources != nil {
		src, err := c.Sources.Get(ref)
		if err == nil {
			return src.VisibleTo(c.scopeOwner())
		}
		if !errors.Is(err, sources.ErrNotFound) {
			return false
		}
	}
	return c.docAllowed(ref)
}

func (c *Canvas) docAllowed(docID string) bool {
	docID = strings.TrimSpace(docID)
	if docID == "" || c.Documents == nil {
		return true
	}
	doc, err := c.Documents.Get(docID)
	if err != nil {
		return errors.Is(err, documents.ErrNotFound)
	}
	return doc.VisibleTo(c.scopeOwner())
}

func (c *Canvas) sourceRefIsLocal(sourceRef string) bool {
	ref := strings.TrimSpace(sourceRef)
	if ref == "" {
		return false
	}
	if docID, isDoc := strings.CutPrefix(ref, "doc:"); isDoc {
		return c.docIsLocal(docID)
	}
	if c.Sources != nil {
		src, err := c.Sources.Get(ref)
		if err == nil {
			return src.IsLocal()
		}
		if !errors.Is(err, sources.ErrNotFound) {
			return true
		}
	}
	return c.docIsLocal(ref)
}

func (c *Canvas) docIsLocal(docID string) bool {
	if strings.TrimSpace(docID) == "" || c.Documents == nil {
		return false
	}
	doc, err := c.Documents.Get(docID)
	if err != nil {
		return !errors.Is(err, documents.ErrNotFound)
	}
	return doc.IsLocal()
}

func (c *Canvas) loadWorkbook(sourceRef string) (*charts.Workbook, string, bool, error) {
	ref := strings.TrimSpace(sourceRef)
	if ref == "" {
		return nil, "", false, fmt.Errorf("source id is required")
	}
	if docID, isDoc := strings.CutPrefix(ref, "doc:"); isDoc {
		return c.loadDocumentWorkbook(docID)
	}
	if c.Sources != nil {
		if f, src, err := c.Sources.Original(ref); err == nil {
			defer f.Close()
			if !src.VisibleTo(c.scopeOwner()) {
				return nil, "", false, fmt.Errorf("spreadsheet source %q is restricted to another chat", ref)
			}
			data, rerr := io.ReadAll(io.LimitReader(f, sources.MaxFileBytes+1))
			if rerr != nil {
				return nil, "", false, rerr
			}
			wb, perr := charts.ParseWorkbook(src.Name, data)
			return wb, src.ID, src.IsLocal(), perr
		}
	}
	if c.Documents != nil {
		if wb, norm, isLocal, err := c.loadDocumentWorkbook(ref); err == nil {
			return wb, norm, isLocal, nil
		}
	}
	return nil, "", false, fmt.Errorf("spreadsheet source %q not found; use list_sources to find source ids", ref)
}

func (c *Canvas) loadDocumentWorkbook(docID string) (*charts.Workbook, string, bool, error) {
	if c.Documents == nil {
		return nil, "", false, fmt.Errorf("documents store is not configured")
	}
	data, doc, err := c.Documents.FileBytes(docID)
	if err != nil {
		return nil, "", false, err
	}
	if !doc.VisibleTo(c.scopeOwner()) {
		return nil, "", false, fmt.Errorf("document %q is restricted to another chat", docID)
	}
	wb, err := charts.ParseWorkbook(doc.OrigName, data)
	if err != nil {
		return nil, "", false, err
	}
	return wb, "doc:" + doc.ID, doc.IsLocal(), nil
}

func chartToolReport(headline string, computed *charts.Computed) string {
	var sb strings.Builder
	if computed.Spec.File != "" {
		fmt.Fprintf(&sb, "%s\nSource: %s (Sheet: %s)\n", headline, computed.Spec.File, computed.Spec.Sheet)
	} else {
		fmt.Fprintf(&sb, "%s\nSource: inline data\n", headline)
	}
	if computed.FilterText != "" {
		fmt.Fprintf(&sb, "Filter: %s (%d of %d rows)\n", computed.FilterText, computed.RowCount, computed.TotalRows)
	} else {
		fmt.Fprintf(&sb, "Rows: %d\n", computed.RowCount)
	}
	sb.WriteString("\nExact computed values:\n")
	sb.WriteString(computed.MarkdownTable())
	return sb.String()
}
