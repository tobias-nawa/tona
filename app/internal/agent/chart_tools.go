// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/charts"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

func chartTools() []engine.Tool {
	filterItem := `{"type":"object","properties":{` +
		`"column":{"type":"string","description":"Column name to filter on."},` +
		`"op":{"type":"string","enum":["in","not_in","eq","neq","contains","gt","gte","lt","lte"],"description":"Filter operator (default in/eq)."},` +
		`"values":{"type":"array","items":{"type":"string"},"description":"Matching values for in/not_in."},` +
		`"value":{"type":"string","description":"Single value for eq/neq/contains/gt/gte/lt/lte."}` +
		`},"required":["column"]}`
	seriesItem := `{"type":"object","properties":{` +
		`"name":{"type":"string","description":"Series display name."},` +
		`"values":{"type":"array","items":{"type":"number"},"description":"Numeric values matching categories 1:1."}` +
		`},"required":["name","values"]}`
	chartProps := `"source":{"type":"string","description":"Spreadsheet source id from Sources (or doc:<id> from Documents). Omit when passing inline categories and series."},` +
		`"sheet":{"type":"string","description":"Worksheet name (defaults to the first sheet)."},` +
		`"kind":{"type":"string","enum":["bar","line","horizontal_bar"],"description":"Chart kind."},` +
		`"title":{"type":"string","description":"Short chart title."},` +
		`"x":{"type":"string","description":"Category / x-axis column name (required with source)."},` +
		`"y":{"type":"array","items":{"type":"string"},"description":"1 to 6 numeric y-series column names (optional when agg is count)."},` +
		`"agg":{"type":"string","enum":["sum","avg","count","none"],"description":"Aggregation per x category (default sum)."},` +
		`"filters":{"type":"array","items":` + filterItem + `,"description":"Optional row filters such as Region in [North, South]."},` +
		`"categories":{"type":"array","items":{"type":"string"},"description":"Inline x-axis category labels (1 to 60) when not using a spreadsheet source."},` +
		`"series":{"type":"array","items":` + seriesItem + `,"description":"Inline numeric series (1 to 6) matching categories when not using a spreadsheet source."},` +
		`"colors":{"type":"array","items":{"type":"string"},"description":"Optional hex palette colors (#RRGGBB)."},` +
		`"unit":{"type":"string","description":"Optional unit or currency label, e.g. EUR, USD, %, °C."}`

	return []engine.Tool{
		tool("inspect_spreadsheet",
			"Inspect sheets, column headers, row count, and sample rows of a spreadsheet (.xlsx, .csv, .tsv) in Sources or Documents.",
			`{"type":"object","properties":{"source":{"type":"string","description":"Source id from Sources or doc:<id> from Documents."},"sheet":{"type":"string","description":"Optional sheet name."}},"required":["source"]}`),
		tool("create_chart",
			"Create a chart canvas block either from a spreadsheet (pass source and x; tona-app computes all values exactly) or from inline structured data (pass categories and series).",
			`{"type":"object","properties":{`+chartProps+`,"after":{"type":"string","description":"Optional block id to place after."}},"required":["title","kind"]}`),
		tool("update_chart",
			"Update an existing chart block on the canvas (for follow-ups like 'as bars' or 'only North and South'). Creates a new canvas version and recomputes all values.",
			`{"type":"object","properties":{"id":{"type":"string","description":"Id of the chart block to update."},`+chartProps+`,"clear_filters":{"type":"boolean","description":"Set true to remove all active filters."}},"required":["id"]}`),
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
	wb, _, err := c.loadWorkbook(a.Source)
	if err != nil {
		return fail("Inspecting spreadsheet failed", "Error: "+err.Error())
	}
	if strings.TrimSpace(a.Sheet) != "" {
		sh, err := wb.SheetByName(a.Sheet)
		if err != nil {
			return fail("Inspecting spreadsheet failed", "Error: "+err.Error())
		}
		single := &charts.Workbook{File: wb.File, Sheets: []charts.Sheet{*sh}}
		return Result{
			Text:    fmt.Sprintf("File: %s\n%s", wb.File, single.Summary(5)),
			Summary: fmt.Sprintf("Inspected sheet %q of %s", sh.Name, wb.File),
		}
	}
	return Result{
		Text:    fmt.Sprintf("File: %s\n%s", wb.File, wb.Summary(5)),
		Summary: fmt.Sprintf("Inspected spreadsheet %s (%d sheets)", wb.File, len(wb.Sheets)),
	}
}

func (c *Canvas) createChart(raw string) Result {
	var a chartArgs
	if len(raw) > canvas.MaxFileBytes || json.Unmarshal([]byte(raw), &a) != nil {
		return fail("Creating chart failed", "Error: send a valid JSON chart specification.")
	}
	if strings.TrimSpace(a.Source) == "" {
		return c.createInlineChart(a)
	}
	wb, sourceRef, err := c.loadWorkbook(a.Source)
	if err != nil {
		return fail("Creating chart failed", "Error: "+err.Error())
	}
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
		return fail("Creating chart failed", "Error: "+err.Error())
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
	b, err := c.Store.Add(c.Chat, canvas.Model, canvas.Chart, title, canvas.Content{Source: srcID, Chart: computed}, a.After)
	if err != nil {
		return canvasProblem("Adding chart", err)
	}
	return Result{
		Text:    chartToolReport("Created chart block "+b.ID, computed),
		Summary: fmt.Sprintf("Added %s chart %q from %s (%s)", computed.Spec.Kind, b.Title, computed.Spec.File, computed.Spec.Sheet),
		Changed: true,
	}
}

func (c *Canvas) createInlineChart(a chartArgs) Result {
	if len(a.Categories) == 0 && len(a.Series) == 0 {
		return fail("Creating chart failed", "Error: provide either a spreadsheet source with x/y columns, or inline categories and series.")
	}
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
		return fail("Creating chart failed", "Error: "+err.Error())
	}
	b, err := c.Store.Add(c.Chat, canvas.Model, canvas.Chart, title, canvas.Content{Chart: computed}, a.After)
	if err != nil {
		return canvasProblem("Adding chart", err)
	}
	return Result{
		Text:    chartToolReport("Created chart block "+b.ID, computed),
		Summary: fmt.Sprintf("Added %s chart %q", computed.Spec.Kind, b.Title),
		Changed: true,
	}
}

func (c *Canvas) updateChart(raw string) Result {
	var a chartArgs
	if len(raw) > canvas.MaxFileBytes || json.Unmarshal([]byte(raw), &a) != nil || strings.TrimSpace(a.ID) == "" {
		return fail("Updating chart failed", "Error: send a valid JSON object with id and changed chart fields.")
	}
	cur, err := c.Store.Get(c.Chat, a.ID)
	if err != nil {
		return canvasProblem("Updating chart", err)
	}
	if cur.Type != canvas.Chart || cur.Content.Chart == nil {
		return fail("Updating chart failed", "Error: that block is not a chart; use edit_block for other block types.")
	}
	if strings.TrimSpace(a.Source) == "" && (cur.Content.Chart.Spec.Source == "" || len(a.Categories) > 0 || len(a.Series) > 0) {
		return c.updateInlineChart(cur, a)
	}
	return c.updateWorkbookChart(cur, a)
}

func (c *Canvas) updateWorkbookChart(cur canvas.Block, a chartArgs) Result {
	spec := mergeChartSpec(cur.Content.Chart.Spec, a)
	wb, sourceRef, err := c.loadWorkbook(spec.Source)
	if err != nil {
		return fail("Updating chart failed", "Error: "+err.Error())
	}
	spec.Source = sourceRef
	computed, err := charts.Compute(wb, spec)
	if err != nil {
		return fail("Updating chart failed", "Error: "+err.Error())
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
	next := canvas.Content{Source: srcID, Chart: computed}
	b, err := c.Store.Edit(c.Chat, cur.ID, canvas.Model, &title, &next, 0)
	if err != nil {
		return canvasProblem("Updating chart", err)
	}
	return Result{
		Text:    chartToolReport(fmt.Sprintf("Updated chart block %s (v%d)", b.ID, b.Rev), computed),
		Summary: fmt.Sprintf("Updated chart %q (v%d)", b.Title, b.Rev),
		Changed: true,
	}
}

func (c *Canvas) updateInlineChart(cur canvas.Block, a chartArgs) Result {
	prev := cur.Content.Chart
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
		return fail("Updating chart failed", "Error: "+err.Error())
	}
	next := canvas.Content{Chart: computed}
	b, err := c.Store.Edit(c.Chat, cur.ID, canvas.Model, &title, &next, 0)
	if err != nil {
		return canvasProblem("Updating chart", err)
	}
	return Result{
		Text:    chartToolReport(fmt.Sprintf("Updated chart block %s (v%d)", b.ID, b.Rev), computed),
		Summary: fmt.Sprintf("Updated chart %q (v%d)", b.Title, b.Rev),
		Changed: true,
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

func (c *Canvas) loadWorkbook(sourceRef string) (*charts.Workbook, string, error) {
	ref := strings.TrimSpace(sourceRef)
	if ref == "" {
		return nil, "", fmt.Errorf("source id is required")
	}
	if docID, isDoc := strings.CutPrefix(ref, "doc:"); isDoc {
		return c.loadDocumentWorkbook(docID)
	}
	if c.Sources != nil {
		if f, src, err := c.Sources.Original(ref); err == nil {
			defer f.Close()
			data, rerr := io.ReadAll(io.LimitReader(f, sources.MaxFileBytes+1))
			if rerr != nil {
				return nil, "", rerr
			}
			wb, perr := charts.ParseWorkbook(src.Name, data)
			return wb, src.ID, perr
		}
	}
	if c.Documents != nil {
		if wb, norm, err := c.loadDocumentWorkbook(ref); err == nil {
			return wb, norm, nil
		}
	}
	return nil, "", fmt.Errorf("spreadsheet source %q not found; use list_sources to find source ids", ref)
}

func (c *Canvas) loadDocumentWorkbook(docID string) (*charts.Workbook, string, error) {
	if c.Documents == nil {
		return nil, "", fmt.Errorf("documents store is not configured")
	}
	data, doc, err := c.Documents.FileBytes(docID)
	if err != nil {
		return nil, "", err
	}
	wb, err := charts.ParseWorkbook(doc.OrigName, data)
	if err != nil {
		return nil, "", err
	}
	return wb, "doc:" + doc.ID, nil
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
