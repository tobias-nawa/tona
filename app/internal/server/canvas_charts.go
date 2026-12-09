// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/charts"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

func (s *api) loadChartWorkbook(sourceRef, chatID string) (*charts.Workbook, string, error) {
	ref := strings.TrimSpace(sourceRef)
	if ref == "" {
		return nil, "", errors.New("choose a spreadsheet from Sources")
	}
	if docID, isDoc := strings.CutPrefix(ref, "doc:"); isDoc {
		return s.loadChartDocumentWorkbook(docID, chatID)
	}
	if s.cfg.Sources != nil {
		if f, src, err := s.cfg.Sources.Original(ref); err == nil {
			defer f.Close()
			if !src.VisibleTo(chatID) {
				return nil, "", errors.New("spreadsheet is restricted to another chat")
			}
			data, rerr := io.ReadAll(io.LimitReader(f, sources.MaxFileBytes+1))
			if rerr != nil {
				return nil, "", rerr
			}
			wb, perr := charts.ParseWorkbook(src.Name, data)
			return wb, src.ID, perr
		}
	}
	if s.cfg.Documents != nil {
		if wb, norm, err := s.loadChartDocumentWorkbook(ref, chatID); err == nil {
			return wb, norm, nil
		} else if errors.Is(err, errChartDocRestricted) {
			return nil, "", err
		}
	}
	return nil, "", errors.New("spreadsheet not found in Sources or Documents")
}

var errChartDocRestricted = errors.New("document is restricted to another chat")

func (s *api) loadChartDocumentWorkbook(docID, chatID string) (*charts.Workbook, string, error) {
	if s.cfg.Documents == nil {
		return nil, "", errors.New("documents store is not configured")
	}
	data, doc, err := s.cfg.Documents.FileBytes(docID)
	if err != nil {
		return nil, "", err
	}
	if !doc.VisibleTo(chatID) {
		return nil, "", errChartDocRestricted
	}
	wb, err := charts.ParseWorkbook(doc.OrigName, data)
	return wb, "doc:" + doc.ID, err
}

func (s *api) sourceSheets(w http.ResponseWriter, r *http.Request) {
	wb, _, err := s.loadChartWorkbook(r.PathValue("id"), r.URL.Query().Get("chat_id"))
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_spreadsheet", err.Error())
		return
	}
	type sheetInfo struct {
		Name    string   `json:"name"`
		Headers []string `json:"headers"`
		Rows    int      `json:"rows"`
	}
	out := make([]sheetInfo, len(wb.Sheets))
	for i, sh := range wb.Sheets {
		out[i] = sheetInfo{Name: sh.Name, Headers: sh.Headers, Rows: len(sh.Rows)}
	}
	writeJSON(w, http.StatusOK, map[string]any{"file": wb.File, "sheets": out})
}

func (s *api) canvasChartCreate(w http.ResponseWriter, r *http.Request) {
	id, ok := s.chatID(w, r)
	if !ok {
		return
	}
	var body struct {
		Title string      `json:"title"`
		After string      `json:"after"`
		Spec  charts.Spec `json:"spec"`
	}
	if !readJSONMax(w, r, &body, maxCanvasBody) {
		return
	}
	wb, sourceRef, err := s.loadChartWorkbook(body.Spec.Source, id)
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_spreadsheet", err.Error())
		return
	}
	body.Spec.Source = sourceRef
	computed, err := charts.Compute(wb, body.Spec)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_chart", err.Error())
		return
	}
	title := strings.TrimSpace(body.Title)
	if title == "" {
		title = strings.TrimSpace(body.Spec.Title)
	}
	if title == "" {
		title = computed.Spec.Sheet
	}
	computed.Spec.Title = title
	srcID := ""
	if !strings.HasPrefix(sourceRef, "doc:") {
		srcID = sourceRef
	}
	b, err := s.cfg.Canvas.Add(id, canvas.You, canvas.Chart, title, canvas.Content{Source: srcID, Chart: computed}, body.After)
	if err != nil {
		canvasError(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, b)
}

func (s *api) canvasChartUpdate(w http.ResponseWriter, r *http.Request) {
	id, ok := s.chatID(w, r)
	if !ok {
		return
	}
	cur, err := s.cfg.Canvas.Get(id, r.PathValue("widget"))
	if err != nil {
		canvasError(w, err)
		return
	}
	if cur.Type != canvas.Chart || cur.Content.Chart == nil {
		writeError(w, http.StatusBadRequest, "not_chart", "This widget is not a chart.")
		return
	}
	var body struct {
		Title string      `json:"title"`
		Spec  charts.Spec `json:"spec"`
		Rev   int         `json:"rev"`
	}
	if !readJSONMax(w, r, &body, maxCanvasBody) {
		return
	}
	if strings.TrimSpace(body.Spec.Source) == "" {
		body.Spec.Source = cur.Content.Chart.Spec.Source
	}
	wb, sourceRef, err := s.loadChartWorkbook(body.Spec.Source, id)
	if err != nil {
		writeError(w, http.StatusBadRequest, "bad_spreadsheet", err.Error())
		return
	}
	body.Spec.Source = sourceRef
	computed, err := charts.Compute(wb, body.Spec)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_chart", err.Error())
		return
	}
	title := strings.TrimSpace(body.Title)
	if title == "" {
		title = cur.Title
	}
	computed.Spec.Title = title
	srcID := ""
	if !strings.HasPrefix(sourceRef, "doc:") {
		srcID = sourceRef
	}
	content := canvas.Content{Source: srcID, Chart: computed}
	b, err := s.cfg.Canvas.Edit(id, cur.ID, canvas.You, &title, &content, body.Rev)
	if err != nil {
		canvasError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, b)
}

func (s *api) getChartWidget(w http.ResponseWriter, r *http.Request) (canvas.Widget, bool) {
	id, ok := s.chatID(w, r)
	if !ok {
		return canvas.Widget{}, false
	}
	wgt, err := s.cfg.Canvas.Get(id, r.PathValue("widget"))
	if err != nil {
		canvasError(w, err)
		return canvas.Widget{}, false
	}
	if wgt.Type != canvas.Chart || wgt.Content.Chart == nil {
		writeError(w, http.StatusBadRequest, "not_chart", "This widget is not a chart.")
		return canvas.Widget{}, false
	}
	return wgt, true
}

func (s *api) canvasChartSVG(w http.ResponseWriter, r *http.Request) {
	wgt, ok := s.getChartWidget(w, r)
	if !ok {
		return
	}
	svg := charts.RenderSVG(*wgt.Content.Chart, charts.RenderOptions{
		Theme: r.URL.Query().Get("theme"),
		Title: wgt.Title,
	})
	name := chartSlug(wgt.Title) + ".svg"
	h := w.Header()
	h.Set("Content-Type", "image/svg+xml; charset=utf-8")
	h.Set("Content-Disposition", mime.FormatMediaType("attachment", map[string]string{"filename": name}))
	h.Set("Content-Security-Policy", "default-src 'none'; sandbox")
	w.WriteHeader(http.StatusOK)
	_, _ = io.WriteString(w, svg)
}

func (s *api) canvasChartPNG(w http.ResponseWriter, r *http.Request) {
	wgt, ok := s.getChartWidget(w, r)
	if !ok {
		return
	}
	pngBytes, err := charts.RenderPNG(*wgt.Content.Chart, charts.RenderOptions{
		Theme: r.URL.Query().Get("theme"),
		Title: wgt.Title,
	})
	if err != nil {
		writeError(w, http.StatusInternalServerError, "render", "tona-app could not render the chart PNG.")
		return
	}
	name := chartSlug(wgt.Title) + ".png"
	h := w.Header()
	h.Set("Content-Type", "image/png")
	h.Set("Content-Disposition", mime.FormatMediaType("attachment", map[string]string{"filename": name}))
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(pngBytes)
}

func (s *api) canvasChartInsertNote(w http.ResponseWriter, r *http.Request) {
	if s.cfg.Notes == nil {
		writeError(w, http.StatusServiceUnavailable, "unavailable", "Notes are not configured.")
		return
	}
	wgt, ok := s.getChartWidget(w, r)
	if !ok {
		return
	}
	var body struct {
		Path  string `json:"path"`
		Name  string `json:"name"`
		Theme string `json:"theme"`
	}
	if !readJSONMax(w, r, &body, 8<<10) {
		return
	}
	pngSourceID := ""
	if s.cfg.Sources != nil {
		if pngBytes, err := charts.RenderPNG(*wgt.Content.Chart, charts.RenderOptions{Theme: body.Theme, Title: wgt.Title}); err == nil {
			if src, err := s.cfg.Sources.Add(chartSlug(wgt.Title)+".png", sources.Uploaded, "Chart export", bytes.NewReader(pngBytes)); err == nil {
				pngSourceID = src.ID
			}
		}
	}
	section := formatChartNoteSection(wgt.Title, *wgt.Content.Chart, pngSourceID, strings.TrimSpace(body.Path) != "")
	pg, err := s.writeChartToNote(body.Path, body.Name, wgt.Title, section)
	if err != nil {
		noteError(w, err)
		return
	}
	if s.cfg.Sources != nil {
		if pngSourceID != "" {
			_ = s.cfg.Sources.RecordUse(pngSourceID, sources.Use{Kind: "note", Ref: pg.Path, Title: pg.Name})
		}
		if wgt.Content.Source != "" {
			_ = s.cfg.Sources.RecordUse(wgt.Content.Source, sources.Use{Kind: "note", Ref: pg.Path, Title: pg.Name})
		}
	}
	writeJSON(w, http.StatusOK, map[string]string{"path": pg.Path, "name": pg.Name, "image_source": pngSourceID})
}

func (s *api) writeChartToNote(path, name, fallbackTitle, section string) (notes.Page, error) {
	targetPath := strings.TrimSpace(path)
	if targetPath != "" {
		pg, err := s.cfg.Notes.Page(targetPath)
		if err != nil {
			return notes.Page{}, err
		}
		text := strings.TrimRight(pg.Text, "\n")
		if text != "" {
			text += "\n\n"
		}
		return s.cfg.Notes.Save(pg.Path, text+section, pg.Rev)
	}
	noteName := sanitizeNoteName(name)
	if noteName == "" {
		noteName = sanitizeNoteName(fallbackTitle)
	}
	if noteName == "" {
		noteName = "Chart"
	}
	pg, err := s.cfg.Notes.Create("", noteName, section)
	if errors.Is(err, notes.ErrExists) {
		stamp := time.Now().UTC().Format("150405")
		pg, err = s.cfg.Notes.Create("", noteName+" "+stamp, section)
	}
	return pg, err
}

func formatChartNoteSection(title string, c charts.Computed, pngSourceID string, includeHeading bool) string {
	var sb strings.Builder
	if includeHeading {
		fmt.Fprintf(&sb, "## %s\n\n", strings.TrimSpace(title))
	}
	if pngSourceID != "" {
		fmt.Fprintf(&sb, "![%s](/media/%s)\n\n", strings.NewReplacer("[", "(", "]", ")").Replace(title), pngSourceID)
	}
	if c.Spec.File != "" {
		fmt.Fprintf(&sb, "Source: `%s`", c.Spec.File)
		if c.Spec.Sheet != "" {
			fmt.Fprintf(&sb, " (Sheet: `%s`)", c.Spec.Sheet)
		}
		if c.FilterText != "" {
			fmt.Fprintf(&sb, " · Filter: %s", c.FilterText)
		}
		sb.WriteString("\n\n")
	}
	sb.WriteString(c.MarkdownTable())
	return sb.String()
}

func chartSlug(title string) string {
	var b strings.Builder
	prevDash := false
	for _, r := range strings.ToLower(strings.TrimSpace(title)) {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			b.WriteRune(r)
			prevDash = false
		} else if !prevDash && b.Len() > 0 {
			b.WriteByte('-')
			prevDash = true
		}
		if b.Len() >= 60 {
			break
		}
	}
	out := strings.TrimRight(b.String(), "-")
	if out == "" {
		return "chart"
	}
	return out
}

func sanitizeNoteName(s string) string {
	var b strings.Builder
	for _, r := range strings.TrimSpace(s) {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') ||
			strings.ContainsRune(" -_.,()'", r) {
			b.WriteRune(r)
		}
		if b.Len() >= 68 {
			break
		}
	}
	return strings.TrimSpace(b.String())
}
