// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package canvas keeps the canvas of a chat: widgets of text, tables, images, audio, transcripts and key points that
// the user or the model adds, changes, moves and deletes. Every change is a version; a deleted widget can come back.
// The canvas of a chat is one file; nothing here takes a path from the user or the model.
package canvas

import (
	"errors"
	"math"
	"strings"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/charts"
)

// Widget types.
const (
	Text       = "text"
	Table      = "table"
	Chart      = "chart"
	Clock      = "clock"
	Image      = "image"
	Audio      = "audio"
	Transcript = "transcript"
	KeyPoints  = "keypoints"
	Calculator = "calculator"
)

// Who made a change.
const (
	You   = "you"
	Model = "model"
)

// Limits of one widget and of one canvas.
const (
	MaxWidgets    = 100
	MaxVersions   = 50 // per widget; the oldest go first
	MaxTitle      = 120
	MaxText       = 64 << 10
	MaxCols       = 12
	MaxRows       = 200
	MaxCell       = 500
	MaxLines      = 5000
	MaxPoints     = 30
	MaxLineText   = 2000
	MaxWho        = 80
	MaxFileBytes  = 8 << 20
	maxTimeSecond = 100 * 3600
)

// Errors the server maps to answers.
var (
	ErrNotFound = errors.New("canvas: no such widget")
	ErrInvalid  = errors.New("canvas: invalid widget")
	ErrConflict = errors.New("canvas: the widget changed meanwhile")
	ErrFull     = errors.New("canvas: too many widgets")
	ErrSource   = errors.New("canvas: no such image or audio source")
	// ErrRestricted is a paired write whose new content points at a source or document the device must not use.
	ErrRestricted = errors.New("canvas: the content uses a restricted source")
)

// Line is one line of a transcript: T is the second it starts at.
type Line struct {
	T    int    `json:"t"`
	Who  string `json:"who,omitempty"`
	Text string `json:"text"`
}

// Point is one key point; T, when set, is the second in the audio it comes from.
type Point struct {
	Text string `json:"text"`
	T    *int   `json:"t,omitempty"`
}

// CalcEntry is one saved calculation in a calculator widget's history.
type CalcEntry struct {
	Expression string `json:"expression"`
	Result     string `json:"result"`
	Note       string `json:"note,omitempty"`
}

// Content holds what a widget shows; the fields that count depend on the widget's type.
type Content struct {
	Text       string           `json:"text,omitempty"`       // text
	Columns    []string         `json:"columns,omitempty"`    // table
	Rows       [][]string       `json:"rows,omitempty"`       // table
	Chart      *charts.Computed `json:"chart,omitempty"`      // chart
	Local      bool             `json:"local,omitempty"`      // chart/widget derived from local scope
	Clock      *ClockState      `json:"clock,omitempty"`      // clock
	Source     string           `json:"source,omitempty"`     // image, audio, chart; transcript: the audio the times refer to
	Caption    string           `json:"caption,omitempty"`    // image, audio
	Lines      []Line           `json:"lines,omitempty"`      // transcript
	Points     []Point          `json:"points,omitempty"`     // key points
	Expression string           `json:"expression,omitempty"` // calculator
	Result     string           `json:"result,omitempty"`     // calculator
	History    []CalcEntry      `json:"history,omitempty"`    // calculator
}

func clip(s string, max int) string {
	s = strings.ToValidUTF8(s, "")
	if utf8.RuneCountInString(s) > max {
		s = string([]rune(s)[:max])
	}
	return s
}

func cleanLine(s string, max int) string {
	return strings.TrimSpace(strings.Map(func(r rune) rune {
		if r < ' ' && r != '\t' || r == 0x7f {
			return -1
		}
		return r
	}, clip(s, max)))
}

// clean checks content for a type and returns it cut to the limits while preserving Local across all widget types.
// SourceKind is "image" or "audio" for the types that name a source; check is told the source id and kind and says
// whether it exists as such.
func clean(typ string, c Content, check func(id, kind string) bool) (Content, error) {
	out, err := cleanByType(typ, c, check)
	if err != nil {
		return Content{}, err
	}
	out.Local = c.Local
	return out, nil
}

func cleanByType(typ string, c Content, check func(id, kind string) bool) (Content, error) {
	switch typ {
	case Text:
		if strings.TrimSpace(c.Text) == "" || len(c.Text) > MaxText {
			return Content{}, ErrInvalid
		}
		return Content{Text: strings.ToValidUTF8(c.Text, "")}, nil
	case Table:
		return cleanTable(c)
	case Chart:
		return cleanChart(c)
	case Clock:
		return cleanClock(c)
	case Image, Audio:
		if !check(c.Source, typ) {
			return Content{}, ErrSource
		}
		return Content{Source: c.Source, Caption: cleanLine(c.Caption, MaxCell)}, nil
	case Transcript:
		return cleanTranscript(c, check)
	case KeyPoints:
		return cleanPoints(c)
	case Calculator:
		return cleanCalculator(c)
	}
	return Content{}, ErrInvalid
}

func cleanTable(c Content) (Content, error) {
	if len(c.Columns) == 0 || len(c.Columns) > MaxCols || len(c.Rows) > MaxRows {
		return Content{}, ErrInvalid
	}
	out := Content{Columns: make([]string, len(c.Columns)), Rows: make([][]string, 0, len(c.Rows))}
	for i, col := range c.Columns {
		out.Columns[i] = cleanLine(col, MaxCell)
	}
	for _, row := range c.Rows {
		if len(row) > len(c.Columns) {
			return Content{}, ErrInvalid
		}
		cells := make([]string, len(c.Columns)) // short rows are padded
		for i, cell := range row {
			cells[i] = cleanLine(cell, MaxCell)
		}
		out.Rows = append(out.Rows, cells)
	}
	return out, nil
}

func cleanChart(c Content) (Content, error) {
	ch := c.Chart
	if ch == nil || !charts.ValidKind(ch.Spec.Kind) {
		return Content{}, ErrInvalid
	}
	if len(ch.Categories) == 0 || len(ch.Categories) > charts.MaxCategories ||
		len(ch.Series) == 0 || len(ch.Series) > charts.MaxSeries {
		return Content{}, ErrInvalid
	}
	cats := make([]string, len(ch.Categories))
	for i, cat := range ch.Categories {
		cats[i] = cleanLine(cat, MaxCell)
	}
	series, err := cleanChartSeries(ch.Series, len(cats))
	if err != nil {
		return Content{}, err
	}
	spec := ch.Spec
	spec.File = cleanLine(spec.File, MaxCell)
	spec.Sheet = cleanLine(spec.Sheet, MaxCell)
	spec.Title = cleanLine(spec.Title, MaxTitle)
	spec.X = cleanLine(spec.X, MaxCell)
	spec.Unit = cleanLine(spec.Unit, 32)
	src := c.Source
	if src == "" && !strings.HasPrefix(spec.Source, "doc:") {
		src = spec.Source
	}
	cp := &charts.Computed{
		Spec: spec, Categories: cats, Series: series,
		RowCount: ch.RowCount, TotalRows: ch.TotalRows,
		FilterText: cleanLine(ch.FilterText, MaxCell),
	}
	return Content{Chart: cp, Source: src, Local: c.Local}, nil
}

func cleanChartSeries(in []charts.Series, nCats int) ([]charts.Series, error) {
	out := make([]charts.Series, len(in))
	for i, s := range in {
		if len(s.Values) != nCats || (s.Color != "" && !charts.ValidColor(s.Color)) {
			return nil, ErrInvalid
		}
		vals := make([]float64, len(s.Values))
		for j, v := range s.Values {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return nil, ErrInvalid
			}
			vals[j] = v
		}
		out[i] = charts.Series{Name: cleanLine(s.Name, MaxCell), Color: s.Color, Custom: s.Custom, Values: vals}
	}
	return out, nil
}

func cleanTranscript(c Content, check func(id, kind string) bool) (Content, error) {
	if len(c.Lines) == 0 || len(c.Lines) > MaxLines || (c.Source != "" && !check(c.Source, Audio)) {
		return Content{}, ErrInvalid
	}
	out := Content{Source: c.Source, Lines: make([]Line, 0, len(c.Lines))}
	for _, l := range c.Lines {
		text := cleanLine(l.Text, MaxLineText)
		if l.T < 0 || l.T > maxTimeSecond || text == "" {
			return Content{}, ErrInvalid
		}
		out.Lines = append(out.Lines, Line{T: l.T, Who: cleanLine(l.Who, MaxWho), Text: text})
	}
	return out, nil
}

func cleanPoints(c Content) (Content, error) {
	if len(c.Points) == 0 || len(c.Points) > MaxPoints {
		return Content{}, ErrInvalid
	}
	out := Content{Points: make([]Point, 0, len(c.Points))}
	for _, p := range c.Points {
		text := cleanLine(p.Text, MaxLineText)
		if text == "" || (p.T != nil && (*p.T < 0 || *p.T > maxTimeSecond)) {
			return Content{}, ErrInvalid
		}
		out.Points = append(out.Points, Point{Text: text, T: p.T})
	}
	return out, nil
}

func cleanCalculator(c Content) (Content, error) {
	if utf8.RuneCountInString(strings.TrimSpace(c.Expression)) > MaxCalcExpression {
		return Content{}, ErrInvalid
	}
	expr := cleanLine(c.Expression, MaxCalcExpression)
	res := cleanLine(c.Result, MaxCalcResult)
	in := c.History
	if len(in) > MaxCalcHistory {
		in = in[len(in)-MaxCalcHistory:]
	}
	var hist []CalcEntry
	if len(in) > 0 {
		hist = make([]CalcEntry, 0, len(in))
		for _, e := range in {
			if utf8.RuneCountInString(strings.TrimSpace(e.Expression)) > MaxCalcExpression {
				return Content{}, ErrInvalid
			}
			ex := cleanLine(e.Expression, MaxCalcExpression)
			rs := cleanLine(e.Result, MaxCalcResult)
			if ex == "" || rs == "" {
				return Content{}, ErrInvalid
			}
			hist = append(hist, CalcEntry{Expression: ex, Result: rs, Note: cleanLine(e.Note, MaxCalcNote)})
		}
	}
	return Content{Expression: expr, Result: res, History: hist}, nil
}
