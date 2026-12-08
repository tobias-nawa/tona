// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package charts

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

// MaxInlineCategories bounds inline chart category counts so model-supplied charts stay legible.
const MaxInlineCategories = 60

// InlineSeries holds one named numeric series for an inline (non-spreadsheet) chart.
type InlineSeries struct {
	Name   string    `json:"name"`
	Values []float64 `json:"values"`
}

// InlineSpec holds structured chart data passed directly without a backing spreadsheet source.
type InlineSpec struct {
	Kind       string         `json:"kind"`
	Title      string         `json:"title,omitempty"`
	Categories []string       `json:"categories"`
	Series     []InlineSeries `json:"series"`
	Colors     []string       `json:"colors,omitempty"`
	Unit       string         `json:"unit,omitempty"`
}

// ComputeInline validates inline categories and numeric series and builds a Computed chart widget.
func ComputeInline(in InlineSpec) (*Computed, error) {
	kind := strings.ToLower(strings.TrimSpace(in.Kind))
	if !ValidKind(kind) {
		return nil, fmt.Errorf("unsupported chart kind %q (use bar, line, or horizontal_bar)", in.Kind)
	}
	cats, err := cleanInlineCategories(in.Categories)
	if err != nil {
		return nil, err
	}
	colors, err := cleanColors(in.Colors)
	if err != nil {
		return nil, err
	}
	series, err := buildInlineSeries(in.Series, len(cats), colors)
	if err != nil {
		return nil, err
	}
	return &Computed{
		Spec: Spec{
			Kind:   kind,
			Title:  strings.TrimSpace(in.Title),
			Colors: colors,
			Unit:   strings.TrimSpace(in.Unit),
		},
		Categories: cats,
		Series:     series,
		RowCount:   len(cats),
		TotalRows:  len(cats),
	}, nil
}

func cleanInlineCategories(raw []string) ([]string, error) {
	if len(raw) == 0 {
		return nil, errors.New("at least 1 category is required")
	}
	if len(raw) > MaxInlineCategories {
		return nil, fmt.Errorf("too many categories (%d > limit %d)", len(raw), MaxInlineCategories)
	}
	cats := make([]string, len(raw))
	for i, c := range raw {
		trimmed := strings.TrimSpace(c)
		if trimmed == "" {
			return nil, fmt.Errorf("category %d is empty", i+1)
		}
		cats[i] = trimmed
	}
	return cats, nil
}

func cleanColors(raw []string) ([]string, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	out := make([]string, len(raw))
	for i, c := range raw {
		c = strings.TrimSpace(c)
		if c != "" && !ValidColor(c) {
			return nil, fmt.Errorf("invalid color %q (use #RRGGBB)", c)
		}
		out[i] = c
	}
	return out, nil
}

func buildInlineSeries(in []InlineSeries, nCats int, colors []string) ([]Series, error) {
	if len(in) == 0 || len(in) > MaxSeries {
		return nil, fmt.Errorf("specify between 1 and %d series", MaxSeries)
	}
	out := make([]Series, len(in))
	for i, s := range in {
		name := strings.TrimSpace(s.Name)
		if name == "" {
			return nil, fmt.Errorf("series %d name is required", i+1)
		}
		if len(s.Values) != nCats {
			return nil, fmt.Errorf("series %q has %d values, want %d to match categories", name, len(s.Values), nCats)
		}
		vals := make([]float64, nCats)
		for j, v := range s.Values {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return nil, fmt.Errorf("series %q value %d is not a finite number", name, j+1)
			}
			vals[j] = v
		}
		col, custom := resolveColor(colors, i)
		out[i] = Series{Name: name, Color: col, Custom: custom, Values: vals}
	}
	return out, nil
}
