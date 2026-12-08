// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package charts

import (
	"fmt"
	"math"
	"strings"
	"testing"
)

func TestComputeInlineAndRender(t *testing.T) {
	c, err := ComputeInline(InlineSpec{
		Kind:       KindLine,
		Title:      "5-Day Forecast - Berlin",
		Categories: []string{"Mon", "Tue", "Wed", "Thu", "Fri"},
		Series: []InlineSeries{
			{Name: "High", Values: []float64{17, 19, 21, 18, 16}},
			{Name: "Low", Values: []float64{9, 10, 12, 11, 8}},
		},
		Unit: "°C",
	})
	if err != nil {
		t.Fatalf("ComputeInline: %v", err)
	}
	if c.Spec.Source != "" || c.Spec.File != "" {
		t.Errorf("inline chart should have empty source/file, got %+v", c.Spec)
	}
	if len(c.Categories) != 5 || len(c.Series) != 2 {
		t.Fatalf("unexpected shape: %d cats, %d series", len(c.Categories), len(c.Series))
	}
	svg := RenderSVG(*c, RenderOptions{Theme: "light"})
	if !strings.Contains(svg, "5-Day Forecast - Berlin") || !strings.Contains(svg, "<polyline") {
		t.Errorf("RenderSVG missing expected elements: %s", svg[:min(240, len(svg))])
	}
	pngBytes, err := RenderPNG(*c, RenderOptions{Theme: "dark"})
	if err != nil || len(pngBytes) < 100 {
		t.Fatalf("RenderPNG failed: len=%d err=%v", len(pngBytes), err)
	}
}

func TestComputeInlineValidation(t *testing.T) {
	tooManyCats := make([]string, MaxInlineCategories+1)
	tooManyVals := make([]float64, MaxInlineCategories+1)
	for i := range tooManyCats {
		tooManyCats[i] = fmt.Sprintf("D%d", i+1)
		tooManyVals[i] = float64(i)
	}
	tooManySeries := make([]InlineSeries, MaxSeries+1)
	for i := range tooManySeries {
		tooManySeries[i] = InlineSeries{Name: fmt.Sprintf("S%d", i+1), Values: []float64{1}}
	}

	cases := []struct {
		name string
		spec InlineSpec
	}{
		{"bad kind", InlineSpec{Kind: "pie", Categories: []string{"A"}, Series: []InlineSeries{{Name: "S", Values: []float64{1}}}}},
		{"no categories", InlineSpec{Kind: KindBar, Series: []InlineSeries{{Name: "S", Values: []float64{}}}}},
		{"too many categories", InlineSpec{Kind: KindBar, Categories: tooManyCats, Series: []InlineSeries{{Name: "S", Values: tooManyVals}}}},
		{"empty category", InlineSpec{Kind: KindBar, Categories: []string{"A", "  "}, Series: []InlineSeries{{Name: "S", Values: []float64{1, 2}}}}},
		{"no series", InlineSpec{Kind: KindBar, Categories: []string{"A"}}},
		{"too many series", InlineSpec{Kind: KindBar, Categories: []string{"A"}, Series: tooManySeries}},
		{"empty series name", InlineSpec{Kind: KindBar, Categories: []string{"A"}, Series: []InlineSeries{{Name: " ", Values: []float64{1}}}}},
		{"length mismatch", InlineSpec{Kind: KindBar, Categories: []string{"A", "B"}, Series: []InlineSeries{{Name: "S", Values: []float64{1}}}}},
		{"NaN value", InlineSpec{Kind: KindLine, Categories: []string{"A"}, Series: []InlineSeries{{Name: "S", Values: []float64{math.NaN()}}}}},
		{"Inf value", InlineSpec{Kind: KindLine, Categories: []string{"A"}, Series: []InlineSeries{{Name: "S", Values: []float64{math.Inf(1)}}}}},
		{"bad color", InlineSpec{Kind: KindBar, Categories: []string{"A"}, Series: []InlineSeries{{Name: "S", Values: []float64{1}}}, Colors: []string{"red"}}},
	}
	for _, tc := range cases {
		if _, err := ComputeInline(tc.spec); err == nil {
			t.Errorf("%s: expected error, got nil", tc.name)
		}
	}
}
