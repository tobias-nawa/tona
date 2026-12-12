// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package charts

import (
	"bytes"
	"encoding/xml"
	"image/png"
	"math"
	"strings"
	"testing"
)

func TestComputeScaleExtremeAndNonFiniteRanges(t *testing.T) {
	cases := []struct {
		name        string
		values      []float64
		includeZero bool
	}{
		{name: "ulp_stalled_1e16", values: []float64{1e16, 1e16 + 2}, includeZero: false},
		{name: "ulp_stalled_1e16_zero", values: []float64{1e16, 1e16 + 2}, includeZero: true},
		{name: "ulp_stalled_timestamps", values: []float64{1.7e18, 1.7e18 + 256}, includeZero: false},
		{name: "overflow_span_line", values: []float64{-1e308, 1e308}, includeZero: false},
		{name: "overflow_span_bar", values: []float64{-1e308, 1e308}, includeZero: true},
		{name: "equal_huge_line", values: []float64{1.5e308, 1.5e308}, includeZero: false},
		{name: "equal_huge_bar", values: []float64{1.5e308, 1.5e308}, includeZero: true},
		{name: "equal_max_float64", values: []float64{math.MaxFloat64, math.MaxFloat64}, includeZero: false},
		{name: "subnormal_range_line", values: []float64{1e-322, 2e-322}, includeZero: false},
		{name: "subnormal_range_bar", values: []float64{1e-322, 2e-322}, includeZero: true},
		{name: "equal_smallest_subnormal", values: []float64{math.SmallestNonzeroFloat64, math.SmallestNonzeroFloat64}, includeZero: false},
		{name: "non_finite_mixed", values: []float64{math.NaN(), 10, math.Inf(1), 20, math.Inf(-1)}, includeZero: false},
		{name: "non_finite_only", values: []float64{math.NaN(), math.Inf(1), math.Inf(-1)}, includeZero: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sc := computeScale([]Series{{Name: "S", Values: tc.values}}, tc.includeZero)
			if !isFinite(sc.min) || !isFinite(sc.max) {
				t.Fatalf("non-finite bounds: min=%v max=%v", sc.min, sc.max)
			}
			if sc.max < sc.min {
				t.Fatalf("inverted bounds: min=%v max=%v", sc.min, sc.max)
			}
			if len(sc.ticks) < 2 || len(sc.ticks) > maxScaleTicks {
				t.Fatalf("unexpected tick count %d (want 2..%d): %v", len(sc.ticks), maxScaleTicks, sc.ticks)
			}
			for i, tick := range sc.ticks {
				if !isFinite(tick) {
					t.Fatalf("tick %d is non-finite: %v", i, tick)
				}
				if i > 0 && tick < sc.ticks[i-1] {
					t.Fatalf("ticks not ordered at %d: %v < %v", i, tick, sc.ticks[i-1])
				}
			}
		})
	}
}

func TestScaleFractionOverflowAndEdgeCases(t *testing.T) {
	wide := scale{min: -1e308, max: 1e308}
	assertNear(t, scaleFraction(-1e308, wide), 0, "wide min")
	assertNear(t, scaleFraction(0, wide), 0.5, "wide mid")
	assertNear(t, scaleFraction(1e308, wide), 1, "wide max")
	assertNear(t, scaleFraction(math.NaN(), wide), 0, "wide NaN")
	assertNear(t, scaleFraction(math.Inf(-1), wide), 0, "wide -Inf")
	assertNear(t, scaleFraction(math.Inf(1), wide), 1, "wide +Inf")

	equal := scale{min: math.SmallestNonzeroFloat64, max: math.SmallestNonzeroFloat64}
	assertNear(t, scaleFraction(math.SmallestNonzeroFloat64, equal), 0, "equal bounds")
}

func TestRenderSVGAndPNGExtremeValues(t *testing.T) {
	cases := []struct {
		name   string
		cats   []string
		values []float64
	}{
		{name: "ulp_1e16", cats: []string{"A", "B"}, values: []float64{1e16, 1e16 + 2}},
		{name: "ulp_timestamps", cats: []string{"T0", "T1"}, values: []float64{1.7e18, 1.7e18 + 256}},
		{name: "overflow_span", cats: []string{"Min", "Zero", "Max"}, values: []float64{-1e308, 0, 1e308}},
		{name: "equal_huge", cats: []string{"A", "B"}, values: []float64{1.5e308, 1.5e308}},
		{name: "subnormal", cats: []string{"A", "B"}, values: []float64{1e-322, 2e-322}},
		{name: "non_finite_mixed", cats: []string{"NaN", "Ok", "PosInf", "NegInf"}, values: []float64{math.NaN(), 10, math.Inf(1), math.Inf(-1)}},
		{name: "non_finite_only", cats: []string{"NaN", "Inf"}, values: []float64{math.NaN(), math.Inf(1)}},
	}
	kinds := []string{KindLine, KindBar, KindHorizontalBar}
	for _, tc := range cases {
		for _, kind := range kinds {
			t.Run(tc.name+"_"+kind, func(t *testing.T) {
				c := Computed{
					Spec:       Spec{Kind: kind, Title: tc.name},
					Categories: tc.cats,
					Series:     []Series{{Name: "Series", Values: tc.values}},
				}
				assertValidExtremeRender(t, c)
			})
		}
	}
}

func assertValidExtremeRender(t *testing.T, c Computed) {
	t.Helper()
	svg := RenderSVG(c, RenderOptions{Theme: "light"})
	var parsed any
	if err := xml.Unmarshal([]byte(svg), &parsed); err != nil {
		t.Fatalf("SVG is not valid XML: %v", err)
	}
	for _, bad := range []string{`="NaN"`, `="+Inf"`, `="-Inf"`, `NaN,`, `,NaN`, `+Inf,`, `-Inf,`, "9,223,372,036,854,775,808"} {
		if strings.Contains(svg, bad) {
			t.Errorf("SVG contains invalid coordinate or overflow token %q", bad)
		}
	}
	pngBytes, err := RenderPNG(c, RenderOptions{Theme: "dark"})
	if err != nil {
		t.Fatalf("RenderPNG failed: %v", err)
	}
	if _, err := png.Decode(bytes.NewReader(pngBytes)); err != nil {
		t.Fatalf("png.Decode failed: %v", err)
	}
}

func TestFormatNumberBoundsAndNonFinite(t *testing.T) {
	cases := []struct {
		v    float64
		want string
	}{
		{v: 0, want: "0"},
		{v: 1e-12, want: "0"},
		{v: 12345, want: "12,345"},
		{v: -12345.5, want: "-12,345.5"},
		{v: 1e18, want: "1e+18"},
		{v: 1e19, want: "1e+19"},
		{v: -1e19, want: "-1e+19"},
		{v: 1e300, want: "1e+300"},
		{v: -1e300, want: "-1e+300"},
		{v: math.NaN(), want: "NaN"},
		{v: math.Inf(1), want: "+Inf"},
		{v: math.Inf(-1), want: "-Inf"},
	}
	for _, tc := range cases {
		got := FormatNumber(tc.v)
		if got != tc.want {
			t.Errorf("FormatNumber(%v) = %q, want %q", tc.v, got, tc.want)
		}
		if strings.Contains(got, "9,223,372,036,854,775,808") || strings.Contains(got, "--") {
			t.Errorf("FormatNumber(%v) overflowed: %q", tc.v, got)
		}
	}
}

func TestFormatTickCompactAndNonFinite(t *testing.T) {
	cases := []struct {
		v    float64
		want string
	}{
		{v: 0, want: "0"},
		{v: 500, want: "500"},
		{v: 12500, want: "12.5k"},
		{v: 1.5e6, want: "1.5M"},
		{v: 1.2e9, want: "1.2B"},
		{v: 1e15, want: "1e+15"},
		{v: 1e19, want: "1e+19"},
		{v: -1e19, want: "-1e+19"},
		{v: 1e300, want: "1e+300"},
		{v: -1e300, want: "-1e+300"},
		{v: math.NaN(), want: "NaN"},
		{v: math.Inf(1), want: "+Inf"},
		{v: math.Inf(-1), want: "-Inf"},
	}
	for _, tc := range cases {
		got := FormatTick(tc.v)
		if got != tc.want {
			t.Errorf("FormatTick(%v) = %q, want %q", tc.v, got, tc.want)
		}
		if len(got) > 12 {
			t.Errorf("FormatTick(%v) is not compact (%d chars): %q", tc.v, len(got), got)
		}
	}
}
