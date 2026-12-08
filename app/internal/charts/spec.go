// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package charts

import (
	"errors"
	"fmt"
	"math"
	"math/big"
	"regexp"
	"strings"
)

// Chart kinds supported by tona-app.
const (
	KindBar           = "bar"
	KindLine          = "line"
	KindHorizontalBar = "horizontal_bar"
)

// Aggregation modes supported when grouping rows by the x column.
const (
	AggSum   = "sum"
	AggAvg   = "avg"
	AggCount = "count"
	AggNone  = "none"
)

// Limits for computed charts so canvas files and SVG/PNG exports stay legible and bounded.
const (
	MaxCategories = 100
	MaxSeries     = 6
	MaxFilters    = 8
)

// DefaultPalette matches app/web/tokens.css (Deep Petrol, Ocean Teal, and calm maritime neutrals).
var DefaultPalette = []string{
	"#0b353a",
	"#0b7a80",
	"#256388",
	"#516c7d",
	"#1a5a62",
	"#64748b",
}

// DarkPalette harmonizes with app/web/dark.css (Nordic Matte Graphite: Sea-Glass Teal + cool slate).
var DarkPalette = []string{
	"#5fa8ad",
	"#8d98aa",
	"#4b828e",
	"#6b7687",
	"#7ab4b8",
	"#a7b0be",
}

var hexColorPattern = regexp.MustCompile(`^#[0-9a-fA-F]{6}$`)

// Filter restricts which spreadsheet rows participate in chart computation.
type Filter struct {
	Column string   `json:"column"`
	Op     string   `json:"op,omitempty"`     // in (default), not_in, eq, neq, contains, gt, gte, lt, lte
	Values []string `json:"values,omitempty"` // for in / not_in
	Value  string   `json:"value,omitempty"`  // for single-value comparisons
}

// Spec describes what chart to compute from a spreadsheet. The model supplies only this specification;
// tona-app computes all numbers deterministically in Go.
type Spec struct {
	Source  string   `json:"source"`            // source ID or "doc:<id>"
	File    string   `json:"file"`              // display file name
	Sheet   string   `json:"sheet"`             // worksheet name
	Kind    string   `json:"kind"`              // bar, line, horizontal_bar
	Title   string   `json:"title,omitempty"`   // chart title
	X       string   `json:"x"`                 // category / x-axis column
	Y       []string `json:"y,omitempty"`       // 1..6 numeric y-series columns (optional for count)
	Agg     string   `json:"agg,omitempty"`     // sum (default), avg, count, none
	Filters []Filter `json:"filters,omitempty"` // optional row filters
	Colors  []string `json:"colors,omitempty"`  // optional custom hex colors (#RRGGBB)
	Unit    string   `json:"unit,omitempty"`    // optional unit or currency label
}

// Series is one computed numeric series aligned 1:1 with Computed.Categories.
type Series struct {
	Name   string    `json:"name"`
	Color  string    `json:"color,omitempty"`
	Custom bool      `json:"custom,omitempty"`
	Values []float64 `json:"values"`
}

// Computed is the exact result stored in a Canvas chart widget and rendered as SVG or PNG.
type Computed struct {
	Spec       Spec     `json:"spec"`
	Categories []string `json:"categories"`
	Series     []Series `json:"series"`
	RowCount   int      `json:"row_count"`
	TotalRows  int      `json:"total_rows"`
	FilterText string   `json:"filter_text,omitempty"`
}

// ValidKind reports whether k is one of the supported chart kinds.
func ValidKind(k string) bool {
	return k == KindBar || k == KindLine || k == KindHorizontalBar
}

// ValidColor reports whether c is a 6-digit hex color such as "#0e7c7b".
func ValidColor(c string) bool {
	return hexColorPattern.MatchString(strings.TrimSpace(c))
}

// Compute evaluates spec deterministically against wb using exact rational arithmetic (math/big.Rat).
func Compute(wb *Workbook, spec Spec) (*Computed, error) {
	sheet, normSpec, err := prepareSpec(wb, spec)
	if err != nil {
		return nil, err
	}
	xIdx, err := findColumn(sheet.Headers, normSpec.X)
	if err != nil {
		return nil, err
	}
	yIdx, yNames, err := resolveYColumns(sheet.Headers, normSpec)
	if err != nil {
		return nil, err
	}
	matched, filterText, err := filterRows(sheet, normSpec.Filters)
	if err != nil {
		return nil, err
	}
	if len(matched) == 0 {
		return nil, errors.New("no rows match the chart filters")
	}
	cats, series, unit, err := aggregate(matched, xIdx, yIdx, yNames, normSpec)
	if err != nil {
		return nil, err
	}
	if normSpec.Unit == "" && unit != "" {
		normSpec.Unit = unit
	}
	return &Computed{
		Spec:       normSpec,
		Categories: cats,
		Series:     series,
		RowCount:   len(matched),
		TotalRows:  len(sheet.Rows),
		FilterText: filterText,
	}, nil
}

func prepareSpec(wb *Workbook, spec Spec) (*Sheet, Spec, error) {
	if wb == nil {
		return nil, Spec{}, errors.New("workbook is required")
	}
	sheet, err := wb.SheetByName(spec.Sheet)
	if err != nil {
		return nil, Spec{}, err
	}
	spec.File = wb.File
	spec.Sheet = sheet.Name
	spec.Kind = strings.ToLower(strings.TrimSpace(spec.Kind))
	if !ValidKind(spec.Kind) {
		return nil, Spec{}, fmt.Errorf("unsupported chart kind %q (use bar, line, or horizontal_bar)", spec.Kind)
	}
	spec.Agg = strings.ToLower(strings.TrimSpace(spec.Agg))
	if spec.Agg == "" {
		spec.Agg = AggSum
	}
	if spec.Agg != AggSum && spec.Agg != AggAvg && spec.Agg != AggCount && spec.Agg != AggNone {
		return nil, Spec{}, fmt.Errorf("unsupported aggregation %q (use sum, avg, count, or none)", spec.Agg)
	}
	if len(spec.Filters) > MaxFilters {
		return nil, Spec{}, fmt.Errorf("at most %d filters are allowed", MaxFilters)
	}
	for i, c := range spec.Colors {
		c = strings.TrimSpace(c)
		if c != "" && !ValidColor(c) {
			return nil, Spec{}, fmt.Errorf("invalid color %q (use #RRGGBB)", c)
		}
		spec.Colors[i] = c
	}
	return sheet, spec, nil
}

func resolveYColumns(headers []string, spec Spec) ([]int, []string, error) {
	if spec.Agg == AggCount && len(spec.Y) == 0 {
		return []int{-1}, []string{"Count"}, nil
	}
	if len(spec.Y) == 0 || len(spec.Y) > MaxSeries {
		return nil, nil, fmt.Errorf("specify between 1 and %d y columns", MaxSeries)
	}
	idxs := make([]int, len(spec.Y))
	names := make([]string, len(spec.Y))
	for i, col := range spec.Y {
		idx, err := findColumn(headers, col)
		if err != nil {
			return nil, nil, err
		}
		idxs[i] = idx
		names[i] = headers[idx]
	}
	return idxs, names, nil
}

func findColumn(headers []string, name string) (int, error) {
	want := strings.TrimSpace(name)
	if want == "" {
		return -1, errors.New("column name is required")
	}
	for i, h := range headers {
		if strings.EqualFold(strings.TrimSpace(h), want) {
			return i, nil
		}
	}
	return -1, fmt.Errorf("column %q not found; available columns: %s", want, strings.Join(headers, ", "))
}

type boundFilter struct {
	colIdx int
	header string
	op     string
	values []string
	num    *big.Rat
}

func filterRows(sheet *Sheet, filters []Filter) ([][]string, string, error) {
	if len(filters) == 0 {
		return sheet.Rows, "", nil
	}
	bound := make([]boundFilter, len(filters))
	parts := make([]string, len(filters))
	for i, f := range filters {
		bf, desc, err := bindFilter(sheet.Headers, f)
		if err != nil {
			return nil, "", err
		}
		bound[i] = bf
		parts[i] = desc
	}
	var out [][]string
	for _, row := range sheet.Rows {
		if matchesAll(row, bound) {
			out = append(out, row)
		}
	}
	return out, strings.Join(parts, "; "), nil
}

func bindFilter(headers []string, f Filter) (boundFilter, string, error) {
	idx, err := findColumn(headers, f.Column)
	if err != nil {
		return boundFilter{}, "", err
	}
	op := strings.ToLower(strings.TrimSpace(f.Op))
	vals := collectFilterValues(f)
	if op == "" {
		if len(f.Values) > 0 {
			op = "in"
		} else {
			op = "eq"
		}
	}
	if len(vals) == 0 {
		return boundFilter{}, "", fmt.Errorf("filter on %q needs a value", headers[idx])
	}
	bf := boundFilter{colIdx: idx, header: headers[idx], op: op, values: vals}
	if op == "gt" || op == "gte" || op == "lt" || op == "lte" {
		rat, _, ok := parseExactNumber(vals[0])
		if !ok {
			return boundFilter{}, "", fmt.Errorf("numeric filter on %q has invalid value %q", headers[idx], vals[0])
		}
		bf.num = rat
	}
	return bf, formatFilterDesc(headers[idx], op, vals), nil
}

func collectFilterValues(f Filter) []string {
	var vals []string
	for _, v := range f.Values {
		if s := strings.TrimSpace(v); s != "" {
			vals = append(vals, s)
		}
	}
	if s := strings.TrimSpace(f.Value); s != "" && len(vals) == 0 {
		vals = append(vals, s)
	}
	return vals
}

func formatFilterDesc(header, op string, vals []string) string {
	switch op {
	case "in", "eq":
		return header + ": " + strings.Join(vals, ", ")
	case "not_in", "neq":
		return header + " excluding " + strings.Join(vals, ", ")
	case "contains":
		return header + " contains " + vals[0]
	default:
		return fmt.Sprintf("%s %s %s", header, op, vals[0])
	}
}

func matchesAll(row []string, filters []boundFilter) bool {
	for _, f := range filters {
		cell := ""
		if f.colIdx < len(row) {
			cell = strings.TrimSpace(row[f.colIdx])
		}
		if !matchFilter(cell, f) {
			return false
		}
	}
	return true
}

func matchFilter(cell string, f boundFilter) bool {
	switch f.op {
	case "in", "eq":
		return anyEqualFold(cell, f.values)
	case "not_in", "neq":
		return !anyEqualFold(cell, f.values)
	case "contains":
		return strings.Contains(strings.ToLower(cell), strings.ToLower(f.values[0]))
	case "gt", "gte", "lt", "lte":
		return matchNumeric(cell, f.op, f.num)
	default:
		return false
	}
}

func anyEqualFold(cell string, vals []string) bool {
	for _, v := range vals {
		if strings.EqualFold(cell, v) {
			return true
		}
	}
	return false
}

func matchNumeric(cell, op string, target *big.Rat) bool {
	rat, _, ok := parseExactNumber(cell)
	if !ok {
		return false
	}
	cmp := rat.Cmp(target)
	switch op {
	case "gt":
		return cmp > 0
	case "gte":
		return cmp >= 0
	case "lt":
		return cmp < 0
	default:
		return cmp <= 0
	}
}

type bucket struct {
	sums   []*big.Rat
	counts []int64
}

func aggregate(rows [][]string, xIdx int, yIdx []int, yNames []string, spec Spec) ([]string, []Series, string, error) {
	if spec.Agg == AggNone {
		return aggregateNone(rows, xIdx, yIdx, yNames, spec)
	}
	order := []string{}
	byKey := map[string]*bucket{}
	detectedUnit := ""
	for _, row := range rows {
		cat := cellVal(row, xIdx)
		if cat == "" {
			continue
		}
		b, ok := byKey[cat]
		if !ok {
			if len(order) >= MaxCategories {
				return nil, nil, "", fmt.Errorf("too many categories (limit %d); filter the data first", MaxCategories)
			}
			b = newBucket(len(yIdx))
			byKey[cat] = b
			order = append(order, cat)
		}
		for sIdx, col := range yIdx {
			if spec.Agg == AggCount {
				if col < 0 || cellVal(row, col) != "" {
					b.counts[sIdx]++
				}
				continue
			}
			rat, unit, ok := parseExactNumber(cellVal(row, col))
			if !ok {
				continue
			}
			if detectedUnit == "" && unit != "" {
				detectedUnit = unit
			}
			b.sums[sIdx].Add(b.sums[sIdx], rat)
			b.counts[sIdx]++
		}
	}
	if len(order) == 0 {
		return nil, nil, "", errors.New("no non-empty categories found in x column")
	}
	cats, series := finalizeSeries(order, byKey, yNames, spec)
	return cats, series, detectedUnit, nil
}

func finalizeSeries(order []string, byKey map[string]*bucket, yNames []string, spec Spec) ([]string, []Series) {
	series := make([]Series, len(yNames))
	for sIdx, name := range yNames {
		vals := make([]float64, len(order))
		for i, cat := range order {
			vals[i] = bucketValue(byKey[cat], sIdx, spec.Agg)
		}
		col, custom := resolveColor(spec.Colors, sIdx)
		series[sIdx] = Series{Name: name, Color: col, Custom: custom, Values: vals}
	}
	return order, series
}

func bucketValue(b *bucket, sIdx int, agg string) float64 {
	if agg == AggCount {
		return float64(b.counts[sIdx])
	}
	if b.counts[sIdx] == 0 {
		return 0
	}
	r := new(big.Rat).Set(b.sums[sIdx])
	if agg == AggAvg {
		r.Quo(r, big.NewRat(b.counts[sIdx], 1))
	}
	return ratToFloat(r)
}

func aggregateNone(rows [][]string, xIdx int, yIdx []int, yNames []string, spec Spec) ([]string, []Series, string, error) {
	if len(rows) > MaxCategories {
		return nil, nil, "", fmt.Errorf("too many rows (%d > %d) for unaggregated chart; aggregate or filter first", len(rows), MaxCategories)
	}
	cats := make([]string, 0, len(rows))
	series := make([]Series, len(yNames))
	for i, name := range yNames {
		col, custom := resolveColor(spec.Colors, i)
		series[i] = Series{Name: name, Color: col, Custom: custom, Values: make([]float64, 0, len(rows))}
	}
	detectedUnit := ""
	for _, row := range rows {
		cat := cellVal(row, xIdx)
		if cat == "" {
			continue
		}
		cats = append(cats, cat)
		for sIdx, col := range yIdx {
			rat, unit, ok := parseExactNumber(cellVal(row, col))
			if !ok {
				series[sIdx].Values = append(series[sIdx].Values, 0)
				continue
			}
			if detectedUnit == "" && unit != "" {
				detectedUnit = unit
			}
			series[sIdx].Values = append(series[sIdx].Values, ratToFloat(rat))
		}
	}
	if len(cats) == 0 {
		return nil, nil, "", errors.New("no non-empty rows found")
	}
	return cats, series, detectedUnit, nil
}

func newBucket(n int) *bucket {
	b := &bucket{sums: make([]*big.Rat, n), counts: make([]int64, n)}
	for i := range b.sums {
		b.sums[i] = new(big.Rat)
	}
	return b
}

func resolveColor(colors []string, idx int) (string, bool) {
	if idx < len(colors) && ValidColor(colors[idx]) {
		return colors[idx], true
	}
	return DefaultPalette[idx%len(DefaultPalette)], false
}

func cellVal(row []string, idx int) string {
	if idx < 0 || idx >= len(row) {
		return ""
	}
	return strings.TrimSpace(row[idx])
}

func ratToFloat(r *big.Rat) float64 {
	f, _ := r.Float64()
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return 0
	}
	return math.Round(f*1e6) / 1e6
}
