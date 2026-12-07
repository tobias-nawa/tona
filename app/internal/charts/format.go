// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package charts

import (
	"fmt"
	"math"
	"math/big"
	"strconv"
	"strings"
)

// parseExactNumber parses US/European decimal numbers, currency symbols, accounting negatives, and percentages into big.Rat.
func parseExactNumber(raw string) (*big.Rat, string, bool) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return nil, "", false
	}
	unit := detectUnit(s)
	neg := false
	if strings.HasPrefix(s, "(") && strings.HasSuffix(s, ")") {
		neg = true
		s = strings.TrimSpace(s[1 : len(s)-1])
	}
	s = stripUnitTokens(s)
	if strings.HasPrefix(s, "-") {
		neg = !neg
		s = strings.TrimSpace(s[1:])
	} else if strings.HasPrefix(s, "+") {
		s = strings.TrimSpace(s[1:])
	}
	norm, ok := normalizeDecimal(s)
	if !ok {
		return nil, "", false
	}
	if neg {
		norm = "-" + norm
	}
	rat, ok := new(big.Rat).SetString(norm)
	if !ok {
		return nil, "", false
	}
	return rat, unit, true
}

func detectUnit(s string) string {
	u := strings.ToUpper(s)
	switch {
	case strings.Contains(s, "€") || strings.Contains(u, "EUR"):
		return "EUR"
	case strings.Contains(s, "$") || strings.Contains(u, "USD"):
		return "USD"
	case strings.Contains(s, "£") || strings.Contains(u, "GBP"):
		return "GBP"
	case strings.Contains(u, "CHF"):
		return "CHF"
	case strings.HasSuffix(strings.TrimSpace(s), "%"):
		return "%"
	default:
		return ""
	}
}

func stripUnitTokens(s string) string {
	repl := strings.NewReplacer(
		"€", "", "$", "", "£", "", "%", "",
		"EUR", "", "eur", "", "USD", "", "usd", "",
		"GBP", "", "gbp", "", "CHF", "", "chf", "",
		"\u00a0", "", " ", "",
	)
	return strings.TrimSpace(repl.Replace(s))
}

func normalizeDecimal(s string) (string, bool) {
	if s == "" {
		return "", false
	}
	lastDot := strings.LastIndexByte(s, '.')
	lastComma := strings.LastIndexByte(s, ',')
	switch {
	case lastComma >= 0 && lastDot >= 0:
		if lastComma > lastDot {
			s = strings.ReplaceAll(s, ".", "")
			s = strings.ReplaceAll(s, ",", ".")
		} else {
			s = strings.ReplaceAll(s, ",", "")
		}
	case lastComma >= 0:
		after := len(s) - lastComma - 1
		if strings.Count(s, ",") == 1 && after != 3 {
			s = strings.ReplaceAll(s, ",", ".")
		} else {
			s = strings.ReplaceAll(s, ",", "")
		}
	}
	if _, err := strconv.ParseFloat(s, 64); err != nil {
		return "", false
	}
	return s, true
}

// MarkdownTable formats the computed chart values as a plain Markdown table for note insertion and tool responses.
func (c *Computed) MarkdownTable() string {
	var sb strings.Builder
	sb.WriteString("| " + mdCell(c.Spec.X))
	for _, s := range c.Series {
		sb.WriteString(" | " + mdCell(s.Name))
	}
	sb.WriteString(" |\n|" + strings.Repeat(" --- |", len(c.Series)+1) + "\n")
	for i, cat := range c.Categories {
		sb.WriteString("| " + mdCell(cat))
		for _, s := range c.Series {
			sb.WriteString(" | " + FormatValue(s.Values[i], c.Spec.Unit))
		}
		sb.WriteString(" |\n")
	}
	return sb.String()
}

// FormatValue formats a numeric value cleanly with optional unit.
func FormatValue(v float64, unit string) string {
	num := FormatNumber(v)
	switch unit {
	case "":
		return num
	case "%":
		return num + "%"
	default:
		return num + " " + unit
	}
}

// FormatNumber formats a float with clean precision and thousands separators.
func FormatNumber(v float64) string {
	if math.Abs(v) < 1e-9 {
		return "0"
	}
	neg := v < 0
	abs := math.Abs(v)
	var raw string
	if math.Abs(abs-math.Round(abs)) < 1e-6 {
		raw = strconv.FormatInt(int64(math.Round(abs)), 10)
	} else {
		raw = strings.TrimRight(strings.TrimRight(fmt.Sprintf("%.2f", abs), "0"), ".")
	}
	intPart, fracPart, hasFrac := strings.Cut(raw, ".")
	if len(intPart) > 3 {
		var b strings.Builder
		rem := len(intPart) % 3
		if rem > 0 {
			b.WriteString(intPart[:rem])
		}
		for i := rem; i < len(intPart); i += 3 {
			if b.Len() > 0 {
				b.WriteByte(',')
			}
			b.WriteString(intPart[i : i+3])
		}
		intPart = b.String()
	}
	if hasFrac {
		intPart += "." + fracPart
	}
	if neg {
		return "-" + intPart
	}
	return intPart
}

// FormatTick formats an axis tick compactly (e.g. 12.5k, 1.2M) to avoid clutter.
func FormatTick(v float64) string {
	if math.Abs(v) < 1e-9 {
		return "0"
	}
	abs := math.Abs(v)
	switch {
	case abs >= 1e9:
		return trimFloat(v/1e9) + "B"
	case abs >= 1e6:
		return trimFloat(v/1e6) + "M"
	case abs >= 1e4:
		return trimFloat(v/1e3) + "k"
	default:
		return FormatNumber(v)
	}
}

func trimFloat(v float64) string {
	return strings.TrimRight(strings.TrimRight(fmt.Sprintf("%.1f", v), "0"), ".")
}

type scale struct {
	min   float64
	max   float64
	step  float64
	ticks []float64
}

func computeScale(series []Series, includeZero bool) scale {
	lo, hi := math.Inf(1), math.Inf(-1)
	for _, s := range series {
		for _, v := range s.Values {
			if v < lo {
				lo = v
			}
			if v > hi {
				hi = v
			}
		}
	}
	if math.IsInf(lo, 1) || math.IsInf(hi, -1) {
		lo, hi = 0, 1
	}
	if includeZero {
		if lo > 0 {
			lo = 0
		}
		if hi < 0 {
			hi = 0
		}
	}
	if hi == lo {
		if hi == 0 {
			hi = 1
		} else {
			hi += math.Abs(hi) * 0.2
		}
	}
	span := niceNum(hi-lo, false)
	step := niceNum(span/4, true)
	minVal := math.Floor(lo/step) * step
	maxVal := math.Ceil(hi/step) * step
	var ticks []float64
	for t := minVal; t <= maxVal+step*0.001; t += step {
		if math.Abs(t) < step*1e-6 {
			t = 0
		}
		ticks = append(ticks, t)
	}
	return scale{min: minVal, max: maxVal, step: step, ticks: ticks}
}

func niceNum(x float64, round bool) float64 {
	if x <= 0 {
		return 1
	}
	exp := math.Floor(math.Log10(x))
	frac := x / math.Pow(10, exp)
	var nice float64
	if round {
		switch {
		case frac < 1.5:
			nice = 1
		case frac < 3:
			nice = 2
		case frac < 7:
			nice = 5
		default:
			nice = 10
		}
	} else {
		switch {
		case frac <= 1:
			nice = 1
		case frac <= 2:
			nice = 2
		case frac <= 5:
			nice = 5
		default:
			nice = 10
		}
	}
	return nice * math.Pow(10, exp)
}
