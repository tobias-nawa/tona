// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode"
)

var (
	reNormISO   = regexp.MustCompile(`^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$`)
	reNormDMY   = regexp.MustCompile(`^(\d{1,2})[./](\d{1,2})[./](\d{2}|\d{4})$`)
	reDayMonYr  = regexp.MustCompile(`^(\d{1,2})\.?\s+([\p{L}.]+)\s+(\d{4})$`)
	reMonDayYr  = regexp.MustCompile(`^([\p{L}.]+)\s+(\d{1,2}),?\s+(\d{4})$`)
	reDashEuro  = regexp.MustCompile(`^([+-]?\d{1,3}(?:[.\s]\d{3})*|\d+),-{1,2}$`)
	reNumTokens = regexp.MustCompile(`^[+-]?[\d.,\s]+$`)
)

var monthNames = map[string]int{
	"jan": 1, "januar": 1, "january": 1,
	"feb": 2, "februar": 2, "february": 2,
	"mar": 3, "m\u00e4r": 3, "maer": 3, "m\u00e4rz": 3, "maerz": 3, "marz": 3, "march": 3,
	"apr": 4, "april": 4,
	"mai": 5, "may": 5,
	"jun": 6, "juni": 6, "june": 6,
	"jul": 7, "juli": 7, "july": 7,
	"aug": 8, "august": 8,
	"sep": 9, "sept": 9, "september": 9,
	"okt": 10, "oct": 10, "oktober": 10, "october": 10,
	"nov": 11, "november": 11,
	"dez": 12, "dec": 12, "dezember": 12, "december": 12,
}

// ParseDate normalizes German and English dates into ISO YYYY-MM-DD.
func ParseDate(raw string) (string, bool) {
	s := trimPunctSpace(raw)
	if s == "" {
		return "", false
	}
	if m := reNormISO.FindStringSubmatch(s); m != nil {
		return buildISODate(m[1], m[2], m[3])
	}
	if m := reNormDMY.FindStringSubmatch(s); m != nil {
		return buildISODate(expandYear(m[3]), m[2], m[1])
	}
	if m := reDayMonYr.FindStringSubmatch(s); m != nil {
		if mon, ok := lookupMonth(m[2]); ok {
			return buildISODate(m[3], strconv.Itoa(mon), m[1])
		}
	}
	if m := reMonDayYr.FindStringSubmatch(s); m != nil {
		if mon, ok := lookupMonth(m[1]); ok {
			return buildISODate(m[3], strconv.Itoa(mon), m[2])
		}
	}
	return "", false
}

func expandYear(y string) string {
	if len(y) != 2 {
		return y
	}
	n, err := strconv.Atoi(y)
	if err != nil {
		return y
	}
	if n >= 70 {
		return strconv.Itoa(1900 + n)
	}
	return strconv.Itoa(2000 + n)
}

func lookupMonth(tok string) (int, bool) {
	k := strings.ToLower(strings.Trim(tok, ".,"))
	m, ok := monthNames[k]
	return m, ok
}

func buildISODate(ys, ms, ds string) (string, bool) {
	y, err1 := strconv.Atoi(ys)
	m, err2 := strconv.Atoi(ms)
	d, err3 := strconv.Atoi(ds)
	if err1 != nil || err2 != nil || err3 != nil || y < 1900 || y > 2100 || m < 1 || m > 12 || d < 1 || d > 31 {
		return "", false
	}
	t := time.Date(y, time.Month(m), d, 0, 0, 0, 0, time.UTC)
	if t.Year() != y || int(t.Month()) != m || t.Day() != d {
		return "", false
	}
	return fmt.Sprintf("%04d-%02d-%02d", y, m, d), true
}

// ParseAmount parses German and English currency amounts (148,50 / 148.50 / 1.234,56 / 1,234.56 / 148,-).
func ParseAmount(raw string) (string, float64, bool) {
	s := stripCurrencyTokens(raw)
	if s == "" {
		return "", 0, false
	}
	if m := reDashEuro.FindStringSubmatch(s); m != nil {
		digits := strings.NewReplacer(".", "", " ", "").Replace(m[1])
		v, err := strconv.ParseFloat(digits, 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			return "", 0, false
		}
		return fmt.Sprintf("%.2f", v), v, true
	}
	if !reNumTokens.MatchString(s) {
		return "", 0, false
	}
	norm, ok := normalizeDecimalString(s)
	if !ok {
		return "", 0, false
	}
	v, err := strconv.ParseFloat(norm, 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return "", 0, false
	}
	return fmt.Sprintf("%.2f", v), v, true
}

func stripCurrencyTokens(raw string) string {
	s := strings.TrimSpace(raw)
	s = strings.NewReplacer("\u00a0", " ", "\u202f", " ").Replace(s)
	for _, tok := range []string{"EUR", "USD", "CHF", "GBP", "eur", "usd", "chf", "gbp", "Euro", "euro", "US$", "Fr.", "€", "$", "£"} {
		s = strings.ReplaceAll(s, tok, "")
	}
	s = strings.Trim(s, " \t\r\n:;()")
	// Collapse space between sign and digits ("- 42,50" -> "-42,50").
	if strings.HasPrefix(s, "- ") || strings.HasPrefix(s, "+ ") {
		s = s[:1] + strings.TrimSpace(s[1:])
	}
	return s
}

func normalizeDecimalString(s string) (string, bool) {
	sign := ""
	if strings.HasPrefix(s, "-") || strings.HasPrefix(s, "+") {
		sign = s[:1]
		s = s[1:]
	}
	s = strings.ReplaceAll(s, " ", "")
	if s == "" || !hasDigit(s) {
		return "", false
	}
	lastDot := strings.LastIndexByte(s, '.')
	lastCom := strings.LastIndexByte(s, ',')
	switch {
	case lastDot >= 0 && lastCom >= 0:
		norm, ok := parseBothSeps(s, lastDot, lastCom)
		if !ok {
			return "", false
		}
		return sign + norm, true
	case lastCom >= 0:
		norm, ok := parseSingleSep(s, ',')
		if !ok {
			return "", false
		}
		return sign + norm, true
	case lastDot >= 0:
		norm, ok := parseSingleSep(s, '.')
		if !ok {
			return "", false
		}
		return sign + norm, true
	default:
		return sign + s, true
	}
}

func parseBothSeps(s string, lastDot, lastCom int) (string, bool) {
	if lastCom > lastDot {
		if strings.Count(s, ",") != 1 || !validThousandsGroups(s[:lastCom], '.') {
			return "", false
		}
		return strings.ReplaceAll(strings.ReplaceAll(s, ".", ""), ",", "."), true
	}
	if strings.Count(s, ".") != 1 || !validThousandsGroups(s[:lastDot], ',') {
		return "", false
	}
	return strings.ReplaceAll(s, ",", ""), true
}

func parseSingleSep(s string, sep byte) (string, bool) {
	parts := strings.Split(s, string(sep))
	if len(parts) > 2 {
		if !validThousandsGroups(s, sep) {
			return "", false
		}
		return strings.Join(parts, ""), true
	}
	if parts[0] == "" || parts[1] == "" {
		return "", false
	}
	frac := parts[1]
	if len(frac) == 3 && len(parts[0]) >= 1 && len(parts[0]) <= 3 && parts[0] != "0" {
		return parts[0] + frac, true
	}
	return parts[0] + "." + frac, true
}

func validThousandsGroups(s string, sep byte) bool {
	parts := strings.Split(s, string(sep))
	if len(parts) < 2 || len(parts[0]) < 1 || len(parts[0]) > 3 {
		return false
	}
	for _, p := range parts[1:] {
		if len(p) != 3 {
			return false
		}
	}
	return true
}

func hasDigit(s string) bool {
	for _, r := range s {
		if r >= '0' && r <= '9' {
			return true
		}
	}
	return false
}

// NormalizeCurrency maps currency symbols and names to 3-letter ISO codes.
func NormalizeCurrency(raw string) string {
	s := strings.ToUpper(strings.Trim(strings.TrimSpace(raw), ".,:;()"))
	switch s {
	case "€", "EURO", "EUR":
		return "EUR"
	case "$", "US$", "USD":
		return "USD"
	case "£", "GBP":
		return "GBP"
	case "CHF", "SFR", "FR":
		return "CHF"
	}
	if len(s) == 3 && isASCIIUpper(s) {
		return s
	}
	return ""
}

func isASCIIUpper(s string) bool {
	for _, r := range s {
		if r < 'A' || r > 'Z' {
			return false
		}
	}
	return true
}

// NormalizeText lowercases and collapses whitespace for deterministic string grounding.
func NormalizeText(s string) string {
	fields := strings.FieldsFunc(strings.ToLower(s), unicode.IsSpace)
	return strings.Join(fields, " ")
}

func trimPunctSpace(s string) string {
	return strings.TrimFunc(strings.TrimSpace(s), func(r rune) bool {
		return r == ',' || r == ';' || r == ':' || r == '(' || r == ')' || r == '[' || r == ']'
	})
}

func stripOuterPunct(s string) string {
	return strings.TrimFunc(strings.ToLower(s), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r)
	})
}
