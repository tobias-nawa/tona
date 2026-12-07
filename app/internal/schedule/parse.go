// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// ParsedWhen is the result of parsing a plain-words schedule expression (e.g. "every first Monday 9:00").
type ParsedWhen struct {
	DueAt     time.Time `json:"due_at"`
	DTStart   time.Time `json:"dtstart"`
	RRule     string    `json:"rrule,omitempty"`
	Summary   string    `json:"summary"`
	NextLabel string    `json:"next_label"`
}

var (
	reClock   = regexp.MustCompile(`(?i)(?:^|\s)(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?(?:\s|$)`)
	reRelIn   = regexp.MustCompile(`(?i)^in\s+(\d+)\s+(m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)$`)
	reISO     = regexp.MustCompile(`\b(\d{4})-(\d{2})-(\d{2})\b`)
	reDayMon  = regexp.MustCompile(`(?i)\b(\d{1,2})(?:st|nd|rd|th)?\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*(?:\s+(\d{4}))?\b`)
	reMonDay  = regexp.MustCompile(`(?i)\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b`)
	reEveryN  = regexp.MustCompile(`(?i)\bevery\s+(\d+)\s+(day|days|week|weeks|month|months|year|years)\b`)
	reOrdDay  = regexp.MustCompile(`(?i)\b(first|1st|second|2nd|third|3rd|fourth|4th|last)\s+(mon(?:day)?|tue(?:sday)?|wed(?:nesday)?|thu(?:rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)\b`)
	reMonthOn = regexp.MustCompile(`(?i)\b(?:on\s+(?:the\s+)?)?(\d{1,2})(?:st|nd|rd|th)\b`)
)

// ParseWhen interprets plain English schedule text (or a raw RRULE) relative to now.
func ParseWhen(raw string, now time.Time) (ParsedWhen, error) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return ParsedWhen{}, fmt.Errorf("%w: empty schedule", ErrInvalid)
	}
	if strings.HasPrefix(strings.ToUpper(s), "RRULE:") || strings.HasPrefix(strings.ToUpper(s), "FREQ=") {
		return parseRawRRule(s, now)
	}
	if t, err := time.Parse(time.RFC3339, s); err == nil {
		local := t.In(now.Location())
		return buildParsed(local, local, "", "Once, "+FormatWhenDate(local, now)+" "+formatClock(local), now), nil
	}
	if p, ok := parseRelativeIn(s, now); ok {
		return p, nil
	}
	hour, minute, rest, hasTime := extractClock(s)
	if !hasTime {
		hour, minute = 9, 0
	}
	low := strings.ToLower(strings.TrimSpace(rest))
	if p, ok, err := parseRecurring(low, hour, minute, now); ok || err != nil {
		return p, err
	}
	return parseOneOff(low, hour, minute, hasTime, now)
}

func parseRawRRule(raw string, now time.Time) (ParsedWhen, error) {
	r, err := ParseRule(raw)
	if err != nil {
		return ParsedWhen{}, err
	}
	loc := now.Location()
	dtstart := time.Date(now.Year(), now.Month(), now.Day(), 9, 0, 0, 0, loc)
	next, ok := NextAfter(r, dtstart, now)
	if !ok {
		return ParsedWhen{}, fmt.Errorf("%w: no upcoming occurrence for rule", ErrInvalid)
	}
	return buildParsed(next, dtstart, r.String(), FormatRule(r, next), now), nil
}

func parseRelativeIn(s string, now time.Time) (ParsedWhen, bool) {
	m := reRelIn.FindStringSubmatch(s)
	if m == nil {
		return ParsedWhen{}, false
	}
	n, err := strconv.Atoi(m[1])
	if err != nil || n < 1 || n > 10000 {
		return ParsedWhen{}, false
	}
	unit := strings.ToLower(m[2])
	var due time.Time
	switch unit[0] {
	case 'm':
		due = now.Add(time.Duration(n) * time.Minute).Truncate(time.Minute)
	case 'h':
		due = now.Add(time.Duration(n) * time.Hour).Truncate(time.Minute)
	default:
		due = now.AddDate(0, 0, n)
	}
	return buildParsed(due, due, "", "Once, "+FormatWhenDate(due, now)+" "+formatClock(due), now), true
}

func extractClock(s string) (int, int, string, bool) {
	// Find a time token like "9:00", "14:30", "at 9", "9am", "9:30 pm". Avoid bare day numbers without colon/am/pm/at.
	idxs := reClock.FindAllStringSubmatchIndex(s, -1)
	for i := len(idxs) - 1; i >= 0; i-- {
		h, min, ok := parseClockMatch(s, idxs[i])
		if !ok {
			continue
		}
		rest := strings.TrimSpace(s[:idxs[i][0]] + " " + s[idxs[i][1]:])
		return h, min, rest, true
	}
	return 0, 0, s, false
}

func parseClockMatch(s string, m []int) (int, int, bool) {
	whole := s[m[0]:m[1]]
	hasColon := m[4] >= 0
	hasAMPM := m[6] >= 0
	if !hasColon && !hasAMPM && !strings.Contains(strings.ToLower(whole), "at ") {
		return 0, 0, false
	}
	h, _ := strconv.Atoi(s[m[2]:m[3]])
	min := 0
	if hasColon {
		min, _ = strconv.Atoi(s[m[4]:m[5]])
	}
	if hasAMPM {
		h, ok := applyAMPM(h, strings.ToLower(s[m[6]:m[7]]))
		if !ok {
			return 0, 0, false
		}
		return h, min, min >= 0 && min <= 59
	}
	return h, min, h >= 0 && h <= 23 && min >= 0 && min <= 59
}

func applyAMPM(h int, ampm string) (int, bool) {
	if h < 1 || h > 12 {
		return 0, false
	}
	if ampm == "pm" && h != 12 {
		return h + 12, true
	}
	if ampm == "am" && h == 12 {
		return 0, true
	}
	return h, true
}

func parseRecurring(low string, hour, minute int, now time.Time) (ParsedWhen, bool, error) {
	if m := reOrdDay.FindStringSubmatch(low); m != nil {
		day, _ := parseWeekdayWord(m[2])
		r := Rule{Freq: "MONTHLY", Interval: 1, ByDay: []WeekdaySpec{{Ord: parseOrdinal(m[1]), Day: day}}}
		return finishRule(r, hour, minute, now)
	}
	if m := reEveryN.FindStringSubmatch(low); m != nil {
		return parseEveryN(low, m, hour, minute, now)
	}
	if r, ok := matchKeywordRule(low, now); ok {
		return finishRule(r, hour, minute, now)
	}
	if strings.HasPrefix(low, "every ") {
		if r, ok := matchEveryWeekdays(low); ok {
			return finishRule(r, hour, minute, now)
		}
	}
	return ParsedWhen{}, false, nil
}

func matchKeywordRule(low string, now time.Time) (Rule, bool) {
	if strings.Contains(low, "weekday") {
		return Rule{Freq: "WEEKLY", Interval: 1, ByDay: []WeekdaySpec{
			{Day: time.Monday}, {Day: time.Tuesday}, {Day: time.Wednesday}, {Day: time.Thursday}, {Day: time.Friday},
		}}, true
	}
	if low == "daily" || low == "every day" {
		return Rule{Freq: "DAILY", Interval: 1}, true
	}
	if low == "weekly" || low == "every week" {
		return Rule{Freq: "WEEKLY", Interval: 1, ByDay: []WeekdaySpec{{Day: now.Weekday()}}}, true
	}
	if strings.HasPrefix(low, "monthly") || strings.HasPrefix(low, "every month") {
		return buildMonthlyWordRule(low), true
	}
	if strings.HasPrefix(low, "yearly") || strings.HasPrefix(low, "every year") {
		return Rule{Freq: "YEARLY", Interval: 1}, true
	}
	return Rule{}, false
}

func buildMonthlyWordRule(low string) Rule {
	r := Rule{Freq: "MONTHLY", Interval: 1}
	if m := reMonthOn.FindStringSubmatch(low); m != nil {
		if d, _ := strconv.Atoi(m[1]); d >= 1 && d <= 31 {
			r.ByMonthDay = []int{d}
		}
	} else if strings.Contains(low, "last day") {
		r.ByMonthDay = []int{-1}
	}
	return r
}

func matchEveryWeekdays(low string) (Rule, bool) {
	days := findWeekdays(low)
	if len(days) == 0 {
		return Rule{}, false
	}
	specs := make([]WeekdaySpec, len(days))
	for i, d := range days {
		specs[i] = WeekdaySpec{Day: d}
	}
	return Rule{Freq: "WEEKLY", Interval: 1, ByDay: specs}, true
}

func parseEveryN(low string, m []string, hour, minute int, now time.Time) (ParsedWhen, bool, error) {
	n, _ := strconv.Atoi(m[1])
	if n < 1 || n > 100 {
		return ParsedWhen{}, true, fmt.Errorf("%w: interval out of range", ErrInvalid)
	}
	r := Rule{Interval: n}
	switch m[2][0] {
	case 'd':
		r.Freq = "DAILY"
	case 'w':
		r.Freq = "WEEKLY"
		for _, d := range findWeekdays(low) {
			r.ByDay = append(r.ByDay, WeekdaySpec{Day: d})
		}
	case 'm':
		r.Freq = "MONTHLY"
	default:
		r.Freq = "YEARLY"
	}
	return finishRule(r, hour, minute, now)
}

func finishRule(r Rule, hour, minute int, now time.Time) (ParsedWhen, bool, error) {
	loc := now.Location()
	dtstart := time.Date(now.Year(), now.Month(), now.Day(), hour, minute, 0, 0, loc)
	next, ok := NextAfter(r, dtstart, now)
	if !ok {
		return ParsedWhen{}, true, fmt.Errorf("%w: could not compute next occurrence", ErrInvalid)
	}
	return buildParsed(next, dtstart, r.String(), FormatRule(r, next), now), true, nil
}

func parseOneOff(low string, hour, minute int, hasTime bool, now time.Time) (ParsedWhen, error) {
	loc := now.Location()
	if low == "" && hasTime {
		cand := time.Date(now.Year(), now.Month(), now.Day(), hour, minute, 0, 0, loc)
		if !cand.After(now) {
			cand = cand.AddDate(0, 0, 1)
		}
		return buildParsed(cand, cand, "", "Once, "+FormatWhenDate(cand, now)+" "+formatClock(cand), now), nil
	}
	if low == "today" {
		cand := time.Date(now.Year(), now.Month(), now.Day(), hour, minute, 0, 0, loc)
		return buildParsed(cand, cand, "", "Once, "+FormatWhenDate(cand, now)+" "+formatClock(cand), now), nil
	}
	if low == "tomorrow" {
		cand := time.Date(now.Year(), now.Month(), now.Day()+1, hour, minute, 0, 0, loc)
		return buildParsed(cand, cand, "", "Once, "+FormatWhenDate(cand, now)+" "+formatClock(cand), now), nil
	}
	if d, ok := parseDateWord(low, hour, minute, now); ok {
		return buildParsed(d, d, "", "Once, "+FormatWhenDate(d, now)+" "+formatClock(d), now), nil
	}
	trimmed := strings.TrimPrefix(low, "next ")
	if wd, ok := parseWeekdayWord(trimmed); ok {
		daysAhead := (int(wd) - int(now.Weekday()) + 7) % 7
		cand := time.Date(now.Year(), now.Month(), now.Day()+daysAhead, hour, minute, 0, 0, loc)
		if !cand.After(now) {
			cand = cand.AddDate(0, 0, 7)
		}
		return buildParsed(cand, cand, "", "Once, "+FormatWhenDate(cand, now)+" "+formatClock(cand), now), nil
	}
	return ParsedWhen{}, fmt.Errorf("%w: could not understand %q", ErrInvalid, low)
}

func parseDateWord(low string, hour, minute int, now time.Time) (time.Time, bool) {
	loc := now.Location()
	if m := reISO.FindStringSubmatch(low); m != nil {
		y, _ := strconv.Atoi(m[1])
		mo, _ := strconv.Atoi(m[2])
		d, _ := strconv.Atoi(m[3])
		if mo >= 1 && mo <= 12 && d >= 1 && d <= daysInMonth(y, time.Month(mo)) {
			return time.Date(y, time.Month(mo), d, hour, minute, 0, 0, loc), true
		}
	}
	var day, year int
	var monStr string
	if m := reDayMon.FindStringSubmatch(low); m != nil {
		day, _ = strconv.Atoi(m[1])
		monStr = m[2]
		year, _ = strconv.Atoi(m[3])
	} else if m := reMonDay.FindStringSubmatch(low); m != nil {
		monStr = m[1]
		day, _ = strconv.Atoi(m[2])
		year, _ = strconv.Atoi(m[3])
	} else {
		return time.Time{}, false
	}
	mo, ok := parseMonthWord(monStr)
	if !ok || day < 1 {
		return time.Time{}, false
	}
	y := year
	if y == 0 {
		y = now.Year()
	}
	if day > daysInMonth(y, mo) {
		return time.Time{}, false
	}
	cand := time.Date(y, mo, day, hour, minute, 0, 0, loc)
	if year == 0 && !cand.After(now) {
		cand = time.Date(y+1, mo, day, hour, minute, 0, 0, loc)
	}
	return cand, true
}

func buildParsed(due, dtstart time.Time, rrule, summary string, now time.Time) ParsedWhen {
	return ParsedWhen{
		DueAt:     due,
		DTStart:   dtstart,
		RRule:     rrule,
		Summary:   summary,
		NextLabel: FormatWhenDate(due, now) + ", " + formatClock(due),
	}
}

// FormatWhenDate formats a due date concisely as in the design (e.g. "Fri 5 Dec", "15 Dec", "Today").
func FormatWhenDate(t, now time.Time) string {
	if t.IsZero() {
		return ""
	}
	lt := t.In(now.Location())
	ln := now.In(now.Location())
	if lt.Year() == ln.Year() && lt.YearDay() == ln.YearDay() {
		return "Today"
	}
	tom := ln.AddDate(0, 0, 1)
	if lt.Year() == tom.Year() && lt.YearDay() == tom.YearDay() {
		return "Tomorrow"
	}
	return lt.Format("Mon 2 Jan")
}

func parseOrdinal(s string) int {
	switch strings.ToLower(s) {
	case "first", "1st":
		return 1
	case "second", "2nd":
		return 2
	case "third", "3rd":
		return 3
	case "fourth", "4th":
		return 4
	case "last":
		return -1
	default:
		return 1
	}
}

func parseWeekdayWord(s string) (time.Weekday, bool) {
	switch strings.ToLower(strings.Trim(s, ",.")) {
	case "mon", "monday":
		return time.Monday, true
	case "tue", "tues", "tuesday":
		return time.Tuesday, true
	case "wed", "wednesday":
		return time.Wednesday, true
	case "thu", "thur", "thurs", "thursday":
		return time.Thursday, true
	case "fri", "friday":
		return time.Friday, true
	case "sat", "saturday":
		return time.Saturday, true
	case "sun", "sunday":
		return time.Sunday, true
	}
	return 0, false
}

func findWeekdays(low string) []time.Weekday {
	var out []time.Weekday
	seen := map[time.Weekday]bool{}
	for tok := range strings.FieldsSeq(strings.ReplaceAll(low, ",", " ")) {
		if wd, ok := parseWeekdayWord(tok); ok && !seen[wd] {
			seen[wd] = true
			out = append(out, wd)
		}
	}
	return out
}

func parseMonthWord(s string) (time.Month, bool) {
	months := map[string]time.Month{
		"jan": time.January, "feb": time.February, "mar": time.March, "apr": time.April,
		"may": time.May, "jun": time.June, "jul": time.July, "aug": time.August,
		"sep": time.September, "oct": time.October, "nov": time.November, "dec": time.December,
	}
	if len(s) < 3 {
		return 0, false
	}
	m, ok := months[strings.ToLower(s[:3])]
	return m, ok
}
