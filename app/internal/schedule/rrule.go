// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"
)

// WeekdaySpec is one RFC 5545 BYDAY item, with an optional ordinal (e.g. 1MO = first Monday, -1FR = last Friday).
type WeekdaySpec struct {
	Ord int          // 0 means every matching weekday in the period
	Day time.Weekday // time.Sunday .. time.Saturday
}

// Rule is a parsed RFC 5545 RRULE subset for reminders and recurring jobs.
type Rule struct {
	Freq       string        // DAILY, WEEKLY, MONTHLY, YEARLY
	Interval   int           // >= 1
	ByDay      []WeekdaySpec // optional
	ByMonthDay []int         // optional, 1..31 or -1
	ByMonth    []int         // optional, 1..12
	Count      int           // 0 = unlimited
	Until      time.Time     // zero = unlimited
}

var dayCodes = []struct {
	code string
	day  time.Weekday
	name string
}{
	{"MO", time.Monday, "Monday"},
	{"TU", time.Tuesday, "Tuesday"},
	{"WE", time.Wednesday, "Wednesday"},
	{"TH", time.Thursday, "Thursday"},
	{"FR", time.Friday, "Friday"},
	{"SA", time.Saturday, "Saturday"},
	{"SU", time.Sunday, "Sunday"},
}

// ParseRule parses and validates an RFC 5545 RRULE string (with or without a leading "RRULE:").
func ParseRule(raw string) (Rule, error) {
	s := strings.TrimSpace(raw)
	s = strings.TrimPrefix(s, "RRULE:")
	if s == "" || len(s) > MaxRRule {
		return Rule{}, fmt.Errorf("%w: empty or oversized RRULE", ErrInvalid)
	}
	r := Rule{Interval: 1}
	for part := range strings.SplitSeq(s, ";") {
		if part == "" {
			continue
		}
		k, v, ok := strings.Cut(part, "=")
		if !ok || v == "" {
			return Rule{}, fmt.Errorf("%w: bad RRULE part %q", ErrInvalid, part)
		}
		if err := applyRulePart(&r, strings.ToUpper(k), strings.ToUpper(v)); err != nil {
			return Rule{}, err
		}
	}
	if r.Freq == "" {
		return Rule{}, fmt.Errorf("%w: RRULE requires FREQ", ErrInvalid)
	}
	return r, nil
}

var rulePartParsers = map[string]func(*Rule, string) error{
	"FREQ":       applyFreq,
	"INTERVAL":   applyInterval,
	"BYDAY":      applyByDay,
	"BYMONTHDAY": applyByMonthDay,
	"BYMONTH":    applyByMonth,
	"COUNT":      applyCount,
	"UNTIL":      applyUntil,
	"WKST":       applyWkst,
}

func applyRulePart(r *Rule, k, v string) error {
	fn, ok := rulePartParsers[k]
	if !ok {
		return fmt.Errorf("%w: unsupported RRULE key %q", ErrInvalid, k)
	}
	return fn(r, v)
}

func applyFreq(r *Rule, v string) error {
	if v != "DAILY" && v != "WEEKLY" && v != "MONTHLY" && v != "YEARLY" {
		return fmt.Errorf("%w: unsupported FREQ %q", ErrInvalid, v)
	}
	r.Freq = v
	return nil
}

func applyInterval(r *Rule, v string) error {
	n, err := strconv.Atoi(v)
	if err != nil || n < 1 || n > 1000 {
		return fmt.Errorf("%w: bad INTERVAL %q", ErrInvalid, v)
	}
	r.Interval = n
	return nil
}

func applyByDay(r *Rule, v string) error {
	specs, err := parseByDay(v)
	if err != nil {
		return err
	}
	r.ByDay = specs
	return nil
}

func applyByMonthDay(r *Rule, v string) error {
	days, err := parseIntList(v, -1, 31, true)
	if err != nil {
		return err
	}
	r.ByMonthDay = days
	return nil
}

func applyByMonth(r *Rule, v string) error {
	months, err := parseIntList(v, 1, 12, false)
	if err != nil {
		return err
	}
	r.ByMonth = months
	return nil
}

func applyCount(r *Rule, v string) error {
	n, err := strconv.Atoi(v)
	if err != nil || n < 1 || n > 100000 {
		return fmt.Errorf("%w: bad COUNT %q", ErrInvalid, v)
	}
	r.Count = n
	return nil
}

func applyUntil(r *Rule, v string) error {
	u, err := parseUntil(v)
	if err != nil {
		return err
	}
	r.Until = u
	return nil
}

func applyWkst(_ *Rule, v string) error {
	if _, ok := parseDayCode(v); !ok {
		return fmt.Errorf("%w: bad WKST %q", ErrInvalid, v)
	}
	return nil
}

func parseByDay(v string) ([]WeekdaySpec, error) {
	var out []WeekdaySpec
	for item := range strings.SplitSeq(v, ",") {
		if len(item) < 2 {
			return nil, fmt.Errorf("%w: bad BYDAY %q", ErrInvalid, item)
		}
		code := item[len(item)-2:]
		day, ok := parseDayCode(code)
		if !ok {
			return nil, fmt.Errorf("%w: bad BYDAY %q", ErrInvalid, item)
		}
		ord := 0
		if len(item) > 2 {
			n, err := strconv.Atoi(item[:len(item)-2])
			if err != nil || n == 0 || n < -5 || n > 5 {
				return nil, fmt.Errorf("%w: bad BYDAY ordinal %q", ErrInvalid, item)
			}
			ord = n
		}
		out = append(out, WeekdaySpec{Ord: ord, Day: day})
	}
	return out, nil
}

func parseIntList(v string, minVal, maxVal int, forbidZero bool) ([]int, error) {
	var out []int
	for item := range strings.SplitSeq(v, ",") {
		n, err := strconv.Atoi(item)
		if err != nil || n < minVal || n > maxVal || (forbidZero && n == 0) {
			return nil, fmt.Errorf("%w: bad list value %q", ErrInvalid, item)
		}
		out = append(out, n)
	}
	return out, nil
}

func parseUntil(v string) (time.Time, error) {
	for _, layout := range []string{"20060102T150405Z", "20060102T150405", "20060102"} {
		if t, err := time.Parse(layout, v); err == nil {
			return t.UTC(), nil
		}
	}
	return time.Time{}, fmt.Errorf("%w: bad UNTIL %q", ErrInvalid, v)
}

func parseDayCode(code string) (time.Weekday, bool) {
	for _, d := range dayCodes {
		if d.code == code {
			return d.day, true
		}
	}
	return 0, false
}

func dayCode(day time.Weekday) string {
	for _, d := range dayCodes {
		if d.day == day {
			return d.code
		}
	}
	return "MO"
}

func dayName(day time.Weekday) string {
	for _, d := range dayCodes {
		if d.day == day {
			return d.name
		}
	}
	return "Monday"
}

// String formats the rule in canonical RFC 5545 form (without the leading "RRULE:").
func (r Rule) String() string {
	parts := []string{"FREQ=" + r.Freq}
	if r.Interval > 1 {
		parts = append(parts, fmt.Sprintf("INTERVAL=%d", r.Interval))
	}
	if len(r.ByMonth) > 0 {
		parts = append(parts, "BYMONTH="+joinInts(r.ByMonth))
	}
	if len(r.ByMonthDay) > 0 {
		parts = append(parts, "BYMONTHDAY="+joinInts(r.ByMonthDay))
	}
	if len(r.ByDay) > 0 {
		ds := make([]string, len(r.ByDay))
		for i, sp := range r.ByDay {
			if sp.Ord != 0 {
				ds[i] = fmt.Sprintf("%d%s", sp.Ord, dayCode(sp.Day))
			} else {
				ds[i] = dayCode(sp.Day)
			}
		}
		parts = append(parts, "BYDAY="+strings.Join(ds, ","))
	}
	if r.Count > 0 {
		parts = append(parts, fmt.Sprintf("COUNT=%d", r.Count))
	}
	if !r.Until.IsZero() {
		parts = append(parts, "UNTIL="+r.Until.UTC().Format("20060102T150405Z"))
	}
	return strings.Join(parts, ";")
}

func joinInts(xs []int) string {
	s := make([]string, len(xs))
	for i, x := range xs {
		s[i] = strconv.Itoa(x)
	}
	return strings.Join(s, ",")
}

// NextAfter returns the first occurrence of rule anchored at dtstart that is strictly after `after`.
func NextAfter(r Rule, dtstart, after time.Time) (time.Time, bool) {
	loc := dtstart.Location()
	start := dtstart.In(loc)
	limit := after.In(loc)
	hour, min, sec := start.Clock()
	seen := 0
	// Iterate day by day from the start date when COUNT is set; otherwise jump close to `after` for speed.
	cur := time.Date(start.Year(), start.Month(), start.Day(), hour, min, sec, 0, loc)
	if r.Count == 0 && limit.After(cur) {
		cur = jumpNear(r, cur, limit)
	}
	for range scanDays(r) {
		if !r.Until.IsZero() && cur.After(r.Until.In(loc)) {
			return time.Time{}, false
		}
		if matchesRule(r, start, cur) {
			seen++
			if r.Count > 0 && seen > r.Count {
				return time.Time{}, false
			}
			if cur.After(limit) {
				return cur, true
			}
		}
		cur = time.Date(cur.Year(), cur.Month(), cur.Day()+1, hour, min, sec, 0, loc)
	}
	return time.Time{}, false
}

// Day-scan bounds. The floor keeps short rules on the old 12-year window; the cap stops
// impossible rules (Feb 30) after about 400 years of days, a few milliseconds of work.
const (
	minScanDays = 366 * 12
	maxScanDays = 366 * 400
	// Feb 29 recurs at most every 8 years (1896 to 1904), the sparsest date a rule can name,
	// so allow 8 periods per wanted occurrence.
	sparsePeriods = 8
)

var freqPeriodDays = map[string]int64{"DAILY": 1, "WEEKLY": 7, "MONTHLY": 31, "YEARLY": 366}

// scanDays sizes the day-by-day scan from the rule. With COUNT the scan starts at DTSTART
// and must pass occurrence Count+1 to report the end; without COUNT it starts one period
// before `after` (jumpNear) and needs one interval to reach the next occurrence.
func scanDays(r Rule) int {
	period := freqPeriodDays[r.Freq]
	wanted := int64(1)
	if r.Count > 0 {
		wanted = int64(r.Count) + 1
	}
	days := (wanted*int64(r.Interval) + 1) * period * sparsePeriods
	return int(min(max(days, minScanDays), maxScanDays))
}

func jumpNear(r Rule, start, limit time.Time) time.Time {
	hour, min, sec := start.Clock()
	loc := start.Location()
	// Step back a full period before limit so we never skip a valid occurrence in the current period.
	backDays := 7
	switch r.Freq {
	case "DAILY":
		backDays = r.Interval + 1
	case "WEEKLY":
		backDays = 7*r.Interval + 7
	case "MONTHLY":
		backDays = 32
	case "YEARLY":
		backDays = 366
	}
	cand := time.Date(limit.Year(), limit.Month(), limit.Day()-backDays, hour, min, sec, 0, loc)
	if cand.Before(start) {
		return start
	}
	return cand
}

func matchesRule(r Rule, start, cur time.Time) bool {
	if cur.Before(start) {
		return false
	}
	if len(r.ByMonth) > 0 && !slices.Contains(r.ByMonth, int(cur.Month())) {
		return false
	}
	switch r.Freq {
	case "DAILY":
		return daysBetween(start, cur)%r.Interval == 0 && matchesByDaySimple(r.ByDay, cur)
	case "WEEKLY":
		return matchesWeekly(r, start, cur)
	case "MONTHLY":
		return matchesMonthly(r, start, cur)
	case "YEARLY":
		return matchesYearly(r, start, cur)
	}
	return false
}

func matchesWeekly(r Rule, start, cur time.Time) bool {
	if weeksBetween(start, cur)%r.Interval != 0 {
		return false
	}
	if len(r.ByDay) == 0 {
		return cur.Weekday() == start.Weekday()
	}
	return matchesByDaySimple(r.ByDay, cur)
}

func matchesMonthly(r Rule, start, cur time.Time) bool {
	months := (cur.Year()-start.Year())*12 + int(cur.Month()-start.Month())
	return months >= 0 && months%r.Interval == 0 && matchesMonthDay(r, start, cur)
}

func matchesYearly(r Rule, start, cur time.Time) bool {
	years := cur.Year() - start.Year()
	if years < 0 || years%r.Interval != 0 {
		return false
	}
	if len(r.ByMonth) == 0 && cur.Month() != start.Month() {
		return false
	}
	return matchesMonthDay(r, start, cur)
}

func matchesMonthDay(r Rule, start, cur time.Time) bool {
	if len(r.ByDay) > 0 {
		return matchesByDayMonthly(r.ByDay, cur)
	}
	if len(r.ByMonthDay) > 0 {
		last := daysInMonth(cur.Year(), cur.Month())
		for _, d := range r.ByMonthDay {
			if (d > 0 && cur.Day() == d) || (d == -1 && cur.Day() == last) {
				return true
			}
		}
		return false
	}
	return cur.Day() == start.Day()
}

func matchesByDaySimple(specs []WeekdaySpec, cur time.Time) bool {
	if len(specs) == 0 {
		return true
	}
	for _, sp := range specs {
		if sp.Day == cur.Weekday() {
			return true
		}
	}
	return false
}

func matchesByDayMonthly(specs []WeekdaySpec, cur time.Time) bool {
	last := daysInMonth(cur.Year(), cur.Month())
	for _, sp := range specs {
		if sp.Day != cur.Weekday() {
			continue
		}
		if sp.Ord == 0 {
			return true
		}
		if sp.Ord > 0 && (cur.Day()-1)/7+1 == sp.Ord {
			return true
		}
		if sp.Ord < 0 && (last-cur.Day())/7+1 == -sp.Ord {
			return true
		}
	}
	return false
}

func daysBetween(a, b time.Time) int {
	au := time.Date(a.Year(), a.Month(), a.Day(), 0, 0, 0, 0, time.UTC)
	bu := time.Date(b.Year(), b.Month(), b.Day(), 0, 0, 0, 0, time.UTC)
	return int(bu.Sub(au) / (24 * time.Hour))
}

func weeksBetween(a, b time.Time) int {
	aMon := mondayStart(a)
	bMon := mondayStart(b)
	return int(bMon.Sub(aMon) / (7 * 24 * time.Hour))
}

func mondayStart(t time.Time) time.Time {
	offset := (int(t.Weekday()) + 6) % 7
	return time.Date(t.Year(), t.Month(), t.Day()-offset, 0, 0, 0, 0, time.UTC)
}

func daysInMonth(year int, m time.Month) int {
	return time.Date(year, m+1, 0, 0, 0, 0, 0, time.UTC).Day()
}
