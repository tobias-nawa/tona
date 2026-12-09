// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package todos

import (
	"regexp"
	"strings"
	"time"
	"unicode/utf8"
)

var (
	reTag      = regexp.MustCompile(`(?:^|\s)#([\p{L}\p{N}_-]{1,40})`)
	reISODate  = regexp.MustCompile(`\b(\d{4}-\d{2}-\d{2})\b`)
	reToday    = regexp.MustCompile(`(?i)\b(?:today|heute)\b`)
	reTomorrow = regexp.MustCompile(`(?i)\b(?:tomorrow|morgen)\b`)
	reNextWeek = regexp.MustCompile("(?i)\\b(?:next\\s+week|n(?:\u00e4|ae)chste\\s+woche)\\b")
	reWeekday  = regexp.MustCompile(`(?i)\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|montag|dienstag|mittwoch|donnerstag|freitag|samstag|sonntag)\b`)
	reSpaces   = regexp.MustCompile(`\s+`)
)

var weekdayMap = map[string]time.Weekday{
	"monday": time.Monday, "montag": time.Monday,
	"tuesday": time.Tuesday, "dienstag": time.Tuesday,
	"wednesday": time.Wednesday, "mittwoch": time.Wednesday,
	"thursday": time.Thursday, "donnerstag": time.Thursday,
	"friday": time.Friday, "freitag": time.Friday,
	"saturday": time.Saturday, "samstag": time.Saturday,
	"sunday": time.Sunday, "sonntag": time.Sunday,
}

// ParsedQuickAdd holds the extracted task title, due date, bucket, label, and list name.
type ParsedQuickAdd struct {
	Title     string
	DueDate   string
	DueBucket string
	DueLabel  string
	ListName  string
}

// ParseQuickAdd extracts #ListName, ISO dates, and English/German natural date phrases from a quick-add input.
func ParseQuickAdd(raw string, now time.Time, existingLists []string) ParsedQuickAdd {
	if now.IsZero() {
		now = time.Now().UTC()
	}
	today := dateOnly(now)
	text := strings.TrimSpace(raw)
	out := ParsedQuickAdd{DueBucket: BucketNone}

	if m := reTag.FindStringSubmatchIndex(text); len(m) >= 4 {
		tag := text[m[2]:m[3]]
		out.ListName = matchExistingList(tag, existingLists)
		text = strings.TrimSpace(text[:m[0]] + " " + text[m[1]:])
	}
	text, out.DueDate = extractDueDate(text, today)
	out.DueBucket, out.DueLabel = BucketForDate(out.DueDate, now)
	out.Title = cleanSpaces(text)
	return out
}

func extractDueDate(text string, today time.Time) (string, string) {
	if m := reISODate.FindStringSubmatchIndex(text); len(m) >= 4 {
		iso := text[m[2]:m[3]]
		if _, err := time.Parse("2006-01-02", iso); err == nil {
			return stripSpan(text, m[0], m[1]), iso
		}
	}
	if m := reToday.FindStringIndex(text); len(m) == 2 {
		return stripSpan(text, m[0], m[1]), today.Format("2006-01-02")
	}
	if m := reTomorrow.FindStringIndex(text); len(m) == 2 {
		return stripSpan(text, m[0], m[1]), today.AddDate(0, 0, 1).Format("2006-01-02")
	}
	if m := reNextWeek.FindStringIndex(text); len(m) == 2 {
		return stripSpan(text, m[0], m[1]), today.AddDate(0, 0, 7).Format("2006-01-02")
	}
	if m := reWeekday.FindStringSubmatchIndex(text); len(m) >= 4 {
		wd := weekdayMap[strings.ToLower(text[m[2]:m[3]])]
		delta := (int(wd) - int(today.Weekday()) + 7) % 7
		if delta == 0 {
			delta = 7
		}
		return stripSpan(text, m[0], m[1]), today.AddDate(0, 0, delta).Format("2006-01-02")
	}
	return text, ""
}

func stripSpan(s string, start, end int) string {
	return strings.TrimSpace(s[:start] + " " + s[end:])
}

func matchExistingList(tag string, existing []string) string {
	low := strings.ToLower(tag)
	for _, name := range existing {
		if strings.EqualFold(name, tag) {
			return name
		}
	}
	for _, name := range existing {
		if strings.HasPrefix(strings.ToLower(name), low) {
			return name
		}
	}
	return tag
}

// BucketForDate maps an ISO date (YYYY-MM-DD) relative to now into a bucket and concise display label.
func BucketForDate(dueDate string, now time.Time) (string, string) {
	dueDate = strings.TrimSpace(dueDate)
	if dueDate == "" {
		return BucketNone, ""
	}
	due, err := time.Parse("2006-01-02", dueDate)
	if err != nil {
		return BucketNone, ""
	}
	if now.IsZero() {
		now = time.Now().UTC()
	}
	today := dateOnly(now)
	days := int(due.Sub(today).Hours() / 24)
	switch {
	case days < -1:
		return BucketOverdue, formatShortDate(due, today)
	case days == -1:
		return BucketOverdue, "Yesterday"
	case days == 0:
		return BucketToday, "Today"
	case days == 1:
		return BucketTomorrow, "Tomorrow"
	default:
		return BucketWeek, formatShortDate(due, today)
	}
}

// DateForBucket converts a symbolic bucket ("today", "tomorrow", "week", "none") to a concrete ISO date.
func DateForBucket(bucket string, now time.Time) (string, bool) {
	if now.IsZero() {
		now = time.Now().UTC()
	}
	today := dateOnly(now)
	switch strings.ToLower(strings.TrimSpace(bucket)) {
	case BucketToday:
		return today.Format("2006-01-02"), true
	case BucketTomorrow:
		return today.AddDate(0, 0, 1).Format("2006-01-02"), true
	case BucketWeek:
		return today.AddDate(0, 0, 7).Format("2006-01-02"), true
	case BucketNone, "":
		return "", true
	default:
		return "", false
	}
}

func formatShortDate(due, today time.Time) string {
	if due.Year() != today.Year() {
		return due.Format("Jan 2, 2006")
	}
	return due.Format("Jan 2")
}

func dateOnly(t time.Time) time.Time {
	return time.Date(t.Year(), t.Month(), t.Day(), 0, 0, 0, 0, time.UTC)
}

func cleanSpaces(s string) string {
	return strings.TrimSpace(reSpaces.ReplaceAllString(s, " "))
}

func cleanTitle(raw string) (string, error) {
	s := cleanSpaces(raw)
	if s == "" || utf8.RuneCountInString(s) > MaxTitle {
		return "", ErrInvalid
	}
	return s, nil
}

func cleanListName(raw string) (string, error) {
	s := cleanSpaces(raw)
	if s == "" {
		return "", nil
	}
	if utf8.RuneCountInString(s) > MaxListName {
		return "", ErrInvalid
	}
	return s, nil
}

func cleanSubtasks(in []Subtask) ([]Subtask, error) {
	if len(in) > MaxSubtasks {
		return nil, ErrInvalid
	}
	out := make([]Subtask, 0, len(in))
	for _, st := range in {
		txt := cleanSpaces(st.Text)
		if txt == "" {
			continue
		}
		if utf8.RuneCountInString(txt) > MaxTitle {
			return nil, ErrInvalid
		}
		out = append(out, Subtask{Text: txt, Done: st.Done})
	}
	return out, nil
}
