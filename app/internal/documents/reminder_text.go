// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

// Reminder text limits of the schedule store (schedule.MaxTitle and schedule.MaxDetails). The
// schedule package imports this one, so the values are repeated here and a schedule test keeps
// them equal.
const (
	ReminderTitleMax   = 120
	ReminderDetailsMax = 500
)

// reminderTitle joins the base title and the amount suffix and keeps the suffix intact by
// shortening the base, because the schedule store rejects titles over its limit.
func reminderTitle(base, suffix string) string {
	base = cleanReminderLine(base)
	suffix = cleanReminderLine(suffix)
	room := ReminderTitleMax - utf8.RuneCountInString(suffix)
	if suffix != "" {
		room--
	}
	if room < 1 {
		return truncateReminder(strings.TrimSpace(base+" "+suffix), ReminderTitleMax)
	}
	base = truncateReminder(base, room)
	return strings.TrimSpace(base + " " + suffix)
}

// reminderDetails collapses whitespace and drops control characters, which the schedule store
// rejects, then caps the length.
func reminderDetails(s string) string {
	return truncateReminder(cleanReminderLine(s), ReminderDetailsMax)
}

func cleanReminderLine(s string) string {
	if !utf8.ValidString(s) {
		s = strings.ToValidUTF8(s, "")
	}
	s = strings.Map(func(r rune) rune {
		if unicode.IsSpace(r) {
			return ' '
		}
		if unicode.IsControl(r) || unicode.Is(unicode.Cf, r) {
			return -1
		}
		return r
	}, s)
	return strings.Join(strings.Fields(s), " ")
}

func truncateReminder(s string, limit int) string {
	if utf8.RuneCountInString(s) <= limit {
		return s
	}
	return strings.TrimSpace(string([]rune(s)[:limit-1])) + "…"
}
