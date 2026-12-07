// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"fmt"
	"strconv"
	"strings"
	"time"
)

// FormatRule turns an RRULE and its clock time into plain English words for the Scheduled list.
func FormatRule(r Rule, at time.Time) string {
	clock := formatClock(at)
	rec := describeRecurrence(r)
	if rec == "" {
		return clock
	}
	return clock + ", " + rec
}

func formatClock(t time.Time) string {
	if t.IsZero() {
		return ""
	}
	return fmt.Sprintf("%d:%02d", t.Hour(), t.Minute())
}

func describeRecurrence(r Rule) string {
	switch r.Freq {
	case "DAILY":
		if r.Interval == 1 {
			return "daily"
		}
		return fmt.Sprintf("every %d days", r.Interval)
	case "WEEKLY":
		return describeWeekly(r)
	case "MONTHLY":
		return describeMonthly(r)
	case "YEARLY":
		if r.Interval == 1 {
			return "yearly"
		}
		return fmt.Sprintf("every %d years", r.Interval)
	}
	return ""
}

func describeWeekly(r Rule) string {
	if r.Interval == 1 && isWeekdays(r.ByDay) {
		return "weekdays"
	}
	if r.Interval == 1 && len(r.ByDay) <= 1 {
		return "weekly"
	}
	if r.Interval > 1 {
		return fmt.Sprintf("every %d weeks", r.Interval)
	}
	names := make([]string, len(r.ByDay))
	for i, sp := range r.ByDay {
		names[i] = dayName(sp.Day)[:3]
	}
	return "weekly on " + strings.Join(names, ", ")
}

func describeMonthly(r Rule) string {
	if len(r.ByDay) == 1 && r.ByDay[0].Ord != 0 {
		ord := ordinalWord(r.ByDay[0].Ord)
		if r.Interval == 1 {
			return fmt.Sprintf("%s %s each month", ord, dayName(r.ByDay[0].Day))
		}
		return fmt.Sprintf("%s %s every %d months", ord, dayName(r.ByDay[0].Day), r.Interval)
	}
	if r.Interval == 1 {
		return "monthly"
	}
	return fmt.Sprintf("every %d months", r.Interval)
}

func isWeekdays(specs []WeekdaySpec) bool {
	if len(specs) != 5 {
		return false
	}
	want := []time.Weekday{time.Monday, time.Tuesday, time.Wednesday, time.Thursday, time.Friday}
	for _, w := range want {
		found := false
		for _, sp := range specs {
			if sp.Day == w && sp.Ord == 0 {
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	return true
}

func ordinalWord(n int) string {
	switch n {
	case 1:
		return "first"
	case 2:
		return "second"
	case 3:
		return "third"
	case 4:
		return "fourth"
	case -1:
		return "last"
	default:
		return strconv.Itoa(n) + "th"
	}
}
