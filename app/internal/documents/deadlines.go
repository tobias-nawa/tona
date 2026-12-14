// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

func applyRetention(d *Document, policies []RetentionPolicy, now time.Time) {
	d.RetainUntil = RetainUntil(d.DocType, d.DocDate, policies)
	d.PastRetention = IsPastRetention(d.RetainUntil, now)
}

// Deadline status buckets for the Deadlines view (#280).
const (
	DeadlineOverdue  = "overdue"
	DeadlineSoon     = "soon"
	DeadlineUpcoming = "upcoming"
	soonWindowDays   = 14
)

// DeadlineCalc holds a deterministically calculated deadline ISO date and its human-readable derivation (#280).
type DeadlineCalc struct {
	Date        string `json:"date"`
	Phrase      string `json:"phrase,omitempty"`
	Calculation string `json:"calculation"`
	Rule        string `json:"rule"`
}

// DeadlineItem is one entry in the Deadlines view and RFC 5545 .ics export (#280).
type DeadlineItem struct {
	DocID       string `json:"doc_id"`
	Title       string `json:"title"`
	Sender      string `json:"sender"`
	DocType     string `json:"doc_type"`
	RelPath     string `json:"rel_path,omitempty"`
	Date        string `json:"date"`
	Calculation string `json:"calculation,omitempty"`
	Status      string `json:"status"`
	DaysLeft    int    `json:"days_left"`
	Amount      string `json:"amount,omitempty"`
	Currency    string `json:"currency,omitempty"`
	State       string `json:"state"`
	CreatedAt   string `json:"created_at,omitempty"`
	UpdatedAt   string `json:"updated_at,omitempty"`
}

// DeadlineSink optionally mirrors document deadlines into tona-app's Scheduled reminders (#280, #290).
type DeadlineSink interface {
	SyncDocumentDeadline(docID, title, details string, dueDate time.Time) error
}

// DeadlineRemover is optionally implemented by a DeadlineSink to purge reminders when a document is deleted, marked local, or loses a valid deadline.
type DeadlineRemover interface {
	RemoveDocumentDeadline(docID string) error
}

var (
	reTaxNoticeDE = regexp.MustCompile(`(?i)(?:innerhalb|binnen)\s+(?:eines|1)\s+Monats\s+nach\s+Bekanntgabe`)
	reTaxNoticeEN = regexp.MustCompile(`(?i)within\s+(?:one|1)\s+month\s+(?:after|of|from)\s+notification`)
	reRelDays     = regexp.MustCompile("(?i)(?:(?:zahlbar\\s+)?(?:innerhalb(?:\\s+von)?|binnen)|within|net)\\s+(\\d{1,3}|einem|zwei|drei|vier|sieben|vierzehn|drei\u00dfig|dreissig|one|two|three|four|seven|fourteen|thirty)\\s+(?:tagen?|kalendertagen?|days?)")
	reRelWeeks    = regexp.MustCompile(`(?i)(?:innerhalb(?:\s+von)?|binnen|within)\s+(\d{1,2}|einer|zwei|drei|vier|one|two|three|four)\s+(?:wochen?|weeks?)`)
	reRelMonths   = regexp.MustCompile(`(?i)(?:innerhalb(?:\s+von)?|binnen|within)\s+(\d{1,2}|eines|einem|zwei|drei|sechs|one|two|three|six)\s+(?:monat(?:en|s)?|months?)`)
	reExplicitDL  = regexp.MustCompile("(?i)(?:due(?:\\s+by|\\s+date)?|deadline|pay(?:\\s+by)?|objection\\s+deadline|einspruchsfrist|frist|zahlbar\\s+bis(?:\\s+zum)?|bis\\s+zum)[:\\s]{0,12}(\\d{4}-\\d{2}-\\d{2}|\\d{1,2}\\.\\d{1,2}\\.\\d{2,4}|\\d{1,2}\\.?\\s+(?:Januar|Februar|M\u00e4rz|Maerz|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember|January|February|March|April|May|June|July|August|September|October|November|December)\\s+\\d{4})")
)

var wordNumbers = map[string]int{
	"einem": 1, "eines": 1, "einer": 1, "one": 1,
	"zwei": 2, "two": 2,
	"drei": 3, "three": 3,
	"vier": 4, "four": 4,
	"sechs": 6, "six": 6,
	"sieben": 7, "seven": 7,
	"vierzehn": 14, "fourteen": 14,
	"drei\u00dfig": 30, "dreissig": 30, "thirty": 30,
}

// ComputeDeadline deterministically derives an ISO deadline date and its calculation explanation from document text.
// For German tax notices since 2025-01-01, applies AO section 122 Abs. 2 Nr. 1 (4-day notification fiction enacted
// by PostModG, previously 3 days), AO section 108 Abs. 3 (weekend/federal holiday shift to next working day),
// and AO section 355 Abs. 1 (1-month objection period).
func ComputeDeadline(docType, docDate, text string) (DeadlineCalc, bool) {
	if phrase := findTaxNoticePhrase(text); phrase != "" && docDate != "" {
		if calc, ok := computeAOTaxDeadline(docDate, phrase); ok {
			return calc, true
		}
	}
	if m := reExplicitDL.FindStringSubmatch(text); len(m) > 1 {
		if iso, ok := ParseDate(m[1]); ok {
			return DeadlineCalc{
				Date:        iso,
				Phrase:      strings.TrimSpace(m[0]),
				Calculation: fmt.Sprintf("Explicit deadline in document: %s", iso),
				Rule:        "explicit_date",
			}, true
		}
	}
	if docDate != "" {
		if calc, ok := computeRelativeDeadline(docDate, text); ok {
			return calc, true
		}
	}
	return DeadlineCalc{}, false
}

func findTaxNoticePhrase(text string) string {
	if m := reTaxNoticeDE.FindString(text); m != "" {
		return m
	}
	return reTaxNoticeEN.FindString(text)
}

func computeAOTaxDeadline(letterISO, phrase string) (DeadlineCalc, bool) {
	base, err := time.Parse("2006-01-02", letterISO)
	if err != nil {
		return DeadlineCalc{}, false
	}
	// PostModG changed AO section 122 Abs. 2 Nr. 1 / Abs. 2a from 3 to 4 days starting 2025-01-01.
	notifyDays := 4
	if base.Year() < 2025 {
		notifyDays = 3
	}
	rawNotify := base.AddDate(0, 0, notifyDays)
	notify := shiftGermanWorkingDay(rawNotify)
	rawEnd := addMonthsClamped(notify, 1)
	finalEnd := shiftGermanWorkingDay(rawEnd)

	var sb strings.Builder
	fmt.Fprintf(&sb, "Letter date %s + %d days notification (AO 122 Abs. 2)", letterISO, notifyDays)
	if !notify.Equal(rawNotify) {
		fmt.Fprintf(&sb, " -> %s (next working day, AO 108 Abs. 3)", notify.Format("2006-01-02"))
	}
	fmt.Fprintf(&sb, " + 1 month (AO 355 Abs. 1)")
	if !finalEnd.Equal(rawEnd) {
		fmt.Fprintf(&sb, " -> %s (next working day, AO 108 Abs. 3)", finalEnd.Format("2006-01-02"))
	}
	fmt.Fprintf(&sb, " = %s", finalEnd.Format("2006-01-02"))

	return DeadlineCalc{
		Date:        finalEnd.Format("2006-01-02"),
		Phrase:      phrase,
		Calculation: sb.String(),
		Rule:        "ao_122_355",
	}, true
}

func computeRelativeDeadline(docDate, text string) (DeadlineCalc, bool) {
	base, err := time.Parse("2006-01-02", docDate)
	if err != nil {
		return DeadlineCalc{}, false
	}
	if m := reRelDays.FindStringSubmatch(text); len(m) > 1 {
		if n, ok := parseSmallCount(m[1]); ok && n > 0 {
			end := base.AddDate(0, 0, n)
			return DeadlineCalc{
				Date:        end.Format("2006-01-02"),
				Phrase:      strings.TrimSpace(m[0]),
				Calculation: fmt.Sprintf("Letter date %s + %d days = %s", docDate, n, end.Format("2006-01-02")),
				Rule:        "relative_days",
			}, true
		}
	}
	if m := reRelWeeks.FindStringSubmatch(text); len(m) > 1 {
		if n, ok := parseSmallCount(m[1]); ok && n > 0 {
			end := base.AddDate(0, 0, n*7)
			return DeadlineCalc{
				Date:        end.Format("2006-01-02"),
				Phrase:      strings.TrimSpace(m[0]),
				Calculation: fmt.Sprintf("Letter date %s + %d weeks = %s", docDate, n, end.Format("2006-01-02")),
				Rule:        "relative_weeks",
			}, true
		}
	}
	if m := reRelMonths.FindStringSubmatch(text); len(m) > 1 {
		if n, ok := parseSmallCount(m[1]); ok && n > 0 {
			end := addMonthsClamped(base, n)
			return DeadlineCalc{
				Date:        end.Format("2006-01-02"),
				Phrase:      strings.TrimSpace(m[0]),
				Calculation: fmt.Sprintf("Letter date %s + %d month(s) = %s", docDate, n, end.Format("2006-01-02")),
				Rule:        "relative_months",
			}, true
		}
	}
	return DeadlineCalc{}, false
}

func parseSmallCount(tok string) (int, bool) {
	low := strings.ToLower(strings.TrimSpace(tok))
	if n, ok := wordNumbers[low]; ok {
		return n, true
	}
	n, err := strconv.Atoi(low)
	return n, err == nil && n > 0 && n <= 365
}

// addMonthsClamped adds months and clamps day overflow (e.g. Jan 31 + 1 month -> Feb 28/29, BGB section 188 Abs. 3).
func addMonthsClamped(t time.Time, months int) time.Time {
	targetMonth := time.Date(t.Year(), t.Month()+time.Month(months), 1, 0, 0, 0, 0, time.UTC)
	lastDay := targetMonth.AddDate(0, 1, -1).Day()
	day := min(t.Day(), lastDay)
	return time.Date(targetMonth.Year(), targetMonth.Month(), day, 0, 0, 0, 0, time.UTC)
}

func shiftGermanWorkingDay(t time.Time) time.Time {
	for t.Weekday() == time.Saturday || t.Weekday() == time.Sunday || isGermanFederalHoliday(t) {
		t = t.AddDate(0, 0, 1)
	}
	return t
}

// isGermanFederalHoliday checks the 9 nationwide German public holidays used under AO section 108 Abs. 3.
func isGermanFederalHoliday(t time.Time) bool {
	m, d := t.Month(), t.Day()
	switch {
	case m == time.January && d == 1,
		m == time.May && d == 1,
		m == time.October && d == 3,
		m == time.December && (d == 25 || d == 26):
		return true
	}
	easter := gregorianEaster(t.Year())
	for _, offset := range []int{-2, 1, 39, 50} {
		if t.Equal(easter.AddDate(0, 0, offset)) {
			return true
		}
	}
	return false
}

// gregorianEaster computes Easter Sunday (Anonymous Gregorian algorithm) for federal movable holidays.
func gregorianEaster(year int) time.Time {
	a := year % 19
	b := year / 100
	c := year % 100
	d := b / 4
	e := b % 4
	f := (b + 8) / 25
	g := (b - f + 1) / 3
	h := (19*a + b - d - g + 15) % 30
	i := c / 4
	k := c % 4
	l := (32 + 2*e + 2*i - h - k) % 7
	m := (a + 11*h + 22*l) / 451
	month := (h + l - 7*m + 114) / 31
	day := ((h + l - 7*m + 114) % 31) + 1
	return time.Date(year, time.Month(month), day, 0, 0, 0, 0, time.UTC)
}

// Deadlines returns all shared document deadlines sorted ascending by date with overdue/soon status (#280),
// queried directly via idx_documents_deadline without scanning full document lists.
func (s *Store) Deadlines(now time.Time) ([]DeadlineItem, error) {
	if now.IsZero() {
		now = time.Now().UTC()
	}
	today := time.Date(now.Year(), now.Month(), now.Day(), 0, 0, 0, 0, time.UTC)
	rows, err := s.db.Query(`SELECT id, title, sender, doc_type, rel_path, deadline, deadline_calc, amount, currency, state, created_at, updated_at
		FROM documents
		WHERE deadline != '' AND scope != 'local'
		ORDER BY deadline ASC, id ASC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	items := []DeadlineItem{}
	for rows.Next() {
		var it DeadlineItem
		if err := rows.Scan(
			&it.DocID, &it.Title, &it.Sender, &it.DocType, &it.RelPath,
			&it.Date, &it.Calculation, &it.Amount, &it.Currency, &it.State,
			&it.CreatedAt, &it.UpdatedAt,
		); err != nil {
			return nil, err
		}
		due, err := time.Parse("2006-01-02", it.Date)
		if err != nil {
			continue
		}
		days := int(due.Sub(today).Hours() / 24)
		status := DeadlineUpcoming
		if days < 0 {
			status = DeadlineOverdue
		} else if days <= soonWindowDays {
			status = DeadlineSoon
		}
		it.Status = status
		it.DaysLeft = days
		items = append(items, it)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	sort.Slice(items, func(i, j int) bool {
		if items[i].Date != items[j].Date {
			return items[i].Date < items[j].Date
		}
		return items[i].DocID < items[j].DocID
	})
	return items, nil
}

// RenderDeadlinesICS encodes document deadlines as an RFC 5545 text/calendar file with 7-day and 1-day VALARM reminders.
func RenderDeadlinesICS(items []DeadlineItem, now time.Time) string {
	if now.IsZero() {
		now = time.Now().UTC()
	}
	stamp := now.UTC().Format("20060102T150405Z")
	var sb strings.Builder
	writeICSLine(&sb, "BEGIN:VCALENDAR")
	writeICSLine(&sb, "VERSION:2.0")
	writeICSLine(&sb, "PRODID:-//Tona//Documents Deadlines//EN")
	writeICSLine(&sb, "CALSCALE:GREGORIAN")
	writeICSLine(&sb, "METHOD:PUBLISH")
	for _, it := range items {
		appendDeadlineEvent(&sb, it, stamp)
	}
	writeICSLine(&sb, "END:VCALENDAR")
	return sb.String()
}

func appendDeadlineEvent(sb *strings.Builder, it DeadlineItem, stamp string) {
	due, err := time.Parse("2006-01-02", it.Date)
	if err != nil {
		return
	}
	summary := it.Title
	if summary == "" {
		summary = it.DocType + " deadline"
	}
	if it.Sender != "" && !strings.Contains(strings.ToLower(summary), strings.ToLower(it.Sender)) {
		summary += " (" + it.Sender + ")"
	}
	var desc []string
	desc = append(desc, "Type: "+it.DocType)
	if it.Sender != "" {
		desc = append(desc, "Sender: "+it.Sender)
	}
	if it.Amount != "" {
		desc = append(desc, strings.TrimSpace("Amount: "+it.Amount+" "+it.Currency))
	}
	if it.Calculation != "" {
		desc = append(desc, "Calculation: "+it.Calculation)
	}

	writeICSLine(sb, "BEGIN:VEVENT")
	writeICSLine(sb, "UID:"+it.DocID+"@tona.local")
	writeICSLine(sb, "DTSTAMP:"+stamp)
	writeICSLine(sb, "DTSTART;VALUE=DATE:"+due.Format("20060102"))
	writeICSLine(sb, "DTEND;VALUE=DATE:"+due.AddDate(0, 0, 1).Format("20060102"))
	writeICSLine(sb, "SUMMARY:"+escapeICS(summary))
	writeICSLine(sb, "DESCRIPTION:"+escapeICS(strings.Join(desc, "\n")))
	for _, trig := range []string{"-P7D", "-P1D"} {
		writeICSLine(sb, "BEGIN:VALARM")
		writeICSLine(sb, "ACTION:DISPLAY")
		writeICSLine(sb, "TRIGGER:"+trig)
		writeICSLine(sb, "DESCRIPTION:"+escapeICS("Upcoming deadline: "+summary))
		writeICSLine(sb, "END:VALARM")
	}
	writeICSLine(sb, "END:VEVENT")
}

func escapeICS(s string) string {
	r := strings.NewReplacer(`\`, `\\`, "\r\n", `\n`, "\n", `\n`, "\r", `\n`, ";", `\;`, ",", `\,`)
	return r.Replace(s)
}

// writeICSLine folds long content lines at 75 octets per RFC 5545 section 3.1 and terminates with CRLF.
func writeICSLine(sb *strings.Builder, line string) {
	const limit = 75
	line = strings.ToValidUTF8(line, "\uFFFD")
	for len(line) > limit {
		cut := limit
		for cut > 0 && (line[cut]&0xc0) == 0x80 {
			cut--
		}
		if cut == 0 {
			cut = limit
		}
		sb.WriteString(line[:cut])
		sb.WriteString("\r\n ")
		line = line[cut:]
	}
	sb.WriteString(line)
	sb.WriteString("\r\n")
}
