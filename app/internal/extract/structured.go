// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

func extractStructured(ctx context.Context, ext, filename string, data []byte) (*Result, error) {
	if !HasUTF16BOM(data) && bytes.IndexByte(data, 0) >= 0 {
		return nil, errors.New("file is not plain text")
	}
	text := DecodeTextBytes(data)
	clean := []byte(text)
	mime := MimeOf(filename)
	if mime == "application/octet-stream" {
		mime = "text/plain"
	}
	switch ext {
	case ".html", ".htm":
		txt := htmlToText(text)
		return &Result{Category: CategoryStructured, Mime: mime, Pages: []Page{{N: 1, Text: clipText(txt, maxExtractedText)}}}, nil
	case ".xml":
		return extractXML(ctx, clean)
	case ".json":
		return extractJSON(clean, filename)
	case ".jsonl":
		return extractJSONL(clean, filename)
	case ".ics":
		return extractICS(text, filename)
	case ".vcf":
		return extractVCF(text, filename)
	case ".yaml", ".yml", ".toml":
		return extractConfigKV(ext, text, filename)
	default:
		txt := clipText(text, maxExtractedText)
		return &Result{Category: CategoryStructured, Mime: mime, Pages: splitFormFeedPages(txt)}, nil
	}
}

const maxExtractedPages = 10_000

func splitFormFeedPages(text string) []Page {
	norm := strings.ReplaceAll(strings.ReplaceAll(text, "\r\n", "\n"), "\r", "\n")
	return splitFormFeedBounded(norm, maxExtractedPages, false)
}

func splitFormFeedBounded(text string, maxPages int, trim bool) []Page {
	if !strings.Contains(text, "\f") {
		if trim {
			text = strings.TrimSpace(text)
		}
		return []Page{{N: 1, Text: text}}
	}
	var pages []Page
	rest := text
	for len(rest) > 0 {
		for len(rest) > 0 && rest[0] == '\f' {
			rest = rest[1:]
		}
		if len(rest) == 0 {
			break
		}
		if len(pages) == maxPages-1 {
			tail := foldRemainingFormFeeds(rest, trim)
			if strings.TrimSpace(tail) != "" {
				pages = append(pages, Page{N: len(pages) + 1, Text: tail})
			}
			break
		}
		seg, more := cutFormFeed(rest)
		rest = more
		if trim {
			seg = strings.TrimSpace(seg)
		}
		if strings.TrimSpace(seg) == "" {
			continue
		}
		pages = append(pages, Page{N: len(pages) + 1, Text: seg})
	}
	if len(pages) == 0 {
		return []Page{{N: 1, Text: ""}}
	}
	return pages
}

func cutFormFeed(s string) (seg, rest string) {
	if idx := strings.IndexByte(s, '\f'); idx >= 0 {
		return s[:idx], s[idx+1:]
	}
	return s, ""
}

func foldRemainingFormFeeds(s string, trim bool) string {
	var sb strings.Builder
	sb.Grow(min(len(s), 64<<10))
	prevFF := false
	for i := 0; i < len(s); i++ {
		if s[i] == '\f' {
			if !prevFF && sb.Len() > 0 {
				sb.WriteByte('\n')
			}
			prevFF = true
			continue
		}
		prevFF = false
		sb.WriteByte(s[i])
	}
	out := sb.String()
	if trim {
		return strings.TrimSpace(out)
	}
	return strings.TrimRight(out, "\n")
}

func extractJSON(data []byte, filename string) (*Result, error) {
	txt := string(data)
	formatted := false
	if len(data) <= 2<<20 {
		if pretty, ok := indentJSONBounded(data, maxJSONIndentDepth, maxExtractedText); ok {
			txt = pretty
			formatted = true
		}
	}
	var meta *StructuredMeta
	var obj map[string]any
	if formatted && len(data) <= 32<<10 && json.Unmarshal(data, &obj) == nil && len(obj) > 0 {
		meta = &StructuredMeta{Structured: obj}
	}
	return &Result{
		Category: CategoryStructured,
		Mime:     MimeOf(filename),
		Pages:    []Page{{N: 1, Text: clipText(txt, maxExtractedText)}},
		Meta:     meta,
	}, nil
}

func nextLine(s string) (line, rest string, ok bool) {
	if len(s) == 0 {
		return "", "", false
	}
	idx := strings.IndexAny(s, "\r\n")
	if idx < 0 {
		return s, "", true
	}
	if s[idx] == '\r' && idx+1 < len(s) && s[idx+1] == '\n' {
		return s[:idx], s[idx+2:], true
	}
	return s[:idx], s[idx+1:], true
}

func extractConfigKV(ext, raw, filename string) (*Result, error) {
	sep := ":"
	if ext == ".toml" {
		sep = "="
	}
	fields := map[string]any{"format": strings.TrimPrefix(ext, ".")}
	kv := map[string]string{}
	for rest := raw; len(kv) < 64; {
		line, next, ok := nextLine(rest)
		if !ok {
			break
		}
		rest = next
		t := strings.TrimSpace(line)
		if t == "" || strings.HasPrefix(t, "#") || strings.HasPrefix(t, "[") {
			continue
		}
		if k, v, found := strings.Cut(t, sep); found {
			k = strings.TrimSpace(k)
			v = strings.Trim(strings.TrimSpace(v), `"'`)
			if k != "" && v != "" {
				kv[k] = v
			}
		}
	}
	if len(kv) > 0 {
		fields["fields"] = kv
	}
	return &Result{
		Category: CategoryStructured,
		Mime:     MimeOf(filename),
		Pages:    splitFormFeedPages(clipText(raw, maxExtractedText)),
		Meta:     &StructuredMeta{Structured: fields},
	}, nil
}

func extractJSONL(data []byte, filename string) (*Result, error) {
	var sb strings.Builder
	lineNo := 0
	for rest := string(data); ; {
		line, next, ok := nextLine(rest)
		if !ok {
			break
		}
		rest = next
		lineNo++
		t := strings.TrimSpace(line)
		if t == "" {
			continue
		}
		if sb.Len() > maxExtractedText {
			break
		}
		var pretty bytes.Buffer
		if len(t) <= 4096 && json.Compact(&pretty, []byte(t)) == nil {
			fmt.Fprintf(&sb, "[%d] %s\n", lineNo, pretty.String())
		} else {
			fmt.Fprintf(&sb, "[%d] %s\n", lineNo, t)
		}
	}
	return &Result{
		Category: CategoryStructured,
		Mime:     MimeOf(filename),
		Pages:    []Page{{N: 1, Text: clipText(strings.TrimSpace(sb.String()), maxExtractedText)}},
	}, nil
}

func extractICS(raw, filename string) (*Result, error) {
	lines := unfoldFoldedLines(raw)
	var sb strings.Builder
	var ev map[string]string
	var events []map[string]string
	count := 0
	for _, line := range lines {
		u := strings.ToUpper(strings.TrimSpace(line))
		switch {
		case u == "BEGIN:VEVENT":
			ev = map[string]string{}
		case u == "END:VEVENT" && ev != nil:
			count++
			writeICSEvent(&sb, count, ev)
			if len(events) < 64 {
				events = append(events, icsEventMap(ev))
			}
			ev = nil
		case ev != nil:
			if k, v, ok := splitPropLine(line); ok {
				ev[k] = v
			}
		}
	}
	out := strings.TrimSpace(sb.String())
	if out == "" {
		out = strings.TrimSpace(raw)
	}
	var meta *StructuredMeta
	if len(events) > 0 {
		meta = &StructuredMeta{Structured: map[string]any{"format": "ics", "events": events}}
	}
	return &Result{
		Category: CategoryStructured,
		Mime:     MimeOf(filename),
		Pages:    []Page{{N: 1, Text: clipText(out, maxExtractedText)}},
		Meta:     meta,
	}, nil
}

func icsEventMap(ev map[string]string) map[string]string {
	m := map[string]string{}
	if v := ev["SUMMARY"]; v != "" {
		m["summary"] = v
	}
	if v := formatICSDate(ev["DTSTART"]); v != "" {
		m["start"] = v
	}
	if v := formatICSDate(ev["DTEND"]); v != "" {
		m["end"] = v
	}
	if v := ev["LOCATION"]; v != "" {
		m["location"] = v
	}
	return m
}

func writeICSEvent(sb *strings.Builder, idx int, ev map[string]string) {
	summary := ev["SUMMARY"]
	if summary == "" {
		summary = fmt.Sprintf("Event %d", idx)
	}
	fmt.Fprintf(sb, "## %s\n", summary)
	if v := formatICSDate(ev["DTSTART"]); v != "" {
		fmt.Fprintf(sb, "Start: %s\n", v)
	}
	if v := formatICSDate(ev["DTEND"]); v != "" {
		fmt.Fprintf(sb, "End: %s\n", v)
	}
	if v := ev["LOCATION"]; v != "" {
		fmt.Fprintf(sb, "Location: %s\n", v)
	}
	if v := ev["DESCRIPTION"]; v != "" {
		fmt.Fprintf(sb, "Description: %s\n", unescapeICSText(v))
	}
	sb.WriteByte('\n')
}

func extractVCF(raw, filename string) (*Result, error) {
	lines := unfoldFoldedLines(raw)
	var sb strings.Builder
	var card map[string][]string
	var contacts []map[string]string
	for _, line := range lines {
		u := strings.ToUpper(strings.TrimSpace(line))
		switch {
		case u == "BEGIN:VCARD":
			card = map[string][]string{}
		case u == "END:VCARD" && card != nil:
			writeVCard(&sb, card)
			if len(contacts) < 64 {
				contacts = append(contacts, vcardMap(card))
			}
			card = nil
		case card != nil:
			if k, v, ok := splitPropLine(line); ok {
				card[k] = append(card[k], v)
			}
		}
	}
	out := strings.TrimSpace(sb.String())
	if out == "" {
		out = strings.TrimSpace(raw)
	}
	var meta *StructuredMeta
	if len(contacts) > 0 {
		meta = &StructuredMeta{Structured: map[string]any{"format": "vcf", "contacts": contacts}}
	}
	return &Result{
		Category: CategoryStructured,
		Mime:     MimeOf(filename),
		Pages:    []Page{{N: 1, Text: clipText(out, maxExtractedText)}},
		Meta:     meta,
	}, nil
}

func vcardMap(card map[string][]string) map[string]string {
	m := map[string]string{}
	if v := firstSliceVal(card["FN"]); v != "" {
		m["name"] = v
	}
	if v := firstSliceVal(card["ORG"]); v != "" {
		m["organization"] = v
	}
	if v := firstSliceVal(card["EMAIL"]); v != "" {
		m["email"] = v
	}
	if v := firstSliceVal(card["TEL"]); v != "" {
		m["phone"] = v
	}
	return m
}

func writeVCard(sb *strings.Builder, card map[string][]string) {
	name := firstSliceVal(card["FN"])
	if name == "" {
		name = strings.TrimSpace(strings.ReplaceAll(firstSliceVal(card["N"]), ";", " "))
	}
	if name != "" {
		fmt.Fprintf(sb, "## %s\n", name)
	}
	for _, pair := range [][2]string{
		{"ORG", "Organization"},
		{"TITLE", "Title"},
		{"EMAIL", "Email"},
		{"TEL", "Phone"},
		{"ADR", "Address"},
		{"NOTE", "Note"},
	} {
		for _, v := range card[pair[0]] {
			clean := strings.TrimSpace(strings.ReplaceAll(v, ";", ", "))
			if clean != "" {
				fmt.Fprintf(sb, "%s: %s\n", pair[1], clean)
			}
		}
	}
	sb.WriteByte('\n')
}

func unfoldFoldedLines(raw string) []string {
	var out []string
	var cur strings.Builder
	hasCur := false
	total := 0
	for rest := raw; ; {
		ln, next, ok := nextLine(rest)
		if !ok {
			break
		}
		rest = next
		if len(ln) > 0 && (ln[0] == ' ' || ln[0] == '\t') && hasCur {
			rem := maxExtractedText - total
			if rem <= 0 {
				break
			}
			part := clipText(ln[1:], rem)
			cur.WriteString(part)
			total += len(part)
			continue
		}
		if hasCur && cur.Len() > 0 {
			out = append(out, cur.String())
		}
		cur.Reset()
		hasCur = false
		if len(ln) == 0 {
			continue
		}
		rem := maxExtractedText - total
		if rem <= 0 {
			break
		}
		part := clipText(ln, rem)
		cur.WriteString(part)
		total += len(part)
		hasCur = true
	}
	if hasCur && cur.Len() > 0 {
		out = append(out, cur.String())
	}
	return out
}

func splitPropLine(line string) (key, val string, ok bool) {
	idx := strings.IndexByte(line, ':')
	if idx <= 0 {
		return "", "", false
	}
	k := line[:idx]
	if semi := strings.IndexByte(k, ';'); semi >= 0 {
		k = k[:semi]
	}
	if dot := strings.LastIndexByte(k, '.'); dot >= 0 {
		k = k[dot+1:]
	}
	return strings.ToUpper(strings.TrimSpace(k)), strings.TrimSpace(line[idx+1:]), true
}

func formatICSDate(s string) string {
	s = strings.TrimSpace(s)
	if len(s) >= 8 && allDigits(s[:8]) {
		d := s[0:4] + "-" + s[4:6] + "-" + s[6:8]
		if len(s) >= 15 && s[8] == 'T' && allDigits(s[9:15]) {
			return fmt.Sprintf("%s %s:%s", d, s[9:11], s[11:13])
		}
		return d
	}
	return s
}

func unescapeICSText(s string) string {
	return strings.NewReplacer(`\n`, "\n", `\N`, "\n", `\,`, ",", `\;`, ";", `\\`, `\`).Replace(s)
}

func firstSliceVal(s []string) string {
	if len(s) == 0 {
		return ""
	}
	return strings.TrimSpace(s[0])
}
