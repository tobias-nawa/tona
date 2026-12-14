// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"mime/quotedprintable"
	"net/mail"
	"strings"
	"time"
)

const maxEMLDepth = 16

func extractEML(data []byte) (*Result, error) {
	msg, err := mail.ReadMessage(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("parse email: %w", err)
	}
	subject := decodeRFC2047(msg.Header.Get("Subject"))
	from := decodeRFC2047(msg.Header.Get("From"))
	to := decodeRFC2047(msg.Header.Get("To"))
	dateRaw := strings.TrimSpace(msg.Header.Get("Date"))
	isoDate := parseMailDate(dateRaw)

	var col emlCollector
	ct := msg.Header.Get("Content-Type")
	cte := msg.Header.Get("Content-Transfer-Encoding")
	col.walk(ct, cte, msg.Body, 0)

	body := strings.TrimSpace(strings.Join(col.plain, "\n\n"))
	if body == "" && len(col.html) > 0 {
		body = strings.TrimSpace(htmlToText(strings.Join(col.html, "\n\n")))
	}

	var sb strings.Builder
	writeEMLHeader(&sb, "Subject", subject)
	writeEMLHeader(&sb, "From", from)
	writeEMLHeader(&sb, "To", to)
	if isoDate != "" {
		writeEMLHeader(&sb, "Date", isoDate)
	} else {
		writeEMLHeader(&sb, "Date", dateRaw)
	}
	if len(col.attach) > 0 {
		writeEMLHeader(&sb, "Attachments", strings.Join(col.attach, ", "))
	}
	if body != "" {
		sb.WriteByte('\n')
		sb.WriteString(body)
	}
	text := clipText(strings.TrimSpace(sb.String()), maxExtractedText)
	emlStruct := map[string]any{"format": "eml"}
	putNonEmpty(emlStruct, "subject", subject)
	putNonEmpty(emlStruct, "from", from)
	putNonEmpty(emlStruct, "to", to)
	putNonEmpty(emlStruct, "date", isoDate)
	if len(col.attach) > 0 {
		emlStruct["attachments"] = col.attach
	}
	meta := &StructuredMeta{
		DocType:    "Letter",
		Title:      subject,
		Sender:     cleanMailSender(from),
		DocDate:    isoDate,
		Tags:       []string{"email"},
		Structured: emlStruct,
	}
	return &Result{
		Category: CategoryOffice,
		Mime:     MimeOf(".eml"),
		Pages:    []Page{{N: 1, Text: text}},
		Meta:     meta,
	}, nil
}

type emlCollector struct {
	plain, html, attach   []string
	plainBytes, htmlBytes int
}

func (c *emlCollector) walk(ct, cte string, body io.Reader, depth int) {
	if depth > maxEMLDepth {
		return
	}
	mt, params, err := mime.ParseMediaType(ct)
	if err != nil || mt == "" {
		mt = "text/plain"
	}
	mt = strings.ToLower(mt)
	if strings.HasPrefix(mt, "multipart/") {
		c.walkMultipart(params["boundary"], body, depth)
		return
	}
	raw, err := readDecodedPart(body, cte)
	if err != nil {
		return
	}
	decoded := decodeCharsetBytes(raw, params["charset"])
	switch mt {
	case "text/plain":
		if t := strings.TrimSpace(decoded); t != "" && c.plainBytes < maxExtractedText {
			t = clipText(t, maxExtractedText-c.plainBytes)
			c.plain = append(c.plain, t)
			c.plainBytes += len(t)
		}
	case "text/html":
		if t := strings.TrimSpace(decoded); t != "" && c.htmlBytes < maxExtractedText {
			t = clipText(t, maxExtractedText-c.htmlBytes)
			c.html = append(c.html, t)
			c.htmlBytes += len(t)
		}
	}
}

func (c *emlCollector) walkMultipart(boundary string, body io.Reader, depth int) {
	if boundary == "" {
		return
	}
	mr := multipart.NewReader(io.LimitReader(body, MaxInputBytes), boundary)
	for {
		part, perr := mr.NextPart()
		if errors.Is(perr, io.EOF) || perr != nil {
			return
		}
		disp := part.Header.Get("Content-Disposition")
		if fname := attachmentFilename(disp, part.Header.Get("Content-Type")); fname != "" {
			c.attach = append(c.attach, fname)
			_ = part.Close()
			continue
		}
		c.walk(part.Header.Get("Content-Type"), part.Header.Get("Content-Transfer-Encoding"), part, depth+1)
		_ = part.Close()
	}
}

func readDecodedPart(r io.Reader, cte string) ([]byte, error) {
	limited := io.LimitReader(r, maxExtractedText)
	switch strings.ToLower(strings.TrimSpace(cte)) {
	case "quoted-printable":
		return io.ReadAll(io.LimitReader(quotedprintable.NewReader(limited), maxExtractedText))
	case "base64":
		return io.ReadAll(io.LimitReader(base64.NewDecoder(base64.StdEncoding, limited), maxExtractedText))
	default:
		return io.ReadAll(limited)
	}
}

func attachmentFilename(disp, ct string) string {
	if d, params, err := mime.ParseMediaType(disp); err == nil {
		if strings.EqualFold(d, "attachment") {
			if name := decodeRFC2047(params["filename"]); name != "" {
				return name
			}
			return "attachment"
		}
	}
	if _, params, err := mime.ParseMediaType(ct); err == nil {
		if name := decodeRFC2047(params["name"]); name != "" && !strings.HasPrefix(strings.ToLower(ct), "text/") {
			return name
		}
	}
	return ""
}

func decodeRFC2047(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return ""
	}
	dec := &mime.WordDecoder{
		CharsetReader: func(charset string, input io.Reader) (io.Reader, error) {
			b, err := io.ReadAll(io.LimitReader(input, 64<<10))
			if err != nil {
				return nil, err
			}
			return strings.NewReader(decodeCharsetBytes(b, charset)), nil
		},
	}
	out, err := dec.DecodeHeader(s)
	if err != nil {
		return s
	}
	return strings.TrimSpace(out)
}

func decodeCharsetBytes(b []byte, charset string) string {
	cs := strings.ToLower(strings.TrimSpace(charset))
	if cs == "" || cs == "utf-8" || cs == "utf8" || cs == "us-ascii" || cs == "ascii" || strings.HasPrefix(cs, "utf-16") {
		return DecodeTextBytes(b)
	}
	return decodeWin1252Bytes(b)
}

func parseMailDate(raw string) string {
	if raw == "" {
		return ""
	}
	if t, err := mail.ParseDate(raw); err == nil {
		return t.UTC().Format("2006-01-02")
	}
	for _, layout := range []string{time.RFC1123Z, time.RFC1123, time.RFC822Z, time.RFC822} {
		if t, err := time.Parse(layout, raw); err == nil {
			return t.UTC().Format("2006-01-02")
		}
	}
	return ""
}

func cleanMailSender(from string) string {
	if addr, err := mail.ParseAddress(from); err == nil {
		if strings.TrimSpace(addr.Name) != "" {
			return strings.TrimSpace(addr.Name)
		}
		return strings.TrimSpace(addr.Address)
	}
	return strings.TrimSpace(from)
}

func writeEMLHeader(sb *strings.Builder, label, val string) {
	if strings.TrimSpace(val) != "" {
		fmt.Fprintf(sb, "%s: %s\n", label, strings.TrimSpace(val))
	}
}
