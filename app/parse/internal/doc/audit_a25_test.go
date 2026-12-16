// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package doc

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

const clientMaxOutput = 16 << 20

func encodeNoEscapeHTML(t *testing.T, v any) []byte {
	t.Helper()
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		t.Fatalf("encode failed: %v", err)
	}
	return buf.Bytes()
}

func TestBudgetUnifiedJSONCapHybridPDF(t *testing.T) {
	b := &Budget{}
	res := &Result{Kind: "pdf", Sandbox: "seccomp+landlock+rlimit"}

	// Fill ~10 MiB of text across text pages.
	pageTxt := strings.Repeat("abcdefghij", 3200) // 32,000 bytes
	for i := range 320 {
		if err := b.Page(pageTxt); err != nil {
			t.Fatalf("text page %d failed unexpectedly: %v", i+1, err)
		}
		res.Pages = append(res.Pages, Page{N: len(res.Pages) + 1, Text: pageTxt, Width: 595.28, Height: 841.89})
	}

	// Fill ~2 MiB of positioned words.
	word := Word{Text: "invoice", X: 72.15, Y: 700.25, W: 40.5, H: 12.25}
	wSize := WordJSONBytes(word)
	wCount := (MaxWordBytes - 1024) / wSize
	if err := b.Words(wCount, wCount*wSize); err != nil {
		t.Fatalf("words charge failed: %v", err)
	}
	words := make([]Word, wCount)
	for i := range words {
		words[i] = word
	}
	res.Pages[0].Words = words

	// Remaining shared JSON budget is ~3 MiB (~2.25 MiB raw image); attaching 3x 1.8 MiB images must cap cleanly.
	rawImg := bytes.Repeat([]byte{0x5A}, 1800<<10)
	b64Img := base64.StdEncoding.EncodeToString(rawImg)
	attached := 0
	for range 3 {
		if err := b.Page(""); err != nil {
			res.Truncated = true
			break
		}
		p := Page{N: len(res.Pages) + 1, Width: 595, Height: 842, NeedsOCR: true}
		if err := b.Image(len(rawImg)); err != nil {
			res.Truncated = true
		} else {
			p.ImageMime = "image/jpeg"
			p.ImageBase64 = b64Img
			attached++
		}
		res.Pages = append(res.Pages, p)
	}
	if attached != 1 || !res.Truncated {
		t.Fatalf("attached=%d truncated=%v, want 1 true", attached, res.Truncated)
	}
	res.PageCount = len(res.Pages)

	rawDefault, err := json.Marshal(res)
	if err != nil {
		t.Fatalf("json.Marshal failed: %v", err)
	}
	if len(rawDefault) >= clientMaxOutput {
		t.Fatalf("hybrid marshal = %d bytes, want < %d", len(rawDefault), clientMaxOutput)
	}
	rawNoHTML := encodeNoEscapeHTML(t, res)
	if len(rawNoHTML) >= clientMaxOutput {
		t.Fatalf("hybrid no-escape encode = %d bytes, want < %d", len(rawNoHTML), clientMaxOutput)
	}
}

func TestBudgetCapsHTMLEscapedAndControlHeavyText(t *testing.T) {
	b := &Budget{}
	res := &Result{Kind: "pdf", Sandbox: "seccomp+landlock+rlimit"}
	// Mix HTML metacharacters, quotes, backslashes, and control chars that expand 2x-6x in JSON.
	chunk := strings.Repeat(`<script>&"\`+"\x01", 2000)
	for range 1000 {
		if err := b.Page(chunk); err != nil {
			res.Truncated = true
			break
		}
		res.Pages = append(res.Pages, Page{N: len(res.Pages) + 1, Text: chunk})
	}
	if !res.Truncated {
		t.Fatal("expected Truncated=true on escape-heavy text")
	}
	res.PageCount = len(res.Pages)

	rawDefault, err := json.Marshal(res)
	if err != nil {
		t.Fatalf("json.Marshal failed: %v", err)
	}
	if len(rawDefault) >= clientMaxOutput {
		t.Fatalf("escape-heavy marshal = %d bytes, want < %d", len(rawDefault), clientMaxOutput)
	}
	rawNoHTML := encodeNoEscapeHTML(t, res)
	if len(rawNoHTML) >= clientMaxOutput {
		t.Fatalf("escape-heavy no-escape encode = %d bytes, want < %d", len(rawNoHTML), clientMaxOutput)
	}
}

func TestBudgetCapsManyEmptyPagesBelowClientLimit(t *testing.T) {
	b := &Budget{}
	res := &Result{Kind: "pdf", PageCount: MaxPages, Sandbox: "seccomp+landlock+rlimit"}
	for i := range MaxPages {
		if err := b.Page(""); err != nil {
			res.Truncated = true
			break
		}
		res.Pages = append(res.Pages, Page{
			N:        i + 1,
			Width:    595.28,
			Height:   841.89,
			NeedsOCR: true,
		})
	}
	if !res.Truncated || len(res.Pages) == 0 || len(res.Pages) >= MaxPages {
		t.Fatalf("truncated=%v pages=%d, want true and 0 < pages < %d", res.Truncated, len(res.Pages), MaxPages)
	}
	raw, err := json.Marshal(res)
	if err != nil {
		t.Fatalf("json.Marshal failed: %v", err)
	}
	if len(raw) >= clientMaxOutput {
		t.Fatalf("many-page marshal = %d bytes, want < %d", len(raw), clientMaxOutput)
	}
}

func TestBudgetCapsEscapeHeavySpreadsheetCells(t *testing.T) {
	b := &Budget{}
	if err := b.Sheet("Data"); err != nil {
		t.Fatal(err)
	}
	cell := strings.Repeat("\x01\"", 20)
	escLen := JSONEscapedLen(cell)
	var rows [][]string
	truncated := false
	for range 200_000 {
		if err := b.Cells(2); err != nil {
			truncated = true
			break
		}
		if err := b.TextBytes(len(cell)*2, escLen*2); err != nil {
			truncated = true
			break
		}
		rows = append(rows, []string{cell, cell})
	}
	if !truncated {
		t.Fatal("expected spreadsheet budget to truncate escape-heavy cells")
	}
	res := &Result{
		Kind:      "xlsx",
		Sheets:    []Sheet{{Name: "Data", Rows: rows}},
		Truncated: truncated,
	}
	raw, err := json.Marshal(res)
	if err != nil {
		t.Fatalf("json.Marshal failed: %v", err)
	}
	if len(raw) >= clientMaxOutput {
		t.Fatalf("spreadsheet marshal = %d bytes, want < %d", len(raw), clientMaxOutput)
	}
	if err := b.Text(-1); !errors.Is(err, ErrBudget) {
		t.Fatalf("negative Text err = %v, want ErrBudget", err)
	}
	if err := b.Cells(-1); !errors.Is(err, ErrBudget) {
		t.Fatalf("negative Cells err = %v, want ErrBudget", err)
	}
	if err := b.Image(-1); !errors.Is(err, ErrBudget) {
		t.Fatalf("negative Image err = %v, want ErrBudget", err)
	}
}

func TestJSONEscapedLenCoversAllBytesAndInvalidUTF8(t *testing.T) {
	// Every single byte 0x00..0xFF (including invalid UTF-8 lead/continuation bytes that encoding/json escapes as \ufffd)
	// must satisfy jsonEscapedLen(s) >= len(json.Marshal(s)) - 2.
	for b := range 256 {
		s := string([]byte{byte(b)})
		raw, err := json.Marshal(s)
		if err != nil {
			t.Fatalf("json.Marshal(0x%02x) failed: %v", b, err)
		}
		if got, want := JSONEscapedLen(s), len(raw)-2; got < want {
			t.Fatalf("byte 0x%02x: JSONEscapedLen=%d < actual JSON escaped len=%d (%s)", b, got, want, string(raw))
		}
	}
	// Multi-byte sequences that are also invalid UTF-8 or special line separators.
	for _, s := range []string{"\x80\xff\xfe", "\xc0\xaf", "\xed\xa0\x80", "\u2028\u2029", "<>&\"\\\x00\x1f"} {
		raw, err := json.Marshal(s)
		if err != nil {
			t.Fatalf("json.Marshal(%q) failed: %v", s, err)
		}
		if got, want := JSONEscapedLen(s), len(raw)-2; got < want {
			t.Fatalf("%x: JSONEscapedLen=%d < actual JSON escaped len=%d", []byte(s), got, want)
		}
	}

	// 4.5 MiB of 0xFF expands 6x (\ufffd) in JSON (~27 MiB uncapped); Budget must cap output strictly below 16 MiB.
	b := &Budget{}
	res := &Result{Kind: "pdf", Sandbox: "seccomp+landlock+rlimit"}
	chunk := string(bytes.Repeat([]byte{0xFF}, 32<<10))
	for range 150 {
		if err := b.Page(chunk); err != nil {
			res.Truncated = true
			break
		}
		res.Pages = append(res.Pages, Page{N: len(res.Pages) + 1, Text: chunk})
	}
	if !res.Truncated {
		t.Fatal("expected Budget to truncate 4.5 MiB of 0xFF bytes")
	}
	res.PageCount = len(res.Pages)
	raw, err := json.Marshal(res)
	if err != nil {
		t.Fatalf("json.Marshal failed: %v", err)
	}
	if len(raw) >= clientMaxOutput {
		t.Fatalf("invalid-UTF8 marshal = %d bytes, want < %d", len(raw), clientMaxOutput)
	}
}
