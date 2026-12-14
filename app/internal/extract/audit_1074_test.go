// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"runtime"
	"strings"
	"testing"
	"time"
)

func TestExtractJSONDeepNestingNoOOM(t *testing.T) {
	// Crafted ~118 KiB deeply nested JSON that triggers O(depth * elements) blowup in stdlib json.Indent.
	var buf bytes.Buffer
	buf.WriteString(strings.Repeat("[", 9000))
	buf.WriteString(strings.Repeat("0,", 50000))
	buf.WriteByte('0')
	buf.WriteString(strings.Repeat("]", 9000))
	data := buf.Bytes()

	runtime.GC()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	start := time.Now()
	res, err := Extract(context.Background(), "deep.json", data)
	took := time.Since(start)
	runtime.ReadMemStats(&after)

	if err != nil {
		t.Fatalf("Extract deep.json: %v", err)
	}
	if took > time.Second {
		t.Fatalf("deep.json took %v, want < 1s", took)
	}
	if allocBytes := after.TotalAlloc - before.TotalAlloc; allocBytes > 4<<20 {
		t.Fatalf("deep.json allocated %d bytes, want < 4 MiB", allocBytes)
	}
	if len(res.Pages) != 1 || res.Pages[0].Text != string(data) {
		t.Fatalf("expected raw fallback text of len %d, got len %d", len(data), len(res.Pages[0].Text))
	}
}

func TestIndentJSONBoundedRespectsLimitsAndFormat(t *testing.T) {
	in := []byte(`{"a":1,"b":[true,false,null,{}],"c":[]}`)
	got, ok := indentJSONBounded(in, maxJSONIndentDepth, maxExtractedText)
	if !ok {
		t.Fatal("expected valid shallow JSON to format")
	}
	want := "{\n  \"a\": 1,\n  \"b\": [\n    true,\n    false,\n    null,\n    {}\n  ],\n  \"c\": []\n}"
	if got != want {
		t.Fatalf("indentJSONBounded =\n%s\nwant:\n%s", got, want)
	}
	if _, ok := indentJSONBounded(in, maxJSONIndentDepth, 10); ok {
		t.Fatal("expected output cap to reject formatting")
	}
	if _, ok := indentJSONBounded([]byte("{invalid"), maxJSONIndentDepth, maxExtractedText); ok {
		t.Fatal("expected invalid JSON to fail")
	}
}

func TestExtractXMLDeepLongPathNoQuadraticChurn(t *testing.T) {
	tag := "T" + strings.Repeat("x", 2047)
	var buf strings.Builder
	buf.WriteString("<Invoice>")
	for range 250 {
		buf.WriteByte('<')
		buf.WriteString(tag)
		buf.WriteByte('>')
	}
	for range 20000 {
		buf.WriteString("<a>1</a>")
	}
	for range 250 {
		buf.WriteString("</")
		buf.WriteString(tag)
		buf.WriteByte('>')
	}
	buf.WriteString("<ID>INV-2026-99</ID></Invoice>")
	data := []byte(buf.String())

	runtime.GC()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	start := time.Now()
	res, err := Extract(context.Background(), "hostile.xml", data)
	took := time.Since(start)
	runtime.ReadMemStats(&after)

	if err != nil {
		t.Fatalf("Extract hostile.xml: %v", err)
	}
	if took > 2*time.Second {
		t.Fatalf("hostile.xml took %v, want < 2s", took)
	}
	if allocBytes := after.TotalAlloc - before.TotalAlloc; allocBytes > 64<<20 {
		t.Fatalf("hostile.xml allocated %d bytes, want < 64 MiB", allocBytes)
	}
	// After unwinding the 250 deep tags, normal top-level Invoice fields still parse cleanly.
	if res.Meta == nil || res.Meta.InvoiceID != "INV-2026-99" {
		t.Fatalf("expected InvoiceID INV-2026-99 after unwinding deep tags, got meta=%+v", res.Meta)
	}
}

func TestExtractXMLHonorsCanceledContext(t *testing.T) {
	var buf strings.Builder
	buf.WriteString("<root>")
	for range 2000 {
		buf.WriteString("<a>1</a>")
	}
	buf.WriteString("</root>")
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	_, err := Extract(ctx, "cancel.xml", []byte(buf.String()))
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
}

func TestExtractXMLCapsVATBreakdown(t *testing.T) {
	var buf strings.Builder
	buf.WriteString("<Invoice><ID>INV-CAP</ID>")
	for i := range 200 {
		fmt.Fprintf(&buf, "<TaxSubtotal><TaxableAmount>%d.00</TaxableAmount><TaxAmount>1.90</TaxAmount></TaxSubtotal>", i+1)
	}
	buf.WriteString("</Invoice>")

	res, err := Extract(context.Background(), "vat.xml", []byte(buf.String()))
	if err != nil {
		t.Fatalf("Extract vat.xml: %v", err)
	}
	if res.Meta == nil || res.Meta.Structured == nil {
		t.Fatalf("expected structured metadata, got %+v", res.Meta)
	}
	rawVAT, ok := res.Meta.Structured["vat_breakdown"].([]map[string]string)
	if !ok {
		t.Fatalf("unexpected vat_breakdown type: %T", res.Meta.Structured["vat_breakdown"])
	}
	if len(rawVAT) != maxXMLVATEntries {
		t.Fatalf("len(vat_breakdown) = %d, want %d", len(rawVAT), maxXMLVATEntries)
	}
}
