// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build linux && cgo

package integration

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"os"
	"strings"
	"testing"
)

func buildTextPDFForSandbox(lines ...string) []byte {
	var b bytes.Buffer
	offsets := []int{}
	obj := func(body string) {
		offsets = append(offsets, b.Len())
		fmt.Fprintf(&b, "%d 0 obj\n%s\nendobj\n", len(offsets), body)
	}
	b.WriteString("%PDF-1.4\n")
	kids := make([]string, 0, len(lines))
	for i := range lines {
		kids = append(kids, fmt.Sprintf("%d 0 R", 4+2*i))
	}
	obj("<< /Type /Catalog /Pages 2 0 R >>")
	obj(fmt.Sprintf("<< /Type /Pages /Kids [%s] /Count %d >>", strings.Join(kids, " "), len(lines)))
	obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
	for i, l := range lines {
		stream := fmt.Sprintf("BT /F1 18 Tf 72 700 Td (%s) Tj ET", l)
		obj(fmt.Sprintf("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>", 5+2*i))
		obj(fmt.Sprintf("<< /Length %d >>\nstream\n%s\nendstream", len(stream), stream))
	}
	xref := b.Len()
	fmt.Fprintf(&b, "xref\n0 %d\n0000000000 65535 f \n", len(offsets)+1)
	for _, o := range offsets {
		fmt.Fprintf(&b, "%010d 00000 n \n", o)
	}
	fmt.Fprintf(&b, "trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n", len(offsets)+1, xref)
	return b.Bytes()
}

type renderedOutput struct {
	Kind        string `json:"kind"`
	Page        int    `json:"page"`
	PageCount   int    `json:"page_count"`
	Width       int    `json:"width"`
	Height      int    `json:"height"`
	ImageMime   string `json:"image_mime"`
	ImageBase64 string `json:"image_base64"`
	Sandbox     string `json:"sandbox"`
}

func assertActiveSandbox(t *testing.T, status string) {
	t.Helper()
	if !strings.Contains(status, "seccomp+rlimit") {
		t.Fatalf("expected active sandbox, got %q", status)
	}
	if lsm, err := os.ReadFile("/sys/kernel/security/lsm"); err == nil && strings.Contains(string(lsm), "landlock") &&
		!strings.HasPrefix(status, "landlock+") {
		t.Fatalf("kernel has Landlock but sandbox says %q", status)
	}
}

func assertRenderedPage(t *testing.T, o outcome, wantPage, wantCount, wantMaxDim int) []byte {
	t.Helper()
	if o.code != 0 || o.signal != 0 {
		t.Fatalf("tona-parse pdf-render failed: %v", o)
	}
	var res renderedOutput
	if err := json.Unmarshal([]byte(o.stdout), &res); err != nil {
		t.Fatalf("invalid JSON: %v\n%s", err, o.stdout)
	}
	assertActiveSandbox(t, res.Sandbox)
	if res.Kind != "pdf-render" || res.Page != wantPage || res.PageCount != wantCount {
		t.Fatalf("unexpected render metadata: %+v", res)
	}
	if max(res.Width, res.Height) != wantMaxDim {
		t.Fatalf("rendered size %dx%d, want longest edge %d", res.Width, res.Height, wantMaxDim)
	}
	raw, err := base64.StdEncoding.DecodeString(res.ImageBase64)
	if err != nil || len(raw) == 0 {
		t.Fatalf("invalid base64 image: err=%v len=%d", err, len(raw))
	}
	img, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("rendered image cannot be decoded: %v", err)
	}
	if img.Bounds().Dx() != res.Width || img.Bounds().Dy() != res.Height {
		t.Fatalf("decoded bounds %v != %dx%d", img.Bounds(), res.Width, res.Height)
	}
	return raw
}

func TestRenderPDFPageInsideSandbox(t *testing.T) {
	bin := probeBinary(t)
	pdfBytes := buildTextPDFForSandbox("First Page Invoice", "Second Page Appendix")

	o1 := start(t, bin, pdfBytes, "--kind", "pdf-render", "--page", "1", "--max-dim", "800")
	raw1 := assertRenderedPage(t, o1, 1, 2, 800)

	o2 := start(t, bin, pdfBytes, "--kind", "pdf-render", "--page", "2", "--max-dim", "1200")
	raw2 := assertRenderedPage(t, o2, 2, 2, 1200)

	if bytes.Equal(raw1, raw2) {
		t.Fatal("page 1 and page 2 rendered identically")
	}
}

func TestRenderPDFPageErrorsInsideSandbox(t *testing.T) {
	bin := probeBinary(t)
	pdfBytes := buildTextPDFForSandbox("Only Page")

	if o := start(t, bin, pdfBytes, "--kind", "pdf-render", "--page", "0"); o.code != exitUsage || o.stdout != "" {
		t.Errorf("page 0: %v", o)
	}
	if o := start(t, bin, pdfBytes, "--kind", "pdf-render", "--page", "2"); o.code != exitFailed || o.stdout != "" {
		t.Errorf("out-of-range page: %v", o)
	}
	if o := start(t, bin, pdfBytes, "--kind", "pdf-render", "--max-dim", "-5"); o.code != exitUsage || o.stdout != "" {
		t.Errorf("negative max-dim: %v", o)
	}
	if o := start(t, bin, []byte("not a pdf"), "--kind", "pdf-render", "--page", "1"); o.code != exitFailed || o.stdout != "" {
		t.Errorf("non-pdf: %v", o)
	}
	if o := start(t, bin, pdfBytes[:40], "--kind", "pdf-render", "--page", "1"); o.code != exitFailed || o.stdout != "" {
		t.Errorf("corrupt pdf: %v", o)
	}
}
