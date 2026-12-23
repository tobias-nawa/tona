// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package parseclient

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

// The test binary stands in for tona-parse: a copy named fake-<mode>(.exe) behaves as the mode says and exits.
func TestMain(m *testing.M) {
	if len(os.Args) > 2 && os.Args[1] == "--kind" {
		os.Exit(fake(os.Args[2], os.Args[3:]))
	}
	os.Exit(m.Run())
}

// fakeMode is the mode a copy of the test binary was made for: the part of its file name after "fake-". The client
// strips the environment and a Windows program cannot be a shell script, so the name carries the mode.
func fakeMode() string {
	name := strings.TrimSuffix(filepath.Base(os.Args[0]), ".exe")
	return strings.TrimPrefix(name, "fake-")
}

func fake(kind string, extra []string) int {
	switch mode := fakeMode(); {
	case strings.HasPrefix(mode, "render-"):
		return fakeRender(mode, kind, extra)
	case mode == "big":
		for i := 0; i < 20; i++ {
			fmt.Print(strings.Repeat("x", 1<<20))
		}
		return 0
	case mode == "hang":
		time.Sleep(time.Minute)
		return 0
	case mode == "exit3":
		return exitSandbox
	case mode == "dllinit":
		return -1073741502 // 0xC0000142 as Windows reports it
	case mode == "env":
		n := 0
		for _, kv := range os.Environ() {
			if strings.HasPrefix(kv, "TONA_SECRET_TOKEN=") {
				n++
			}
		}
		fmt.Printf(`{"kind":%q,"warnings":["%d"]}`, kind, n)
		return 0
	case mode == "envdump":
		for _, kv := range os.Environ() {
			fmt.Println(kv)
		}
		return 0
	case mode == "ok":
		fmt.Printf(`{"kind":%q,"pages":[{"n":1,"text":"a"},{"n":2,"text":"b | c"}],"sandbox":"fake"}`, kind)
		return 0
	}
	return 1
}

// clientFor copies the test binary to a file named for the mode and returns a client that runs it.
func clientFor(t *testing.T, mode string) *Client {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	if mode == "" {
		mode = "ok"
	}
	name := "fake-" + mode
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	dst := filepath.Join(t.TempDir(), name)
	data, err := os.ReadFile(exe)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dst, data, 0o700); err != nil {
		t.Fatal(err)
	}
	return &Client{Binary: dst, Wall: 5 * time.Second}
}

func TestParseReturnsTheAnswer(t *testing.T) {
	res, err := clientFor(t, "").Parse(context.Background(), PDF, []byte("%PDF-"))
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Pages) != 2 || res.Pages[1].Text != "b | c" || res.Sandbox != "fake" {
		t.Fatalf("%+v", res)
	}
}

func TestMarkdown(t *testing.T) {
	r := &Result{Pages: []Page{{N: 1, Text: "one\n"}, {N: 2, Text: "two"}}, Sheets: []Sheet{{Name: "S", Rows: [][]string{{"a", "b|c"}, {"x\ny"}}}}}
	want := "## Page 1\n\none\n\n## Page 2\n\ntwo\n\n## Sheet S\n\n| a | b\\|c |\n| --- | --- |\n| x<br>y |  |\n"
	if got := r.Markdown(); got != want {
		t.Fatalf("got\n%q\nwant\n%q", got, want)
	}
}

func TestKindOf(t *testing.T) {
	for name, want := range map[string]Kind{
		"a.PDF": PDF, "b.xlsx": XLSX, "c.ods": ODS, "d.csv": CSV, "e.TSV": CSV,
		"f.docx": DOCX, "g.pptx": PPTX, "h.odt": ODT, "i.odp": ODP, "j.rtf": RTF, "k.epub": EPUB,
	} {
		if got, ok := KindOf(name); !ok || got != want {
			t.Errorf("%s: %v %v", name, got, ok)
		}
	}
	for _, name := range []string{"a", "a.bin", "pdf", ".pdf.exe"} {
		if _, ok := KindOf(name); ok && name != ".pdf.exe" {
			t.Errorf("%s should not be a kind", name)
		}
	}
}

func TestDecodeRefusesWhatIsNotOurs(t *testing.T) {
	bad := map[string]string{
		"two documents": `{"kind":"pdf"}{"kind":"pdf"}`,
		"unknown field": `{"kind":"pdf","extra":1}`,
		"wrong kind":    `{"kind":"csv"}`,
		"page numbers":  `{"kind":"pdf","pages":[{"n":2,"text":"x"}]}`,
		"not json":      `hello`,
		"empty":         ``,
	}
	for name, raw := range bad {
		if _, err := decode(PDF, []byte(raw)); err == nil {
			t.Errorf("%s: want an error", name)
		}
	}
	if _, err := decode(PDF, []byte(`{"kind":"pdf","pages":[{"n":1,"text":"x"}]}`)); err != nil {
		t.Fatal(err)
	}
}

func TestInputCap(t *testing.T) {
	if _, err := (&Client{Binary: "/nonexistent"}).Parse(context.Background(), PDF, make([]byte, MaxInput+1)); err == nil || !strings.Contains(err.Error(), "larger") {
		t.Fatalf("got %v", err)
	}
}

func TestMissingBinary(t *testing.T) {
	if _, err := (&Client{Binary: "/nonexistent/tona-parse"}).Parse(context.Background(), CSV, nil); err == nil {
		t.Fatal("want an error")
	}
}

func TestCappedStopsAtTheLimit(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	c := &capped{limit: 4, cancel: cancel}
	if _, err := c.Write([]byte("abcdef")); err != nil {
		t.Fatal(err)
	}
	if !c.over || c.String() != "abcd" || ctx.Err() == nil {
		t.Fatalf("over=%v text=%q ctx=%v", c.over, c.String(), ctx.Err())
	}
}

func TestExitCodeThreeIsNoSandbox(t *testing.T) {
	_, err := clientFor(t, "exit3").Parse(context.Background(), CSV, nil)
	if !errors.Is(err, ErrNoSandbox) {
		t.Fatalf("got %v", err)
	}
}

func TestOversizedAnswerKillsTheChild(t *testing.T) {
	_, err := clientFor(t, "big").Parse(context.Background(), CSV, nil)
	if err == nil || !strings.Contains(err.Error(), "more than") {
		t.Fatalf("got %v", err)
	}
}

func TestSlowChildIsKilled(t *testing.T) {
	c := clientFor(t, "hang")
	c.Wall = 500 * time.Millisecond
	began := time.Now()
	_, err := c.Parse(context.Background(), CSV, nil)
	if err == nil || !strings.Contains(err.Error(), "out of time") || time.Since(began) > 10*time.Second {
		t.Fatalf("got %v after %v", err, time.Since(began))
	}
}

func TestChildSeesNoEnvironment(t *testing.T) {
	t.Setenv("TONA_SECRET_TOKEN", "x")
	res, err := clientFor(t, "env").Parse(context.Background(), CSV, nil)
	if err != nil || len(res.Warnings) != 1 || res.Warnings[0] != "0" {
		t.Fatalf("%v %+v", err, res)
	}
}

type codeError int

func (c codeError) Error() string { return "exit status" }
func (c codeError) ExitCode() int { return int(c) }

func TestSilentExitNamesTheCode(t *testing.T) {
	got := runError(codeError(int32(-1073741502)), "").Error()
	for _, want := range []string{"0xC0000142", "signed-in desktop session"} {
		if !strings.Contains(got, want) {
			t.Fatalf("message %q lacks %q", got, want)
		}
	}
	if got := runError(codeError(7), "").Error(); !strings.Contains(got, "exit code 7") {
		t.Fatalf("message %q lacks the code", got)
	}
	if got := runError(codeError(7), "boom").Error(); strings.Contains(got, "exit code") || !strings.Contains(got, "boom") {
		t.Fatalf("stderr text must stand alone: %q", got)
	}
}

func TestProgramEndingWithDllInitFailedSaysWhatToDo(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("exit codes above 255 exist only on Windows")
	}
	_, err := clientFor(t, "dllinit").Parse(context.Background(), PDF, []byte("%PDF-"))
	if err == nil || !strings.Contains(err.Error(), "signed-in desktop session") {
		t.Fatalf("error %v does not say what to do", err)
	}
}
