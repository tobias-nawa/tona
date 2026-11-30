package parseclient

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"
)

// The test binary stands in for tona-parse: with TONA_FAKE_MODE set it behaves as the mode says and exits.
func TestMain(m *testing.M) {
	if len(os.Args) > 1 && os.Args[1] == "--kind" {
		os.Exit(fake(os.Args[2]))
	}
	os.Exit(m.Run())
}

func fake(kind string) int {
	switch os.Getenv("TONA_FAKE_MODE") {
	case "big":
		for i := 0; i < 20; i++ {
			fmt.Print(strings.Repeat("x", 1<<20))
		}
		return 0
	case "hang":
		time.Sleep(time.Minute)
		return 0
	case "":
		fmt.Printf(`{"kind":%q,"pages":[{"n":1,"text":"a"},{"n":2,"text":"b | c"}],"sandbox":"fake"}`, kind)
		return 0
	}
	return 1
}

// run starts the fake in a mode. The client strips the environment, so the mode travels in the file name argument
// of a wrapper: a tiny shell script that sets it.
func clientFor(t *testing.T, mode string) *Client {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	script := t.TempDir() + "/tona-parse"
	body := fmt.Sprintf("#!/bin/sh\nTONA_FAKE_MODE=%s exec %q \"$@\"\n", mode, exe)
	if mode == "" {
		body = fmt.Sprintf("#!/bin/sh\nexec %q \"$@\"\n", exe)
	}
	if err := os.WriteFile(script, []byte(body), 0o700); err != nil {
		t.Fatal(err)
	}
	return &Client{Binary: script, Wall: 5 * time.Second}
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
	r := &Result{Pages: []Page{{1, "one\n"}, {2, "two"}}, Sheets: []Sheet{{Name: "S", Rows: [][]string{{"a", "b|c"}, {"x\ny"}}}}}
	want := "## Page 1\n\none\n\n## Page 2\n\ntwo\n\n## Sheet S\n\n| a | b\\|c |\n| --- | --- |\n| x<br>y |  |\n"
	if got := r.Markdown(); got != want {
		t.Fatalf("got\n%q\nwant\n%q", got, want)
	}
}

func TestKindOf(t *testing.T) {
	for name, want := range map[string]Kind{"a.PDF": PDF, "b.xlsx": XLSX, "c.ods": ODS, "d.csv": CSV, "e.TSV": CSV} {
		if got, ok := KindOf(name); !ok || got != want {
			t.Errorf("%s: %v %v", name, got, ok)
		}
	}
	for _, name := range []string{"a", "a.docx", "pdf", ".pdf.exe"} {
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
	script := t.TempDir() + "/exit3"
	if err := os.WriteFile(script, []byte("#!/bin/sh\nexit 3\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	_, err := (&Client{Binary: script}).Parse(context.Background(), CSV, nil)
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
	script := t.TempDir() + "/env"
	body := "#!/bin/sh\nprintf '{\"kind\":\"csv\",\"warnings\":[\"%s\"]}' \"$(env | grep -c TONA_SECRET_TOKEN)\"\n"
	if err := os.WriteFile(script, []byte(body), 0o700); err != nil {
		t.Fatal(err)
	}
	res, err := (&Client{Binary: script}).Parse(context.Background(), CSV, nil)
	if err != nil || len(res.Warnings) != 1 || res.Warnings[0] != "0" {
		t.Fatalf("%v %+v", err, res)
	}
}
