package modelctl

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

// fakeTona is a program that answers like tona's `models` commands and records its arguments.
func fakeTona(t *testing.T, rec string, getScript string) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("shell script")
	}
	script := `#!/bin/sh
echo "$@" >> ` + rec + `
case "$1 $2" in
"models --json") echo '[{"id":"bolt-24gb","name":"Bolt","state":"to_download","size_gb":41},` +
		`{"id":"coder","name":"Coder","state":"installed","size_gb":55},` +
		`{"id":"-rf","name":"bad","state":"to_download"},{"name":"Soon","state":"coming"}]';;
"models get") ` + getScript + `;;
esac
`
	p := filepath.Join(t.TempDir(), "tona")
	if err := os.WriteFile(p, []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	return p
}

const getOK = `case "$*" in
*--yes*) echo '{"event":"progress","line":"fetching bolt 50 %"}'; echo 'not json'; echo '{"event":"done","id":"bolt-24gb"}';;
*) echo '{"event":"licence","id":"bolt-24gb","size_gb":41,"licence":{"name":"MIT","url":"https://example.org/l","condition":"ok"}}'; echo '{"event":"needs_confirm"}'; exit 4;;
esac`

func wait(t *testing.T, c *Controller) Job {
	t.Helper()
	for i := 0; i < 300; i++ {
		if j := c.Job(); j != nil && j.State != "running" {
			return *j
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("job did not finish")
	return Job{}
}

func TestListKeepsOnlyRealModels(t *testing.T) {
	c := New(fakeTona(t, filepath.Join(t.TempDir(), "args"), getOK))
	defer c.Close()
	list, err := c.List(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if len(list) != 2 || list[0].ID != "bolt-24gb" || list[1].State != "installed" {
		t.Errorf("list: %+v", list)
	}
}

func TestTwoStepsLicenceThenDownload(t *testing.T) {
	rec := filepath.Join(t.TempDir(), "args")
	c := New(fakeTona(t, rec, getOK))
	defer c.Close()
	if _, err := c.Begin(context.Background(), "bolt-24gb", false); err != nil {
		t.Fatal(err)
	}
	j := wait(t, c)
	if j.State != "needs_confirm" || j.Licence == nil || j.Licence.Name != "MIT" || j.SizeGB != 41 {
		t.Errorf("preview: %+v", j)
	}
	if got, _ := os.ReadFile(rec); strings.Contains(string(got), "--yes") {
		t.Errorf("the preview must not download: %q", got)
	}
	if _, err := c.Begin(context.Background(), "bolt-24gb", true); err != nil {
		t.Fatal(err)
	}
	j = wait(t, c)
	if j.State != "ok" || j.Line != "fetching bolt 50 %" || !j.Confirm {
		t.Errorf("download: %+v", j)
	}
	if got, _ := os.ReadFile(rec); !strings.Contains(string(got), "models get bolt-24gb --json --yes\n") {
		t.Errorf("arguments: %q", got)
	}
}

func TestOnlyListedModelsAreFetched(t *testing.T) {
	rec := filepath.Join(t.TempDir(), "args")
	c := New(fakeTona(t, rec, getOK))
	defer c.Close()
	for id, want := range map[string]error{
		"coder": ErrUnknown, "nope": ErrUnknown, "": ErrID, "-rf": ErrID, "bolt-24gb; rm -rf /": ErrID,
		"../x": ErrID, "Bolt": ErrID, strings.Repeat("a", 81): ErrID,
	} {
		if _, err := c.Begin(context.Background(), id, true); !errors.Is(err, want) {
			t.Errorf("Begin(%q): %v, want %v", id, err, want)
		}
	}
	if got, _ := os.ReadFile(rec); strings.Contains(string(got), "models get") {
		t.Errorf("a refused id ran tona get: %q", got)
	}
}

func TestOneJobAtATimeAndFailures(t *testing.T) {
	c := New(fakeTona(t, filepath.Join(t.TempDir(), "args"), getOK))
	defer c.Close()
	release := make(chan struct{})
	c.stream = func(ctx context.Context, line func([]byte), name string, args ...string) error {
		<-release
		line([]byte(`{"event":"error","message":"disk full\u0007"}`))
		return errors.New("exit status 1")
	}
	if _, err := c.Begin(context.Background(), "bolt-24gb", true); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Begin(context.Background(), "bolt-24gb", true); !errors.Is(err, ErrBusy) {
		t.Errorf("second job: %v", err)
	}
	close(release)
	if j := wait(t, c); j.State != "failed" || j.Message != "disk full" {
		t.Errorf("failed job: %+v", j)
	}
	// A program that ends without a result is a failure, not a hang
	c.stream = func(context.Context, func([]byte), string, ...string) error { return nil }
	if _, err := c.Begin(context.Background(), "bolt-24gb", true); err != nil {
		t.Fatal(err)
	}
	if j := wait(t, c); j.State != "failed" || j.Message == "" {
		t.Errorf("no answer: %+v", j)
	}
}
