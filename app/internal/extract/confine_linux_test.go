// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build linux

package extract

import (
	"context"
	"encoding/json"
	"errors"
	"net"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"
)

type confineContract struct {
	ReadPaths      []string `json:"read_paths"`
	DeniedSyscalls []string `json:"denied_syscalls"`
	Rlimits        struct {
		AddressSpace uint64 `json:"address_space"`
		OpenFiles    uint64 `json:"open_files"`
	} `json:"rlimits"`
	HeifConvert struct {
		FileSize uint64 `json:"file_size"`
	} `json:"heif_convert"`
}

func TestConfinementMatchesTheSharedContract(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", "..", "data", "contracts", "confinement.json"))
	if err != nil {
		t.Fatal(err)
	}
	var c confineContract
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(c.ReadPaths, confineReadPaths) {
		t.Errorf("read paths %v, contract %v", confineReadPaths, c.ReadPaths)
	}
	if c.Rlimits.AddressSpace != confineAddressSpace || c.Rlimits.OpenFiles != confineOpenFiles || c.HeifConvert.FileSize != heifConvertFileSize {
		t.Errorf("limits differ from the contract: %+v", c)
	}
	want := map[string]uintptr{"socket": syscall.SYS_SOCKET, "socketpair": syscall.SYS_SOCKETPAIR}
	var got []uintptr
	for _, n := range c.DeniedSyscalls {
		got = append(got, want[n])
	}
	if !slices.Equal(got, confineDeniedSyscalls) {
		t.Errorf("denied syscalls %v, contract %v", confineDeniedSyscalls, c.DeniedSyscalls)
	}
}

func runConfined(t *testing.T, script, input string, dir string) error {
	t.Helper()
	confineConverters = true
	t.Cleanup(func() { confineConverters = false })
	return runImageConverter(context.Background(), "/bin/sh", []string{"-c", script}, dir, input, dir)
}

func skipWithoutLandlock(t *testing.T, dir, in string) {
	t.Helper()
	err := runConfined(t, "true", in, dir)
	if errors.Is(err, errCannotConfine) {
		t.Skipf("no Landlock: %v", err)
	}
	if err != nil {
		t.Fatalf("confined true: %v", err)
	}
}

func TestConfinedDecoderReadsOnlyItsInputAndWritesOnlyItsFolder(t *testing.T) {
	root := t.TempDir()
	work := filepath.Join(root, "out")
	inDir := filepath.Join(root, "in")
	for _, d := range []string{work, inDir} {
		if err := os.Mkdir(d, 0o700); err != nil {
			t.Fatal(err)
		}
	}
	in := filepath.Join(inDir, "in.heic")
	secret := filepath.Join(root, "secret.txt")
	for p, body := range map[string]string{in: "photo", secret: "secret"} {
		if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	skipWithoutLandlock(t, work, in)

	if err := runConfined(t, `cat "`+in+`" > "`+filepath.Join(work, "out.png")+`"`, in, work); err != nil {
		t.Fatalf("legitimate run failed: %v", err)
	}
	if b, _ := os.ReadFile(filepath.Join(work, "out.png")); string(b) != "photo" {
		t.Fatalf("output = %q", b)
	}
	for name, script := range map[string]string{
		"read a neighbor":      `cat "` + secret + `"`,
		"read the passwd file": `cat /etc/passwd`,
		"write outside":        `echo x > "` + filepath.Join(root, "evil.txt") + `"`,
		"change the input":     `echo x >> "` + in + `"`,
		"delete the input":     `rm "` + in + `"`,
		"list the home folder": `ls "$HOME/.."`,
		"write in the system":  `echo x > /var/tmp/tona-go-confine-probe`,
	} {
		if err := runConfined(t, script, in, work); err == nil {
			t.Errorf("%s: confined decoder succeeded", name)
		}
	}
	for _, p := range []string{filepath.Join(root, "evil.txt"), "/var/tmp/tona-go-confine-probe"} {
		if _, err := os.Stat(p); err == nil {
			t.Errorf("%s was created", p)
		}
	}
	if b, _ := os.ReadFile(in); string(b) != "photo" {
		t.Errorf("input changed to %q", b)
	}
}

func TestConfinedDecoderHasNoNetworkAndLimits(t *testing.T) {
	work := t.TempDir()
	in := filepath.Join(work, "in.heic")
	if err := os.WriteFile(in, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	skipWithoutLandlock(t, work, in)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	accepted := make(chan struct{}, 1)
	go func() {
		if c, err := ln.Accept(); err == nil {
			c.Close()
			accepted <- struct{}{}
		}
	}()
	port := ln.Addr().(*net.TCPAddr).Port
	if _, err := os.Stat("/usr/bin/bash"); err == nil {
		script := "exec 3<>/dev/tcp/127.0.0.1/" + strings.TrimSpace(itoa(port))
		confineConverters = true
		err := runImageConverter(context.Background(), "/usr/bin/bash", []string{"-c", script}, work, in, work)
		confineConverters = false
		if err == nil {
			t.Error("confined decoder connected to a local server")
		}
		select {
		case <-accepted:
			t.Error("the server saw a connection")
		case <-time.After(200 * time.Millisecond):
		}
	}
	if err := runConfined(t, `test "$(ulimit -n)" = 64 && test "$(ulimit -v)" = 4194304`, in, work); err != nil {
		t.Errorf("limits are not the contract's: %v", err)
	}
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var b []byte
	for ; n > 0; n /= 10 {
		b = append([]byte{byte('0' + n%10)}, b...)
	}
	return string(b)
}
