// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
//go:build darwin && cgo

package integration

import (
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

const darwinSecretText = "TONA-SECRET-CONTENT-7"

func TestHostileFileCannotReadOtherFiles(t *testing.T) {
	bin := probeBinary(t)
	secret := filepath.Join(t.TempDir(), "secret.txt")
	if err := os.WriteFile(secret, []byte(darwinSecretText), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{secret, "/etc/passwd"} {
		o := mustStop(t, bin, "read", p)
		if strings.Contains(o.stdout, darwinSecretText) {
			t.Errorf("read %s leaked its content", p)
		}
	}
	mustStop(t, bin, "list", filepath.Dir(secret))
	mustStop(t, bin, "list", "/")
}

func TestHostileFileCannotReachTheNetwork(t *testing.T) {
	bin := probeBinary(t)
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Skip("no loopback:", err)
	}
	defer l.Close()
	var hits atomic.Int32
	go func() {
		for {
			c, err := l.Accept()
			if err != nil {
				return
			}
			hits.Add(1)
			c.Close()
		}
	}()
	u, err := net.ListenPacket("udp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer u.Close()
	var packets atomic.Int32
	go func() {
		buf := make([]byte, 16)
		for {
			if _, _, err := u.ReadFrom(buf); err != nil {
				return
			}
			packets.Add(1)
		}
	}()
	mustStop(t, bin, "tcp", l.Addr().String())
	mustStop(t, bin, "udp", u.LocalAddr().String())
	time.Sleep(200 * time.Millisecond)
	if hits.Load() != 0 || packets.Load() != 0 {
		t.Fatalf("the listeners saw %d connections and %d packets", hits.Load(), packets.Load())
	}
}
