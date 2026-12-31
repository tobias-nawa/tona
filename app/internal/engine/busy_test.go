// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"context"
	"errors"
	"net"
	"testing"
	"time"
)

// silentListener accepts connections in the kernel and never answers, like an engine that computes on every core.
func silentListener(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ln.Close() })
	return "http://" + ln.Addr().String()
}

func TestSilentEngineIsBusyNotStopped(t *testing.T) {
	c, _ := New(silentListener(t), "")
	ctx, cancel := context.WithTimeout(context.Background(), 400*time.Millisecond)
	defer cancel()
	st := c.StatusInfo(ctx)
	if !st.Running || !st.Busy {
		t.Fatalf("a listener that never answers must read as running and busy: %+v", st)
	}
	hctx, hcancel := context.WithTimeout(context.Background(), 400*time.Millisecond)
	defer hcancel()
	if h := c.Health(hctx); !h.Running || !h.Busy {
		t.Errorf("Health of a silent listener: %+v", h)
	}
	ctx2, cancel2 := context.WithTimeout(context.Background(), 400*time.Millisecond)
	defer cancel2()
	if _, err := c.Chat(ctx2, nil); !errors.Is(err, ErrBusy) {
		t.Errorf("a request without an answer is ErrBusy, got %v", err)
	}
}

func TestRefusedConnectionStaysNotRunning(t *testing.T) {
	down, _ := New("http://127.0.0.1:"+freePort(t), "")
	if st := down.StatusInfo(context.Background()); st.Running || st.Busy {
		t.Errorf("a refused connection is not running: %+v", st)
	}
}
