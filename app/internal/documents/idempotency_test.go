// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type blockingExtractor struct {
	calls   atomic.Int32
	entered chan struct{}
	release chan struct{}
}

func (b *blockingExtractor) Extract(_ context.Context, _ ExtractRequest) (ExtractResponse, error) {
	if b.calls.Add(1) == 1 {
		close(b.entered)
	}
	<-b.release
	return ExtractResponse{DocType: "Other", Title: "T"}, nil
}

func TestIngestIdempotentConcurrentRepeatRunsOneIngest(t *testing.T) {
	st := mustOpen(t)
	ex := &blockingExtractor{entered: make(chan struct{}), release: make(chan struct{})}
	st.Extractor = ex
	data := []byte("Invoice\nTotal: 10.00 EUR\n")
	var wg sync.WaitGroup
	ids := make([]string, 2)
	replayed := make([]bool, 2)
	run := func(i int) {
		defer wg.Done()
		d, rep, err := st.IngestIdempotent(context.Background(), "device:a", "key-12345678", "a.txt", data, nil)
		if err != nil {
			t.Error(err)
			return
		}
		ids[i], replayed[i] = d.ID, rep
	}
	wg.Add(1)
	go run(0)
	select {
	case <-ex.entered:
	case <-time.After(5 * time.Second):
		t.Fatal("first ingest never reached the extractor")
	}
	wg.Add(1)
	go run(1)
	time.Sleep(100 * time.Millisecond)
	close(ex.release)
	wg.Wait()
	if ids[0] == "" || ids[0] != ids[1] {
		t.Fatalf("ids differ: %v", ids)
	}
	if replayed[0] == replayed[1] {
		t.Fatalf("exactly one request must be a replay: %v", replayed)
	}
	if n := ex.calls.Load(); n != 1 {
		t.Fatalf("extractor calls = %d, want 1", n)
	}
	docs, _, err := st.List(Filter{View: "all"})
	if err != nil || len(docs) != 1 {
		t.Fatalf("documents = %d err=%v, want 1", len(docs), err)
	}
}

func TestIngestIdempotentConflictOwnerAndInvalid(t *testing.T) {
	st := mustOpen(t)
	ctx := context.Background()
	first, rep, err := st.IngestIdempotent(ctx, "device:a", "key-12345678", "a.txt", []byte("one"), nil)
	if err != nil || rep {
		t.Fatalf("first: rep=%v err=%v", rep, err)
	}
	again, rep, err := st.IngestIdempotent(ctx, "device:a", "key-12345678", "a.txt", []byte("one"), nil)
	if err != nil || !rep || again.ID != first.ID {
		t.Fatalf("repeat: id=%s rep=%v err=%v", again.ID, rep, err)
	}
	if _, _, err := st.IngestIdempotent(ctx, "device:a", "key-12345678", "a.txt", []byte("two"), nil); !errors.Is(err, ErrIdempotencyConflict) {
		t.Fatalf("different bytes err = %v, want conflict", err)
	}
	other, rep, err := st.IngestIdempotent(ctx, "device:b", "key-12345678", "zzz-unrelated.txt", []byte("Totally different words here 99"), nil)
	if err != nil || rep || other.ID == first.ID {
		t.Fatalf("other device: id=%s rep=%v err=%v", other.ID, rep, err)
	}
	if _, _, err := st.IngestIdempotent(ctx, "device:a", "bad key", "a.txt", []byte("x"), nil); !errors.Is(err, ErrInvalidIdempotencyKey) {
		t.Fatalf("invalid key err = %v", err)
	}
}
