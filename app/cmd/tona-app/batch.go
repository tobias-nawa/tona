// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"context"
	"path/filepath"
	"sync/atomic"
	"time"

	"github.com/tobias-nawa/tona/app/internal/batchjobs"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
)

const batchPollEvery = 2 * time.Second

type batchServices struct {
	store  *batchjobs.Store
	proc   *batchjobs.Processor
	runner *batchjobs.Runner
	busy   *atomic.Int32
	stop   func()
}

func openBatchJobs(dataDir string, eng *engine.Client, parser documents.Parser) (batchServices, error) {
	store, err := batchjobs.Open(filepath.Join(dataDir, "batch-jobs.db"))
	if err != nil {
		return batchServices{}, err
	}
	if err := store.ResumeOnStartup(); err != nil {
		_ = store.Close()
		return batchServices{}, err
	}
	busy := &atomic.Int32{}
	proc := &batchjobs.Processor{
		Engine: eng,
		Parser: parser,
		OCR:    &documents.ModelOCR{Client: eng},
	}
	runner := batchjobs.NewRunner(store, proc, eng, func(context.Context) (bool, string) {
		if busy.Load() > 0 {
			return true, "Paused while you chat"
		}
		return false, ""
	})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		runner.Run(ctx, batchPollEvery)
		close(done)
	}()
	return batchServices{
		store: store, proc: proc, runner: runner, busy: busy,
		stop: func() {
			cancel()
			<-done
			_ = store.Close()
		},
	}, nil
}
