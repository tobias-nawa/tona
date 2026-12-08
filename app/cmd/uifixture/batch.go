// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"context"
	"os"
	"path/filepath"
	"time"

	"github.com/tobias-nawa/tona/app/internal/batchjobs"
	"github.com/tobias-nawa/tona/app/internal/engine"
)

type fixtureBatch struct {
	store  *batchjobs.Store
	proc   *batchjobs.Processor
	runner *batchjobs.Runner
	folder string
	stop   func()
}

func seedBatchJobs(dir string, eng *engine.Client) (fixtureBatch, error) {
	sampleDir := filepath.Join(dir, "batch-invoices")
	if err := os.MkdirAll(sampleDir, 0o700); err != nil {
		return fixtureBatch{}, err
	}
	files := map[string]string{
		"01-acme-cloud.txt":       "From: Acme Cloud GmbH\nDate: 2026-11-01\nDue: 2026-11-15\nTotal: 149.90 EUR\nIBAN: DE89370400440532013000\n",
		"02-nordic-supply.txt":    "From: Nordic Supply\nDate: 2026-11-02\nItem A  40.00\nItem B  50.00\nTotal: 120.00 EUR\n",
		"03-studio-memo.txt":      "From: Studio Memo\nDate: 2026-11-03\nMeeting notes without a total amount.\n",
		"04-harbor-logistics.txt": "From: Harbor Logistics\nDate: 2026-11-04\nTotal: 84.50 EUR\n",
	}
	for name, body := range files {
		if err := os.WriteFile(filepath.Join(sampleDir, name), []byte(body), 0o600); err != nil {
			return fixtureBatch{}, err
		}
	}
	store, err := batchjobs.Open(filepath.Join(dir, "batch-jobs.db"))
	if err != nil {
		return fixtureBatch{}, err
	}
	proc := &batchjobs.Processor{Engine: eng}
	runner := batchjobs.NewRunner(store, proc, eng, nil)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		runner.Run(ctx, 120*time.Millisecond)
		close(done)
	}()
	return fixtureBatch{
		store: store, proc: proc, runner: runner, folder: sampleDir,
		stop: func() {
			cancel()
			<-done
			_ = store.Close()
		},
	}, nil
}
