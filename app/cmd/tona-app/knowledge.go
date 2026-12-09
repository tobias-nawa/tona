// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"context"
	"path/filepath"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/knowledge"
)

func openIndexAndKnowledge(dataDir string, eng *engine.Client, st appStores) (*index.Index, *index.Syncer, *knowledge.Syncer, func(), error) {
	ix, syncer, stopIdx, err := openIndex(dataDir, eng, st)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	ks, err := knowledge.Open(filepath.Join(dataDir, ".tona", "knowledge.db"))
	if err != nil {
		stopIdx()
		return nil, nil, nil, nil, err
	}
	kg := knowledge.NewSyncer(ks, st.notes, st.docs, st.chats, st.sources)
	ctx, stop := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		kg.Run(ctx, searchSyncEvery)
		close(done)
	}()
	cleanup := func() {
		stop()
		<-done
		_ = ks.Close()
		stopIdx()
	}
	return ix, syncer, kg, cleanup, nil
}
