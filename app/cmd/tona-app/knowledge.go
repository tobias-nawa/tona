// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"context"
	"path/filepath"

	"github.com/tobias-nawa/tona/app/internal/knowledge"
)

func openKnowledge(dataDir string, st appStores) (*knowledge.Syncer, func() error, error) {
	ks, err := knowledge.Open(filepath.Join(dataDir, ".tona", "knowledge.db"))
	if err != nil {
		return nil, nil, err
	}
	kg := knowledge.NewSyncer(ks, st.notes, st.docs, st.chats, st.sources)
	ctx, stop := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		kg.Run(ctx, searchSyncEvery)
		close(done)
	}()
	cleanup := func() error {
		stop()
		<-done
		return ks.Close()
	}
	return kg, cleanup, nil
}
