// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"context"
	"path/filepath"

	"github.com/tobias-nawa/tona/app/internal/agentd"
	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/enginectl"
	"github.com/tobias-nawa/tona/app/internal/modelctl"
	"github.com/tobias-nawa/tona/app/internal/notify"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
	"github.com/tobias-nawa/tona/app/internal/server"
)

func asPDFRenderer(p documents.Parser) parseclient.PDFRenderer {
	r, _ := p.(parseclient.PDFRenderer)
	return r
}

func openControlAndModels(o options, engURL string) (*enginectl.Controller, *modelctl.Controller, func(), error) {
	ctl, err := openControl(o, engURL)
	if err != nil || ctl == nil {
		return nil, nil, func() {}, err
	}
	models := modelctl.New(ctl.Bin())
	return ctl, models, func() {
		models.Close()
		ctl.Close()
	}, nil
}

func openNotify(dataDir string, sheets *canvas.Store) (*notify.Policy, *agentd.Client, notify.Notifier, func(), error) {
	pol, err := notify.OpenPolicy(filepath.Join(dataDir, "notify-policy.json"))
	if err != nil {
		return nil, nil, nil, nil, err
	}
	osNotifier := notify.NewOSNotifier("Tona", nil)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { server.WatchClocks(ctx, sheets, osNotifier, canvasClockTickEvery); close(done) }()
	cleanup := func() {
		cancel()
		<-done
		_ = osNotifier.Close()
	}
	return pol, agentd.NewClient(agentd.DefaultPort, configPath("agent-token")), osNotifier, cleanup, nil
}
