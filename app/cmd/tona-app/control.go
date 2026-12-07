// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"log"
	"net"
	"net/url"
	"os"

	"github.com/tobias-nawa/tona/app/internal/enginectl"
)

// openControl returns the controller for --engine-control, or nil when the app only watches the engine. "auto" never
// fails: without a tona program or with a remote engine the app keeps the "tona start" hint. A path that is given
// and unusable is an error.
func openControl(o options, engineURL string) (*enginectl.Controller, error) {
	if o.engineControl == "off" {
		return nil, nil
	}
	// Only an engine on this PC can be started by this PC
	if u, err := url.Parse(engineURL); err != nil || u.Scheme != "http" || !loopback(u.Hostname()) {
		if o.engineControl != "auto" {
			log.Printf("--engine-control ignored: the engine at %s is not on this PC", engineURL)
		}
		return nil, nil
	}
	bin := o.engineControl
	if bin == "auto" {
		self, _ := os.Executable()
		found, err := enginectl.Find(self)
		if err != nil {
			log.Printf("the app cannot start the engine (%v); start it with: tona start", err)
			return nil, nil
		}
		bin = found
	}
	return enginectl.New(bin, o.engineLog)
}

func loopback(host string) bool {
	ip := net.ParseIP(host)
	return host == "localhost" || (ip != nil && ip.IsLoopback())
}
