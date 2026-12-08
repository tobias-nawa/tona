// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"fmt"
	"log"
	"net"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/enginectl"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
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

// openParser wires tona-parse when present next to tona-app, via TONA_PARSE_BIN, or on PATH.
// Returns nil gracefully when absent so plain-text documents still work.
func openParser() documents.Parser {
	self, _ := os.Executable()
	return openParserFor(self, os.Getenv("TONA_PARSE_BIN"))
}

func openParserFor(self, envBin string) documents.Parser {
	bin, err := findParser(self, envBin)
	if err != nil {
		if strings.TrimSpace(envBin) != "" {
			log.Printf("TONA_PARSE_BIN ignored: %v", err)
		}
		return nil
	}
	if bin == "" {
		return nil
	}
	return &parseclient.Client{Binary: bin}
}

func findParser(self, envBin string) (string, error) {
	if envBin = strings.TrimSpace(envBin); envBin != "" {
		p, err := filepath.Abs(envBin)
		if err != nil {
			return "", err
		}
		return p, usableBinary(p)
	}
	name := "tona-parse"
	if runtime.GOOS == "windows" {
		name = "tona-parse.exe"
	}
	if self != "" {
		if p := filepath.Join(filepath.Dir(self), name); usableBinary(p) == nil {
			return p, nil
		}
	}
	p, err := exec.LookPath(name)
	if err != nil {
		return "", nil
	}
	if p, err = filepath.Abs(p); err != nil {
		return "", err
	}
	if err := usableBinary(p); err != nil {
		return "", err
	}
	return p, nil
}

func usableBinary(p string) error {
	if !filepath.IsAbs(p) {
		return fmt.Errorf("%s: give an absolute path", p)
	}
	info, err := os.Stat(p)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || (runtime.GOOS != "windows" && info.Mode()&0o111 == 0) {
		return fmt.Errorf("%s is not an executable file", p)
	}
	if runtime.GOOS != "windows" && info.Mode().Perm()&0o022 != 0 {
		return fmt.Errorf("%s can be changed by other users", p)
	}
	return nil
}
