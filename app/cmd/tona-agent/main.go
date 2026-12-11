// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona-agent is the tiny always-on background daemon for scheduled reminders,
// document deadlines, agent jobs, sleep/wake catch-up, and native OS notifications (#289, #288).
// It loads no GPU runtime and no AI model.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"syscall"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agentd"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/enginectl"
	"github.com/tobias-nawa/tona/app/internal/notify"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/server"
)

type options struct {
	port          string
	dataDir       string
	tokenFile     string
	engineURL     string
	keyFile       string
	engineControl string
	appURL        string
	tickSec       int
	noTray        bool
}

func main() {
	log.SetFlags(0)
	log.SetPrefix("tona-agent: ")
	opt, err := parseFlags(os.Args[1:])
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return
		}
		log.Fatal(err)
	}
	if err := run(opt); err != nil {
		log.Fatal(err)
	}
}

func parseFlags(args []string) (options, error) {
	var o options
	fl := flag.NewFlagSet("tona-agent", flag.ContinueOnError)
	fl.StringVar(&o.port, "port", agentd.DefaultPort, "loopback API port on 127.0.0.1")
	fl.StringVar(&o.dataDir, "data-dir", defaultDataDir(), "folder containing scheduled.db and notify-policy.json")
	fl.StringVar(&o.tokenFile, "token-file", defaultTokenFile(), "file holding the 0600 agent API token")
	fl.StringVar(&o.engineURL, "engine", engine.DefaultEngineURL(), "address of the Tona engine")
	fl.StringVar(&o.keyFile, "engine-key-file", defaultKeyFile(), "file with the engine API key")
	fl.StringVar(&o.engineControl, "engine-control", "auto", "start the engine on due agent jobs: auto, off, or path to tona")
	fl.StringVar(&o.appURL, "app-url", "http://127.0.0.1:"+server.DefaultPort, "loopback URL opened by notification Open button")
	fl.IntVar(&o.tickSec, "tick", 15, "schedule poll interval in seconds")
	fl.BoolVar(&o.noTray, "no-tray", false, "disable desktop tray status indicator probe")
	if err := fl.Parse(args); err != nil {
		return o, err
	}
	if fl.NArg() > 0 {
		return o, fmt.Errorf("unknown argument %q", fl.Arg(0))
	}
	n, err := strconv.Atoi(o.port)
	if err != nil || n < 1024 || n > 65535 || o.port == "8662" {
		return o, fmt.Errorf("--port %q: choose a port between 1024 and 65535 (not 8662)", o.port)
	}
	if o.dataDir != "" {
		absDir, err := filepath.Abs(o.dataDir)
		if err != nil {
			return o, fmt.Errorf("--data-dir %q: %w", o.dataDir, err)
		}
		o.dataDir = absDir
	}
	if o.tickSec < 1 {
		o.tickSec = 15
	}
	return o, nil
}

func buildDaemon(o options) (*agentd.Daemon, func(), error) {
	tok, err := server.LoadToken(o.tokenFile, false)
	if err != nil {
		return nil, nil, err
	}
	sched, err := schedule.Open(filepath.Join(o.dataDir, "scheduled.db"))
	if err != nil {
		return nil, nil, err
	}
	pol, err := notify.OpenPolicy(filepath.Join(o.dataDir, "notify-policy.json"))
	if err != nil {
		_ = sched.Close()
		return nil, nil, err
	}
	key, err := engine.ReadKeyFile(o.keyFile)
	if err != nil {
		_ = sched.Close()
		return nil, nil, err
	}
	eng, err := engine.New(o.engineURL, key)
	if err != nil {
		_ = sched.Close()
		return nil, nil, err
	}
	ctl := openEngineControl(o.engineControl)
	var d *agentd.Daemon
	notifier := notify.NewOSNotifier("Tona", func(ev notify.ActionEvent) {
		if d != nil {
			d.HandleNotificationAction(ev)
		}
	})
	var tray notify.Tray = notify.NoopTray{}
	if !o.noTray {
		tray = notify.NewOSTray()
	}
	d, err = agentd.New(agentd.Config{
		Port:          o.port,
		Token:         tok,
		DataDir:       o.dataDir,
		AppURL:        o.appURL,
		Store:         sched,
		Policy:        pol,
		Notifier:      notifier,
		Tray:          tray,
		Engine:        eng,
		EngineControl: ctl,
		TickInterval:  time.Duration(o.tickSec) * time.Second,
	})
	if err != nil {
		_ = notifier.Close()
		if ctl != nil {
			ctl.Close()
		}
		_ = sched.Close()
		return nil, nil, err
	}
	cleanup := func() {
		_ = notifier.Close()
		if ctl != nil {
			ctl.Close()
		}
		_ = d.Close()
	}
	return d, cleanup, nil
}

func run(o options) error {
	d, cleanup, err := buildDaemon(o)
	if err != nil {
		return err
	}
	defer cleanup()

	ln, err := net.Listen("tcp4", "127.0.0.1:"+o.port)
	if err != nil {
		return fmt.Errorf("listen 127.0.0.1:%s: %w", o.port, err)
	}
	srv := &http.Server{
		Handler:           d.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       15 * time.Second,
		WriteTimeout:      30 * time.Second,
		IdleTimeout:       time.Minute,
		MaxHeaderBytes:    16 << 10,
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	loopDone := make(chan struct{})
	go func() {
		d.Run(ctx)
		close(loopDone)
	}()

	srvErr := make(chan error, 1)
	go func() { srvErr <- srv.Serve(ln) }()

	h := d.Health()
	log.Printf("listening on http://127.0.0.1:%s (notify=%s available=%v)", o.port, h.NotifyPlatform, h.NotifyAvailable)

	select {
	case err := <-srvErr:
		stop()
		<-loopDone
		return err
	case <-ctx.Done():
	}
	shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = srv.Shutdown(shutCtx)
	<-loopDone
	if err := <-srvErr; err != nil && !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

func openEngineControl(mode string) *enginectl.Controller {
	if mode == "off" || mode == "" {
		return nil
	}
	bin := mode
	if mode == "auto" {
		self, _ := os.Executable()
		found, err := enginectl.Find(self)
		if err != nil {
			return nil
		}
		bin = found
	}
	ctl, err := enginectl.New(bin, "")
	if err != nil {
		log.Printf("engine control disabled: %v", err)
		return nil
	}
	return ctl
}

func defaultTokenFile() string {
	dir, err := os.UserConfigDir()
	if err != nil {
		dir = "."
	}
	return filepath.Join(dir, "tona", "agent-token")
}

func defaultKeyFile() string {
	if env := os.Getenv("TONA_API_KEY_FILE"); env != "" {
		return env
	}
	if runtime.GOOS == "windows" {
		if app := os.Getenv("LocalAppData"); app != "" {
			return filepath.Join(app, "tona", "config", "api-key")
		}
	}
	if xdg := os.Getenv("XDG_CONFIG_HOME"); xdg != "" {
		return filepath.Join(xdg, "tona", "api-key")
	}
	if home, err := os.UserHomeDir(); err == nil {
		return filepath.Join(home, ".config", "tona", "api-key")
	}
	return filepath.Join(".", "tona", "api-key")
}

func defaultDataDir() string {
	var base string
	switch runtime.GOOS {
	case "windows":
		base = os.Getenv("LocalAppData")
	case "darwin":
		if home, err := os.UserHomeDir(); err == nil {
			base = filepath.Join(home, "Library", "Application Support")
		}
	default:
		base = os.Getenv("XDG_DATA_HOME")
		if base == "" {
			if home, err := os.UserHomeDir(); err == nil {
				base = filepath.Join(home, ".local", "share")
			}
		}
	}
	if base == "" {
		base = "."
	}
	return filepath.Join(base, "tona", "app")
}
