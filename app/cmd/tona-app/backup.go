// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/backup"
	"github.com/tobias-nawa/tona/app/internal/notify"
)

const backupTickEvery = time.Minute

func openBackupScheduler(dataDir string, notifier notify.Notifier) (*backup.Scheduler, func()) {
	sched := backup.NewScheduler(dataDir, version, notifier)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		sched.Run(ctx, backupTickEvery)
		close(done)
	}()
	return sched, func() {
		cancel()
		<-done
	}
}

func runBackupCLI(args []string, out io.Writer) error {
	if len(args) == 0 || isHelpArg(args[0]) {
		printBackupUsage(out)
		return nil
	}
	sub := args[0]
	rest := args[1:]
	switch sub {
	case "create":
		return runBackupCreateCLI(rest, out)
	case "verify":
		return runBackupVerifyCLI(rest, out)
	case "restore":
		return runBackupRestoreCLI(rest, out)
	default:
		printBackupUsage(out)
		return fmt.Errorf("unknown backup command %q (use create, verify, or restore)", sub)
	}
}

func isHelpArg(s string) bool { return s == "-h" || s == "--help" || s == "help" }

func printBackupUsage(out io.Writer) {
	_, _ = fmt.Fprintln(out, "usage:")
	_, _ = fmt.Fprintln(out, "  tona-app backup create  [--data-dir DIR] [--out FILE|DIR] [--passphrase-file FILE]")
	_, _ = fmt.Fprintln(out, "  tona-app backup verify  <archive> [--passphrase-file FILE]")
	_, _ = fmt.Fprintln(out, "  tona-app backup restore <archive> [--data-dir DIR] [--passphrase-file FILE]")
}

func readPassphraseFile(path string) (string, error) {
	if strings.TrimSpace(path) == "" {
		return "", nil
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", fmt.Errorf("read passphrase file: %w", err)
	}
	pass := strings.TrimRight(string(raw), "\r\n")
	if pass == "" {
		return "", errors.New("passphrase file is empty")
	}
	return pass, nil
}

// reorderFlagsFirst moves flags before positional arguments so `<archive> --flag val` works cleanly.
func reorderFlagsFirst(args []string, valueFlags map[string]bool) []string {
	var flags, pos []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			pos = append(pos, args[i+1:]...)
			break
		}
		if strings.HasPrefix(a, "-") && a != "-" {
			flags = append(flags, a)
			name := strings.TrimLeft(a, "-")
			if !strings.Contains(name, "=") && valueFlags[name] && i+1 < len(args) {
				i++
				flags = append(flags, args[i])
			}
			continue
		}
		pos = append(pos, a)
	}
	return append(flags, pos...)
}

func runBackupCreateCLI(args []string, out io.Writer) error {
	fl := flag.NewFlagSet("tona-app backup create", flag.ContinueOnError)
	fl.SetOutput(out)
	var dataDir, outPath, passFile string
	fl.StringVar(&dataDir, "data-dir", defaultDataDir(), "workspace data directory")
	fl.StringVar(&outPath, "out", ".", "destination file or folder")
	fl.StringVar(&passFile, "passphrase-file", "", "file containing encryption passphrase")
	if err := fl.Parse(reorderFlagsFirst(args, map[string]bool{"data-dir": true, "out": true, "passphrase-file": true})); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fl.NArg() > 0 {
		return fmt.Errorf("unexpected argument %q", fl.Arg(0))
	}
	pass, err := readPassphraseFile(passFile)
	if err != nil {
		return err
	}
	res, err := backup.CreateVerified(backup.CreateOptions{
		DataDir:    dataDir,
		OutPath:    outPath,
		Passphrase: pass,
		AppVersion: version,
	})
	if err != nil {
		return err
	}
	kind := "zip"
	if res.Encrypted {
		kind = "encrypted"
	}
	_, _ = fmt.Fprintf(out, "created %s (%s, %d files, %d bytes, verified)\n", res.Path, kind, res.FileCount, res.Size)
	for _, w := range res.Warnings {
		_, _ = fmt.Fprintf(out, "warning: %s\n", w)
	}
	return nil
}

func runBackupVerifyCLI(args []string, out io.Writer) error {
	fl := flag.NewFlagSet("tona-app backup verify", flag.ContinueOnError)
	fl.SetOutput(out)
	var passFile string
	fl.StringVar(&passFile, "passphrase-file", "", "file containing decryption passphrase")
	if err := fl.Parse(reorderFlagsFirst(args, map[string]bool{"passphrase-file": true})); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fl.NArg() != 1 {
		return errors.New("usage: tona-app backup verify <archive> [--passphrase-file FILE]")
	}
	pass, err := readPassphraseFile(passFile)
	if err != nil {
		return err
	}
	res, err := backup.Verify(fl.Arg(0), pass)
	if err != nil {
		return err
	}
	_, _ = fmt.Fprintf(
		out,
		"verified %s (created %s, %d files, %d bytes, %d sqlite dbs ok)\n",
		fl.Arg(0), res.CreatedAt, res.FileCount, res.TotalBytes, res.DBCount,
	)
	return nil
}

func runBackupRestoreCLI(args []string, out io.Writer) error {
	fl := flag.NewFlagSet("tona-app backup restore", flag.ContinueOnError)
	fl.SetOutput(out)
	var dataDir, passFile string
	fl.StringVar(&dataDir, "data-dir", defaultDataDir(), "workspace data directory to restore into")
	fl.StringVar(&passFile, "passphrase-file", "", "file containing decryption passphrase")
	if err := fl.Parse(reorderFlagsFirst(args, map[string]bool{"data-dir": true, "passphrase-file": true})); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fl.NArg() != 1 {
		return errors.New("usage: tona-app backup restore <archive> [--data-dir DIR] [--passphrase-file FILE]")
	}
	pass, err := readPassphraseFile(passFile)
	if err != nil {
		return err
	}
	if err := backup.CheckDataDirIdle(dataDir); err != nil {
		if errors.Is(err, backup.ErrDataDirInUse) {
			return errors.New("tona-app is running; restore from Settings > Backup in the app, or stop tona-app first")
		}
		return err
	}
	res, err := backup.Restore(fl.Arg(0), dataDir, pass)
	if err != nil {
		return err
	}
	if res.SafetyBackup != "" {
		_, _ = fmt.Fprintf(out, "restored %d files to %s (safety copy: %s)\n", res.RestoredFiles, dataDir, res.SafetyBackup)
	} else {
		_, _ = fmt.Fprintf(out, "restored %d files to %s\n", res.RestoredFiles, dataDir)
	}
	return nil
}
