// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Read-only cached update notice checks for tona-agent: reads state.json (zero network calls)
// and emits at most one desktop notification per newly discovered release version.
package agentd

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/notify"
)

const (
	maxUpdateStateBytes = 4096
	updateNotifiedFile  = "update-notified.json"
)

type cachedUpdateState struct {
	Seq                uint64 `json:"seq"`
	Checks             bool   `json:"checks"`
	Platform           string `json:"platform,omitempty"`
	AvailableVersion   string `json:"available_version,omitempty"`
	AvailableCheckedAt uint64 `json:"available_checked_at,omitempty"`
}

type notifiedRecord struct {
	LastNotifiedVersion string `json:"last_notified_version"`
}

type releaseVersion struct {
	major uint64
	minor uint64
	patch uint64
	isRC  bool
	rc    uint64
}

func defaultUpdateStatePath() string {
	if dir := strings.TrimSpace(os.Getenv("TONA_INSTALL_DIR")); dir != "" {
		return filepath.Join(dir, "state.json")
	}
	if runtime.GOOS == "windows" {
		if app := strings.TrimSpace(os.Getenv("LOCALAPPDATA")); app != "" {
			return filepath.Join(app, "tona", "state.json")
		}
	}
	if data := strings.TrimSpace(os.Getenv("XDG_DATA_HOME")); data != "" {
		return filepath.Join(data, "tona", "state.json")
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		return filepath.Join(home, ".local", "share", "tona", "state.json")
	}
	return ""
}

func parseVersionPart(s string) (uint64, bool) {
	if len(s) == 0 || len(s) > 6 {
		return 0, false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return 0, false
		}
	}
	n, err := strconv.ParseUint(s, 10, 64)
	return n, err == nil
}

func parseReleaseVersion(v string) (releaseVersion, bool) {
	core := v
	var rv releaseVersion
	if idx := strings.IndexByte(v, '-'); idx >= 0 {
		suffix := v[idx:]
		if !strings.HasPrefix(suffix, "-rc.") {
			return rv, false
		}
		rcStr := suffix[4:]
		if len(rcStr) == 0 || rcStr[0] == '0' {
			return rv, false
		}
		rc, ok := parseVersionPart(rcStr)
		if !ok {
			return rv, false
		}
		rv.isRC = true
		rv.rc = rc
		core = v[:idx]
	}
	parts := strings.Split(core, ".")
	if len(parts) != 3 {
		return rv, false
	}
	maj, ok1 := parseVersionPart(parts[0])
	min, ok2 := parseVersionPart(parts[1])
	pat, ok3 := parseVersionPart(parts[2])
	if !ok1 || !ok2 || !ok3 {
		return rv, false
	}
	rv.major, rv.minor, rv.patch = maj, min, pat
	return rv, true
}

func isNewerReleaseVersion(candidate, current string) bool {
	a, ok1 := parseReleaseVersion(candidate)
	b, ok2 := parseReleaseVersion(current)
	if !ok1 || !ok2 {
		return false
	}
	if a.major != b.major {
		return a.major > b.major
	}
	if a.minor != b.minor {
		return a.minor > b.minor
	}
	if a.patch != b.patch {
		return a.patch > b.patch
	}
	if a.isRC != b.isRC {
		return !a.isRC
	}
	return a.rc > b.rc
}

func installedVersionForRoot(root string) string {
	target, err := os.Readlink(filepath.Join(root, "current"))
	if err != nil {
		return ""
	}
	clean := filepath.ToSlash(filepath.Clean(target))
	const marker = "versions/"
	idx := strings.LastIndex(clean, marker)
	if idx < 0 {
		return ""
	}
	rest := clean[idx+len(marker):]
	if slash := strings.IndexByte(rest, '/'); slash >= 0 {
		rest = rest[:slash]
	}
	if _, ok := parseReleaseVersion(rest); !ok {
		return ""
	}
	return rest
}

func readCachedUpdateVersion(statePath string) (string, bool) {
	if statePath == "" {
		return "", false
	}
	f, err := os.Open(statePath)
	if err != nil {
		return "", false
	}
	defer func() { _ = f.Close() }()
	data, err := io.ReadAll(io.LimitReader(f, maxUpdateStateBytes+1))
	if err != nil || len(data) == 0 || len(data) > maxUpdateStateBytes {
		return "", false
	}
	var st cachedUpdateState
	if err := json.Unmarshal(data, &st); err != nil {
		return "", false
	}
	if !st.Checks || st.AvailableVersion == "" {
		return "", false
	}
	if _, ok := parseReleaseVersion(st.AvailableVersion); !ok {
		return "", false
	}
	if cur := installedVersionForRoot(filepath.Dir(statePath)); cur != "" {
		if !isNewerReleaseVersion(st.AvailableVersion, cur) {
			return "", false
		}
	}
	return st.AvailableVersion, true
}

func loadLastNotifiedVersion(dataDir string) string {
	if dataDir == "" {
		return ""
	}
	data, err := os.ReadFile(filepath.Join(dataDir, updateNotifiedFile))
	if err != nil || len(data) > maxUpdateStateBytes {
		return ""
	}
	var rec notifiedRecord
	if err := json.Unmarshal(data, &rec); err != nil {
		return ""
	}
	if _, ok := parseReleaseVersion(rec.LastNotifiedVersion); !ok {
		return ""
	}
	return rec.LastNotifiedVersion
}

func saveLastNotifiedVersion(dataDir, version string) {
	if dataDir == "" || version == "" {
		return
	}
	body, err := json.Marshal(notifiedRecord{LastNotifiedVersion: version})
	if err != nil {
		return
	}
	body = append(body, '\n')
	if err := os.MkdirAll(dataDir, 0o700); err != nil {
		return
	}
	tmp, err := os.CreateTemp(dataDir, updateNotifiedFile+".tmp-*")
	if err != nil {
		return
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(body); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return
	}
	if err := tmp.Chmod(0o600); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return
	}
	if err := os.Rename(tmpName, filepath.Join(dataDir, updateNotifiedFile)); err != nil {
		_ = os.Remove(tmpName)
	}
}

func (d *Daemon) saveLastNotifiedVersion(version string) bool {
	_, _, release, ok := d.beginStoreOp()
	if !ok {
		return false
	}
	defer release()
	saveLastNotifiedVersion(d.cfg.DataDir, version)
	return true
}

func (d *Daemon) checkCachedUpdate(ctx context.Context, now time.Time) {
	if d.cfg.Notifier == nil || d.isStoresPaused() {
		return
	}
	statePath := d.cfg.UpdateStatePath
	if statePath == "" {
		statePath = defaultUpdateStatePath()
	}
	ver, ok := d.cachedUpdateVersionByStat(statePath)
	if !ok {
		return
	}
	d.mu.Lock()
	already := d.lastNotifiedVersion == ver
	d.mu.Unlock()
	if already {
		return
	}
	if suppressed, _ := d.policyCurrent().Suppressed(now.Local()); suppressed {
		return
	}
	n := notify.Notification{
		Title: "Tona update available",
		Body:  fmt.Sprintf("Version v%s is ready. Run 'tona update' in your terminal.", ver),
		Tag:   "tona-update-" + ver,
	}
	if _, err := d.cfg.Notifier.Send(ctx, n); err != nil {
		if !errors.Is(err, notify.ErrUnavailable) {
			log.Printf("agentd: update notification failed: %v", err)
		}
		return
	}
	if !d.saveLastNotifiedVersion(ver) {
		return
	}
	d.mu.Lock()
	d.lastNotifiedVersion = ver
	d.mu.Unlock()
}

func (d *Daemon) cachedUpdateVersionByStat(statePath string) (string, bool) {
	if statePath == "" {
		return "", false
	}
	info, err := os.Stat(statePath)
	if err != nil {
		d.mu.Lock()
		d.stateChecked = false
		d.stateCachedVer = ""
		d.stateCachedOK = false
		d.mu.Unlock()
		return "", false
	}
	modNano, size := info.ModTime().UnixNano(), info.Size()
	d.mu.Lock()
	if d.stateChecked && d.stateModNano == modNano && d.stateSize == size {
		ver, ok := d.stateCachedVer, d.stateCachedOK
		d.mu.Unlock()
		return ver, ok
	}
	d.mu.Unlock()

	ver, ok := readCachedUpdateVersion(statePath)
	d.mu.Lock()
	d.stateChecked = true
	d.stateModNano = modNano
	d.stateSize = size
	d.stateCachedVer = ver
	d.stateCachedOK = ok
	d.mu.Unlock()
	return ver, ok
}
