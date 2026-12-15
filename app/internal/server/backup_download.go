// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strconv"

	"github.com/tobias-nawa/tona/app/internal/backup"
)

func (s *api) backupCreateDownload(w http.ResponseWriter, passphrase string) {
	tmpDir, err := backup.MakeStagingDir(stageParentForDataDir(s.cfg.Backup.DataDir()), ".tona-dl-backup-*")
	if err != nil {
		writeError(w, http.StatusInternalServerError, "backup_error", "Could not prepare backup download.")
		return
	}
	defer os.RemoveAll(tmpDir)
	res, err := backup.CreateVerified(backup.CreateOptions{
		DataDir:    s.cfg.Backup.DataDir(),
		OutPath:    tmpDir,
		Passphrase: passphrase,
		AppVersion: s.cfg.Version,
	})
	if err != nil {
		writeBackupError(w, err)
		return
	}
	f, err := os.Open(res.Path)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "backup_error", "Could not open backup archive.")
		return
	}
	defer f.Close()
	ctype := "application/zip"
	if res.Encrypted {
		ctype = "application/octet-stream"
	}
	w.Header().Set("Content-Type", ctype)
	w.Header().Set("Content-Disposition", fmt.Sprintf(`attachment; filename="%s"`, res.Filename))
	w.Header().Set("Content-Length", strconv.FormatInt(res.Size, 10))
	w.Header().Set("X-Backup-Filename", res.Filename)
	w.Header().Set("X-Backup-File-Count", strconv.Itoa(res.FileCount))
	if len(res.Warnings) > 0 {
		// Percent-encoded because file names in warnings may hold any Unicode.
		w.Header().Set("X-Backup-Warnings", strconv.Itoa(len(res.Warnings)))
		w.Header().Set("X-Backup-Warning-Summary", url.PathEscape(res.Warnings[0]))
	}
	w.WriteHeader(http.StatusOK)
	_, _ = io.Copy(w, f)
}
