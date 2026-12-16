// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

// UpdateStatus reloads backup-config.json under cs.mu, updates only the Last* run-status fields,
// and saves atomically so concurrent user edits are not clobbered.
func (cs *ConfigStore) UpdateStatus(lastRunAt, status, errMsg, lastFile string) error {
	return cs.UpdateStatusWarning(lastRunAt, status, errMsg, lastFile, "")
}

// UpdateStatusWarning is UpdateStatus plus a non-fatal warning (for example files left out of a backup).
func (cs *ConfigStore) UpdateStatusWarning(lastRunAt, status, errMsg, lastFile, warning string) error {
	cs.mu.Lock()
	defer cs.mu.Unlock()
	cfg, err := cs.loadLocked()
	if err != nil {
		return err
	}
	cfg.LastRunAt = lastRunAt
	cfg.LastStatus = status
	cfg.LastError = errMsg
	cfg.LastWarning = warning
	if lastFile != "" {
		cfg.LastFile = lastFile
	}
	return cs.saveLocked(cfg)
}
