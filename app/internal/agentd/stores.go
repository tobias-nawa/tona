// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package agentd

import (
	"context"
	"errors"
	"path/filepath"

	"github.com/tobias-nawa/tona/app/internal/notify"
	"github.com/tobias-nawa/tona/app/internal/schedule"
)

// ErrStoresPaused indicates tona-agent has temporarily closed its workspace handles for backup restore.
var ErrStoresPaused = errors.New("agent stores are paused")

// PauseStores waits for in-flight store operations and running background agent jobs to finish, then closes
// workspace store handles so tona-app can swap the workspace directory cleanly during backup restore.
// If ctx expires before in-flight work drains, storesPaused is reverted so the daemon does not remain stuck paused.
func (d *Daemon) PauseStores(ctx context.Context) error {
	if ctx == nil {
		ctx = context.Background()
	}
	d.storeMu.Lock()
	if d.storesPaused && !d.storesDraining {
		d.storeMu.Unlock()
		return nil
	}
	if d.storesDraining {
		d.storeMu.Unlock()
		return ErrStoresPaused
	}
	d.storesPaused = true
	d.storesDraining = true
	d.storeMu.Unlock()

	// Wait outside storeMu so active ticks, handlers, and jobs can finish cleanly before closing stores.
	if err := d.waitOpsContext(ctx); err != nil {
		d.revertPauseDrain()
		return err
	}
	if err := d.waitJobsContext(ctx); err != nil {
		d.revertPauseDrain()
		return err
	}

	d.storeMu.Lock()
	defer d.storeMu.Unlock()
	d.storesDraining = false
	if !d.storesPaused {
		return context.Canceled
	}
	if d.cfg.CloseStores != nil {
		err := d.cfg.CloseStores()
		d.cfg.Store = nil
		return err
	}
	if d.cfg.Store != nil {
		err := d.cfg.Store.Close()
		d.cfg.Store = nil
		return err
	}
	return nil
}

func (d *Daemon) revertPauseDrain() {
	d.storeMu.Lock()
	d.storesPaused = false
	d.storesDraining = false
	d.storeMu.Unlock()
}

// ResumeStores reopens the workspace schedule store and notification policy after backup restore or rollback.
func (d *Daemon) ResumeStores() error {
	d.storeMu.Lock()
	defer d.storeMu.Unlock()
	if !d.storesPaused {
		return nil
	}
	if d.storesDraining {
		// PauseStores has not closed stores yet; cancel the pending pause and keep stores open.
		d.storesPaused = false
		return nil
	}
	var (
		sched *schedule.Store
		pol   *notify.Policy
		err   error
	)
	if d.cfg.ReopenStores != nil {
		sched, pol, err = d.cfg.ReopenStores()
	} else {
		sched, pol, err = d.defaultReopenStores()
	}
	if err != nil {
		return err
	}
	d.cfg.Store = sched
	if pol != nil {
		d.cfg.Policy = pol
	}
	d.mu.Lock()
	clear(d.dispatched)
	clear(d.notifiedDue)
	d.mu.Unlock()
	d.storesPaused = false
	return nil
}

func (d *Daemon) defaultReopenStores() (*schedule.Store, *notify.Policy, error) {
	if d.cfg.DataDir == "" {
		return nil, nil, errors.New("agentd: cannot reopen stores without DataDir")
	}
	sched, err := schedule.Open(filepath.Join(d.cfg.DataDir, "scheduled.db"))
	if err != nil {
		return nil, nil, err
	}
	pol, err := notify.OpenPolicy(filepath.Join(d.cfg.DataDir, "notify-policy.json"))
	if err != nil {
		_ = sched.Close()
		return nil, nil, err
	}
	return sched, pol, nil
}

// Close closes the daemon's currently open schedule store (safe across PauseStores/ResumeStores cycles).
func (d *Daemon) Close() error {
	d.storeMu.Lock()
	defer d.storeMu.Unlock()
	if d.cfg.Store == nil {
		return nil
	}
	err := d.cfg.Store.Close()
	d.cfg.Store = nil
	return err
}

func (d *Daemon) beginStoreOp() (*schedule.Store, *notify.Policy, func(), bool) {
	d.storeMu.Lock()
	if d.storesPaused {
		d.storeMu.Unlock()
		return nil, nil, nil, false
	}
	st, pol := d.cfg.Store, d.cfg.Policy
	if d.activeOps == 0 {
		d.opsDone = make(chan struct{})
	}
	d.activeOps++
	d.storeMu.Unlock()
	return st, pol, d.endStoreOp, true
}

func (d *Daemon) endStoreOp() {
	d.storeMu.Lock()
	d.activeOps--
	if d.activeOps == 0 && d.opsDone != nil {
		close(d.opsDone)
		d.opsDone = nil
	}
	d.storeMu.Unlock()
}

func (d *Daemon) waitOpsContext(ctx context.Context) error {
	for {
		d.storeMu.Lock()
		if d.activeOps == 0 {
			d.storeMu.Unlock()
			return nil
		}
		done := d.opsDone
		d.storeMu.Unlock()
		select {
		case <-done:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

func (d *Daemon) acquireStore() (*schedule.Store, func(), bool) {
	st, _, release, ok := d.beginStoreOp()
	if !ok {
		return nil, nil, false
	}
	if st == nil {
		release()
		return nil, nil, false
	}
	return st, release, true
}

func (d *Daemon) acquirePolicy() (*notify.Policy, func(), bool) {
	_, pol, release, ok := d.beginStoreOp()
	if !ok {
		return nil, nil, false
	}
	if pol == nil {
		release()
		return nil, nil, false
	}
	return pol, release, true
}

func (d *Daemon) isStoresPaused() bool {
	d.storeMu.RLock()
	paused := d.storesPaused
	d.storeMu.RUnlock()
	return paused
}

func (d *Daemon) storeForRead() (*schedule.Store, bool) {
	d.storeMu.RLock()
	st, paused := d.cfg.Store, d.storesPaused
	d.storeMu.RUnlock()
	if paused || st == nil {
		return nil, false
	}
	return st, true
}

func (d *Daemon) policyCurrent() *notify.Policy {
	d.storeMu.RLock()
	pol := d.cfg.Policy
	d.storeMu.RUnlock()
	return pol
}

func (d *Daemon) pruneDedupMaps(jobs []schedule.Job) {
	active := make(map[string]struct{}, len(jobs))
	for _, j := range jobs {
		active[j.ID] = struct{}{}
	}
	d.mu.Lock()
	for id := range d.notifiedDue {
		if _, ok := active[id]; !ok {
			delete(d.notifiedDue, id)
		}
	}
	for id := range d.dispatched {
		if _, ok := active[id]; !ok {
			delete(d.dispatched, id)
		}
	}
	d.mu.Unlock()
}
