// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package modelctl

import (
	"context"
	"errors"
	"fmt"
	"time"
)

// useLimit caps `tona use <id> --yes`, which writes settings and restarts the engine on the selected model.
const useLimit = 5 * time.Minute

// ErrNotInstalled is returned when the requested model is not installed or loaded on this PC.
var ErrNotInstalled = errors.New("model is not installed")

// Use switches the active model by running `tona use <id> --yes` in the background. Only a model that `tona models
// --json` reports as installed or loaded is accepted; nothing arbitrary from the browser reaches the command line.
func (c *Controller) Use(ctx context.Context, id string) (Job, error) {
	if !idPattern.MatchString(id) {
		return Job{}, ErrID
	}
	models, err := c.List(ctx)
	if err != nil {
		return Job{}, err
	}
	state := ""
	for _, m := range models {
		if m.ID == id {
			state = m.State
			break
		}
	}
	if state != "installed" && state != "loaded" {
		return Job{}, ErrNotInstalled
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.job != nil && c.job.State == "running" {
		return Job{}, ErrBusy
	}
	started := c.now()
	if state == "loaded" {
		c.job = &Job{ID: id, Action: "use", State: "ok", Started: started, Finished: started}
		return *c.job, nil
	}
	job := &Job{ID: id, Action: "use", State: "running", Started: started}
	c.job = job
	j := *job
	c.wg.Add(1)
	go c.workUse(job, id)
	return j, nil
}

func (c *Controller) workUse(job *Job, id string) {
	defer c.wg.Done()
	ctx, cancel := context.WithTimeout(c.ctx, useLimit)
	defer cancel()
	_, err := c.run(ctx, c.bin, "use", id, "--yes")
	c.mu.Lock()
	defer c.mu.Unlock()
	if err != nil {
		job.State = "failed"
		if ctx.Err() != nil {
			job.Message = "Switching the model took too long."
		} else {
			job.Message = clean(err.Error())
		}
	} else {
		job.State = "ok"
	}
	c.invalidateListCacheLocked()
	job.Finished = c.now()
}

// PersistUse saves id as the active model via `tona use <id> --no-restart` after a live /admin/switch.
func (c *Controller) PersistUse(ctx context.Context, id string) error {
	if !idPattern.MatchString(id) {
		return ErrID
	}
	ctx, cancel := context.WithTimeout(ctx, previewLimit)
	defer cancel()
	if _, err := c.run(ctx, c.bin, "use", id, "--no-restart"); err != nil {
		return fmt.Errorf("tona use --no-restart: %w", err)
	}
	c.InvalidateCache()
	return nil
}
