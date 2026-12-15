// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"errors"
	"log"
	"net/http"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/notify"
)

// ClockNotification builds the native desktop notification payload for a fired clock widget (#634).
func ClockNotification(w canvas.Widget) notify.Notification {
	cl := w.Content.Clock
	mode := ""
	msg := ""
	alarmTime := ""
	if cl != nil {
		mode = cl.Mode
		msg = strings.TrimSpace(cl.Message)
		alarmTime = strings.TrimSpace(cl.AlarmTime)
	}
	title := strings.TrimSpace(w.Title)
	if title == "" {
		if mode == canvas.ClockAlarm {
			title = "Alarm"
		} else {
			title = "Timer finished"
		}
	}
	body := msg
	if body == "" {
		if mode == canvas.ClockAlarm {
			if alarmTime != "" {
				body = "Alarm at " + alarmTime
			} else {
				body = "Alarm triggered"
			}
		} else {
			body = "Countdown complete"
		}
	}
	return notify.Notification{
		Title:   title,
		Body:    body,
		ItemIDs: []string{w.ID},
		Tag:     "tona-clock-" + w.ID,
	}
}

// DeliverClockNotification sends one native OS desktop notification for a fired clock widget.
// Returns true when the OS notifier accepted the notification.
func DeliverClockNotification(ctx context.Context, notifier notify.Notifier, w canvas.Widget) bool {
	if notifier == nil {
		return false
	}
	sendCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	if _, err := notifier.Send(sendCtx, ClockNotification(w)); err != nil {
		if !errors.Is(err, notify.ErrUnavailable) {
			log.Printf("canvas clock notify %s: %v", w.ID, err)
		}
		return false
	}
	return true
}

func (s *api) canvasClockFire(w http.ResponseWriter, r *http.Request) {
	id, ok := s.chatID(w, r)
	if !ok {
		return
	}
	var body struct{}
	if !readJSONMax(w, r, &body, 1<<10) {
		return
	}
	paired := isPairedDeviceRequest(r)
	if _, ok := s.loadVisibleCanvasWidget(w, r, id, r.PathValue("widget"), false); !ok {
		return
	}
	var (
		wgt      canvas.Widget
		firedNow bool
		err      error
	)
	if paired {
		wgt, firedNow, err = s.cfg.Canvas.Paired().FireClock(id, r.PathValue("widget"), time.Now())
	} else {
		wgt, firedNow, err = s.cfg.Canvas.FireClock(id, r.PathValue("widget"), time.Now())
	}
	if err != nil {
		canvasError(w, err)
		return
	}
	notified := false
	// The desktop notification belongs to the host, not to a phone browser that happened to fire the clock.
	if firedNow && !paired {
		notified = DeliverClockNotification(r.Context(), s.cfg.Notifier, wgt)
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"widget":   wgt,
		"fired":    firedNow,
		"notified": notified,
	})
}

// CheckDueClocks runs one server-side scan for due canvas clock widgets and sends native notifications.
func CheckDueClocks(ctx context.Context, store *canvas.Store, notifier notify.Notifier, now time.Time) int {
	if store == nil {
		return 0
	}
	due, err := store.FireDueClocks(now)
	if err != nil {
		log.Printf("canvas clock scan: %v", err)
		return 0
	}
	for _, d := range due {
		DeliverClockNotification(ctx, notifier, d.Widget)
	}
	return len(due)
}

// WatchClocks checks armed canvas timers and alarms on a steady interval until ctx is canceled,
// so desktop notifications fire even when the browser tab is hidden or closed.
func WatchClocks(ctx context.Context, store *canvas.Store, notifier notify.Notifier, interval time.Duration) {
	if store == nil || interval <= 0 {
		return
	}
	CheckDueClocks(ctx, store, notifier, time.Now())
	tk := time.NewTicker(interval)
	defer tk.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case now := <-tk.C:
			CheckDueClocks(ctx, store, notifier, now)
		}
	}
}
