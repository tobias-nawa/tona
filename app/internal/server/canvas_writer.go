// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"net/http"

	"github.com/tobias-nawa/tona/app/internal/canvas"
)

// canvasWriter is the set of canvas mutations a REST handler may call. A paired request gets the paired store with
// the source and document scope rule evaluated under the store lock; the handler's earlier load-and-check is only
// for the response, so a scope change between that check and the write cannot expose or change local content.
type canvasWriter interface {
	Edit(chat, id, by string, title *string, c *canvas.Content, rev int) (canvas.Widget, error)
	Delete(chat, id, by string) error
	Undelete(chat, id, by string) (canvas.Widget, error)
	Restore(chat, id, by, version string) (canvas.Widget, error)
	MoveAmong(chat, id string, to int) error
}

// deviceCanvas adapts the full store for the desktop; its move counts every live widget.
type deviceCanvas struct{ *canvas.Store }

func (d deviceCanvas) MoveAmong(chat, id string, to int) error {
	return d.Store.MoveAmong(chat, id, to, nil)
}

// canvasWriterFor picks the writer for the request. It is the only place the full store is used for canvas
// mutations from a handler (TestCanvasHandlersMutateOnlyThroughWriter enforces this).
func (s *api) canvasWriterFor(r *http.Request) canvasWriter {
	if isPairedDeviceRequest(r) {
		return s.cfg.Canvas.PairedAllowing(func(c canvas.Content) bool { return s.canvasContentAllowed("", c) })
	}
	return deviceCanvas{s.cfg.Canvas}
}
