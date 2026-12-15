// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import "github.com/tobias-nawa/tona/app/internal/canvas"

// canvasAccess is the part of canvas.Store the tools use; canvas.PairedStore implements it with local-scope
// widgets hidden, so a paired device cannot read or change them through any tool.
type canvasAccess interface {
	List(chat string) ([]canvas.Widget, error)
	Get(chat, id string) (canvas.Widget, error)
	Add(chat, by, typ, title string, c canvas.Content, after string) (canvas.Widget, error)
	Edit(chat, id, by string, title *string, c *canvas.Content, rev int) (canvas.Widget, error)
	Delete(chat, id, by string) error
	LastCalcAnswer(chat string) (*float64, error)
	RecordCalcScoped(chat, by, expr, note string, local bool) (canvas.Widget, canvas.CalcEntry, error)
}

// cs returns the store access for this caller: the guarded view when the caller is a paired device.
func (c *Canvas) cs() canvasAccess {
	if c.Paired {
		return c.Store.Paired()
	}
	return c.Store
}
