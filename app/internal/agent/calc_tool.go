// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

func (c *Canvas) registerCalcTools(reg *ToolRegistry) {
	reg.MustRegisterFunc(calculateTool(), func(ctx context.Context, raw json.RawMessage, _ EmitFunc) Result {
		if errRes := canceledResult(ctx); errRes != nil {
			return *errRes
		}
		return c.callCalculate(ctx, string(raw))
	})
}

func calculateTool() engine.Tool {
	return tool(
		"calculate",
		"Evaluate a math formula exactly and show it in the chat calculator (leave expression empty to open it).",
		`{"type":"object","properties":{`+
			`"expression":{"type":"string","description":"Math formula (e.g. 2450 + 19%, sqrt(144) * 3, ans * 12). Leave empty to open."},`+
			`"label":{"type":"string","description":"Optional short note for the calculation history."},`+
			`"show_in_canvas":{"type":"boolean","description":"Show in the chat calculator (default: true)."}`+
			`},"required":[]}`,
	)
}

type calcToolArgs struct {
	Expression   string `json:"expression"`
	Label        string `json:"label"`
	ShowInCanvas *bool  `json:"show_in_canvas"`
}

type calcToolOutput struct {
	Expression string `json:"expression"`
	Result     string `json:"result"`
	WidgetID   string `json:"widget_id"`
}

func (c *Canvas) callCalculate(ctx context.Context, raw string) Result {
	var a calcToolArgs
	if len(raw) > canvas.MaxFileBytes || json.Unmarshal([]byte(raw), &a) != nil {
		return fail("Calculation failed", "Error: send a valid JSON object for calculate.")
	}
	showInCanvas := a.ShowInCanvas == nil || *a.ShowInCanvas
	expr := strings.TrimSpace(a.Expression)
	label := strings.TrimSpace(a.Label)
	isLocal := websearch.LocalScopeFromContext(ctx)

	if expr == "" {
		return c.openEmptyCalculator(showInCanvas, isLocal)
	}
	if !showInCanvas {
		return c.evalInlineOnly(expr, isLocal)
	}
	w, entry, err := c.Store.RecordCalcScoped(c.Chat, canvas.Model, expr, label, isLocal)
	if err != nil {
		return fail("Calculation failed: "+err.Error(), "Error: "+err.Error())
	}
	out, _ := json.Marshal(calcToolOutput{Expression: entry.Expression, Result: entry.Result, WidgetID: w.ID})
	return Result{
		Text:    string(out),
		Summary: fmt.Sprintf("Calculated %s = %s", entry.Expression, entry.Result),
		Changed: true,
		Local:   isLocal || w.Content.Local,
	}
}

func (c *Canvas) openEmptyCalculator(showInCanvas, isLocal bool) Result {
	if !showInCanvas {
		return fail("Calculation failed", "Error: give a math expression to evaluate.")
	}
	w, _, err := c.Store.RecordCalcScoped(c.Chat, canvas.Model, "", "", isLocal)
	if err != nil {
		return canvasProblem("Opening the calculator", err)
	}
	out, _ := json.Marshal(calcToolOutput{Expression: w.Content.Expression, Result: w.Content.Result, WidgetID: w.ID})
	return Result{
		Text:    string(out),
		Summary: "Opened the calculator on the canvas",
		Changed: true,
		Local:   isLocal || w.Content.Local,
	}
}

func (c *Canvas) evalInlineOnly(expr string, isLocal bool) Result {
	var prev *float64
	if c.Store != nil && !c.Paired {
		prev, _ = c.Store.LastCalcAnswer(c.Chat)
	}
	_, formatted, err := canvas.EvalCalc(expr, prev)
	if err != nil {
		return fail("Calculation failed: "+err.Error(), "Error: "+err.Error())
	}
	out, _ := json.Marshal(calcToolOutput{Expression: expr, Result: formatted})
	return Result{
		Text:    string(out),
		Summary: fmt.Sprintf("Calculated %s = %s", expr, formatted),
		Changed: false,
		Local:   isLocal,
	}
}
