// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import "github.com/tobias-nawa/tona/app/internal/engine"

// Tool groups that only work on stored material are sent to the model only when the workspace holds that material.
// Every tool schema sits in the prompt of every turn (local-tool-design.md, section 1), and an empty workspace
// leaves these tools nothing to read: a first-time chat sends about a fifth fewer tool bytes. The set follows the
// workspace, not the chat, so it stays the same for a whole conversation unless the first file arrives. Hidden tools
// stay registered, so a call to one still runs and answers with its own message.
var (
	// needSources: tools that take a source id from list_sources.
	needSources = []string{"list_sources", "read_source", "add_image_widget", "add_audio_widget", "attach_source_to_page"}
	// needDocuments: tools that read the document library.
	needDocuments = []string{"query_documents"}
	// needTables: tools that open a spreadsheet, which is either a source or a document.
	needTables = []string{"inspect_spreadsheet"}
)

// ToolMaterial says which stored material the workspace holds.
type ToolMaterial struct {
	Sources   bool
	Documents bool
}

// Material answers what the stores of c hold now. A store that is not configured holds nothing.
func (c *Canvas) Material() ToolMaterial {
	return ToolMaterial{
		Sources:   c.Sources != nil && c.Sources.Any(),
		Documents: c.Documents != nil && c.Documents.Any(),
	}
}

// SpecsFor lists the tool schemas for a chat of a workspace that holds m: all of Specs minus the groups without material.
func (r *ToolRegistry) SpecsFor(m ToolMaterial) []engine.Tool {
	hidden := map[string]bool{}
	hide := func(names []string) {
		for _, n := range names {
			hidden[n] = true
		}
	}
	if !m.Sources {
		hide(needSources)
	}
	if !m.Documents {
		hide(needDocuments)
	}
	if !m.Sources && !m.Documents {
		hide(needTables)
	}
	out := make([]engine.Tool, 0, len(r.order))
	for _, name := range r.order {
		if !hidden[name] {
			out = append(out, r.handlers[name].Spec())
		}
	}
	return out
}
