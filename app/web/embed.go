// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package web holds the UI files. They are compiled into tona-app, so the browser loads nothing from elsewhere.
package web

import "embed"

// Files is index.html at the root, plus stylesheets, icons, js/ and fonts/.
//
//go:embed index.html tokens.css shell.css app.css views.css code.css documents.css documents-viewer.css dark.css audio.css charts.css canvas-calc.css canvas-clock.css web-search.css scheduled-jobs.css batch-jobs.css thinking.css graph.css scope-updates.css citations.css dropzone.css notes-history.css todos.css backup.css onboarding.css memory.css icon.svg icon-dark.svg js fonts
var Files embed.FS
