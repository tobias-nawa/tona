// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package web holds the UI files. They are compiled into tona-app, so the browser loads nothing from elsewhere.
package web

import "embed"

// Files is index.html at the root, plus app.css, documents.css, dark.css, audio.css, charts.css, web-search.css, icons, js/ and fonts/.
//
//go:embed index.html app.css documents.css dark.css audio.css charts.css web-search.css icon.svg icon-dark.svg js fonts
var Files embed.FS
