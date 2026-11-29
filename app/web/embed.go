// Package web holds the UI files. They are compiled into tona-app, so the browser loads nothing from elsewhere.
package web

import "embed"

// Files is index.html at the root, plus app.css, js/ and fonts/.
//
//go:embed index.html app.css js fonts
var Files embed.FS
