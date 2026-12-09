// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package locales embeds the XLIFF 2.0 translation catalogs for tona-app.
package locales

import "embed"

// Files holds every compiled XLIFF 2.0 locale file (for example en.xlf and de.xlf).
//
//go:embed *.xlf
var Files embed.FS
