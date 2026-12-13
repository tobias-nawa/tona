// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package websearch

import (
	"net/url"
	"strings"
)

func isURLSegmentDelimiter(r rune) bool {
	return r == '/' || r == '&' || r == '='
}

func appendDecodedURLParts(parts []string, raw string, unescape func(string) (string, error)) []string {
	for _, seg := range strings.FieldsFunc(raw, isURLSegmentDelimiter) {
		decoded := seg
		if u, err := unescape(seg); err == nil {
			decoded = u
		}
		for _, piece := range strings.FieldsFunc(decoded, isURLSegmentDelimiter) {
			if trimmed := strings.TrimSpace(piece); trimmed != "" {
				parts = append(parts, trimmed)
			}
		}
	}
	return parts
}

// extractURLCheckText splits URL path and query segments independently before percent-unescaping
// so delimiter characters and a single malformed escape cannot hide sibling parameters or path segments.
func extractURLCheckText(u *url.URL) string {
	var parts []string
	if host := strings.TrimSpace(u.Hostname()); host != "" {
		parts = append(parts, host)
	}
	parts = appendDecodedURLParts(parts, u.Path, url.PathUnescape)
	parts = appendDecodedURLParts(parts, u.RawQuery, url.QueryUnescape)
	return strings.Join(parts, " ")
}
