// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"strings"
	"unicode"
)

// dropForeignSenders removes sender-like values that the document's own text
// does not name. The prompt lists previously filed senders and a model
// sometimes copies one into a document that never names it (#1442). A value
// counts as named when every word of it occurs in the text, legal forms
// (GmbH, Inc, ...) aside: the prompt asks the model to reuse the filed
// spelling, so "Harbor Tools" in the text may come back as "Harbor Tools GmbH".
func dropForeignSenders(fields map[string]string, fullText string) map[string]string {
	words := map[string]bool{}
	for _, w := range strings.FieldsFunc(strings.ToLower(fullText), notWordRune) {
		words[w] = true
	}
	out := make(map[string]string, len(fields))
	for k, v := range fields {
		switch k {
		case "sender", "office", "party":
			if !namedIn(v, words) {
				continue
			}
		}
		out[k] = v
	}
	return out
}

var legalForms = map[string]bool{"gmbh": true, "ag": true, "kg": true, "ug": true, "se": true, "ev": true, "e": true,
	"v": true, "co": true, "inc": true, "ltd": true, "llc": true, "plc": true, "corp": true, "sa": true, "sarl": true,
	"bv": true, "nv": true, "oy": true, "ab": true, "as": true, "srl": true, "spa": true}

func namedIn(value string, words map[string]bool) bool {
	seen := false
	for _, w := range strings.FieldsFunc(strings.ToLower(value), notWordRune) {
		if legalForms[w] {
			continue
		}
		if !words[w] {
			return false
		}
		seen = true
	}
	return seen || strings.TrimSpace(value) == ""
}

func notWordRune(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) }
