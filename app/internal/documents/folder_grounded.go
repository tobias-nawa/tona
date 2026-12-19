// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import "strings"

// folderGrounded reports whether a folder the model proposed rests on something it was given: every segment is a
// segment of the existing folder tree, or its words occur in the document text, the document type, or the sender.
// A small model otherwise fills an empty tree with an invented name that sounds plausible. When it fails, the caller
// leaves the folder empty and proposeFolder derives one from the type, the sender, and the known folders instead,
// the same fallback that serves a run without a model.
func folderGrounded(folder string, resp ExtractResponse, fullText string, knownFolders []string) bool {
	known := map[string]bool{}
	for _, f := range knownFolders {
		for _, seg := range strings.Split(f, "/") {
			known[strings.ToLower(strings.TrimSpace(seg))] = true
		}
	}
	words := map[string]bool{}
	for _, src := range []string{fullText, resp.DocType, resp.Fields["sender"], resp.Fields["office"], resp.Fields["party"]} {
		for _, w := range strings.FieldsFunc(strings.ToLower(src), notWordRune) {
			words[w] = true
		}
	}
	for _, seg := range strings.Split(folder, "/") {
		if known[strings.ToLower(strings.TrimSpace(seg))] {
			continue
		}
		if !segmentInWords(seg, words) {
			return false
		}
	}
	return true
}

// segmentInWords accepts a word that differs from a text word only by an ending ("Invoices" for "invoice",
// "Rechnungen" for "Rechnung"): the shared stem must be at least five letters.
func segmentInWords(seg string, words map[string]bool) bool {
	seen := false
	for _, w := range strings.FieldsFunc(strings.ToLower(seg), notWordRune) {
		seen = true
		if words[w] {
			continue
		}
		stem := false
		for tw := range words {
			if sharesStem(w, tw) {
				stem = true
				break
			}
		}
		if !stem {
			return false
		}
	}
	return seen
}

func sharesStem(a, b string) bool {
	short, long := a, b
	if len(short) > len(long) {
		short, long = long, short
	}
	return len([]rune(short)) >= 5 && strings.HasPrefix(long, short)
}
