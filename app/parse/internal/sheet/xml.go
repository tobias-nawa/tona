// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sheet

import (
	"encoding/xml"
	"errors"
	"io"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

var errDepth = errors.New("xml nesting too deep")

// tokens reads XML elements and text from r and calls on for each token. The decoder is strict, never fetches
// anything, and does not expand entities defined in a DOCTYPE (it rejects them as unknown), so an entity bomb ends in
// an error. Nesting is capped by us because encoding/xml has no limit.
type tokens struct {
	dec   *xml.Decoder
	depth int
}

func newTokens(r io.Reader) *tokens {
	d := xml.NewDecoder(r)
	d.Strict = true
	d.CharsetReader = nil // only UTF-8; a declared other encoding is an error
	return &tokens{dec: d}
}

// next returns the next token. Start and end elements keep the depth in sync.
func (t *tokens) next() (xml.Token, error) {
	tok, err := t.dec.Token()
	if err != nil {
		return nil, err
	}
	switch tok.(type) {
	case xml.StartElement:
		t.depth++
		if t.depth > doc.MaxXMLDepth {
			return nil, errDepth
		}
	case xml.EndElement:
		t.depth--
	}
	return tok, nil
}

func attr(se xml.StartElement, local string) string {
	for _, a := range se.Attr {
		if a.Name.Local == local {
			return a.Value
		}
	}
	return ""
}
