// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"encoding/json"
)

const maxJSONIndentDepth = 64

type jsonIndenter struct {
	src      []byte
	out      bytes.Buffer
	maxDepth int
	maxOut   int
	depth    int
}

// indentJSONBounded pretty-prints JSON while capping nesting depth and output size.
// Standard json.Indent allocates O(depth * elements) indentation bytes and can OOM on crafted inputs.
func indentJSONBounded(src []byte, maxDepth, maxOut int) (string, bool) {
	if !json.Valid(src) {
		return "", false
	}
	ind := jsonIndenter{src: src, maxDepth: maxDepth, maxOut: maxOut}
	if !ind.format() {
		return "", false
	}
	return ind.out.String(), true
}

func (g *jsonIndenter) format() bool {
	for i := 0; i < len(g.src); {
		b := g.src[i]
		if isJSONSpace(b) {
			i++
			continue
		}
		if b == '"' {
			next, ok := g.copyString(i)
			if !ok {
				return false
			}
			i = next
			continue
		}
		next, ok := g.writeTokenByte(i)
		if !ok {
			return false
		}
		i = next
	}
	return g.out.Len() <= g.maxOut
}

func (g *jsonIndenter) copyString(start int) (int, bool) {
	i := start + 1
	for i < len(g.src) {
		if g.src[i] == '\\' && i+1 < len(g.src) {
			i += 2
			continue
		}
		if g.src[i] == '"' {
			i++
			break
		}
		i++
	}
	if g.out.Len()+(i-start) > g.maxOut {
		return 0, false
	}
	g.out.Write(g.src[start:i])
	return i, true
}

func (g *jsonIndenter) writeNewlineIndent() bool {
	if g.out.Len()+1+g.depth*2 > g.maxOut {
		return false
	}
	g.out.WriteByte('\n')
	for range g.depth {
		g.out.WriteString("  ")
	}
	return true
}

func (g *jsonIndenter) writeTokenByte(i int) (int, bool) {
	b := g.src[i]
	switch b {
	case '{', '[':
		return g.writeOpen(i, b)
	case '}', ']':
		g.depth--
		if g.depth < 0 || !g.writeNewlineIndent() || g.out.Len()+1 > g.maxOut {
			return 0, false
		}
		g.out.WriteByte(b)
		return i + 1, true
	case ',':
		if g.out.Len()+1 > g.maxOut {
			return 0, false
		}
		g.out.WriteByte(',')
		return i + 1, g.writeNewlineIndent()
	case ':':
		if g.out.Len()+2 > g.maxOut {
			return 0, false
		}
		g.out.WriteString(": ")
		return i + 1, true
	default:
		if g.out.Len()+1 > g.maxOut {
			return 0, false
		}
		g.out.WriteByte(b)
		return i + 1, true
	}
}

func (g *jsonIndenter) writeOpen(i int, b byte) (int, bool) {
	next := skipJSONSpace(g.src, i+1)
	if next < len(g.src) && ((b == '{' && g.src[next] == '}') || (b == '[' && g.src[next] == ']')) {
		if g.out.Len()+2 > g.maxOut {
			return 0, false
		}
		g.out.WriteByte(b)
		g.out.WriteByte(g.src[next])
		return next + 1, true
	}
	g.depth++
	if g.depth > g.maxDepth || g.out.Len()+1 > g.maxOut {
		return 0, false
	}
	g.out.WriteByte(b)
	return i + 1, g.writeNewlineIndent()
}

func isJSONSpace(b byte) bool {
	return b == ' ' || b == '\t' || b == '\r' || b == '\n'
}

func skipJSONSpace(src []byte, i int) int {
	for i < len(src) && isJSONSpace(src[i]) {
		i++
	}
	return i
}
