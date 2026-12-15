// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package pdf

import (
	"math"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

// maxPageCharBoxes bounds the per-page character box array allocated in C. Even if every byte in a
// MaxPageWordBytes page came from a CRLF pair collapsed to LF, 2*MaxPageWordBytes covers all chars
// that can survive doc.Clip while capping the temporary C buffer to ~2.5 MiB instead of 80 MiB.
const maxPageCharBoxes = 2 * doc.MaxPageWordBytes

type charBox struct {
	ch     rune
	left   float64
	right  float64
	bottom float64
	top    float64
}

type wordPageResult struct {
	words         []doc.Word
	jsonBytes     int
	pageTruncated bool
	budgetHit     bool
}

type wordState struct {
	budget    *doc.Budget
	res       *doc.Result
	exhausted bool
}

// extractWith extracts one page's words within the remaining document word count and word-byte budgets.
// Once either budget is exhausted, subsequent pages skip the extractor callback completely.
func (s *wordState) extractWith(fn func(maxWords, maxWordBytes int) wordPageResult) []doc.Word {
	if s.exhausted || s.budget.WordsRemaining() <= 0 || s.budget.WordBytesRemaining() < doc.MinWordJSONBytes {
		if !s.exhausted {
			s.exhausted = true
			s.res.Truncated = true
		}
		return nil
	}
	got := fn(s.budget.WordsRemaining(), s.budget.WordBytesRemaining())
	if got.pageTruncated {
		s.res.Truncated = true
	}
	if len(got.words) > 0 {
		if err := s.budget.Words(len(got.words), got.jsonBytes); err != nil {
			s.exhausted = true
			s.res.Truncated = true
			return nil
		}
	}
	if got.budgetHit {
		s.exhausted = true
		s.res.Truncated = true
	}
	return got.words
}

// wordBuilder groups character bounding boxes into positioned words while enforcing per-word,
// per-page, and remaining document-wide word count and serialized JSON byte limits.
type wordBuilder struct {
	words          []doc.Word
	sb             strings.Builder
	minX, minY     float64
	maxX, maxY     float64
	pageH          float64
	maxWords       int
	maxWordBytes   int
	pageTextBytes  int
	totalJSONBytes int
	inWord         bool
	wordClipped    bool
	pageFull       bool
	pageTruncated  bool
	budgetHit      bool
}

func newWordBuilder(pageH float64, maxWords, maxWordBytes int) wordBuilder {
	return wordBuilder{
		pageH:        pageH,
		maxWords:     maxWords,
		maxWordBytes: maxWordBytes,
	}
}

func (wb *wordBuilder) done() bool {
	return wb.budgetHit || wb.pageFull
}

func (wb *wordBuilder) add(b charBox) {
	if wb.done() {
		return
	}
	r := b.ch
	if r == 0 || unicode.IsSpace(r) || unicode.IsControl(r) {
		wb.flush()
		return
	}
	if wb.wordClipped {
		return
	}
	if !utf8.ValidRune(r) {
		r = utf8.RuneError
	}
	rLen := utf8.RuneLen(r)
	if wb.sb.Len()+rLen > doc.MaxWordTextBytes {
		wb.wordClipped = true
		wb.pageTruncated = true
		return
	}
	if wb.pageTextBytes+wb.sb.Len()+rLen > doc.MaxPageWordBytes {
		wb.flush()
		wb.pageFull = true
		wb.pageTruncated = true
		return
	}
	wb.appendRune(r, b)
}

func (wb *wordBuilder) appendRune(r rune, b charBox) {
	x0, x1 := b.left, b.right
	y0, y1 := wb.pageH-b.top, wb.pageH-b.bottom
	if !wb.inWord {
		wb.minX, wb.minY, wb.maxX, wb.maxY = x0, y0, x1, y1
		wb.inWord = true
	} else {
		wb.minX, wb.minY = min(wb.minX, x0), min(wb.minY, y0)
		wb.maxX, wb.maxY = max(wb.maxX, x1), max(wb.maxY, y1)
	}
	wb.sb.WriteRune(r)
}

func (wb *wordBuilder) flush() {
	if !wb.inWord {
		return
	}
	wb.inWord = false
	wb.wordClipped = false
	if wb.sb.Len() == 0 {
		return
	}
	word := doc.Word{
		Text: wb.sb.String(),
		X:    round2(wb.minX),
		Y:    round2(wb.minY),
		W:    round2(max(0, wb.maxX-wb.minX)),
		H:    round2(max(0, wb.maxY-wb.minY)),
	}
	wb.sb.Reset()
	size := doc.WordJSONBytes(word)
	if len(wb.words) >= wb.maxWords || wb.totalJSONBytes+size > wb.maxWordBytes {
		wb.budgetHit = true
		return
	}
	wb.words = append(wb.words, word)
	wb.pageTextBytes += len(word.Text)
	wb.totalJSONBytes += size
}

func (wb *wordBuilder) finish(cTruncated bool) wordPageResult {
	wb.flush()
	return wordPageResult{
		words:         wb.words,
		jsonBytes:     wb.totalJSONBytes,
		pageTruncated: wb.pageTruncated || cTruncated,
		budgetHit:     wb.budgetHit,
	}
}

func round2(v float64) float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0
	}
	return math.Round(v*100) / 100
}
