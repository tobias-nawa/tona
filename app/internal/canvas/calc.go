// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package canvas

import (
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Calculator parser bounds.
const (
	MaxCalcExpression = 512
	MaxCalcDepth      = 32
	MaxCalcResult     = 64
	MaxCalcNote       = 120
	MaxCalcHistory    = 50
)

// EvalCalc safely evaluates a math formula using a bounded recursive-descent parser (no eval).
// prev supplies the value of `ans` when non-nil.
func EvalCalc(raw string, prev *float64) (float64, string, error) {
	expr := normalizeCalcChars(strings.TrimSpace(raw))
	if expr == "" {
		return 0, "", errors.New("expression is empty")
	}
	if utf8.RuneCountInString(expr) > MaxCalcExpression {
		return 0, "", fmt.Errorf("expression exceeds %d characters", MaxCalcExpression)
	}
	p := &calcParser{src: expr, prev: prev}
	val, err := p.parseAddSub()
	if err != nil {
		return 0, "", err
	}
	p.skipSpace()
	if p.pos < len(p.src) {
		return 0, "", fmt.Errorf("unexpected character %q", p.src[p.pos])
	}
	formatted, err := FormatCalcNumber(val)
	if err != nil {
		return 0, "", err
	}
	return val, formatted, nil
}

type calcParser struct {
	src           string
	pos           int
	depth         int
	prev          *float64
	commaIsArgSep bool
}

func (p *calcParser) enter() error {
	p.depth++
	if p.depth > MaxCalcDepth {
		return fmt.Errorf("expression nesting exceeds max depth %d", MaxCalcDepth)
	}
	return nil
}

func (p *calcParser) leave() { p.depth-- }

func (p *calcParser) skipSpace() {
	for p.pos < len(p.src) && (p.src[p.pos] == ' ' || p.src[p.pos] == '\t') {
		p.pos++
	}
}

func (p *calcParser) peek() byte {
	p.skipSpace()
	if p.pos >= len(p.src) {
		return 0
	}
	return p.src[p.pos]
}

func (p *calcParser) parseAddSub() (float64, error) {
	left, _, err := p.parseMulDiv()
	if err != nil {
		return 0, err
	}
	for {
		op := p.peek()
		if op != '+' && op != '-' {
			return left, nil
		}
		p.pos++
		right, isPct, err := p.parseMulDiv()
		if err != nil {
			return 0, err
		}
		if isPct {
			right = left * right
		}
		scale := math.Max(math.Abs(left), math.Abs(right))
		if op == '+' {
			left += right
		} else {
			left -= right
		}
		if scale > 0 && math.Abs(left) <= scale*1e-14 {
			left = 0
		}
	}
}

func (p *calcParser) parseMulDiv() (float64, bool, error) {
	val, isPct, err := p.parseUnary()
	if err != nil {
		return 0, false, err
	}
	for {
		op := p.peek()
		if op == '*' || op == '/' {
			p.pos++
			rhs, _, err := p.parseUnary()
			if err != nil {
				return 0, false, err
			}
			if op == '/' {
				if rhs == 0 {
					return 0, false, errors.New("division by zero")
				}
				val /= rhs
			} else {
				val *= rhs
			}
			isPct = false
			continue
		}
		if isPct && p.consumeWord("of") {
			rhs, _, err := p.parseUnary()
			if err != nil {
				return 0, false, err
			}
			val *= rhs
			isPct = false
			continue
		}
		return val, isPct, nil
	}
}

func (p *calcParser) consumeWord(word string) bool {
	p.skipSpace()
	end := p.pos + len(word)
	if end > len(p.src) || !strings.EqualFold(p.src[p.pos:end], word) {
		return false
	}
	if end < len(p.src) && isIdentChar(p.src[end]) {
		return false
	}
	p.pos = end
	return true
}

func (p *calcParser) parseUnary() (float64, bool, error) {
	op := p.peek()
	if op == '+' || op == '-' {
		if err := p.enter(); err != nil {
			return 0, false, err
		}
		defer p.leave()
		p.pos++
		val, isPct, err := p.parseUnary()
		if err != nil {
			return 0, false, err
		}
		if op == '-' {
			return -val, isPct, nil
		}
		return val, isPct, nil
	}
	return p.parsePower()
}

func (p *calcParser) parsePower() (float64, bool, error) {
	base, isPct, err := p.parsePostfix()
	if err != nil {
		return 0, false, err
	}
	if p.peek() != '^' {
		return base, isPct, nil
	}
	if err := p.enter(); err != nil {
		return 0, false, err
	}
	defer p.leave()
	p.pos++
	exp, _, err := p.parseUnary()
	if err != nil {
		return 0, false, err
	}
	res := math.Pow(base, exp)
	if math.IsNaN(res) || math.IsInf(res, 0) {
		return 0, false, errors.New("result is not a finite number")
	}
	return res, false, nil
}

func (p *calcParser) parsePostfix() (float64, bool, error) {
	val, err := p.parsePrimary()
	if err != nil {
		return 0, false, err
	}
	isPct := false
	for p.peek() == '%' {
		p.pos++
		val /= 100
		isPct = true
	}
	return val, isPct, nil
}

func (p *calcParser) parsePrimary() (float64, error) {
	ch := p.peek()
	if ch == 0 {
		return 0, errors.New("unexpected end of expression")
	}
	if ch == '(' {
		return p.parseGroup()
	}
	if isDigit(ch) || ch == '.' {
		return p.parseNumber()
	}
	if isIdentStart(ch) {
		return p.parseIdent()
	}
	return 0, fmt.Errorf("unexpected character %q", ch)
}

func (p *calcParser) parseGroup() (float64, error) {
	if err := p.enter(); err != nil {
		return 0, err
	}
	defer p.leave()
	p.pos++ // '('
	saved := p.commaIsArgSep
	p.commaIsArgSep = false
	val, err := p.parseAddSub()
	p.commaIsArgSep = saved
	if err != nil {
		return 0, err
	}
	if p.peek() != ')' {
		return 0, errors.New("missing closing parenthesis")
	}
	p.pos++
	return val, nil
}

func (p *calcParser) parseIdent() (float64, error) {
	start := p.pos
	for p.pos < len(p.src) && isIdentChar(p.src[p.pos]) {
		p.pos++
	}
	name := strings.ToLower(p.src[start:p.pos])
	if p.peek() == '(' {
		return p.parseFuncCall(name)
	}
	switch name {
	case "pi":
		return math.Pi, nil
	case "e":
		return math.E, nil
	case "ans":
		if p.prev == nil {
			return 0, errors.New("no previous result for ans")
		}
		return *p.prev, nil
	default:
		return 0, fmt.Errorf("unknown identifier %q", name)
	}
}

func (p *calcParser) parseFuncCall(name string) (float64, error) {
	if err := p.enter(); err != nil {
		return 0, err
	}
	defer p.leave()
	p.pos++ // '('
	saved := p.commaIsArgSep
	p.commaIsArgSep = p.funcUsesCommaSep(name)
	args, err := p.parseArgList()
	p.commaIsArgSep = saved
	if err != nil {
		return 0, err
	}
	return evalCalcFunc(name, args)
}

// funcUsesCommaSep decides whether ',' splits arguments inside name(...).
// Single-arg functions and calls that use ';' treat ',' as a German decimal comma.
func (p *calcParser) funcUsesCommaSep(name string) bool {
	hasSemi, hasCommaSpace, hasDot := p.scanArgHints()
	if hasSemi {
		return false
	}
	switch name {
	case "min", "max", "pow":
		return true
	case "round":
		return hasCommaSpace || hasDot
	default:
		return false
	}
}

func (p *calcParser) scanArgHints() (hasSemi, hasCommaSpace, hasDot bool) {
	depth := 0
	for i := p.pos; i < len(p.src); i++ {
		switch p.src[i] {
		case '(':
			depth++
		case ')':
			if depth == 0 {
				return hasSemi, hasCommaSpace, hasDot
			}
			depth--
		case ';':
			if depth == 0 {
				hasSemi = true
			}
		case '.':
			if depth == 0 {
				hasDot = true
			}
		case ',':
			if depth == 0 && i+1 < len(p.src) && (p.src[i+1] == ' ' || p.src[i+1] == '\t') {
				hasCommaSpace = true
			}
		}
	}
	return hasSemi, hasCommaSpace, hasDot
}

func (p *calcParser) parseArgList() ([]float64, error) {
	if p.peek() == ')' {
		p.pos++
		return nil, nil
	}
	var args []float64
	for {
		val, err := p.parseAddSub()
		if err != nil {
			return nil, err
		}
		args = append(args, val)
		ch := p.peek()
		if ch == ';' || (p.commaIsArgSep && ch == ',') {
			p.pos++
			continue
		}
		if ch == ')' {
			p.pos++
			return args, nil
		}
		return nil, errors.New("missing closing parenthesis in function call")
	}
}

func (p *calcParser) parseNumber() (float64, error) {
	start := p.pos
	for p.pos < len(p.src) {
		ch := p.src[p.pos]
		if isDigit(ch) || ch == '.' {
			p.pos++
			continue
		}
		if ch == ',' && !p.commaIsArgSep && p.pos+1 < len(p.src) && isDigit(p.src[p.pos+1]) {
			p.pos++
			continue
		}
		break
	}
	mantissa := p.src[start:p.pos]
	expPart := p.consumeExponent()
	norm, err := normalizeNumberMantissa(mantissa)
	if err != nil {
		return 0, err
	}
	v, err := strconv.ParseFloat(norm+expPart, 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, fmt.Errorf("invalid number %q", mantissa+expPart)
	}
	return v, nil
}

func (p *calcParser) consumeExponent() string {
	if p.pos >= len(p.src) || (p.src[p.pos] != 'e' && p.src[p.pos] != 'E') {
		return ""
	}
	i := p.pos + 1
	if i < len(p.src) && (p.src[i] == '+' || p.src[i] == '-') {
		i++
	}
	digitStart := i
	for i < len(p.src) && isDigit(p.src[i]) {
		i++
	}
	if i == digitStart {
		return ""
	}
	exp := p.src[p.pos:i]
	p.pos = i
	return exp
}

func isDigit(b byte) bool      { return b >= '0' && b <= '9' }
func isIdentStart(b byte) bool { return unicode.IsLetter(rune(b)) || b == '_' }
func isIdentChar(b byte) bool  { return isIdentStart(b) || isDigit(b) }
