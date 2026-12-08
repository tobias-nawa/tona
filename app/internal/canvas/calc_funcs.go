// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package canvas

import (
	"errors"
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"
)

var (
	reGermanThousandsDec = regexp.MustCompile(`^\d{1,3}(\.\d{3})+,\d+$`)
	reUSThousandsDec     = regexp.MustCompile(`^\d{1,3}(,\d{3})+\.\d+$`)
	reDotThousands       = regexp.MustCompile(`^\d{1,3}(\.\d{3})+$`)
	reCommaThousands     = regexp.MustCompile(`^\d{1,3}(,\d{3})+$`)
)

// FormatCalcNumber formats a finite float64 cleanly without IEEE-754 noise (e.g. 0.1+0.2 -> "0.3").
func FormatCalcNumber(v float64) (string, error) {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return "", errors.New("result is not a finite number")
	}
	if v == 0 {
		return "0", nil
	}
	return strconv.FormatFloat(v, 'g', 12, 64), nil
}

func normalizeCalcChars(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		switch r {
		case '×', '·':
			b.WriteByte('*')
		case '÷':
			b.WriteByte('/')
		case '−', '–':
			b.WriteByte('-')
		case '\u00a0', '\u202f':
			b.WriteByte(' ')
		default:
			b.WriteRune(r)
		}
	}
	return b.String()
}

func normalizeNumberMantissa(m string) (string, error) {
	dots := strings.Count(m, ".")
	commas := strings.Count(m, ",")
	switch {
	case dots > 0 && commas > 0:
		if strings.LastIndexByte(m, '.') < strings.LastIndexByte(m, ',') {
			if !reGermanThousandsDec.MatchString(m) {
				return "", fmt.Errorf("invalid number %q", m)
			}
			return strings.ReplaceAll(strings.ReplaceAll(m, ".", ""), ",", "."), nil
		}
		if !reUSThousandsDec.MatchString(m) {
			return "", fmt.Errorf("invalid number %q", m)
		}
		return strings.ReplaceAll(m, ",", ""), nil
	case dots > 1:
		if !reDotThousands.MatchString(m) {
			return "", fmt.Errorf("invalid number %q", m)
		}
		return strings.ReplaceAll(m, ".", ""), nil
	case commas == 1:
		return strings.ReplaceAll(m, ",", "."), nil
	case commas > 1:
		if !reCommaThousands.MatchString(m) {
			return "", fmt.Errorf("invalid number %q", m)
		}
		return strings.ReplaceAll(m, ",", ""), nil
	default:
		if m == "." {
			return "", errors.New("invalid number \".\"")
		}
		return m, nil
	}
}

var unaryCalcFuncs = map[string]func(float64) (float64, error){
	"sqrt": func(x float64) (float64, error) {
		if x < 0 {
			return 0, errors.New("sqrt requires a non-negative number")
		}
		return math.Sqrt(x), nil
	},
	"abs":   func(x float64) (float64, error) { return math.Abs(x), nil },
	"floor": func(x float64) (float64, error) { return math.Floor(x), nil },
	"ceil":  func(x float64) (float64, error) { return math.Ceil(x), nil },
	"log": func(x float64) (float64, error) {
		if x <= 0 {
			return 0, errors.New("log requires a positive number")
		}
		return math.Log10(x), nil
	},
	"ln": func(x float64) (float64, error) {
		if x <= 0 {
			return 0, errors.New("ln requires a positive number")
		}
		return math.Log(x), nil
	},
	"sin": func(x float64) (float64, error) { return math.Sin(x), nil },
	"cos": func(x float64) (float64, error) { return math.Cos(x), nil },
	"tan": func(x float64) (float64, error) { return math.Tan(x), nil },
}

func evalCalcFunc(name string, args []float64) (float64, error) {
	if fn, ok := unaryCalcFuncs[name]; ok {
		if len(args) != 1 {
			return 0, fmt.Errorf("%s expects 1 argument", name)
		}
		return fn(args[0])
	}
	switch name {
	case "round":
		return evalRound(args)
	case "pow":
		return evalPow(args)
	case "min", "max":
		return evalMinMax(name, args)
	default:
		return 0, fmt.Errorf("unknown function %q", name)
	}
}

func evalRound(args []float64) (float64, error) {
	if len(args) == 1 {
		return math.Round(args[0]), nil
	}
	if len(args) != 2 || args[1] != math.Trunc(args[1]) || args[1] < -12 || args[1] > 12 {
		return 0, errors.New("round expects 1 argument or (value, integer digits -12..12)")
	}
	scale := math.Pow(10, args[1])
	return math.Round(args[0]*scale) / scale, nil
}

func evalPow(args []float64) (float64, error) {
	if len(args) != 2 {
		return 0, errors.New("pow expects 2 arguments")
	}
	res := math.Pow(args[0], args[1])
	if math.IsNaN(res) || math.IsInf(res, 0) {
		return 0, errors.New("result is not a finite number")
	}
	return res, nil
}

func evalMinMax(name string, args []float64) (float64, error) {
	if len(args) == 0 {
		return 0, fmt.Errorf("%s expects at least 1 argument", name)
	}
	best := args[0]
	for _, v := range args[1:] {
		if (name == "min" && v < best) || (name == "max" && v > best) {
			best = v
		}
	}
	return best, nil
}
