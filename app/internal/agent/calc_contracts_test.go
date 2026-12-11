// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package agent

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/canvas"
)

type formulaVectorCase struct {
	Name       string   `json:"name"`
	Expression string   `json:"expression"`
	Prev       *float64 `json:"prev"`
	OK         bool     `json:"ok"`
	Expected   string   `json:"expected"`
}

func loadFormulaVectors(t *testing.T) (core, extended []formulaVectorCase) {
	t.Helper()
	_, thisFile, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("cannot resolve current file path")
	}
	dir := filepath.Dir(thisFile)
	var vectorPath string
	for range 8 {
		cand := filepath.Join(dir, "data", "contracts", "vectors", "formula_eval_vectors.json")
		if _, err := os.Stat(cand); err == nil {
			vectorPath = cand
			break
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
		dir = parent
	}
	if vectorPath == "" {
		t.Fatal("data/contracts/vectors/formula_eval_vectors.json not found")
	}
	raw, err := os.ReadFile(vectorPath)
	if err != nil {
		t.Fatalf("read %s: %v", vectorPath, err)
	}
	var doc struct {
		Core     []formulaVectorCase `json:"core"`
		Extended []formulaVectorCase `json:"extended"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("decode %s: %v", vectorPath, err)
	}
	return doc.Core, doc.Extended
}

func TestContractFormulaEvalVectors(t *testing.T) {
	core, extended := loadFormulaVectors(t)
	if len(core) == 0 || len(extended) == 0 {
		t.Fatalf("expected non-empty core (%d) and extended (%d) formula vectors", len(core), len(extended))
	}
	runCases := func(group string, cases []formulaVectorCase) {
		for _, tc := range cases {
			t.Run(group+"/"+tc.Name, func(t *testing.T) {
				_, formatted, err := canvas.EvalCalc(tc.Expression, tc.Prev)
				if tc.OK {
					if err != nil {
						t.Fatalf("EvalCalc(%q) unexpected error: %v", tc.Expression, err)
					}
					if formatted != tc.Expected {
						t.Fatalf("EvalCalc(%q) = %q, want %q", tc.Expression, formatted, tc.Expected)
					}
					return
				}
				if err == nil {
					t.Fatalf("EvalCalc(%q) succeeded with %q, want error", tc.Expression, formatted)
				}
			})
		}
	}
	runCases("core", core)
	runCases("extended", extended)
}
