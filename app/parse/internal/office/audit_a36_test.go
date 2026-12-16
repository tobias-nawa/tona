// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package office

import (
	"strings"
	"testing"
)

// A huge \binN parameter must not wrap the read index negative.
func TestParseRTFHugeBinParameter(t *testing.T) {
	for _, n := range []string{"9223372036854775807", "2147483648", "4294967295", "99999999999999999999"} {
		input := `{\rtf1 hello \bin` + n + ` x}`
		res, err := ParseRTF([]byte(input))
		if err != nil {
			continue
		}
		if len(res.Pages) > 0 && !strings.Contains(res.Pages[0].Text, "hello") {
			t.Errorf("bin%s: lost leading text: %q", n, res.Pages[0].Text)
		}
	}
}

// FuzzRTF is a target of scripts/fuzz.sh: any input may fail, none may panic.
func FuzzRTF(f *testing.F) {
	f.Add([]byte(`{\rtf1 hello \bin9223372036854775807 x}`))
	f.Add([]byte(`{\rtf1 {\*\ignored \{ nested} \u-10179?\uc3⌺bc}`))
	f.Fuzz(func(t *testing.T, data []byte) { _, _ = ParseRTF(data) })
}
