// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package web

import (
	"crypto/sha256"
	"encoding/hex"
	"io/fs"
	"regexp"
	"strings"
	"testing"
)

// The fonts are unmodified files of github.com/google/fonts at commit 5026800714d07231937d92eb4cceabf06e05d74e
// (ofl/schibstedgrotesk, ofl/jetbrainsmono), both under the SIL Open Font License 1.1, which travels with them.
var fonts = map[string]string{
	"fonts/SchibstedGrotesk.ttf":     "6ceeadf6be8e1fd7687011c7fa38ed0edd1abe967a0b73d97caec183552e823d",
	"fonts/JetBrainsMono.ttf":        "48715a42ec242c21e9f02692891e147d022299a52e48d5e413e1a942193ffeda",
	"fonts/OFL-SchibstedGrotesk.txt": "3b4f3063b6ac7c1e403e2c4a5e8ef3a58190ff83ed7b15af66511858699139ce",
	"fonts/OFL-JetBrainsMono.txt":    "b2fe5e8987594e9ffd1d2ca52a2f5d73eb8335243893c5d6254b5ad69269591d",
}

func TestFontsAreThePinnedFiles(t *testing.T) {
	for name, want := range fonts {
		data, err := fs.ReadFile(Files, name)
		if err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(data)
		if got := hex.EncodeToString(sum[:]); got != want {
			t.Errorf("%s: sha256 %s, want %s", name, got, want)
		}
	}
}

// The CSP forbids inline code and other origins; these checks catch a page that would break under it or reach out.
func TestNoInlineCodeOrRemoteResources(t *testing.T) {
	inline := regexp.MustCompile(`(?i)<script(?:\s[^>]*)?>\s*[^<\s]|\son[a-z]+\s*=|\sstyle\s*=|javascript:`)
	remote := regexp.MustCompile(`(?i)(?:src|href)\s*=\s*"(?:https?:)?//|url\(\s*["']?(?:https?:)?//|@import`)
	sink := regexp.MustCompile(`\.(?:innerHTML|outerHTML)\s*=|insertAdjacentHTML|document\.write|\beval\(|new Function\(`)
	err := fs.WalkDir(Files, ".", func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || strings.HasPrefix(path, "fonts/") {
			return err
		}
		data, err := fs.ReadFile(Files, path)
		if err != nil {
			return err
		}
		text := string(data)
		if strings.HasSuffix(path, ".html") && inline.MatchString(text) {
			t.Errorf("%s: inline script, handler or style", path)
		}
		if remote.MatchString(text) {
			t.Errorf("%s: loads from another origin", path)
		}
		if strings.HasSuffix(path, ".js") && sink.MatchString(text) {
			t.Errorf("%s: writes markup or evaluates strings", path)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}
