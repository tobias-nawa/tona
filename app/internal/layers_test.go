// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package internal_test

import (
	"go/parser"
	"go/token"
	"io/fs"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

const appModulePrefix = "github.com/tobias-nawa/tona/app/"

var foundationPackages = toSet(
	"migrate", "i18n", "qr", "charts", "extract", "parseclient",
	"notify", "enginectl", "modelctl", "websearch", "engine",
)

var domainStorePackages = toSet(
	"chats", "canvas", "sources", "notes", "documents", "todos",
	"knowledge", "index", "schedule", "batchjobs", "backup", "sync",
)

var agentPackages = toSet("agent", "agentd")

func toSet(items ...string) map[string]bool {
	m := make(map[string]bool, len(items))
	for _, s := range items {
		m[s] = true
	}
	return m
}

func forbiddenTargets(pkg string) []string {
	if foundationPackages[pkg] || domainStorePackages[pkg] {
		return []string{"internal/server", "internal/agent", "internal/agentd", "cmd/"}
	}
	if agentPackages[pkg] {
		return []string{"internal/server", "cmd/"}
	}
	if pkg == "server" {
		return []string{"cmd/"}
	}
	return []string{"internal/server", "cmd/"}
}

func matchesForbidden(relImport, rule string) bool {
	if strings.HasSuffix(rule, "/") {
		return strings.HasPrefix(relImport, rule)
	}
	return relImport == rule || strings.HasPrefix(relImport, rule+"/")
}

func checkFileImports(t *testing.T, fset *token.FileSet, pkg, path string) {
	t.Helper()
	file, err := parser.ParseFile(fset, path, nil, parser.ImportsOnly)
	if err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	rules := forbiddenTargets(pkg)
	for _, imp := range file.Imports {
		target, err := strconv.Unquote(imp.Path.Value)
		if err != nil || !strings.HasPrefix(target, appModulePrefix) {
			continue
		}
		rel := strings.TrimPrefix(target, appModulePrefix)
		for _, rule := range rules {
			if matchesForbidden(rel, rule) {
				t.Errorf("%s (layer pkg %q) must not import %q", path, pkg, target)
			}
		}
	}
}

func TestInternalPackageLayers(t *testing.T) {
	fset := token.NewFileSet()
	checked := 0
	err := filepath.WalkDir(".", func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() || !strings.HasSuffix(d.Name(), ".go") {
			return nil
		}
		parts := strings.Split(filepath.ToSlash(path), "/")
		if len(parts) < 2 {
			return nil
		}
		checked++
		checkFileImports(t, fset, parts[0], path)
		return nil
	})
	if err != nil {
		t.Fatalf("walk app/internal: %v", err)
	}
	if checked == 0 {
		t.Fatal("expected at least one Go file under app/internal/*")
	}
}
