// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package internal_test

import (
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

const appModulePrefix = "github.com/tobias-nawa/tona/app/"

type layer int

const (
	layerFoundation layer = iota
	layerDomainStore
	layerAgent
	layerServer
)

func (l layer) String() string {
	switch l {
	case layerFoundation:
		return "foundation"
	case layerDomainStore:
		return "domainStore"
	case layerAgent:
		return "agent"
	case layerServer:
		return "server"
	default:
		return "unknown"
	}
}

// packageLayers classifies every direct package under app/internal/.
// Dependencies may only flow within a layer or downward (lower numeric rank).
// Adding a new directory under app/internal/ without classifying it here fails the test.
var packageLayers = map[string]layer{
	// Foundation: pure utilities, OS wrappers, protocols, and shared DB migration helpers.
	"apptoken":    layerFoundation,
	"browser":     layerFoundation,
	"charts":      layerFoundation,
	"engine":      layerFoundation,
	"enginectl":   layerFoundation,
	"extract":     layerFoundation,
	"httpx":       layerFoundation,
	"i18n":        layerFoundation,
	"mdns":        layerFoundation,
	"mdplain":     layerFoundation,
	"migrate":     layerFoundation,
	"modelctl":    layerFoundation,
	"notify":      layerFoundation,
	"parseclient": layerFoundation,
	"paths":       layerFoundation,
	"qr":          layerFoundation,

	// Domain stores and stateful workspace services.
	"backup":    layerDomainStore,
	"batchjobs": layerDomainStore,
	"canvas":    layerDomainStore,
	"chats":     layerDomainStore,
	"devices":   layerDomainStore,
	"documents": layerDomainStore,
	"index":     layerDomainStore,
	"knowledge": layerDomainStore,
	"notes":     layerDomainStore,
	"schedule":  layerDomainStore,
	"sources":   layerDomainStore,
	"sync":      layerDomainStore,
	"syncstore": layerDomainStore,
	"todos":     layerDomainStore,
	"websearch": layerDomainStore,

	// Agent loops and background daemon orchestration.
	"agent":  layerAgent,
	"agentd": layerAgent,

	// HTTP API and UI server layer.
	"server": layerServer,
}

func checkPackageClassification(t *testing.T) {
	t.Helper()
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatalf("read app/internal: %v", err)
	}
	seen := make(map[string]bool, len(entries))
	for _, entry := range entries {
		if !entry.IsDir() || strings.HasPrefix(entry.Name(), ".") {
			continue
		}
		name := entry.Name()
		seen[name] = true
		if _, ok := packageLayers[name]; !ok {
			t.Errorf("unclassified package app/internal/%s: assign a layer in app/internal/layers_test.go", name)
		}
	}
	for pkg := range packageLayers {
		if !seen[pkg] {
			t.Errorf("stale package %q in app/internal/layers_test.go: directory does not exist", pkg)
		}
	}
}

func checkFileImports(t *testing.T, fset *token.FileSet, pkg, path string) {
	t.Helper()
	srcLayer, ok := packageLayers[pkg]
	if !ok {
		return // already reported by checkPackageClassification
	}
	file, err := parser.ParseFile(fset, path, nil, parser.ImportsOnly)
	if err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	for _, imp := range file.Imports {
		target, err := strconv.Unquote(imp.Path.Value)
		if err != nil || !strings.HasPrefix(target, appModulePrefix) {
			continue
		}
		rel := strings.TrimPrefix(target, appModulePrefix)
		if strings.HasPrefix(rel, "cmd/") {
			t.Errorf("%s (%s/%s) must not import %q", path, pkg, srcLayer, target)
			continue
		}
		if !strings.HasPrefix(rel, "internal/") {
			continue
		}
		targetPkg := strings.Split(strings.TrimPrefix(rel, "internal/"), "/")[0]
		targetLayer, ok := packageLayers[targetPkg]
		if !ok {
			t.Errorf("%s imports unclassified package %q", path, target)
			continue
		}
		if targetLayer > srcLayer {
			t.Errorf("%s (%s, layer %s) must not import %q (%s, layer %s)",
				path, pkg, srcLayer, target, targetPkg, targetLayer)
		}
	}
}

func TestInternalPackageLayers(t *testing.T) {
	checkPackageClassification(t)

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
