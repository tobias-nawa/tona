// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"bytes"
	"context"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"strings"
)

const (
	maxEPUBChapters      = 256
	maxEPUBSpineItems    = 2048
	maxEPUBManifestItems = 10000
)

func extractEPUB(ctx context.Context, data []byte) (*Result, error) {
	if ctx != nil && ctx.Err() != nil {
		return nil, ctx.Err()
	}
	a, err := openSafeZip(data)
	if err != nil {
		return nil, err
	}
	if a.has("meta-inf/encryption.xml") {
		enc, eerr := a.readPart("meta-inf/encryption.xml")
		if isHardZipErr(eerr) {
			return nil, eerr
		}
		if eerr == nil && epubHasEncryptedContent(enc) {
			return nil, ErrPasswordProtected
		}
	}
	opfPath, err := findEPUBRootfile(a)
	if err != nil {
		return nil, err
	}
	opfBytes, err := a.readPart(opfPath)
	if err != nil {
		return nil, err
	}
	pkg, err := parseEPUBOPF(opfBytes)
	if err != nil {
		return nil, err
	}
	pages, err := readEPUBSpine(ctx, a, opfPath, pkg)
	if err != nil {
		return nil, err
	}
	var meta *StructuredMeta
	if pkg.title != "" || pkg.creator != "" {
		meta = &StructuredMeta{Title: pkg.title, Sender: pkg.creator, Tags: []string{"ebook"}}
	}
	return &Result{
		Category: CategoryOffice,
		Mime:     MimeOf(".epub"),
		Pages:    pages,
		Meta:     meta,
	}, nil
}

func epubHasEncryptedContent(encXML []byte) bool {
	low := bytes.ToLower(encXML)
	if !bytes.Contains(low, []byte("encrypteddata")) {
		return false
	}
	// Font obfuscation (Adobe/IDPF) only obfuscates embedded fonts; reject DRM/encrypted chapters.
	return !bytes.Contains(low, []byte("font-mangling")) &&
		!bytes.Contains(low, []byte("embed-font")) &&
		!bytes.Contains(low, []byte("adobe.com/pdf/enc#rc"))
}

func findEPUBRootfile(a *safeArchive) (string, error) {
	if !a.has("meta-inf/container.xml") {
		return "", errors.New("not a valid EPUB file: META-INF/container.xml is missing")
	}
	raw, err := a.readPart("meta-inf/container.xml")
	if err != nil {
		return "", err
	}
	x := newSafeXML(raw)
	for {
		tok, err := x.next()
		if err != nil {
			break
		}
		if se, ok := tok.(xml.StartElement); ok && se.Name.Local == "rootfile" {
			if p := strings.TrimSpace(xmlAttr(se, "full-path")); p != "" {
				return cleanZipName(p), nil
			}
		}
	}
	return "", errors.New("not a valid EPUB file: OPF rootfile path missing")
}

type epubOPF struct {
	title    string
	creator  string
	manifest map[string]string
	spine    []string
}

func parseEPUBOPF(data []byte) (epubOPF, error) {
	x := newSafeXML(data)
	pkg := epubOPF{manifest: map[string]string{}}
	curTag := ""
	for {
		tok, err := x.next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return pkg, fmt.Errorf("parse epub opf: %w", err)
		}
		curTag = stepEPUBOPF(tok, curTag, &pkg)
	}
	if len(pkg.spine) == 0 {
		return pkg, errors.New("epub contains no spine chapters")
	}
	return pkg, nil
}

func stepEPUBOPF(tok xml.Token, curTag string, pkg *epubOPF) string {
	switch v := tok.(type) {
	case xml.StartElement:
		return startEPUBOPF(v, pkg)
	case xml.CharData:
		if curTag == "title" {
			setIfEmpty(&pkg.title, strings.TrimSpace(string(v)))
		} else if curTag == "creator" {
			setIfEmpty(&pkg.creator, strings.TrimSpace(string(v)))
		}
	case xml.EndElement:
		return ""
	}
	return curTag
}

func startEPUBOPF(se xml.StartElement, pkg *epubOPF) string {
	switch se.Name.Local {
	case "title", "creator":
		return se.Name.Local
	case "item":
		if len(pkg.manifest) < maxEPUBManifestItems {
			if id, href := xmlAttr(se, "id"), xmlAttr(se, "href"); id != "" && href != "" {
				pkg.manifest[id] = href
			}
		}
	case "itemref":
		if len(pkg.spine) < maxEPUBSpineItems {
			if idref := xmlAttr(se, "idref"); idref != "" {
				pkg.spine = append(pkg.spine, idref)
			}
		}
	}
	return ""
}

func prependEPUBHeader(txt string, pkg epubOPF) string {
	if pkg.title == "" && pkg.creator == "" {
		return txt
	}
	var hdr strings.Builder
	if pkg.title != "" {
		hdr.WriteString("# " + pkg.title + "\n")
	}
	if pkg.creator != "" {
		hdr.WriteString("From: " + pkg.creator + "\n")
	}
	return strings.TrimSpace(hdr.String()) + "\n\n" + txt
}

func readEPUBSpine(ctx context.Context, a *safeArchive, opfPath string, pkg epubOPF) ([]Page, error) {
	var pages []Page
	total := 0
	seen := make(map[string]bool, min(len(pkg.spine), maxEPUBSpineItems))
	for _, idref := range pkg.spine {
		if ctx != nil && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if len(pages) >= maxEPUBChapters || total >= maxExtractedText {
			break
		}
		href, ok := pkg.manifest[idref]
		if !ok {
			continue
		}
		partPath := resolveZipRel(opfPath, href)
		if seen[partPath] || !a.has(partPath) {
			continue
		}
		seen[partPath] = true
		raw, err := a.readPart(partPath)
		if err != nil {
			return nil, err
		}
		txt := htmlBytesToText(raw)
		if txt == "" {
			continue
		}
		if len(pages) == 0 {
			txt = prependEPUBHeader(txt, pkg)
		}
		txt = strings.TrimSpace(clipText(txt, maxExtractedText-total))
		if txt == "" {
			continue
		}
		pages = append(pages, Page{N: len(pages) + 1, Text: txt})
		total += len(txt)
	}
	if len(pages) == 0 {
		return nil, errors.New("epub contains no readable text chapters")
	}
	return pages, nil
}
