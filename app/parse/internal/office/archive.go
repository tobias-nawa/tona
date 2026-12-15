// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package office extracts text from Office, OpenDocument, RTF, and EPUB files inside tona-parse's sandbox.
package office

import (
	"archive/zip"
	"bytes"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"path"
	"strings"

	"github.com/tobias-nawa/tona/parse/internal/doc"
)

const (
	maxEntries        = 10000
	maxPart           = 32 << 20
	maxTotal          = 64 << 20
	maxPartReads      = 4096
	minPartReadCharge = 1024
	bombRatio         = 200
	bombFloor         = 4 << 20
)

var (
	ole2Magic   = []byte{0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1}
	errPassword = errors.New("password-protected file")
	errBomb     = errors.New("part inflates too much")
	errDepth    = errors.New("xml nesting too deep")
)

type archive struct {
	files       map[string]*zip.File
	names       []string
	archiveSize uint64
	totalRead   int64
	partReads   int
}

func isEncryptedOLE2(data []byte) bool {
	if len(data) < len(ole2Magic) || !bytes.Equal(data[:len(ole2Magic)], ole2Magic) {
		return false
	}
	encPkg := []byte{'E', 0, 'n', 0, 'c', 0, 'r', 0, 'y', 0, 'p', 0, 't', 0, 'e', 0, 'd', 0, 'P', 0, 'a', 0, 'c', 0, 'k', 0, 'a', 0, 'g', 0, 'e', 0}
	return bytes.Contains(data, encPkg)
}

func openArchive(data []byte) (*archive, error) {
	if isEncryptedOLE2(data) {
		return nil, errPassword
	}
	zr, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return nil, fmt.Errorf("not a zip file: %w", err)
	}
	if len(zr.File) > maxEntries {
		return nil, fmt.Errorf("zip has %d entries, limit is %d", len(zr.File), maxEntries)
	}
	a := &archive{
		files:       make(map[string]*zip.File, len(zr.File)),
		names:       make([]string, 0, len(zr.File)),
		archiveSize: uint64(len(data)),
	}
	for _, f := range zr.File {
		if f.Flags&0x1 != 0 {
			return nil, errPassword
		}
		comp := min(f.CompressedSize64, a.archiveSize)
		if f.UncompressedSize64 > bombFloor && f.UncompressedSize64 > max(comp, 1)*bombRatio {
			return nil, fmt.Errorf("%s: %w", f.Name, errBomb)
		}
		k := cleanName(f.Name)
		if k != "" {
			a.files[k] = f
			a.names = append(a.names, k)
		}
	}
	return a, nil
}

func cleanName(name string) string {
	return strings.ToLower(strings.TrimPrefix(path.Clean("/"+strings.ReplaceAll(name, "\\", "/")), "/"))
}

func (a *archive) has(name string) bool {
	_, ok := a.files[cleanName(name)]
	return ok
}

func isHardArchiveErr(err error) bool {
	return errors.Is(err, errBomb) || errors.Is(err, errPassword)
}

func exceedsInflation(got int64, comp uint64) bool {
	return got > bombFloor && uint64(got) > max(comp, 1)*bombRatio
}

func (a *archive) read(name string) ([]byte, error) {
	if a.partReads >= maxPartReads {
		return nil, fmt.Errorf("%s: %w", name, errBomb)
	}
	a.partReads++
	f, ok := a.files[cleanName(name)]
	if !ok {
		return nil, fmt.Errorf("%s: part is missing", name)
	}
	if f.Flags&0x1 != 0 {
		return nil, errPassword
	}
	if a.totalRead >= maxTotal {
		return nil, fmt.Errorf("%s: %w", name, errBomb)
	}
	return a.readFile(f, name)
}

func (a *archive) readFile(f *zip.File, name string) ([]byte, error) {
	var got int64
	defer func() {
		if got < minPartReadCharge {
			a.totalRead += minPartReadCharge - got
		}
	}()
	rc, err := f.Open()
	if err != nil {
		return nil, err
	}
	defer rc.Close()
	comp := min(f.CompressedSize64, a.archiveSize)
	var buf bytes.Buffer
	chunk := make([]byte, 32<<10)
	for {
		n, rerr := rc.Read(chunk)
		if n > 0 {
			got += int64(n)
			a.totalRead += int64(n)
			if got > maxPart || a.totalRead > maxTotal || exceedsInflation(got, comp) {
				return nil, fmt.Errorf("%s: %w", name, errBomb)
			}
			buf.Write(chunk[:n])
		}
		if errors.Is(rerr, io.EOF) {
			return buf.Bytes(), nil
		}
		if rerr != nil {
			return nil, rerr
		}
	}
}

func resolveRel(basePart, target string) string {
	t := strings.ReplaceAll(strings.TrimSpace(target), "\\", "/")
	if strings.HasPrefix(t, "/") {
		return cleanName(t)
	}
	return cleanName(path.Join(path.Dir(basePart), t))
}

type xmlStream struct {
	dec   *xml.Decoder
	depth int
}

func newXMLStream(data []byte) *xmlStream {
	d := xml.NewDecoder(bytes.NewReader(data))
	d.Strict = true
	d.Entity = map[string]string{}
	return &xmlStream{dec: d}
}

func (x *xmlStream) next() (xml.Token, error) {
	tok, err := x.dec.Token()
	if err != nil {
		return nil, err
	}
	switch tok.(type) {
	case xml.StartElement:
		x.depth++
		if x.depth > doc.MaxXMLDepth {
			return nil, errDepth
		}
	case xml.EndElement:
		x.depth--
	}
	return tok, nil
}

func attr(se xml.StartElement, local string) string {
	for _, a := range se.Attr {
		if a.Name.Local == local {
			return a.Value
		}
	}
	return ""
}
