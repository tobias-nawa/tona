// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package extract

import (
	"archive/zip"
	"bytes"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"path"
	"strings"
)

const (
	maxZipEntries        = 10000
	maxEntryUncompressed = 32 << 20
	maxTotalUncompressed = 64 << 20
	maxPartReads         = 4096
	minPartReadCharge    = 1024
	maxExtractedText     = 8 << 20
	maxXMLDepth          = 256
	zipBombFloor         = 4 << 20
	zipBombRatio         = 200
)

var (
	ole2Magic = []byte{0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1}
	// ErrXMLDepth is returned when XML element nesting exceeds maxXMLDepth.
	ErrXMLDepth = errors.New("xml nesting exceeds safe limit")
	errXMLDepth = ErrXMLDepth
)

// SafeArchive wraps an in-memory ZIP with strict entry, total-byte, ratio, and encryption guards.
type SafeArchive struct {
	files       map[string]*zip.File
	names       []string
	archiveSize uint64
	totalRead   int64
	partReads   int
}

type safeArchive = SafeArchive

// IsEncryptedOffice detects password-protected OOXML (.docx/.xlsx/.pptx), which Microsoft Office wraps in an
// OLE2 Compound File containing EncryptedPackage / EncryptionInfo streams.
func IsEncryptedOffice(data []byte) bool {
	if len(data) < len(ole2Magic) || !bytes.Equal(data[:len(ole2Magic)], ole2Magic) {
		return false
	}
	// UTF-16LE "EncryptedPackage" or "EncryptionInfo" appears in OLE2 directory entries.
	utf16EncPkg := []byte{'E', 0, 'n', 0, 'c', 0, 'r', 0, 'y', 0, 'p', 0, 't', 0, 'e', 0, 'd', 0, 'P', 0, 'a', 0, 'c', 0, 'k', 0, 'a', 0, 'g', 0, 'e', 0}
	utf16EncInfo := []byte{'E', 0, 'n', 0, 'c', 0, 'r', 0, 'y', 0, 'p', 0, 't', 0, 'i', 0, 'o', 0, 'n', 0, 'I', 0, 'n', 0, 'f', 0, 'o', 0}
	return bytes.Contains(data, utf16EncPkg) || bytes.Contains(data, utf16EncInfo)
}

// OpenSafeZip validates an in-memory ZIP archive against encryption, entry count, and ZIP bomb limits.
func OpenSafeZip(data []byte) (*SafeArchive, error) {
	if IsEncryptedOffice(data) {
		return nil, ErrPasswordProtected
	}
	zr, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return nil, fmt.Errorf("not a valid zip archive: %w", err)
	}
	if len(zr.File) > maxZipEntries {
		return nil, fmt.Errorf("%w: %d entries exceeds limit %d", ErrZipBomb, len(zr.File), maxZipEntries)
	}
	a := &SafeArchive{
		files:       make(map[string]*zip.File, len(zr.File)),
		names:       make([]string, 0, len(zr.File)),
		archiveSize: uint64(len(data)),
	}
	const maxDeclaredTotal = maxTotalUncompressed * 4
	var declaredTotal uint64
	for _, f := range zr.File {
		if f.Flags&0x1 != 0 {
			return nil, ErrPasswordProtected
		}
		comp := min(f.CompressedSize64, a.archiveSize)
		if f.UncompressedSize64 > zipBombFloor && f.UncompressedSize64 > max(comp, 1)*zipBombRatio {
			return nil, fmt.Errorf("%w: %s inflates too much", ErrZipBomb, f.Name)
		}
		if f.UncompressedSize64 > maxDeclaredTotal || declaredTotal > maxDeclaredTotal-f.UncompressedSize64 {
			return nil, fmt.Errorf("%w: declared uncompressed size exceeds safe limit", ErrZipBomb)
		}
		declaredTotal += f.UncompressedSize64
		key := cleanZipName(f.Name)
		if key == "" {
			continue
		}
		a.files[key] = f
		a.names = append(a.names, key)
	}
	return a, nil
}

func openSafeZip(data []byte) (*safeArchive, error) { return OpenSafeZip(data) }

func cleanZipName(name string) string {
	clean := path.Clean("/" + strings.ReplaceAll(name, "\\", "/"))
	return strings.ToLower(strings.TrimPrefix(clean, "/"))
}

// Has reports whether the archive contains a normalized entry matching name.
func (a *SafeArchive) Has(name string) bool {
	_, ok := a.files[cleanZipName(name)]
	return ok
}

func (a *SafeArchive) has(name string) bool { return a.Has(name) }

// Names returns all normalized entry paths in archive order.
func (a *SafeArchive) Names() []string {
	out := make([]string, len(a.names))
	copy(out, a.names)
	return out
}

func isHardZipErr(err error) bool {
	return errors.Is(err, ErrZipBomb) || errors.Is(err, ErrPasswordProtected)
}

func exceedsZipRatio(readBytes int64, comp uint64) bool {
	return readBytes > zipBombFloor && uint64(readBytes) > max(comp, 1)*zipBombRatio
}

// ReadPart reads one archive entry while enforcing per-entry, cumulative, and actual inflation limits.
func (a *SafeArchive) ReadPart(name string) ([]byte, error) {
	if a.partReads >= maxPartReads {
		return nil, fmt.Errorf("%w: archive read limit %d reached", ErrZipBomb, maxPartReads)
	}
	a.partReads++
	f, ok := a.files[cleanZipName(name)]
	if !ok {
		return nil, fmt.Errorf("archive entry %q not found", name)
	}
	if f.Flags&0x1 != 0 {
		return nil, ErrPasswordProtected
	}
	if a.totalRead >= maxTotalUncompressed {
		return nil, fmt.Errorf("%w: total uncompressed limit reached", ErrZipBomb)
	}
	return a.readFile(f, name)
}

func (a *SafeArchive) readFile(f *zip.File, name string) ([]byte, error) {
	var readBytes int64
	defer func() {
		if readBytes < minPartReadCharge {
			a.totalRead += minPartReadCharge - readBytes
		}
	}()
	limit := min(int64(maxEntryUncompressed), maxTotalUncompressed-a.totalRead)
	rc, err := f.Open()
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", name, err)
	}
	defer rc.Close()

	comp := min(f.CompressedSize64, a.archiveSize)
	var buf bytes.Buffer
	chunk := make([]byte, 32<<10)
	for {
		n, rerr := rc.Read(chunk)
		if n > 0 {
			readBytes += int64(n)
			a.totalRead += int64(n)
			if readBytes > maxEntryUncompressed || a.totalRead > maxTotalUncompressed {
				return nil, fmt.Errorf("%w: %s exceeds %d bytes", ErrZipBomb, name, limit)
			}
			if exceedsZipRatio(readBytes, comp) {
				return nil, fmt.Errorf("%w: %s actual inflation exceeds safe ratio", ErrZipBomb, name)
			}
			buf.Write(chunk[:n])
		}
		if errors.Is(rerr, io.EOF) {
			return buf.Bytes(), nil
		}
		if rerr != nil {
			return nil, fmt.Errorf("read %s: %w", name, rerr)
		}
	}
}

func (a *SafeArchive) readPart(name string) ([]byte, error) { return a.ReadPart(name) }

func resolveZipRel(basePart, target string) string {
	t := strings.ReplaceAll(strings.TrimSpace(target), "\\", "/")
	if strings.HasPrefix(t, "/") {
		return cleanZipName(t)
	}
	return cleanZipName(path.Join(path.Dir(basePart), t))
}

// SafeXML enforces strict XML parsing, UTF-8 only, no external/custom entity expansion, and a nesting cap.
type SafeXML struct {
	dec   *xml.Decoder
	depth int
}

type safeXML = SafeXML

// NewSafeXML creates a strict XML token reader with entity expansion disabled and a maxXMLDepth cap.
func NewSafeXML(data []byte) *SafeXML {
	d := xml.NewDecoder(bytes.NewReader(data))
	d.Strict = true
	d.Entity = map[string]string{}
	// Callers decode bytes to UTF-8 via DecodeTextBytes before parsing; accept declared encoding headers as UTF-8.
	d.CharsetReader = func(_ string, input io.Reader) (io.Reader, error) {
		return input, nil
	}
	return &SafeXML{dec: d}
}

func newSafeXML(data []byte) *safeXML { return NewSafeXML(data) }

// Next returns the next XML token, failing with ErrXMLDepth when nesting exceeds maxXMLDepth.
func (x *SafeXML) Next() (xml.Token, error) {
	tok, err := x.dec.Token()
	if err != nil {
		return nil, err
	}
	switch tok.(type) {
	case xml.StartElement:
		x.depth++
		if x.depth > maxXMLDepth {
			return nil, ErrXMLDepth
		}
	case xml.EndElement:
		x.depth--
	}
	return tok, nil
}

func (x *SafeXML) next() (xml.Token, error) { return x.Next() }

// Depth returns the current element nesting depth.
func (x *SafeXML) Depth() int { return x.depth }

// XMLAttr returns the value of the first attribute on se whose local name matches local.
func XMLAttr(se xml.StartElement, local string) string {
	for _, a := range se.Attr {
		if a.Name.Local == local {
			return a.Value
		}
	}
	return ""
}

func xmlAttr(se xml.StartElement, local string) string { return XMLAttr(se, local) }

func formatPipeRow(cells []string) string {
	cleaned := make([]string, len(cells))
	for i, c := range cells {
		cleaned[i] = strings.TrimSpace(strings.NewReplacer("|", `\|`, "\r", " ", "\n", " ").Replace(c))
	}
	return "| " + strings.Join(cleaned, " | ") + " |"
}

func clipText(s string, limit int) string {
	if len(s) <= limit {
		return s
	}
	cut := limit
	for cut > 0 && s[cut]&0xC0 == 0x80 {
		cut--
	}
	return s[:cut]
}
