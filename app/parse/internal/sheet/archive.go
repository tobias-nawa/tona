// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package sheet

import (
	"archive/zip"
	"bytes"
	"errors"
	"fmt"
	"io"
	"path"
	"strings"
)

const (
	maxEntries = 10000
	// maxPart is the most decompressed bytes of one XML part that are read.
	maxPart = 128 << 20
	// bombRatio and bombFloor: a part above bombFloor that inflates more than bombRatio to one is refused. Real
	// worksheets compress 5 to 20 to one; the bomb of the hostile tests is 1000 to one.
	bombRatio = 200
	bombFloor = 8 << 20
)

var (
	errBomb    = errors.New("part inflates too much")
	errTooBig  = errors.New("part is too large")
	errNoEntry = errors.New("part is missing")
)

// archive is a zip held in memory. Nothing is ever extracted to disk and names are only map keys.
type archive struct {
	files map[string]*zip.File
}

func openArchive(data []byte) (*archive, error) {
	zr, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return nil, fmt.Errorf("not a zip file: %w", err)
	}
	if len(zr.File) > maxEntries {
		return nil, fmt.Errorf("zip has %d entries, the limit is %d", len(zr.File), maxEntries)
	}
	a := &archive{files: make(map[string]*zip.File, len(zr.File))}
	for _, f := range zr.File {
		a.files[strings.ToLower(path.Clean("/" + f.Name))[1:]] = f
	}
	return a, nil
}

// has reports whether the archive holds the part.
func (a *archive) has(name string) bool {
	_, ok := a.files[strings.ToLower(name)]
	return ok
}

// open returns a reader of the part that fails with errTooBig after maxPart bytes, whatever the zip header claims.
func (a *archive) open(name string) (io.ReadCloser, error) {
	f, ok := a.files[strings.ToLower(name)]
	if !ok {
		return nil, fmt.Errorf("%s: %w", name, errNoEntry)
	}
	if f.UncompressedSize64 > bombFloor && f.UncompressedSize64 > uint64(f.CompressedSize64)*bombRatio {
		return nil, fmt.Errorf("%s: %w", name, errBomb)
	}
	rc, err := f.Open()
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	return &capReader{rc: rc, left: maxPart, name: name}, nil
}

type capReader struct {
	rc   io.ReadCloser
	left int64
	name string
}

func (c *capReader) Read(p []byte) (int, error) {
	if c.left <= 0 {
		return 0, fmt.Errorf("%s: %w", c.name, errTooBig)
	}
	if int64(len(p)) > c.left {
		p = p[:c.left]
	}
	n, err := c.rc.Read(p)
	c.left -= int64(n)
	return n, err
}

func (c *capReader) Close() error { return c.rc.Close() }

// resolve joins a relationship target to the folder of the part that names it.
func resolve(base, target string) string {
	if strings.HasPrefix(target, "/") {
		return path.Clean(target)[1:]
	}
	return path.Clean(path.Join(path.Dir(base), target))
}
