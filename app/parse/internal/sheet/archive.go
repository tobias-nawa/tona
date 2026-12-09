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
	// maxTotalRead caps cumulative decompressed bytes across all parts opened from one archive.
	maxTotalRead = 256 << 20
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
	files     map[string]*zip.File
	dataLen   uint64
	totalRead int64
}

func openArchive(data []byte) (*archive, error) {
	zr, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return nil, fmt.Errorf("not a zip file: %w", err)
	}
	if len(zr.File) > maxEntries {
		return nil, fmt.Errorf("zip has %d entries, the limit is %d", len(zr.File), maxEntries)
	}
	a := &archive{files: make(map[string]*zip.File, len(zr.File)), dataLen: uint64(len(data))}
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

// open returns a reader of the part that enforces per-part, cumulative archive, and runtime inflation limits,
// whatever the zip header claims.
func (a *archive) open(name string) (io.ReadCloser, error) {
	f, ok := a.files[strings.ToLower(name)]
	if !ok {
		return nil, fmt.Errorf("%s: %w", name, errNoEntry)
	}
	comp := max(f.CompressedSize64, 1)
	if a.dataLen > 0 && comp > a.dataLen {
		comp = a.dataLen
	}
	if f.UncompressedSize64 > bombFloor && f.UncompressedSize64 > comp*bombRatio {
		return nil, fmt.Errorf("%s: %w", name, errBomb)
	}
	rem := maxTotalRead - a.totalRead
	if rem <= 0 {
		return nil, fmt.Errorf("%s: %w", name, errTooBig)
	}
	rc, err := f.Open()
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	return &capReader{
		rc:         rc,
		left:       min(int64(maxPart), rem),
		name:       name,
		compressed: comp,
		archive:    a,
	}, nil
}

type capReader struct {
	rc         io.ReadCloser
	left       int64
	got        int64
	compressed uint64
	archive    *archive
	name       string
}

func (c *capReader) Read(p []byte) (int, error) {
	if c.left <= 0 {
		return 0, fmt.Errorf("%s: %w", c.name, errTooBig)
	}
	if int64(len(p)) > c.left {
		p = p[:c.left]
	}
	n, err := c.rc.Read(p)
	if n > 0 {
		c.left -= int64(n)
		c.got += int64(n)
		if c.archive != nil {
			c.archive.totalRead += int64(n)
			if c.archive.totalRead > maxTotalRead {
				return n, fmt.Errorf("%s: %w", c.name, errTooBig)
			}
		}
		if c.compressed > 0 && c.got > bombFloor && uint64(c.got) > c.compressed*bombRatio {
			return n, fmt.Errorf("%s: %w", c.name, errBomb)
		}
	}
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
