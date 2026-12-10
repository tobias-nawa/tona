// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"runtime"
	"strings"
)

// ErrUnsafePath is returned when a document path traverses outside the root or touches a symbolic link.
var ErrUnsafePath = errors.New("unsafe document path")

func cleanRel(rel string) (string, error) {
	if strings.ContainsAny(rel, "\x00\r\n") {
		return "", ErrUnsafePath
	}
	slash := strings.ReplaceAll(rel, "\\", "/")
	if strings.HasPrefix(slash, "/") {
		return "", ErrUnsafePath
	}
	for _, seg := range strings.Split(slash, "/") {
		if seg == ".." {
			return "", ErrUnsafePath
		}
	}
	clean := path.Clean(slash)
	if clean == "." || clean == "" || clean == ".." || strings.HasPrefix(clean, "../") || strings.HasPrefix(clean, "/") {
		return "", ErrUnsafePath
	}
	return clean, nil
}

func randomHex(nBytes int) string {
	b := make([]byte, nBytes)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

// lstatRel verifies every path component inside s.rootFS is a plain directory and the leaf is a plain file or directory.
func (s *Store) lstatRel(rel string) (fs.FileInfo, error) {
	clean, err := cleanRel(rel)
	if err != nil {
		return nil, err
	}
	parts := strings.Split(clean, "/")
	var info fs.FileInfo
	for i := range parts {
		info, err = s.rootFS.Lstat(strings.Join(parts[:i+1], "/"))
		if err != nil {
			return nil, err
		}
		if info.Mode()&fs.ModeSymlink != 0 || (i < len(parts)-1 && !info.IsDir()) {
			return nil, ErrUnsafePath
		}
		if i == len(parts)-1 && !info.IsDir() && !info.Mode().IsRegular() {
			return nil, ErrUnsafePath
		}
	}
	return info, nil
}

func (s *Store) mkdirAllRel(rel string) error {
	clean, err := cleanRel(rel)
	if err != nil {
		return err
	}
	parts := strings.Split(clean, "/")
	for i := range parts {
		p := strings.Join(parts[:i+1], "/")
		info, err := s.rootFS.Lstat(p)
		if err == nil {
			if info.Mode()&fs.ModeSymlink != 0 || !info.IsDir() {
				return ErrUnsafePath
			}
			continue
		}
		if !errors.Is(err, os.ErrNotExist) {
			return err
		}
		if err := s.rootFS.Mkdir(p, 0o700); err != nil && !errors.Is(err, os.ErrExist) {
			return err
		}
		if runtime.GOOS != "windows" {
			if d, oerr := s.rootFS.Open(p); oerr == nil {
				_ = d.Chmod(0o700)
				_ = d.Close()
			}
		}
	}
	return nil
}

func (s *Store) readFileRel(rel string) ([]byte, error) {
	clean, err := cleanRel(rel)
	if err != nil {
		return nil, err
	}
	info, err := s.lstatRel(clean)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, ErrUnsafePath
	}
	if info.Size() > MaxFileBytes {
		return nil, fmt.Errorf("file is larger than %d MiB", MaxFileBytes>>20)
	}
	f, err := s.rootFS.OpenFile(clean, os.O_RDONLY|openFlags, 0)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	if st, err := f.Stat(); err != nil || !st.Mode().IsRegular() {
		return nil, ErrUnsafePath
	}
	data, err := io.ReadAll(io.LimitReader(f, MaxFileBytes+1))
	if err != nil {
		return nil, err
	}
	if len(data) > MaxFileBytes {
		return nil, fmt.Errorf("file is larger than %d MiB", MaxFileBytes>>20)
	}
	return data, nil
}

func (s *Store) writeFileExclRel(rel string, data []byte) error {
	clean, err := cleanRel(rel)
	if err != nil {
		return err
	}
	if dir := path.Dir(clean); dir != "." {
		if err := s.mkdirAllRel(dir); err != nil {
			return err
		}
	}
	f, err := s.rootFS.OpenFile(clean, os.O_WRONLY|os.O_CREATE|os.O_EXCL|openFlags, 0o600)
	if err != nil {
		return err
	}
	if runtime.GOOS != "windows" {
		_ = f.Chmod(0o600)
	}
	_, werr := f.Write(data)
	if werr == nil {
		werr = f.Sync()
	}
	cerr := f.Close()
	if werr != nil || cerr != nil {
		_ = s.rootFS.Remove(clean)
		if werr != nil {
			return werr
		}
		return cerr
	}
	return nil
}

func (s *Store) writeFileAtomicRel(rel string, data []byte) error {
	clean, err := cleanRel(rel)
	if err != nil {
		return err
	}
	dir := path.Dir(clean)
	if dir != "." {
		if err := s.mkdirAllRel(dir); err != nil {
			return err
		}
	}
	if info, err := s.rootFS.Lstat(clean); err == nil {
		if info.Mode()&fs.ModeSymlink != 0 || info.IsDir() {
			return ErrUnsafePath
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	tmp := path.Join(dir, ".tmp-"+randomHex(8))
	if dir == "." {
		tmp = ".tmp-" + randomHex(8)
	}
	if err := s.writeFileExclRel(tmp, data); err != nil {
		return err
	}
	if err := s.rootFS.Rename(tmp, clean); err != nil {
		_ = s.rootFS.Remove(tmp)
		return err
	}
	return nil
}

func (s *Store) renameRel(fromRel, toRel string) error {
	fromClean, err := cleanRel(fromRel)
	if err != nil {
		return err
	}
	toClean, err := cleanRel(toRel)
	if err != nil {
		return err
	}
	if info, err := s.lstatRel(fromClean); err != nil {
		return err
	} else if !info.Mode().IsRegular() {
		return ErrUnsafePath
	}
	if dir := path.Dir(toClean); dir != "." {
		if err := s.mkdirAllRel(dir); err != nil {
			return err
		}
	}
	if _, err := s.rootFS.Lstat(toClean); err == nil {
		return os.ErrExist
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return s.rootFS.Rename(fromClean, toClean)
}

func (s *Store) removeRel(rel string) error {
	clean, err := cleanRel(rel)
	if err != nil {
		return err
	}
	if _, err := s.lstatRel(clean); err != nil {
		return err
	}
	return s.rootFS.Remove(clean)
}

func (s *Store) removeAllRel(rel string) error {
	clean, err := cleanRel(rel)
	if err != nil {
		return err
	}
	if _, err := s.lstatRel(clean); err != nil {
		return err
	}
	return s.rootFS.RemoveAll(clean)
}

func (s *Store) removeEmptyParentsRel(dirRel string) {
	cur := strings.ReplaceAll(strings.TrimSpace(dirRel), "\\", "/")
	for {
		clean, err := cleanRel(cur)
		if err != nil {
			return
		}
		info, err := s.lstatRel(clean)
		if err != nil || !info.IsDir() {
			return
		}
		if err := s.rootFS.Remove(clean); err != nil {
			return
		}
		next := path.Dir(clean)
		if next == "." || next == clean {
			return
		}
		cur = next
	}
}

func (s *Store) readDirRel(rel string) ([]fs.DirEntry, error) {
	clean, err := cleanRel(rel)
	if err != nil {
		return nil, err
	}
	info, err := s.lstatRel(clean)
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, ErrUnsafePath
	}
	d, err := s.rootFS.Open(clean)
	if err != nil {
		return nil, err
	}
	defer d.Close()
	return d.ReadDir(-1)
}
