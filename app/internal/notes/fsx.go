// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package notes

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

// All file access of the store is here. Names are relative to the notes folder and go through an os.Root, which
// refuses ".." and links that leave the folder. On top of that every component is checked with Lstat: a symbolic
// link anywhere in the tree is refused, not followed.

// lstat is Lstat for a relative path whose every component must be a plain folder, and the last one a plain file or
// folder. A missing component returns os.ErrNotExist.
func (s *Store) lstat(rel string) (fs.FileInfo, error) {
	if rel == "." {
		return s.root.Lstat(".")
	}
	parts := strings.Split(rel, "/")
	var info fs.FileInfo
	for i := range parts {
		var err error
		info, err = s.root.Lstat(strings.Join(parts[:i+1], "/"))
		if err != nil {
			return nil, err
		}
		if info.Mode()&fs.ModeSymlink != 0 || (i < len(parts)-1 && !info.IsDir()) {
			return nil, ErrUnsafe
		}
		if i == len(parts)-1 && !info.IsDir() && !info.Mode().IsRegular() {
			return nil, ErrUnsafe
		}
	}
	return info, nil
}

func (s *Store) exists(rel string) (bool, error) {
	_, err := s.lstat(rel)
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	return err == nil, err
}

func (s *Store) isDir(rel string) bool {
	info, err := s.lstat(rel)
	return err == nil && info.IsDir()
}

func (s *Store) readFile(rel string) ([]byte, error) { return s.readFileMax(rel, MaxNoteBytes) }

func (s *Store) readFileMax(rel string, limit int64) ([]byte, error) {
	info, err := s.lstat(rel)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() > limit {
		return nil, ErrTooLarge
	}
	f, err := s.root.OpenFile(rel, os.O_RDONLY|openFlags, 0)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	if st, err := f.Stat(); err != nil || !st.Mode().IsRegular() {
		return nil, ErrUnsafe
	}
	data, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > limit {
		return nil, ErrTooLarge
	}
	return data, nil
}

// writeFile replaces the file atomically: a crash leaves the old or the new file, never half of one. File mode 0600.
func (s *Store) writeFile(rel string, data []byte) error {
	dir := path.Dir(rel)
	if !s.isDir(dir) {
		return fmt.Errorf("save: folder %q missing", dir)
	}
	if ok, err := s.exists(rel); err != nil || (ok && s.isDir(rel)) {
		return errors.Join(ErrUnsafe, err)
	}
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return err
	}
	tmp := path.Join(dir, ".tmp-"+hex.EncodeToString(b[:]))
	f, err := s.root.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_EXCL|openFlags, 0o600)
	if err != nil {
		return err
	}
	_, werr := f.Write(data)
	if werr == nil {
		werr = f.Sync()
	}
	if cerr := f.Close(); werr == nil {
		werr = cerr
	}
	if werr == nil {
		werr = s.root.Rename(tmp, rel)
	}
	if werr != nil {
		_ = s.root.Remove(tmp)
		return werr
	}
	return s.syncDir(dir)
}

// writeFileNew creates a new file exclusively so Create operations can never overwrite an existing file.
func (s *Store) writeFileNew(rel string, data []byte) error {
	dir := path.Dir(rel)
	if !s.isDir(dir) {
		return fmt.Errorf("create: folder %q missing", dir)
	}
	if ok, err := s.exists(rel); err != nil {
		return err
	} else if ok {
		return ErrExists
	}
	f, err := s.root.OpenFile(rel, os.O_WRONLY|os.O_CREATE|os.O_EXCL|openFlags, 0o600)
	if err != nil {
		if errors.Is(err, os.ErrExist) {
			return ErrExists
		}
		return err
	}
	_, werr := f.Write(data)
	if werr == nil {
		werr = f.Sync()
	}
	if cerr := f.Close(); werr == nil {
		werr = cerr
	}
	if werr != nil {
		_ = s.root.Remove(rel)
		return werr
	}
	return s.syncDir(dir)
}

// syncDir makes a create or rename durable. Windows cannot sync a folder; there the error is ignored.
func (s *Store) syncDir(rel string) error {
	d, err := s.root.Open(rel)
	if err != nil {
		return err
	}
	defer d.Close()
	if err := d.Sync(); err != nil && runtime.GOOS != "windows" {
		return err
	}
	return nil
}

func (s *Store) mkdirAll(rel string) error {
	parts := strings.Split(rel, "/")
	for i := range parts {
		p := strings.Join(parts[:i+1], "/")
		ok, err := s.exists(p)
		if err != nil {
			return err
		}
		if ok {
			if !s.isDir(p) {
				return ErrUnsafe
			}
			continue
		}
		if err := s.root.Mkdir(p, 0o700); err != nil {
			return err
		}
		if err := s.syncDir(path.Dir(p)); err != nil {
			return err
		}
	}
	return nil
}

// rename moves a file or folder; the destination must not exist.
func (s *Store) rename(from, to string) error {
	if _, err := s.lstat(from); err != nil {
		return err
	}
	if !s.isDir(path.Dir(to)) {
		return fmt.Errorf("move: folder %q missing", path.Dir(to))
	}
	ok, err := s.exists(to)
	switch {
	case err != nil:
		return err
	case ok && s.sameEntry(from, to):
		// A case-only rename on a file system that ignores case: `to` is `from` itself. Windows and macOS
		// refuse or ignore a direct rename, so the entry takes a temporary name on the way.
		if err := s.renameViaTemp(from, to); err != nil {
			return err
		}
	case ok:
		return ErrExists
	default:
		if err := s.root.Rename(from, to); err != nil {
			return err
		}
	}
	if err := s.syncDir(path.Dir(to)); err != nil {
		return err
	}
	return s.syncDir(path.Dir(from))
}

// sameEntry says whether two names are one file or folder: true for the two spellings of a name on a file system
// that ignores case, false for two entries.
func (s *Store) sameEntry(a, b string) bool {
	ia, err := s.lstat(a)
	if err != nil {
		return false
	}
	ib, err := s.lstat(b)
	return err == nil && os.SameFile(ia, ib)
}

// renameViaTemp renames in two steps through a name nobody else uses; a failure of the second step puts the entry
// back under its old name.
func (s *Store) renameViaTemp(from, to string) error {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return err
	}
	tmp := path.Join(path.Dir(from), ".tmp-"+hex.EncodeToString(b[:]))
	if err := s.root.Rename(from, tmp); err != nil {
		return err
	}
	if err := s.root.Rename(tmp, to); err != nil {
		return errors.Join(err, s.root.Rename(tmp, from))
	}
	return nil
}

// renameIf moves from to to when from exists, making the folders of to.
func (s *Store) renameIf(from, to string) error {
	ok, err := s.exists(from)
	if err != nil || !ok {
		return err
	}
	if err := s.mkdirAll(path.Dir(to)); err != nil {
		return err
	}
	return s.rename(from, to)
}

// readDir lists a folder; the caller filters.
func (s *Store) readDir(rel string) ([]fs.DirEntry, error) {
	if _, err := s.lstat(rel); err != nil {
		return nil, err
	}
	d, err := s.root.Open(rel)
	if err != nil {
		return nil, err
	}
	defer d.Close()
	return d.ReadDir(-1)
}
