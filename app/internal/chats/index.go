// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package chats

import (
	"encoding/json"
	"os"
	"path/filepath"
)

const metasIndexFile = "metas.json"

type cachedChatMeta struct {
	Meta    Meta  `json:"meta"`
	Size    int64 `json:"size"`
	ModNano int64 `json:"mod_nano"`
}

func (s *Store) indexPath() string {
	return filepath.Join(s.dir, metasIndexFile)
}

func (s *Store) loadMetaIndex() map[string]cachedChatMeta {
	data, err := os.ReadFile(s.indexPath())
	if err != nil {
		return nil
	}
	var cached map[string]cachedChatMeta
	if json.Unmarshal(data, &cached) != nil {
		return nil
	}
	return cached
}

func (s *Store) saveMetaIndexLocked() {
	data, err := json.Marshal(s.metaCache)
	if err != nil {
		return
	}
	tmp, err := os.CreateTemp(s.dir, ".tmp-*")
	if err != nil {
		return
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return
	}
	if err := os.Rename(tmpName, s.indexPath()); err != nil {
		_ = os.Remove(tmpName)
	}
}

func (s *Store) recordMetaCacheLocked(m Meta) {
	if s.metaCache == nil {
		s.metaCache = map[string]cachedChatMeta{}
	}
	var size, modNano int64
	if info, err := os.Stat(s.path(m.ID)); err == nil {
		size = info.Size()
		modNano = info.ModTime().UnixNano()
	}
	s.metaCache[m.ID] = cachedChatMeta{Meta: m, Size: size, ModNano: modNano}
	s.saveMetaIndexLocked()
}

func (s *Store) deleteMetaCacheLocked(id string) {
	if s.metaCache == nil {
		return
	}
	delete(s.metaCache, id)
	s.saveMetaIndexLocked()
}
