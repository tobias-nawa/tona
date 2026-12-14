// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"path"
	"time"

	"github.com/tobias-nawa/tona/app/internal/parseclient"
)

type histRenderReq struct {
	page   int
	maxDim int
}

func (s *Store) renderHistoricalPDFPage(ctx context.Context, d Document, fv FileVersion, req histRenderReq, renderer parseclient.PDFRenderer) (*PreviewData, error) {
	if req.page < 1 || req.page > MaxViewerPage {
		return nil, ErrPageOutOfRange
	}
	if fv.PageCount > 0 && req.page > fv.PageCount {
		return nil, ErrPageOutOfRange
	}
	dim := PreviewMaxDim
	if req.maxDim > 0 {
		dim = normalizeRenderDim(req.maxDim)
	}
	cacheKey := fmt.Sprintf("%s_v%d", d.ID, fv.VersionNum)
	if !d.IsLocal() {
		if cached, ok := s.readThumbCache(cacheKey, req.page, dim); ok {
			return &PreviewData{Data: cached, Mime: "image/png", Page: req.page, PageCount: fv.PageCount}, nil
		}
	}
	if renderer == nil {
		return nil, ErrPreviewUnavailable
	}
	key := pdfRenderKey{docID: cacheKey, page: req.page, maxDim: dim}
	return s.renders.do(ctx, key, func(rctx context.Context) (*PreviewData, error) {
		if !d.IsLocal() {
			if cached, ok := s.readThumbCache(cacheKey, req.page, dim); ok {
				return &PreviewData{Data: cached, Mime: "image/png", Page: req.page, PageCount: fv.PageCount}, nil
			}
		}
		raw, err := s.readFileRel(fv.StoredRelPath)
		if err != nil {
			return nil, err
		}
		rendered, err := renderer.RenderPDFPage(rctx, raw, req.page, dim)
		if err != nil {
			return nil, classifyRenderError(err)
		}
		if !validRasterBytes(rendered.ImageMime, rendered.ImageData) {
			return nil, errors.New("rendered PDF page failed image validation")
		}
		if !d.IsLocal() && rendered.ImageMime == "image/png" {
			_ = s.writeThumbCache(cacheKey, req.page, dim, rendered.ImageData)
		}
		return &PreviewData{
			Data:      rendered.ImageData,
			Mime:      rendered.ImageMime,
			Page:      rendered.Page,
			PageCount: rendered.PageCount,
			Width:     rendered.Width,
			Height:    rendered.Height,
		}, nil
	})
}

// RestoreFileVersion promotes a historical version as the new latest version (v<N+1>), archiving current vN untouched.
func (s *Store) RestoreFileVersion(ctx context.Context, id string, versionNum int, parser Parser) (Document, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	d, err := s.Get(id)
	if err != nil {
		return Document{}, err
	}
	curNum := max(d.VersionCount, 1)
	if versionNum < 1 || versionNum > curNum {
		return Document{}, ErrVersionNotFound
	}
	if versionNum == curNum {
		return Document{}, errors.New("version is already the latest")
	}
	raw, fv, err := s.FileVersionBytes(id, versionNum)
	if err != nil {
		return Document{}, err
	}
	note := fmt.Sprintf("Restored from v%d", versionNum)
	return s.addFileVersionLocked(ctx, id, versionUpload{origName: fv.OrigName, data: raw, note: note}, parser)
}

// SplitFileVersion detaches one file version into its own standalone document without losing any other version.
func (s *Store) SplitFileVersion(ctx context.Context, id string, versionNum int, parser Parser) (SplitResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	d, err := s.Get(id)
	if err != nil {
		return SplitResult{}, err
	}
	curNum := max(d.VersionCount, 1)
	if curNum < 2 {
		return SplitResult{}, errors.New("cannot split a document with only one version")
	}
	if versionNum < 1 || versionNum > curNum {
		return SplitResult{}, ErrVersionNotFound
	}
	splitBytes, splitFV, err := s.FileVersionBytes(id, versionNum)
	if err != nil {
		return SplitResult{}, err
	}
	excludeDupID := ""
	if versionNum == curNum {
		excludeDupID = d.ID
	}
	standalone, err := s.ingestStandaloneLocked(ctx, standaloneIngestReq{
		origName:     splitFV.OrigName,
		data:         splitBytes,
		scope:        d.Scope,
		scopeOwner:   d.ScopeOwner,
		excludeDupID: excludeDupID,
	}, parser)
	if err != nil {
		return SplitResult{}, err
	}
	var parent Document
	if versionNum == curNum {
		parent, err = s.revertToPreviousVersion(ctx, d, curNum-1, parser)
	} else {
		parent, err = s.removeArchivedVersion(d, versionNum)
	}
	if err != nil {
		_ = s.deleteLocked(standalone.ID)
		return SplitResult{}, err
	}
	return SplitResult{Document: standalone, Parent: parent}, nil
}

func (s *Store) revertToPreviousVersion(ctx context.Context, d Document, prevNum int, parser Parser) (Document, error) {
	prevBytes, prevFV, err := s.FileVersionBytes(d.ID, prevNum)
	if err != nil {
		return Document{}, err
	}
	oldRel := d.RelPath
	newRel, err := s.replaceActiveFile(oldRel, prevFV.OrigName, prevBytes)
	if err != nil {
		return Document{}, err
	}
	updated, err := s.activateNewVersion(ctx, d, versionPayload{
		origName:     prevFV.OrigName,
		relPath:      newRel,
		data:         prevBytes,
		versionNum:   prevNum,
		note:         prevFV.Note,
		autoAttached: false,
		summary:      fmt.Sprintf("Split v%d as separate document", prevNum+1),
		txHook: func(tx *sql.Tx) error {
			_, err := tx.Exec(`DELETE FROM document_file_versions WHERE document_id = ? AND version_num = ?`, d.ID, prevNum)
			return err
		},
	}, parser)
	if err != nil {
		if newRel != "" && newRel != oldRel {
			_ = s.removeRel(newRel)
		}
		return Document{}, err
	}
	if oldRel != "" && oldRel != newRel {
		_ = s.removeRel(oldRel)
	}
	if prevFV.StoredRelPath != "" {
		_ = s.removeRel(prevFV.StoredRelPath)
	}
	return updated, nil
}

func (s *Store) removeArchivedVersion(d Document, versionNum int) (Document, error) {
	fv, err := s.loadArchivedVersion(d.ID, versionNum)
	if err != nil {
		return Document{}, err
	}
	tx, err := s.db.BeginTx(context.Background(), nil)
	if err != nil {
		return Document{}, err
	}
	defer func() { _ = tx.Rollback() }()
	if _, err := tx.Exec(`DELETE FROM document_file_versions WHERE document_id = ? AND version_num = ?`, d.ID, versionNum); err != nil {
		return Document{}, err
	}
	if _, err := tx.Exec(`UPDATE document_file_versions SET version_num = version_num - 1 WHERE document_id = ? AND version_num > ?`, d.ID, versionNum); err != nil {
		return Document{}, err
	}
	d.VersionCount = max(d.VersionCount-1, 1)
	if d.AutoAttachedVersion > versionNum {
		d.AutoAttachedVersion--
	}
	d.Version++
	d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if err := saveDocExec(tx, d); err != nil {
		return Document{}, err
	}
	if err := recordVersionExec(tx, d, "user", fmt.Sprintf("Split v%d as separate document", versionNum)); err != nil {
		return Document{}, err
	}
	if err := tx.Commit(); err != nil {
		return Document{}, err
	}
	_ = s.removeRel(fv.StoredRelPath)
	s.PurgeThumbCache(d.ID)
	s.gen.Add(1)
	return d, nil
}

// ResolveVersionCandidate handles user review of an uncertain "Possible new version" flag (attach or keep_separate).
func (s *Store) ResolveVersionCandidate(ctx context.Context, id, action string, parser Parser) (Document, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	d, err := s.Get(id)
	if err != nil {
		return Document{}, err
	}
	if d.VersionOf == "" {
		return Document{}, errors.New("document is not flagged as a possible new version")
	}
	switch action {
	case VersionResolveAttach:
		if d.IsLocal() {
			return Document{}, errors.New("cannot attach a local-only document as a version")
		}
		targetDoc, err := s.Get(d.VersionOf)
		if err != nil {
			return Document{}, err
		}
		if targetDoc.IsLocal() {
			return Document{}, errors.New("cannot attach a version to a local-only document")
		}
		raw, _, err := s.FileBytes(d.ID)
		if err != nil {
			return Document{}, err
		}
		target, err := s.addFileVersionLocked(ctx, d.VersionOf, versionUpload{origName: d.OrigName, data: raw, note: "Attached from " + d.OrigName}, parser)
		if err != nil {
			return Document{}, err
		}
		if err := s.deleteLocked(d.ID); err != nil {
			return Document{}, err
		}
		return target, nil
	case VersionResolveKeepSeparate:
		return s.clearVersionCandidateFlag(d)
	default:
		return Document{}, fmt.Errorf("unknown version action %q (use attach or keep_separate)", action)
	}
}

func (s *Store) clearVersionCandidateFlag(d Document) (Document, error) {
	d.VersionOf, d.VersionOfTitle, d.VersionOfNext = "", "", 0
	d.VersionScore, d.VersionReason = 0, ""
	d.Uncertain = removeItem(d.Uncertain, "possible_version")
	if d.State == StateNeedsYou && s.shouldAutoFile(d) {
		if err := s.relocateToFolder(&d); err != nil {
			return Document{}, err
		}
	}
	d.Version++
	d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if err := s.saveDoc(d); err != nil {
		return Document{}, err
	}
	if err := s.recordVersion(d, "user", "Kept as separate document"); err != nil {
		return Document{}, err
	}
	s.gen.Add(1)
	return d, nil
}

func (s *Store) purgeVersionArchive(docID string) {
	if !isSafeCacheID(docID) {
		return
	}
	_ = s.removeAllRel(path.Join(".tona", "versions", docID))
}

func (s *Store) populateVersionOfMeta(d *Document) {
	if d.VersionOf == "" {
		return
	}
	var title, orig string
	var vc int
	err := s.db.QueryRow(`SELECT title, orig_name, version_count FROM documents WHERE id = ? AND scope != 'local'`, d.VersionOf).Scan(&title, &orig, &vc)
	if err != nil {
		return
	}
	d.VersionOfTitle = firstNonEmpty(title, orig)
	d.VersionOfNext = max(vc, 1) + 1
}

func populateVersionOfMetaList(all []Document) {
	byID := make(map[string]Document, len(all))
	for _, d := range all {
		byID[d.ID] = d
	}
	for i := range all {
		if all[i].VersionOf == "" {
			continue
		}
		if target, ok := byID[all[i].VersionOf]; ok && !target.IsLocal() {
			all[i].VersionOfTitle = firstNonEmpty(target.Title, target.OrigName)
			all[i].VersionOfNext = max(target.VersionCount, 1) + 1
		}
	}
}
