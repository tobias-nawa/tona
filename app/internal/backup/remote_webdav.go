// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"context"
	"encoding/xml"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"path"
	"strconv"
	"strings"
	"time"
)

const (
	webdavPropfindBody = `<?xml version="1.0" encoding="utf-8"?><d:propfind xmlns:d="DAV:"><d:prop><d:getcontentlength/><d:getlastmodified/><d:resourcetype/></d:prop></d:propfind>`
	maxWebDAVXMLBytes  = 16 << 20
)

// WebDAVTarget implements RemoteTarget over RFC 4918 WebDAV using pure Go stdlib net/http.
type WebDAVTarget struct {
	baseURL  *url.URL
	prefix   string
	username string
	password string
	authMode string
	client   *http.Client
}

// ValidateWebDAVConfig checks non-secret WebDAV configuration fields.
func ValidateWebDAVConfig(cfg WebDAVConfig) error {
	if _, err := ValidateRemoteURL(cfg.URL, cfg.AllowInsecureHTTP); err != nil {
		return err
	}
	if _, err := NormalizeRemotePrefix(cfg.Prefix); err != nil {
		return err
	}
	mode := normalizeWebDAVAuthMode(cfg.AuthMode)
	switch mode {
	case WebDAVAuthBasic, WebDAVAuthBearer:
	default:
		return fmt.Errorf("%w: WebDAV auth_mode must be basic or bearer", ErrInvalidConfig)
	}
	if mode == WebDAVAuthBasic && strings.TrimSpace(cfg.Username) == "" {
		return fmt.Errorf("%w: WebDAV username is required for basic auth", ErrInvalidConfig)
	}
	return nil
}

func normalizeWebDAVAuthMode(mode string) string {
	m := strings.ToLower(strings.TrimSpace(mode))
	if m == "" {
		return WebDAVAuthBasic
	}
	return m
}

// NewWebDAVTarget validates cfg and creates a WebDAVTarget with Basic or Bearer auth.
func NewWebDAVTarget(cfg WebDAVConfig, secret string) (*WebDAVTarget, error) {
	if err := ValidateWebDAVConfig(cfg); err != nil {
		return nil, err
	}
	if strings.TrimSpace(secret) == "" {
		return nil, fmt.Errorf("%w: WebDAV password or bearer token is required", ErrInvalidConfig)
	}
	u, err := ValidateRemoteURL(cfg.URL, cfg.AllowInsecureHTTP)
	if err != nil {
		return nil, err
	}
	prefix, err := NormalizeRemotePrefix(cfg.Prefix)
	if err != nil {
		return nil, err
	}
	return &WebDAVTarget{
		baseURL:  u,
		prefix:   prefix,
		username: strings.TrimSpace(cfg.Username),
		password: secret,
		authMode: normalizeWebDAVAuthMode(cfg.AuthMode),
		client:   NewRemoteHTTPClient(0),
	}, nil
}

func (t *WebDAVTarget) joinURL(relPath string, trailingSlash bool) string {
	u := *t.baseURL
	base := strings.TrimRight(u.Path, "/")
	if relPath != "" {
		segs := strings.Split(strings.Trim(relPath, "/"), "/")
		encoded := make([]string, 0, len(segs))
		for _, seg := range segs {
			encoded = append(encoded, url.PathEscape(seg))
		}
		u.Path = base + "/" + strings.Join(encoded, "/")
	} else if base == "" {
		u.Path = "/"
	} else {
		u.Path = base
	}
	if trailingSlash && !strings.HasSuffix(u.Path, "/") {
		u.Path += "/"
	}
	return u.String()
}

func (t *WebDAVTarget) collectionURL() string {
	return t.joinURL(t.prefix, true)
}

func (t *WebDAVTarget) fileURL(filename string) string {
	if t.prefix == "" {
		return t.joinURL(filename, false)
	}
	return t.joinURL(t.prefix+"/"+filename, false)
}

func (t *WebDAVTarget) newRequest(ctx context.Context, method, targetURL string, body io.Reader) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, method, targetURL, body)
	if err != nil {
		return nil, err
	}
	if t.authMode == WebDAVAuthBearer {
		req.Header.Set("Authorization", "Bearer "+t.password)
	} else {
		req.SetBasicAuth(t.username, t.password)
	}
	return req, nil
}

// Test checks endpoint reachability, WebDAV support, and credentials via OPTIONS and PROPFIND.
func (t *WebDAVTarget) Test(ctx context.Context) error {
	baseTarget := t.joinURL("", true)
	req, err := t.newRequest(ctx, "PROPFIND", baseTarget, strings.NewReader(webdavPropfindBody))
	if err != nil {
		return err
	}
	req.Header.Set("Depth", "0")
	req.Header.Set("Content-Type", "application/xml; charset=utf-8")
	resp, err := t.client.Do(req)
	if err != nil {
		return fmt.Errorf("connect to WebDAV server: %w", err)
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	if resp.StatusCode == http.StatusMultiStatus || (resp.StatusCode >= 200 && resp.StatusCode < 300) {
		return nil
	}
	return mapWebDAVStatus(resp.StatusCode, "PROPFIND")
}

func (t *WebDAVTarget) ensurePrefixDirs(ctx context.Context) error {
	if t.prefix == "" {
		return nil
	}
	parts := strings.Split(t.prefix, "/")
	cur := ""
	for _, p := range parts {
		if cur == "" {
			cur = p
		} else {
			cur += "/" + p
		}
		req, err := t.newRequest(ctx, "MKCOL", t.joinURL(cur, true), nil)
		if err != nil {
			return err
		}
		resp, err := t.client.Do(req)
		if err != nil {
			return fmt.Errorf("WebDAV MKCOL %q: %w", cur, err)
		}
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		_ = resp.Body.Close()
		switch resp.StatusCode {
		case http.StatusCreated, http.StatusOK, http.StatusNoContent,
			http.StatusMethodNotAllowed, http.StatusMovedPermanently, http.StatusFound:
			continue
		default:
			return mapWebDAVStatus(resp.StatusCode, "MKCOL")
		}
	}
	return nil
}

// Upload streams an encrypted .tona-backup archive to a temporary WebDAV path and atomically finalizes it via MOVE.
func (t *WebDAVTarget) Upload(ctx context.Context, filename string, r io.Reader, size int64) error {
	if err := ValidateEncryptedRemoteFilename(filename); err != nil {
		return err
	}
	checked, err := verifyEncryptedStream(r)
	if err != nil {
		return err
	}
	if err := t.ensurePrefixDirs(ctx); err != nil {
		return err
	}
	tmpName := filename + ".tmp-" + randomHex8()
	tmpURL := t.fileURL(tmpName)
	req, err := t.newRequest(ctx, http.MethodPut, tmpURL, checked)
	if err != nil {
		return err
	}
	if size >= 0 {
		req.ContentLength = size
	}
	req.Header.Set("Content-Type", "application/octet-stream")
	resp, err := t.client.Do(req)
	if err != nil {
		t.cleanupTempFile(ctx, tmpURL)
		return fmt.Errorf("WebDAV PUT: %w", err)
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	_ = resp.Body.Close()
	if err := mapWebDAVStatus(resp.StatusCode, "PUT"); err != nil {
		t.cleanupTempFile(ctx, tmpURL)
		return err
	}
	moveReq, err := t.newRequest(ctx, "MOVE", tmpURL, nil)
	if err != nil {
		t.cleanupTempFile(ctx, tmpURL)
		return err
	}
	moveReq.Header.Set("Destination", t.fileURL(filename))
	moveReq.Header.Set("Overwrite", "T")
	moveResp, err := t.client.Do(moveReq)
	if err != nil {
		t.cleanupTempFile(ctx, tmpURL)
		return fmt.Errorf("WebDAV MOVE: %w", err)
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(moveResp.Body, 4096))
	_ = moveResp.Body.Close()
	if err := mapWebDAVStatus(moveResp.StatusCode, "MOVE"); err != nil {
		t.cleanupTempFile(ctx, tmpURL)
		return err
	}
	return nil
}

func (t *WebDAVTarget) cleanupTempFile(ctx context.Context, tmpURL string) {
	delCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), remoteAbortTimeout)
	defer cancel()
	req, err := t.newRequest(delCtx, http.MethodDelete, tmpURL, nil)
	if err != nil {
		return
	}
	resp, err := t.client.Do(req)
	if err == nil && resp != nil {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 1024))
		_ = resp.Body.Close()
	}
}

type davMultistatus struct {
	Responses []davResponse `xml:"response"`
}

type davResponse struct {
	Href      string        `xml:"href"`
	Propstats []davPropstat `xml:"propstat"`
}

type davPropstat struct {
	Status string  `xml:"status"`
	Prop   davProp `xml:"prop"`
}

type davProp struct {
	ContentLength string          `xml:"getcontentlength"`
	LastModified  string          `xml:"getlastmodified"`
	ResourceType  davResourceType `xml:"resourcetype"`
}

type davResourceType struct {
	Collection *struct{} `xml:"collection"`
}

// List returns all Tona backup archives in the configured WebDAV collection, sorted newest-first.
func (t *WebDAVTarget) List(ctx context.Context) ([]ArchiveInfo, error) {
	req, err := t.newRequest(ctx, "PROPFIND", t.collectionURL(), strings.NewReader(webdavPropfindBody))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Depth", "1")
	req.Header.Set("Content-Type", "application/xml; charset=utf-8")
	resp, err := t.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("WebDAV PROPFIND: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNotFound {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		return nil, nil
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxWebDAVXMLBytes))
	if err != nil {
		return nil, fmt.Errorf("read WebDAV listing: %w", err)
	}
	if resp.StatusCode != http.StatusMultiStatus && (resp.StatusCode < 200 || resp.StatusCode >= 300) {
		return nil, mapWebDAVStatus(resp.StatusCode, "PROPFIND")
	}
	return parseWebDAVListing(raw)
}

func parseWebDAVListing(raw []byte) ([]ArchiveInfo, error) {
	var ms davMultistatus
	if err := xml.Unmarshal(raw, &ms); err != nil {
		return nil, fmt.Errorf("parse WebDAV XML: %w", err)
	}
	var out []ArchiveInfo
	for _, r := range ms.Responses {
		item, ok := extractWebDAVArchive(r)
		if ok {
			out = append(out, item)
		}
	}
	sortArchivesNewestFirst(out)
	return out, nil
}

func extractWebDAVArchive(r davResponse) (ArchiveInfo, bool) {
	prop, ok := okDAVProp(r.Propstats)
	if !ok || prop.ResourceType.Collection != nil {
		return ArchiveInfo{}, false
	}
	href := strings.TrimSpace(r.Href)
	if u, err := url.Parse(href); err == nil && u.Path != "" {
		href = u.Path
	}
	if strings.HasSuffix(href, "/") {
		return ArchiveInfo{}, false
	}
	unescaped, err := url.PathUnescape(href)
	if err == nil {
		href = unescaped
	}
	name := path.Base(href)
	if !ArchiveNamePattern.MatchString(name) {
		return ArchiveInfo{}, false
	}
	size, _ := strconv.ParseInt(strings.TrimSpace(prop.ContentLength), 10, 64)
	return ArchiveInfo{
		Filename:   name,
		Size:       size,
		ModifiedAt: normalizeDAVTime(prop.LastModified),
		Encrypted:  strings.HasSuffix(name, ".tona-backup"),
	}, true
}

func okDAVProp(stats []davPropstat) (davProp, bool) {
	for _, ps := range stats {
		if ps.Status == "" || strings.Contains(ps.Status, " 200 ") {
			return ps.Prop, true
		}
	}
	return davProp{}, false
}

func normalizeDAVTime(raw string) string {
	trimmed := strings.TrimSpace(raw)
	for _, layout := range []string{http.TimeFormat, time.RFC1123Z, time.RFC3339} {
		if ts, err := time.Parse(layout, trimmed); err == nil {
			return ts.UTC().Format(time.RFC3339)
		}
	}
	return trimmed
}

// Download fetches filename from WebDAV into w, enforcing maxBytes.
func (t *WebDAVTarget) Download(ctx context.Context, filename string, w io.Writer, maxBytes int64) (int64, error) {
	if err := ValidateRemoteFilename(filename); err != nil {
		return 0, err
	}
	req, err := t.newRequest(ctx, http.MethodGet, t.fileURL(filename), nil)
	if err != nil {
		return 0, err
	}
	resp, err := t.client.Do(req)
	if err != nil {
		return 0, fmt.Errorf("WebDAV GET: %w", err)
	}
	defer resp.Body.Close()
	if err := mapWebDAVStatus(resp.StatusCode, "GET"); err != nil {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		return 0, err
	}
	if maxBytes > 0 && resp.ContentLength > maxBytes {
		return 0, fmt.Errorf("%w: remote backup exceeds maximum size", ErrZipBomb)
	}
	return copyBounded(w, resp.Body, maxBytes)
}

// Delete removes filename from WebDAV after strict ArchiveNamePattern validation.
func (t *WebDAVTarget) Delete(ctx context.Context, filename string) error {
	if err := ValidateRemoteFilename(filename); err != nil {
		return err
	}
	req, err := t.newRequest(ctx, http.MethodDelete, t.fileURL(filename), nil)
	if err != nil {
		return err
	}
	resp, err := t.client.Do(req)
	if err != nil {
		return fmt.Errorf("WebDAV DELETE: %w", err)
	}
	defer resp.Body.Close()
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	if resp.StatusCode == http.StatusNotFound {
		return nil
	}
	return mapWebDAVStatus(resp.StatusCode, "DELETE")
}

func mapWebDAVStatus(code int, op string) error {
	if code >= 200 && code < 300 {
		return nil
	}
	if code == http.StatusUnauthorized || code == http.StatusForbidden {
		return fmt.Errorf("%w (WebDAV %s returned HTTP %d)", ErrRemoteAuth, op, code)
	}
	if code == http.StatusNotFound {
		return fmt.Errorf("%w (WebDAV %s returned HTTP 404)", ErrRemoteNotFound, op)
	}
	return fmt.Errorf("WebDAV %s failed with HTTP %d", op, code)
}
