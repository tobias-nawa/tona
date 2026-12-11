// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"path"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"
)

type fakeWebDAVServer struct {
	mu       sync.Mutex
	wantAuth string
	dirs     map[string]bool
	files    map[string][]byte
}

func newFakeWebDAVServer(t *testing.T, wantAuth string) (*httptest.Server, *fakeWebDAVServer) {
	t.Helper()
	fd := &fakeWebDAVServer{
		wantAuth: wantAuth,
		dirs:     map[string]bool{"/": true, "/dav": true},
		files:    map[string][]byte{},
	}
	srv := httptest.NewServer(fd)
	t.Cleanup(srv.Close)
	return srv, fd
}

func (d *fakeWebDAVServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Header.Get("Authorization") != d.wantAuth {
		w.WriteHeader(http.StatusUnauthorized)
		return
	}
	clean := path.Clean("/" + strings.TrimPrefix(r.URL.Path, "/"))
	switch r.Method {
	case "OPTIONS":
		w.Header().Set("DAV", "1, 2")
		w.WriteHeader(http.StatusOK)
	case "MKCOL":
		d.handleMKCOL(w, clean)
	case "PROPFIND":
		d.handlePropfind(w, clean, r.Header.Get("Depth"))
	case http.MethodPut:
		d.handlePut(w, r, clean)
	case "MOVE":
		d.handleMove(w, r, clean)
	case http.MethodGet:
		d.handleGet(w, clean)
	case http.MethodDelete:
		d.mu.Lock()
		delete(d.files, clean)
		d.mu.Unlock()
		w.WriteHeader(http.StatusNoContent)
	default:
		w.WriteHeader(http.StatusMethodNotAllowed)
	}
}

func (d *fakeWebDAVServer) handleMKCOL(w http.ResponseWriter, clean string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.dirs[clean] {
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	parent := path.Dir(clean)
	if !d.dirs[parent] {
		w.WriteHeader(http.StatusConflict)
		return
	}
	d.dirs[clean] = true
	w.WriteHeader(http.StatusCreated)
}

func (d *fakeWebDAVServer) handlePut(w http.ResponseWriter, r *http.Request, clean string) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		w.WriteHeader(http.StatusBadRequest)
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if !d.dirs[path.Dir(clean)] {
		w.WriteHeader(http.StatusConflict)
		return
	}
	d.files[clean] = body
	w.WriteHeader(http.StatusCreated)
}

func (d *fakeWebDAVServer) handleMove(w http.ResponseWriter, r *http.Request, src string) {
	dstRaw := strings.TrimSpace(r.Header.Get("Destination"))
	if dstRaw == "" {
		w.WriteHeader(http.StatusBadRequest)
		return
	}
	dstPath := dstRaw
	if idx := strings.Index(dstRaw, "://"); idx >= 0 {
		rest := dstRaw[idx+3:]
		if slash := strings.IndexByte(rest, '/'); slash >= 0 {
			dstPath = rest[slash:]
		}
	}
	dst := path.Clean("/" + strings.TrimPrefix(dstPath, "/"))
	d.mu.Lock()
	defer d.mu.Unlock()
	data, ok := d.files[src]
	if !ok {
		w.WriteHeader(http.StatusNotFound)
		return
	}
	if !d.dirs[path.Dir(dst)] {
		w.WriteHeader(http.StatusConflict)
		return
	}
	_, existed := d.files[dst]
	if existed && strings.EqualFold(r.Header.Get("Overwrite"), "F") {
		w.WriteHeader(http.StatusPreconditionFailed)
		return
	}
	d.files[dst] = data
	delete(d.files, src)
	if existed {
		w.WriteHeader(http.StatusNoContent)
		return
	}
	w.WriteHeader(http.StatusCreated)
}

func (d *fakeWebDAVServer) handleGet(w http.ResponseWriter, clean string) {
	d.mu.Lock()
	data, ok := d.files[clean]
	d.mu.Unlock()
	if !ok {
		w.WriteHeader(http.StatusNotFound)
		return
	}
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(data)
}

func (d *fakeWebDAVServer) handlePropfind(w http.ResponseWriter, clean, depth string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if !d.dirs[clean] {
		w.WriteHeader(http.StatusNotFound)
		return
	}
	var b strings.Builder
	b.WriteString(`<?xml version="1.0" encoding="utf-8"?><D:multistatus xmlns:D="DAV:">`)
	fmt.Fprintf(&b, `<D:response><D:href>%s/</D:href><D:propstat><D:prop><D:resourcetype><D:collection/></D:resourcetype></D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat></D:response>`, clean)
	if depth != "0" {
		var keys []string
		for k := range d.files {
			if path.Dir(k) == clean {
				keys = append(keys, k)
			}
		}
		sort.Strings(keys)
		for _, k := range keys {
			fmt.Fprintf(&b, `<D:response><D:href>%s</D:href><D:propstat><D:prop><D:getcontentlength>%d</D:getcontentlength><D:getlastmodified>%s</D:getlastmodified><D:resourcetype/></D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat></D:response>`,
				k, len(d.files[k]), time.Date(2026, 12, 10, 2, 0, 0, 0, time.UTC).Format(http.TimeFormat))
		}
	}
	b.WriteString(`</D:multistatus>`)
	w.Header().Set("Content-Type", "application/xml; charset=utf-8")
	w.WriteHeader(http.StatusMultiStatus)
	_, _ = io.WriteString(w, b.String())
}

func TestWebDAVSecurityAndAuth(t *testing.T) {
	ctx := context.Background()
	basicAuth := "Basic " + base64.StdEncoding.EncodeToString([]byte("alice:dav-secret"))
	srv, _ := newFakeWebDAVServer(t, basicAuth)

	if _, err := NewWebDAVTarget(WebDAVConfig{
		URL: srv.URL + "/dav", Username: "alice",
	}, "dav-secret"); !errors.Is(err, ErrInsecureScheme) {
		t.Fatalf("http without opt-in err = %v; want ErrInsecureScheme", err)
	}

	target, err := NewWebDAVTarget(WebDAVConfig{
		URL: srv.URL + "/dav", Prefix: "tona/workstation",
		Username: "alice", AuthMode: WebDAVAuthBasic, AllowInsecureHTTP: true,
	}, "dav-secret")
	if err != nil || target.Test(ctx) != nil {
		t.Fatalf("WebDAV Test failed: %v", err)
	}

	badTarget, _ := NewWebDAVTarget(WebDAVConfig{
		URL: srv.URL + "/dav", Username: "alice", AllowInsecureHTTP: true,
	}, "wrong-pass")
	if err := badTarget.Test(ctx); !errors.Is(err, ErrRemoteAuth) {
		t.Fatalf("wrong password err = %v; want ErrRemoteAuth", err)
	}
	if err := target.Upload(ctx, "tona-backup-2026-12-10-020000.zip", strings.NewReader("PK\x03\x04"), 4); !errors.Is(err, ErrRemoteEncryptionRequired) {
		t.Fatalf("unencrypted zip err = %v; want ErrRemoteEncryptionRequired", err)
	}
	if err := target.Delete(ctx, "../escape.tona-backup"); !errors.Is(err, ErrInvalidRemoteFilename) {
		t.Fatalf("traversal delete err = %v; want ErrInvalidRemoteFilename", err)
	}

	bearerSrv, _ := newFakeWebDAVServer(t, "Bearer my-dav-token-42")
	bearerTarget, err := NewWebDAVTarget(WebDAVConfig{
		URL: bearerSrv.URL + "/dav", AuthMode: WebDAVAuthBearer, AllowInsecureHTTP: true,
	}, "my-dav-token-42")
	if err != nil || bearerTarget.Test(ctx) != nil {
		t.Fatalf("WebDAV bearer Test failed: %v", err)
	}
}

func TestWebDAVRoundTripPruneAndRestore(t *testing.T) {
	ctx := context.Background()
	basicAuth := "Basic " + base64.StdEncoding.EncodeToString([]byte("alice:dav-secret"))
	srv, fd := newFakeWebDAVServer(t, basicAuth)

	target, err := NewWebDAVTarget(WebDAVConfig{
		URL: srv.URL + "/dav", Prefix: "tona/workstation",
		Username: "alice", AuthMode: WebDAVAuthBasic, AllowInsecureHTTP: true,
	}, "dav-secret")
	if err != nil {
		t.Fatalf("NewWebDAVTarget: %v", err)
	}
	dataDir := seedWorkspace(t)
	pass := "webdav-backup-pass"
	res, err := Create(CreateOptions{DataDir: dataDir, OutPath: t.TempDir(), Passphrase: pass, AppVersion: "1.0.0"})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	rawEnc, err := io.ReadAll(mustOpenFile(t, res.Path))
	if err != nil {
		t.Fatal(err)
	}
	for i := 1; i <= 3; i++ {
		name := fmt.Sprintf("tona-backup-2026-12-0%d-020000.tona-backup", i)
		if err := target.Upload(ctx, name, bytes.NewReader(rawEnc), int64(len(rawEnc))); err != nil {
			t.Fatalf("WebDAV Upload #%d: %v", i, err)
		}
	}
	fd.mu.Lock()
	fd.files["/dav/tona/workstation/readme.txt"] = []byte("keep")
	fd.mu.Unlock()

	removed, err := PruneRemote(ctx, target, 2)
	if err != nil || removed != 1 {
		t.Fatalf("PruneRemote = (%d, %v); want (1, nil)", removed, err)
	}
	list, err := target.List(ctx)
	if err != nil || len(list) != 2 {
		t.Fatalf("List = %+v, err=%v; want 2", list, err)
	}
	verifyAndRestoreRemote(t, target, list[0].Filename, pass)
}

func mustOpenFile(t *testing.T, p string) io.ReadCloser {
	t.Helper()
	f, err := io.ReadCloser(nil), error(nil)
	file, openErr := openReadFile(p)
	if openErr != nil {
		t.Fatalf("open %s: %v", p, openErr)
	}
	f, err = file, openErr
	_ = err
	t.Cleanup(func() { _ = f.Close() })
	return f
}

func openReadFile(p string) (io.ReadCloser, error) {
	return openOSFile(p)
}

func TestWebDAVJoinURLEscapesOnce(t *testing.T) {
	cases := []struct {
		name     string
		baseURL  string
		prefix   string
		filename string
		wantCol  string
		wantFile string
	}{
		{
			name:     "spaces in prefix",
			baseURL:  "https://dav.example.com/dav",
			prefix:   "Tona Backups",
			filename: "tona-backup-2026-12-01-020000.tona-backup",
			wantCol:  "https://dav.example.com/dav/Tona%20Backups/",
			wantFile: "https://dav.example.com/dav/Tona%20Backups/tona-backup-2026-12-01-020000.tona-backup",
		},
		{
			name:     "utf8 umlaut prefix",
			baseURL:  "https://dav.example.com/dav",
			prefix:   "B\u00fcro/Backups",
			filename: "tona-backup-2026-12-01-020000.tona-backup",
			wantCol:  "https://dav.example.com/dav/B%C3%BCro/Backups/",
			wantFile: "https://dav.example.com/dav/B%C3%BCro/Backups/tona-backup-2026-12-01-020000.tona-backup",
		},
		{
			name:     "hash query percent in prefix",
			baseURL:  "https://dav.example.com/my%20dav",
			prefix:   "a#b/c?d/100%",
			filename: "tona-backup-2026-12-01-020000.tona-backup",
			wantCol:  "https://dav.example.com/my%20dav/a%23b/c%3Fd/100%25/",
			wantFile: "https://dav.example.com/my%20dav/a%23b/c%3Fd/100%25/tona-backup-2026-12-01-020000.tona-backup",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			target, err := NewWebDAVTarget(WebDAVConfig{
				URL:      tc.baseURL,
				Prefix:   tc.prefix,
				Username: "alice",
				AuthMode: WebDAVAuthBasic,
			}, "secret")
			if err != nil {
				t.Fatalf("NewWebDAVTarget: %v", err)
			}
			gotCol := target.collectionURL()
			if gotCol != tc.wantCol {
				t.Errorf("collectionURL() = %q, want %q", gotCol, tc.wantCol)
			}
			if strings.Contains(gotCol, "%2520") || strings.Contains(gotCol, "%25C3") {
				t.Errorf("collectionURL() double-escaped: %q", gotCol)
			}
			gotFile := target.fileURL(tc.filename)
			if gotFile != tc.wantFile {
				t.Errorf("fileURL() = %q, want %q", gotFile, tc.wantFile)
			}
		})
	}
}
