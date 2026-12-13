// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"bytes"
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

type fakeS3Server struct {
	mu           sync.Mutex
	accessKey    string
	secretKey    string
	region       string
	bucket       string
	maxKeys      int
	objects      map[string][]byte
	uploads      map[string]map[int][]byte
	aborted      []string
	completeHook func(w http.ResponseWriter, key, uploadID string) bool
	uploadSeq    int
	verifySigV4  bool
}

func newFakeS3Server(t *testing.T, accessKey, secretKey, region, bucket string) (*httptest.Server, *fakeS3Server) {
	t.Helper()
	fs := &fakeS3Server{
		accessKey:   accessKey,
		secretKey:   secretKey,
		region:      region,
		bucket:      bucket,
		maxKeys:     2,
		objects:     map[string][]byte{},
		uploads:     map[string]map[int][]byte{},
		verifySigV4: true,
	}
	srv := httptest.NewServer(fs)
	t.Cleanup(srv.Close)
	return srv, fs
}

func (f *fakeS3Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		w.WriteHeader(http.StatusBadRequest)
		return
	}
	if f.verifySigV4 && !f.checkSigV4(r, body) {
		w.WriteHeader(http.StatusForbidden)
		return
	}
	trimmed := strings.TrimPrefix(r.URL.Path, "/")
	parts := strings.SplitN(trimmed, "/", 2)
	if len(parts) == 0 || parts[0] != f.bucket {
		w.WriteHeader(http.StatusNotFound)
		return
	}
	key := ""
	if len(parts) == 2 {
		key = parts[1]
	}
	f.dispatch(w, r, key, body)
}

func (f *fakeS3Server) checkSigV4(r *http.Request, body []byte) bool {
	auth := r.Header.Get("Authorization")
	if !strings.HasPrefix(auth, sigV4Algorithm+" ") {
		return false
	}
	amzDate := r.Header.Get("X-Amz-Date")
	payloadHash := r.Header.Get("X-Amz-Content-Sha256")
	if len(amzDate) < 8 || payloadHash != sha256Hex(body) {
		return false
	}
	ts, err := time.Parse("20060102T150405Z", amzDate)
	if err != nil {
		return false
	}
	probe := r.Clone(r.Context())
	probe.Header = r.Header.Clone()
	probe.Header.Del("Authorization")
	probe.Host = r.Host
	signS3Request(probe, f.accessKey, f.secretKey, f.region, payloadHash, ts)
	return hmac.Equal([]byte(auth), []byte(probe.Header.Get("Authorization")))
}

func (f *fakeS3Server) dispatch(w http.ResponseWriter, r *http.Request, key string, body []byte) {
	q := r.URL.Query()
	if f.dispatchMultipart(w, r, key, q, body) {
		return
	}
	if key == "" {
		f.dispatchBucket(w, r, q)
		return
	}
	f.dispatchObject(w, r, key, body)
}

func (f *fakeS3Server) dispatchMultipart(w http.ResponseWriter, r *http.Request, key string, q map[string][]string, body []byte) bool {
	if r.Method == http.MethodPost && len(q["uploads"]) > 0 {
		f.handleInitMultipart(w)
		return true
	}
	if len(q["uploadId"]) == 0 || q["uploadId"][0] == "" {
		return false
	}
	switch r.Method {
	case http.MethodPut:
		f.handleUploadPart(w, q, body)
	case http.MethodPost:
		f.handleCompleteMultipart(w, key, q, body)
	case http.MethodDelete:
		f.handleAbortMultipart(w, q)
	default:
		w.WriteHeader(http.StatusMethodNotAllowed)
	}
	return true
}

func (f *fakeS3Server) dispatchBucket(w http.ResponseWriter, r *http.Request, q map[string][]string) {
	if r.Method == http.MethodHead {
		w.WriteHeader(http.StatusOK)
		return
	}
	if r.Method == http.MethodGet && len(q["list-type"]) > 0 && q["list-type"][0] == "2" {
		f.handleListV2(w, q)
		return
	}
	w.WriteHeader(http.StatusMethodNotAllowed)
}

func (f *fakeS3Server) dispatchObject(w http.ResponseWriter, r *http.Request, key string, body []byte) {
	switch r.Method {
	case http.MethodPut:
		f.mu.Lock()
		f.objects[key] = append([]byte(nil), body...)
		f.mu.Unlock()
		w.WriteHeader(http.StatusOK)
	case http.MethodGet:
		f.mu.Lock()
		data, ok := f.objects[key]
		f.mu.Unlock()
		if !ok {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Length", strconv.Itoa(len(data)))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(data)
	case http.MethodDelete:
		f.mu.Lock()
		delete(f.objects, key)
		f.mu.Unlock()
		w.WriteHeader(http.StatusNoContent)
	default:
		w.WriteHeader(http.StatusMethodNotAllowed)
	}
}

func (f *fakeS3Server) handleInitMultipart(w http.ResponseWriter) {
	f.mu.Lock()
	f.uploadSeq++
	id := fmt.Sprintf("up-%d", f.uploadSeq)
	f.uploads[id] = map[int][]byte{}
	f.mu.Unlock()
	w.Header().Set("Content-Type", "application/xml")
	_, _ = fmt.Fprintf(w, `<InitiateMultipartUploadResult><UploadId>%s</UploadId></InitiateMultipartUploadResult>`, id)
}

func (f *fakeS3Server) handleUploadPart(w http.ResponseWriter, q map[string][]string, body []byte) {
	id := q["uploadId"][0]
	partNum, _ := strconv.Atoi(q["partNumber"][0])
	f.mu.Lock()
	parts, ok := f.uploads[id]
	if ok {
		parts[partNum] = append([]byte(nil), body...)
	}
	f.mu.Unlock()
	if !ok {
		w.WriteHeader(http.StatusNotFound)
		return
	}
	sum := sha256.Sum256(body)
	w.Header().Set("ETag", `"`+hex.EncodeToString(sum[:8])+`"`)
	w.WriteHeader(http.StatusOK)
}

func (f *fakeS3Server) handleCompleteMultipart(w http.ResponseWriter, key string, q map[string][]string, body []byte) {
	id := q["uploadId"][0]
	var req s3CompleteMultipart
	if err := xml.Unmarshal(body, &req); err != nil {
		w.WriteHeader(http.StatusBadRequest)
		return
	}
	f.mu.Lock()
	hook := f.completeHook
	f.mu.Unlock()
	if hook != nil && hook(w, key, id) {
		return
	}
	f.mu.Lock()
	parts, ok := f.uploads[id]
	if !ok {
		f.mu.Unlock()
		w.WriteHeader(http.StatusNotFound)
		return
	}
	var assembled bytes.Buffer
	for _, p := range req.Parts {
		assembled.Write(parts[p.PartNumber])
	}
	raw := assembled.Bytes()
	f.objects[key] = raw
	delete(f.uploads, id)
	f.mu.Unlock()
	sum := sha256.Sum256(raw)
	w.Header().Set("Content-Type", "application/xml")
	w.WriteHeader(http.StatusOK)
	_, _ = fmt.Fprintf(w, `<CompleteMultipartUploadResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><Location>/%s/%s</Location><Bucket>%s</Bucket><Key>%s</Key><ETag>"%s"</ETag></CompleteMultipartUploadResult>`,
		f.bucket, key, f.bucket, key, hex.EncodeToString(sum[:8]))
}

func (f *fakeS3Server) handleAbortMultipart(w http.ResponseWriter, q map[string][]string) {
	id := q["uploadId"][0]
	f.mu.Lock()
	delete(f.uploads, id)
	f.aborted = append(f.aborted, id)
	f.mu.Unlock()
	w.WriteHeader(http.StatusNoContent)
}

func (f *fakeS3Server) handleListV2(w http.ResponseWriter, q map[string][]string) {
	prefix := ""
	if v := q["prefix"]; len(v) > 0 {
		prefix = v[0]
	}
	startIdx := 0
	if v := q["continuation-token"]; len(v) > 0 && v[0] != "" {
		startIdx, _ = strconv.Atoi(v[0])
	}
	f.mu.Lock()
	var keys []string
	for k := range f.objects {
		if strings.HasPrefix(k, prefix) {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	var res s3ListResult
	end := startIdx + f.maxKeys
	if end > len(keys) {
		end = len(keys)
	}
	for _, k := range keys[startIdx:end] {
		res.Contents = append(res.Contents, s3Object{
			Key:          k,
			Size:         int64(len(f.objects[k])),
			LastModified: "2026-12-10T02:00:00Z",
		})
	}
	if end < len(keys) {
		res.IsTruncated = true
		res.NextContinuationToken = strconv.Itoa(end)
	}
	f.mu.Unlock()
	raw, _ := xml.Marshal(res)
	w.Header().Set("Content-Type", "application/xml")
	_, _ = w.Write(raw)
}

func TestS3SecurityAndAuth(t *testing.T) {
	srv, _ := newFakeS3Server(t, "test-access-key", "test-secret-key", "eu-central-1", "tona-bkp")
	ctx := context.Background()

	if _, err := NewS3Target(S3Config{
		Endpoint: srv.URL, Bucket: "tona-bkp", Region: "eu-central-1", AccessKey: "test-access-key",
	}, "test-secret-key"); !errors.Is(err, ErrInsecureScheme) {
		t.Fatalf("http without opt-in err = %v; want ErrInsecureScheme", err)
	}

	target, err := NewS3Target(S3Config{
		Endpoint: srv.URL, Bucket: "tona-bkp", Region: "eu-central-1",
		Prefix: "workstation/daily", AccessKey: "test-access-key", AllowInsecureHTTP: true,
	}, "test-secret-key")
	if err != nil || target.Test(ctx) != nil {
		t.Fatalf("S3 Test failed: %v", err)
	}

	badTarget, _ := NewS3Target(S3Config{
		Endpoint: srv.URL, Bucket: "tona-bkp", Region: "eu-central-1",
		AccessKey: "test-access-key", AllowInsecureHTTP: true,
	}, "WRONG_SECRET")
	if err := badTarget.Test(ctx); !errors.Is(err, ErrRemoteAuth) {
		t.Fatalf("wrong secret err = %v; want ErrRemoteAuth", err)
	}
	if err := target.Upload(ctx, "tona-backup-2026-12-10-020000.zip", strings.NewReader("PK\x03\x04"), 4); !errors.Is(err, ErrRemoteEncryptionRequired) {
		t.Fatalf("unencrypted .zip err = %v; want ErrRemoteEncryptionRequired", err)
	}
	if err := target.Upload(ctx, "tona-backup-2026-12-10-020000.tona-backup", strings.NewReader("PK\x03\x04fake"), 8); !errors.Is(err, ErrRemoteEncryptionRequired) {
		t.Fatalf("fake header err = %v; want ErrRemoteEncryptionRequired", err)
	}
	if _, err := target.Download(ctx, "../escape.tona-backup", io.Discard, 1024); !errors.Is(err, ErrInvalidRemoteFilename) {
		t.Fatalf("traversal download err = %v; want ErrInvalidRemoteFilename", err)
	}
}

func TestS3SchedulerPruneAndRestore(t *testing.T) {
	srv, fs := newFakeS3Server(t, "test-access-key", "test-secret-key", "eu-central-1", "tona-bkp")
	ctx := context.Background()
	target, err := NewS3Target(S3Config{
		Endpoint: srv.URL, Bucket: "tona-bkp", Region: "eu-central-1",
		Prefix: "workstation/daily", AccessKey: "test-access-key", AllowInsecureHTTP: true,
	}, "test-secret-key")
	if err != nil {
		t.Fatalf("NewS3Target: %v", err)
	}

	dataDir := seedWorkspace(t)
	fs.mu.Lock()
	fs.objects["workstation/daily/keep-other.txt"] = []byte("unrelated")
	fs.mu.Unlock()

	sched := NewScheduler(dataDir, "1.0.0", nil)
	pass := "remote-s3-passphrase-2026"
	if err := sched.Store().SetPassphrase(pass); err != nil {
		t.Fatal(err)
	}
	if err := sched.Store().SaveSecrets(RemoteSecrets{S3SecretKey: "test-secret-key"}); err != nil {
		t.Fatal(err)
	}
	assertMode0600(t, filepath.Join(dataDir, RemoteSecretsFilename))
	cfg := Config{
		Enabled: true, Schedule: ScheduleDaily, Hour: 2, TargetType: TargetS3,
		S3: S3Config{
			Endpoint: srv.URL, Bucket: "tona-bkp", Region: "eu-central-1",
			Prefix: "workstation/daily", AccessKey: "test-access-key", AllowInsecureHTTP: true,
		},
		KeepCount: 2, EncryptEnabled: true,
	}
	if err := sched.Store().Save(cfg); err != nil {
		t.Fatal(err)
	}
	lastName := runScheduledTimes(t, sched, 3)

	listed, err := target.List(ctx)
	if err != nil || len(listed) != 2 || listed[0].Filename != lastName {
		t.Fatalf("listed after prune = %+v, err=%v; want 2 ending with %q", listed, err, lastName)
	}
	fs.mu.Lock()
	_, keptOther := fs.objects["workstation/daily/keep-other.txt"]
	fs.mu.Unlock()
	if !keptOther {
		t.Fatalf("PruneRemote deleted unrelated remote object")
	}
	verifyAndRestoreRemote(t, target, lastName, pass)
}

func TestS3MultipartUpload(t *testing.T) {
	srv, _ := newFakeS3Server(t, "test-access-key", "test-secret-key", "eu-central-1", "tona-bkp")
	ctx := context.Background()
	target, err := NewS3Target(S3Config{
		Endpoint: srv.URL, Bucket: "tona-bkp", Region: "eu-central-1",
		Prefix: "workstation/mp", AccessKey: "test-access-key", AllowInsecureHTTP: true,
	}, "test-secret-key")
	if err != nil {
		t.Fatalf("NewS3Target: %v", err)
	}
	target.multipartThreshold = 16 << 10
	target.multipartPartSize = 16 << 10
	bigPlain := bytes.Repeat([]byte("multipart-s3-backup-block-"), 2000)
	bigEnc, err := EncryptEnvelope(bigPlain, "mp-pass-2026")
	if err != nil {
		t.Fatalf("EncryptEnvelope: %v", err)
	}
	mpName := "tona-backup-2026-12-20-120000.tona-backup"
	if err := target.Upload(ctx, mpName, bytes.NewReader(bigEnc), int64(len(bigEnc))); err != nil {
		t.Fatalf("S3 multipart Upload: %v", err)
	}
	var got bytes.Buffer
	if _, err := target.Download(ctx, mpName, &got, MaxEncryptedBytes); err != nil {
		t.Fatalf("S3 multipart Download: %v", err)
	}
	if !bytes.Equal(got.Bytes(), bigEnc) {
		t.Fatalf("multipart downloaded bytes mismatch: got %d, want %d", got.Len(), len(bigEnc))
	}
}

func assertMode0600(t *testing.T, p string) {
	t.Helper()
	if runtime.GOOS == "windows" {
		return
	}
	fi, err := os.Stat(p)
	if err != nil || fi.Mode().Perm() != 0o600 {
		t.Fatalf("file %s mode = %v, err=%v; want 0600", p, fi.Mode().Perm(), err)
	}
}

func runScheduledTimes(t *testing.T, sched *Scheduler, count int) string {
	t.Helper()
	var lastName string
	for i := 1; i <= count; i++ {
		ts := time.Date(2026, 12, i, 2, 0, 0, 0, time.UTC)
		sched.SetNow(func() time.Time { return ts })
		res, err := sched.RunNow(context.Background(), "")
		if err != nil {
			t.Fatalf("RunNow #%d: %v", i, err)
		}
		lastName = res.Filename
	}
	return lastName
}

func verifyAndRestoreRemote(t *testing.T, target RemoteTarget, filename, pass string) {
	t.Helper()
	dlPath, cleanup, err := DownloadRemoteToTemp(context.Background(), target, filename)
	if err != nil {
		t.Fatalf("DownloadRemoteToTemp: %v", err)
	}
	defer cleanup()
	ver, err := Verify(dlPath, pass)
	if err != nil || !ver.Valid || !ver.Encrypted || !ver.DBChecksOK {
		t.Fatalf("Verify remote archive = %+v, err=%v", ver, err)
	}
	restoreDir := filepath.Join(t.TempDir(), "restored")
	if _, err := Restore(dlPath, restoreDir, pass); err != nil {
		t.Fatalf("Restore remote archive: %v", err)
	}
	if _, err := os.Stat(filepath.Join(restoreDir, RemoteSecretsFilename)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("backup-remote-secrets.json must never be archived or restored")
	}
}

func TestRemoteHTTPRedirectStripsAuthAcrossHosts(t *testing.T) {
	var leakedAuth string
	dst := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		leakedAuth = r.Header.Get("Authorization")
		w.WriteHeader(http.StatusOK)
	}))
	defer dst.Close()

	src := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, dst.URL+"/target", http.StatusFound)
	}))
	defer src.Close()

	client := NewRemoteHTTPClient(10 * time.Second)
	req, _ := http.NewRequest(http.MethodGet, src.URL+"/start", nil)
	req.Header.Set("Authorization", "Bearer top-secret-token")
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("redirect request: %v", err)
	}
	_ = resp.Body.Close()
	if leakedAuth != "" {
		t.Fatalf("Authorization leaked across host redirect: %q", leakedAuth)
	}
}
