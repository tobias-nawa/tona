// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

//go:build integration

package backup

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"
)

func envOrSkip(t *testing.T, key string) string {
	t.Helper()
	v := os.Getenv(key)
	if v == "" {
		t.Skipf("set %s (or run scripts/test-backup-containers.sh) to execute container integration tests", key)
	}
	return v
}

func runRemoteContainerRoundTrip(t *testing.T, target RemoteTarget, label string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	if err := target.Test(ctx); err != nil {
		t.Fatalf("%s Test: %v", label, err)
	}
	if err := target.Upload(ctx, "tona-backup-2026-12-10-020000.zip", bytes.NewReader([]byte("PK\x03\x04")), 4); !errors.Is(err, ErrRemoteEncryptionRequired) {
		t.Fatalf("%s unencrypted upload err = %v; want ErrRemoteEncryptionRequired", label, err)
	}

	pass := "container-integration-passphrase-2026"
	rawEnc := createEncryptedTestBytes(t, pass)
	names := []string{
		"tona-backup-2026-12-01-020000.tona-backup",
		"tona-backup-2026-12-02-020000.tona-backup",
		"tona-backup-2026-12-03-020000.tona-backup",
	}
	for _, name := range names {
		if err := target.Upload(ctx, name, bytes.NewReader(rawEnc), int64(len(rawEnc))); err != nil {
			t.Fatalf("%s Upload %s: %v", label, name, err)
		}
	}

	removed, err := PruneRemote(ctx, target, 2)
	if err != nil || removed != 1 {
		t.Fatalf("%s PruneRemote = (%d, %v); want (1, nil)", label, removed, err)
	}
	listed, err := target.List(ctx)
	if err != nil || len(listed) != 2 || listed[0].Filename != names[2] || listed[1].Filename != names[1] {
		t.Fatalf("%s List = %+v, err=%v", label, listed, err)
	}
	verifyContainerDownloadAndRestore(t, ctx, target, listed[0].Filename, pass, label)
}

func createEncryptedTestBytes(t *testing.T, pass string) []byte {
	t.Helper()
	created, err := Create(CreateOptions{
		DataDir: seedWorkspace(t), OutPath: t.TempDir(), Passphrase: pass, AppVersion: "1.0.0",
	})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	raw, err := os.ReadFile(created.Path)
	if err != nil {
		t.Fatalf("read archive: %v", err)
	}
	return raw
}

func verifyContainerDownloadAndRestore(t *testing.T, ctx context.Context, target RemoteTarget, filename, pass, label string) {
	t.Helper()
	dlPath, cleanup, err := DownloadRemoteToTemp(ctx, target, filename)
	if err != nil {
		t.Fatalf("%s DownloadRemoteToTemp: %v", label, err)
	}
	defer cleanup()
	ver, err := Verify(dlPath, pass)
	if err != nil || !ver.Valid || !ver.Encrypted || !ver.DBChecksOK {
		t.Fatalf("%s Verify = %+v, err=%v", label, ver, err)
	}
	restoreDir := filepath.Join(t.TempDir(), "restored")
	if _, err := Restore(dlPath, restoreDir, pass); err != nil {
		t.Fatalf("%s Restore: %v", label, err)
	}
	gotNote, err := os.ReadFile(filepath.Join(restoreDir, "notes", "welcome.md"))
	if err != nil || !bytes.Contains(gotNote, []byte("Local workspace note.")) {
		t.Fatalf("%s restored note mismatch: %q err=%v", label, string(gotNote), err)
	}
}

func TestIntegrationS3Container(t *testing.T) {
	endpoint := envOrSkip(t, "TONA_TEST_S3_ENDPOINT")
	bucket := envOrSkip(t, "TONA_TEST_S3_BUCKET")
	accessKey := envOrSkip(t, "TONA_TEST_S3_ACCESS_KEY")
	secretKey := envOrSkip(t, "TONA_TEST_S3_SECRET_KEY")
	region := os.Getenv("TONA_TEST_S3_REGION")
	if region == "" {
		region = DefaultS3Region
	}

	target, err := NewS3Target(S3Config{
		Endpoint:          endpoint,
		Bucket:            bucket,
		Region:            region,
		Prefix:            "tona-it/s3",
		AccessKey:         accessKey,
		PathStyle:         true,
		AllowInsecureHTTP: true,
	}, secretKey)
	if err != nil {
		t.Fatalf("NewS3Target: %v", err)
	}
	runRemoteContainerRoundTrip(t, target, "VersityGW-S3")

	// Verify bad secret is rejected by real SigV4 verification.
	badTarget, err := NewS3Target(S3Config{
		Endpoint: endpoint, Bucket: bucket, Region: region,
		AccessKey: accessKey, PathStyle: true, AllowInsecureHTTP: true,
	}, "wrong-secret-key")
	if err != nil {
		t.Fatalf("NewS3Target bad: %v", err)
	}
	if err := badTarget.Test(context.Background()); !errors.Is(err, ErrRemoteAuth) {
		t.Fatalf("VersityGW wrong secret err = %v; want ErrRemoteAuth", err)
	}

	// Verify real S3 Multipart Upload (> 5 MiB part size) against VersityGW.
	target.multipartThreshold = 5 << 20
	target.multipartPartSize = 5 << 20
	plain := bytes.Repeat([]byte("versitygw-multipart-payload-0123"), 200000) // ~6.4 MiB
	enc, err := EncryptEnvelope(plain, "mp-pass")
	if err != nil {
		t.Fatalf("EncryptEnvelope multipart: %v", err)
	}
	mpName := "tona-backup-2026-12-25-120000.tona-backup"
	if err := target.Upload(context.Background(), mpName, bytes.NewReader(enc), int64(len(enc))); err != nil {
		t.Fatalf("VersityGW multipart Upload: %v", err)
	}
	var got bytes.Buffer
	if _, err := target.Download(context.Background(), mpName, &got, MaxEncryptedBytes); err != nil {
		t.Fatalf("VersityGW multipart Download: %v", err)
	}
	if !bytes.Equal(got.Bytes(), enc) {
		t.Fatalf("VersityGW multipart mismatch: got %d want %d", got.Len(), len(enc))
	}
	if err := target.Delete(context.Background(), mpName); err != nil {
		t.Fatalf("VersityGW multipart Delete: %v", err)
	}
}

func TestIntegrationWebDAVContainer(t *testing.T) {
	davURL := envOrSkip(t, "TONA_TEST_WEBDAV_URL")
	user := envOrSkip(t, "TONA_TEST_WEBDAV_USER")
	pass := envOrSkip(t, "TONA_TEST_WEBDAV_PASS")

	target, err := NewWebDAVTarget(WebDAVConfig{
		URL:               davURL,
		Prefix:            "tona-it/webdav",
		Username:          user,
		AuthMode:          WebDAVAuthBasic,
		AllowInsecureHTTP: true,
	}, pass)
	if err != nil {
		t.Fatalf("NewWebDAVTarget: %v", err)
	}
	runRemoteContainerRoundTrip(t, target, "rclone-WebDAV")

	badTarget, err := NewWebDAVTarget(WebDAVConfig{
		URL: davURL, Username: user, AuthMode: WebDAVAuthBasic, AllowInsecureHTTP: true,
	}, "wrong-password")
	if err != nil {
		t.Fatalf("NewWebDAVTarget bad: %v", err)
	}
	if err := badTarget.Test(context.Background()); !errors.Is(err, ErrRemoteAuth) {
		t.Fatalf("rclone WebDAV wrong password err = %v; want ErrRemoteAuth", err)
	}
}

func TestIntegrationSFTPContainer(t *testing.T) {
	host := envOrSkip(t, "TONA_TEST_SFTP_HOST")
	portStr := envOrSkip(t, "TONA_TEST_SFTP_PORT")
	user := envOrSkip(t, "TONA_TEST_SFTP_USER")
	pass := envOrSkip(t, "TONA_TEST_SFTP_PASS")
	port, err := strconv.Atoi(portStr)
	if err != nil {
		t.Fatalf("invalid TONA_TEST_SFTP_PORT %q: %v", portStr, err)
	}

	ctx := context.Background()
	fp, keyType, err := ProbeSFTPHostKey(ctx, host, port)
	if err != nil {
		t.Fatalf("ProbeSFTPHostKey: %v", err)
	}
	t.Logf("probed SFTP container host key: %s (%s)", fp, keyType)

	// Unpinned and MITM-mismatched fingerprints must both be rejected.
	unpinned, _ := NewSFTPTarget(SFTPConfig{
		Host: host, Port: port, Username: user, AuthMode: SFTPAuthPassword,
	}, RemoteSecrets{SFTPPassword: pass})
	if err := unpinned.Test(ctx); !errors.Is(err, ErrHostKeyUnknown) {
		t.Fatalf("unpinned SFTP container err = %v; want ErrHostKeyUnknown", err)
	}
	mismatch, _ := NewSFTPTarget(SFTPConfig{
		Host: host, Port: port, Username: user, AuthMode: SFTPAuthPassword,
		HostKeyFingerprint: "SHA256:CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC",
	}, RemoteSecrets{SFTPPassword: pass})
	if err := mismatch.Test(ctx); !errors.Is(err, ErrHostKeyMismatch) {
		t.Fatalf("mismatched SFTP container err = %v; want ErrHostKeyMismatch", err)
	}

	// Password auth round-trip.
	pwTarget, err := NewSFTPTarget(SFTPConfig{
		Host: host, Port: port, Username: user, RemotePath: "tona-it/sftp-pass",
		AuthMode: SFTPAuthPassword, HostKeyFingerprint: fp,
	}, RemoteSecrets{SFTPPassword: pass})
	if err != nil {
		t.Fatalf("NewSFTPTarget password: %v", err)
	}
	runRemoteContainerRoundTrip(t, pwTarget, "rclone-SFTP-password")

	// SSH private key auth round-trip when key file is provided by the harness.
	if keyFile := os.Getenv("TONA_TEST_SFTP_KEY_FILE"); keyFile != "" {
		rawKey, err := os.ReadFile(keyFile)
		if err != nil {
			t.Fatalf("read TONA_TEST_SFTP_KEY_FILE: %v", err)
		}
		keyTarget, err := NewSFTPTarget(SFTPConfig{
			Host: host, Port: port, Username: user, RemotePath: "tona-it/sftp-key",
			AuthMode: SFTPAuthKey, HostKeyFingerprint: fp,
		}, RemoteSecrets{SFTPPrivateKey: string(rawKey)})
		if err != nil {
			t.Fatalf("NewSFTPTarget key: %v", err)
		}
		runRemoteContainerRoundTrip(t, keyTarget, "rclone-SFTP-key")
		fmt.Println("SFTP private key container integration verified")
	}
}
