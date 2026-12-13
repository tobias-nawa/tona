// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package backup

import (
	"bytes"
	"context"
	"net/http"
	"strings"
	"testing"
)

func newMultipartTestTarget(t *testing.T, srvURL string) (*S3Target, []byte) {
	t.Helper()
	target, err := NewS3Target(S3Config{
		Endpoint: srvURL, Bucket: "tona-bkp", Region: "eu-central-1",
		Prefix: "workstation/mp", AccessKey: "test-access-key", AllowInsecureHTTP: true,
	}, "test-secret-key")
	if err != nil {
		t.Fatalf("NewS3Target: %v", err)
	}
	target.multipartThreshold = 16 << 10
	target.multipartPartSize = 16 << 10
	bigPlain := bytes.Repeat([]byte("multipart-s3-xml-check-"), 2000)
	bigEnc, err := EncryptEnvelope(bigPlain, "mp-xml-pass-2026")
	if err != nil {
		t.Fatalf("EncryptEnvelope: %v", err)
	}
	return target, bigEnc
}

func TestS3CompleteMultipartRejectsHTTP200ErrorAndMalformedXML(t *testing.T) {
	cases := []struct {
		name     string
		body     string
		wantText string
	}{
		{
			name:     "http 200 keepalive whitespace with S3 Error XML",
			body:     "   \n   \t  <?xml version=\"1.0\" encoding=\"UTF-8\"?><Error><Code>InternalError</Code><Message>try again</Message></Error>",
			wantText: "InternalError",
		},
		{
			name:     "http 200 truncated XML",
			body:     "   <CompleteMultipartUploadResult><ETag>\"abc\"",
			wantText: "unexpected response body",
		},
		{
			name:     "http 200 unexpected root element",
			body:     "<UnexpectedRoot><ETag>\"abc\"</ETag></UnexpectedRoot>",
			wantText: "unexpected response body",
		},
		{
			name:     "http 200 empty CompleteMultipartUploadResult",
			body:     "<CompleteMultipartUploadResult></CompleteMultipartUploadResult>",
			wantText: "unexpected response body",
		},
		{
			name:     "http 200 empty body",
			body:     "   \n  ",
			wantText: "unexpected response body",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv, fs := newFakeS3Server(t, "test-access-key", "test-secret-key", "eu-central-1", "tona-bkp")
			var gotUploadID string
			fs.completeHook = func(w http.ResponseWriter, _, uploadID string) bool {
				gotUploadID = uploadID
				w.Header().Set("Content-Type", "application/xml")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(tc.body))
				return true
			}
			target, bigEnc := newMultipartTestTarget(t, srv.URL)
			err := target.Upload(context.Background(), "tona-backup-2026-12-21-120000.tona-backup",
				bytes.NewReader(bigEnc), int64(len(bigEnc)))
			if err == nil || !strings.Contains(err.Error(), tc.wantText) {
				t.Fatalf("Upload err = %v, want substring %q", err, tc.wantText)
			}
			fs.mu.Lock()
			aborted := append([]string(nil), fs.aborted...)
			fs.mu.Unlock()
			if len(aborted) != 1 || aborted[0] != gotUploadID {
				t.Fatalf("aborted uploads = %v, want [%s]", aborted, gotUploadID)
			}
		})
	}
}

func TestS3CompleteMultipartAcceptsKeepaliveWhitespaceAndValidXML(t *testing.T) {
	srv, fs := newFakeS3Server(t, "test-access-key", "test-secret-key", "eu-central-1", "tona-bkp")
	fs.completeHook = func(w http.ResponseWriter, _, _ string) bool {
		w.Header().Set("Content-Type", "application/xml")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("   \n  \t  <CompleteMultipartUploadResult><ETag>\"abc\"</ETag></CompleteMultipartUploadResult>"))
		return true
	}
	target, bigEnc := newMultipartTestTarget(t, srv.URL)
	if err := target.Upload(context.Background(), "tona-backup-2026-12-21-120100.tona-backup",
		bytes.NewReader(bigEnc), int64(len(bigEnc))); err != nil {
		t.Fatalf("Upload with keepalive spaces and valid XML failed: %v", err)
	}
	fs.mu.Lock()
	abortedCount := len(fs.aborted)
	fs.mu.Unlock()
	if abortedCount != 0 {
		t.Fatalf("successful upload unexpectedly called abortMultipart %d times", abortedCount)
	}
}
